#!/usr/bin/env python3
"""
Evaluate collected trajectory .pkl files from NaP test runs.

Example (from NaP_prerelease repo root):
  python nap/evaluation/run_evaluate.py \\
      --data-path output/joint_positions/reach_terrain/reach_terrain_1778248438.pkl

After collection with collect_joint_positions=True, pkls are written under:
  output/joint_positions/reach/          (flat goal reach)
  output/joint_positions/reach_terrain/  (terrain goal reach)
  output/joint_positions/reach_multi/    (multi-target)
  output/joint_positions/velocity/       (velocity control, flat)
  output/joint_positions/velocity_terrain/
  output/joint_positions/sit/
  output/joint_positions/traj_terrain/   (path following)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from animate_trajectories import (  # noqa: E402
    animate_goal_reaching_trajectories,
    animate_sitting_fallen_trajectories,
    animate_velocity_control_trajectories,
)
from evidence_hygiene import velocity_tracking_metrics  # noqa: E402
from motion_jitter import compute_jerk, compute_jitter, compute_velocity_smoothness  # noqa: E402
from physics_metrics import physical_metrics_pos  # noqa: E402


def _print_target_success_rates_if_present(data_dict):
    task_names = ("Pelvis", "R_Hand", "L_Hand")
    metadata = data_dict.get("metadata", {})
    task_trial_stats = metadata.get("task_trial_stats", {})
    if not isinstance(task_trial_stats, dict) or len(task_trial_stats) == 0:
        print("Per-target success rates: N/A")
        return

    printed_any = False
    print("Per-target success rates:")
    for task_name in task_names:
        task_stats = task_trial_stats.get(task_name)
        if not isinstance(task_stats, dict):
            continue

        total_trials = task_stats.get("total_trials")
        success_trials = task_stats.get("success_trials")
        success_rate = task_stats.get("success_rate")
        if success_rate is None:
            continue

        printed_any = True
        print(
            f"  {task_name}: {float(success_rate):.4f} "
            f"({success_trials}/{total_trials})"
        )

    if not printed_any:
        print("  N/A")


def _trajectory_status(trajectory):
    """NaP uses goal_status; UniPhys steer uses episode_status."""
    return trajectory.get("goal_status", trajectory.get("episode_status"))


def evaluate(data_path: str, animate: bool = False, sitting: bool = False, animate_status=None):
    data_path = os.path.abspath(data_path)
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Trajectory file not found: {data_path}")

    print(f"Loading: {data_path}")
    data = joblib.load(data_path)
    trajectories = data["trajectories"]

    _print_target_success_rates_if_present(data)

    has_goal_status = _trajectory_status(trajectories[0]) is not None
    has_tar_speed = "tar_speed" in trajectories[0]
    path_following_only = (not has_goal_status) and (not has_tar_speed)
    velocity_control = has_tar_speed

    if velocity_control:
        total_steps = 200
        num_short = sum(
            1 for traj in trajectories
            if traj["rigid_body_pos"].shape[0] < total_steps
        )
        print("fallen: ", num_short)

        traj_list = [np.asarray(tr["rigid_body_pos"]) for tr in data["trajectories"]]
        lengths = [t.shape[0] for t in traj_list]
        root_pos_list = [
            np.asarray(tr["root_pos"]) if "root_pos" in tr else None
            for tr in data["trajectories"]
        ]
        tar_speeds = [float(tr["tar_speed"]) for tr in data["trajectories"]]

        speed_list = []
        for tr, t in zip(data["trajectories"], traj_list):
            T = t.shape[0]
            speeds = np.zeros(T, dtype=np.float32)
            if "root_vel" in tr:
                root_vel = np.asarray(tr["root_vel"])
                if root_vel.ndim == 2 and root_vel.shape[0] == T:
                    speeds = np.linalg.norm(root_vel[:, :2], axis=1).astype(np.float32)
                else:
                    raise ValueError(
                        f"Root velocity shape mismatch: expected (T, 3) or (T, 2), got {root_vel.shape}"
                    )
            speed_list.append(speeds)

        ignore_steps = 90
        velocity_metrics = velocity_tracking_metrics(
            trajectories, total_steps=total_steps, ignore_steps=ignore_steps
        )
        print(
            "Velocity metric coverage: "
            f"episodes={velocity_metrics['episodes_total']}, "
            f"full_horizon={velocity_metrics['episodes_full_horizon']}, "
            f"partial_post_warmup={velocity_metrics['episodes_partial_post_warmup']}, "
            f"no_post_warmup={velocity_metrics['episodes_without_post_warmup']}, "
            f"post_warmup_frames={velocity_metrics['post_warmup_frames']}"
        )
        print(
            "Velocity full-horizon survival rate: "
            f"{velocity_metrics['survival_rate']:.4f} "
            f"({velocity_metrics['episodes_full_horizon']}/{velocity_metrics['episodes_total']})"
        )
        print(
            f"Velocity speed MAE (all observed steps {ignore_steps}..termination): "
            f"{velocity_metrics['speed_mae']:.4f} m/s"
        )
        print(
            f"Velocity speed RMSE (all observed steps {ignore_steps}..termination): "
            f"{velocity_metrics['speed_rmse']:.4f} m/s"
        )
        print(
            f"Velocity vector-error mean (all observed steps {ignore_steps}..termination): "
            f"{velocity_metrics['vector_error_mean']:.4f} m/s"
        )
        print(
            f"Velocity vector-error RMSE (all observed steps {ignore_steps}..termination): "
            f"{velocity_metrics['vector_error_rmse']:.4f} m/s"
        )
        print(
            f"Velocity direction MAE (moving frames): "
            f"{velocity_metrics['velocity_direction_mae_deg']:.4f} deg "
            f"(n={velocity_metrics['velocity_direction_frames']})"
        )
        print(
            f"Body heading MAE (frames with valid root rotation): "
            f"{velocity_metrics['body_heading_mae_deg']:.4f} deg "
            f"(n={velocity_metrics['body_heading_frames']})"
        )

        # Preserve the donor's stdout contract for historical G0 parser and
        # paper-number reproduction.  This is explicitly legacy: signed errors
        # can cancel and only full-horizon trajectories enter it.
        print(
            "Legacy velocity metric below: full-horizon only; signed errors "
            "may cancel. Use Velocity speed MAE/RMSE for new comparisons."
        )
        print(
            "# length-total_steps trajectories (for velocity error): "
            f"{velocity_metrics['legacy_full_horizon_episodes']}"
        )
        if velocity_metrics["legacy_full_horizon_episodes"] > 0:
            print(
                f"Mean sum(current_speed - target_speed) over steps {ignore_steps}..{total_steps}: "
                f"{velocity_metrics['legacy_mean_abs_signed_sum']:.4f}"
            )
            print(
                f"Std  sum(current_speed - target_speed) over steps {ignore_steps}..{total_steps}: "
                f"{velocity_metrics['legacy_std_abs_signed_sum']:.4f}"
            )

        if animate:
            show_only_short = False
            if show_only_short:
                indices = [i for i, T in enumerate(lengths) if T < total_steps]
            else:
                indices = list(range(len(traj_list)))
            if len(indices) > 0:
                animate_velocity_control_trajectories(
                    [traj_list[i] for i in indices],
                    [lengths[i] for i in indices],
                    [root_pos_list[i] for i in indices],
                    [speed_list[i] for i in indices],
                    [tar_speeds[i] for i in indices],
                    animate=True,
                )
    elif path_following_only:
        print(f"Path-following trajectory file detected: {len(trajectories)} episodes")
        print(
            "Task-specific success/velocity metrics are skipped; "
            "only motion naturalness metrics will be reported."
        )

    if sitting and animate:
        if animate_status is None:
            filtered_indices = list(range(len(trajectories)))
        else:
            filtered_indices = [
                i for i, tr in enumerate(trajectories)
                if _trajectory_status(tr) == animate_status
            ]
        animate_sitting_fallen_trajectories(
            trajectories, filtered_indices, animate=True, ANIMATE_STATUS=animate_status
        )

    if not velocity_control and not sitting and animate:
        if animate_status is None:
            goal_reach_indices = list(range(len(trajectories)))
        else:
            goal_reach_indices = [
                i for i, tr in enumerate(trajectories)
                if _trajectory_status(tr) == animate_status
            ]
        animate_goal_reaching_trajectories(trajectories, goal_reach_indices, animate=True)

    if len(trajectories) == 0:
        raise ValueError("No trajectories found in data['trajectories']")

    num_joints = int(trajectories[0]["rigid_body_pos"].shape[1])
    coord_dim = int(trajectories[0]["rigid_body_pos"].shape[2])
    max_frames = max(int(tr["rigid_body_pos"].shape[0]) for tr in trajectories)
    max_episodes = len(trajectories)

    motions = torch.zeros((max_episodes, max_frames, num_joints, coord_dim))
    lengths = [0] * max_episodes
    success_count = 0
    timeout_count = 0
    fallen_count = 0
    idx = 0

    if velocity_control:
        for trajectory in trajectories:
            traj_len = int(trajectory["rigid_body_pos"].shape[0])
            if traj_len >= total_steps:
                motions[idx, :traj_len, :, :] = torch.from_numpy(trajectory["rigid_body_pos"])
                lengths[idx] = traj_len
                idx += 1
                success_count += 1
    elif path_following_only:
        for trajectory in trajectories:
            status = _trajectory_status(trajectory)
            if status == "fallen":
                fallen_count += 1
                continue
            if status == "success":
                success_count += 1
            elif status == "timeout":
                timeout_count += 1

            traj_len = int(trajectory["rigid_body_pos"].shape[0])
            if traj_len <= 0:
                continue
            motions[idx, :traj_len, :, :] = torch.from_numpy(trajectory["rigid_body_pos"])
            lengths[idx] = traj_len
            idx += 1
        if success_count == 0 and timeout_count == 0:
            success_count = idx
    else:
        ignore_final_steps = 0
        ignore_start_steps = 0
        for trajectory in trajectories:
            status = _trajectory_status(trajectory)
            if status == "success":
                traj_len = int(trajectory["rigid_body_pos"].shape[0])
                sliced = trajectory["rigid_body_pos"][
                    ignore_start_steps : traj_len - ignore_final_steps, :, :
                ]
                n_frames = min(sliced.shape[0], motions.shape[1])
                if n_frames <= 0:
                    continue
                success_count += 1
                motions[idx, :n_frames, :, :] = torch.from_numpy(sliced[:n_frames])
                lengths[idx] = n_frames
                idx += 1
            elif status == "timeout":
                traj_len = int(trajectory["rigid_body_pos"].shape[0])
                sliced = trajectory["rigid_body_pos"][
                    ignore_start_steps : traj_len - ignore_final_steps, :, :
                ]
                n_frames = min(sliced.shape[0], motions.shape[1])
                if n_frames <= 0:
                    continue
                timeout_count += 1
                motions[idx, :n_frames, :, :] = torch.from_numpy(sliced[:n_frames])
                lengths[idx] = n_frames
                idx += 1
            elif status == "fallen":
                fallen_count += 1

    motions = motions[:idx]
    lengths = lengths[:idx]
    motions = motions.permute(0, 2, 3, 1)

    metric_sim = physical_metrics_pos(motions, lengths)
    for key, value in metric_sim.items():
        print(f"{key}: {value}")

    fps = 30.0
    jitter = []
    jerk = []
    jerk_values = []
    skipped_jitter_count = 0
    skipped_jerk_count = 0

    for i, length in enumerate(lengths):
        motion = motions[i, :, :, :length].permute(2, 0, 1)
        T = motion.shape[0]
        motion_flat = motion.reshape(T, -1)

        if T >= 3:
            jitter.append(compute_velocity_smoothness(motion_flat))
        else:
            skipped_jitter_count += 1

        if T >= 4:
            jerk.append(compute_jitter(motion_flat))
            jerk_values.append(compute_jerk(motion_flat))
        else:
            skipped_jerk_count += 1

    if skipped_jitter_count > 0:
        print(f"Skipped {skipped_jitter_count} trajectories with length < 3 frames for jitter computation")
    if skipped_jerk_count > 0:
        print(f"Skipped {skipped_jerk_count} trajectories with length < 4 frames for jerk computation")

    if len(jitter) > 0:
        print(f"Jittering={np.mean(jitter)} x {fps} x {fps} = {np.mean(jitter) * (fps ** 2)} mm/s²")
    else:
        print("Jittering=NaN (no valid trajectories with length >= 3)")
    if len(jerk) > 0:
        print(f"Jerk={np.mean(jerk)} x {fps} x {fps} x {fps} = {np.mean(jerk) * (fps ** 3)} mm/s³")
    else:
        print("Jerk=NaN (no valid trajectories with length >= 4)")
    if len(jerk_values) > 0:
        print(
            f"Jerk={np.mean(jerk_values)} x {fps} x {fps} x {fps} = "
            f"{np.mean(jerk_values) * (fps ** 3)} mm/s³"
        )
    else:
        print("Jerk=NaN (no valid trajectories with length >= 4)")

    if path_following_only:
        print(f"Collected trajectory count: {success_count}")
    elif velocity_control:
        # Completing the fixed horizon is a survival outcome, not evidence that
        # the commanded velocity was tracked accurately.  Tracking quality is
        # reported separately above via speed/vector MAE and RMSE.
        print(f"Full-horizon survival count: {success_count}")
        print(f"Early-terminated count: {len(trajectories) - success_count}")
        print(
            "Full-horizon survival rate: "
            f"{success_count / len(trajectories):.4f} "
            f"({success_count}/{len(trajectories)})"
        )
    else:
        print(f"Success count: {success_count}")
        print(f"Timeout count: {timeout_count}")
        print(f"Fallen count: {fallen_count}")

    metadata = data.get("metadata", {})
    total_frames = metadata.get("total_frames")
    total_wall_time = metadata.get("total_wall_time")
    if total_frames is not None and total_wall_time is not None:
        print(f"Total frames: {total_frames}")
        print(f"Total wall time: {total_wall_time}")
        if total_wall_time > 0:
            print(f"FPS: {total_frames / total_wall_time:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate NaP-collected trajectory pickle files (same metrics as CLoSD run_evaluate_example.py)."
    )
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to .pkl file (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Show matplotlib trajectory animations (requires display).",
    )
    parser.add_argument(
        "--sitting",
        action="store_true",
        help="Use sitting-task animation mode when --animate is set.",
    )
    parser.add_argument(
        "--animate-status",
        default=None,
        choices=["success", "timeout", "fallen"],
        help="Only animate trajectories with this status.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    data_path = Path(args.data_path)
    if not data_path.is_absolute():
        data_path = repo_root / data_path
    evaluate(
        str(data_path),
        animate=args.animate,
        sitting=args.sitting,
        animate_status=args.animate_status,
    )


if __name__ == "__main__":
    main()
