"""Small, dependency-light helpers for evaluation evidence hygiene.

This module deliberately has no Isaac Gym or Torch dependency so the metric
and logging contracts can be unit tested outside the simulator environment.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping

import numpy as np


def format_goal_collection_lines(
    current: int,
    maximum: int,
    env_id: int,
    goal_id: int,
    status: str,
    num_frames: int,
    accumulated: int,
    milestone: bool,
) -> List[str]:
    """Format one stable outcome line plus an optional progress line.

    Historically every tenth outcome switched to a progress-only line.  Log
    consumers that counted ``status: ...`` therefore saw exactly 900 outcomes
    from a 1000-goal run.  Outcome and progress are now orthogonal: every goal
    emits the same parseable outcome line, while milestone calls additionally
    retain the old progress line for human readers and existing monitors.
    """

    lines = [(
        f"Collected goal {current}/{maximum}: env {env_id}, goal {goal_id}, "
        f"status: {status} ({num_frames} frames) |"
    )]
    if milestone:
        lines.append(
            f"[Progress] Collected {current}/{maximum} trajectories "
            f"(accumulated: {accumulated}) |"
        )
    return lines


def _target_speed_for_frames(trajectory: Mapping[str, Any], length: int) -> np.ndarray:
    stacked = trajectory.get("tar_speed_stacked")
    if stacked is not None:
        target = np.asarray(stacked, dtype=np.float64).reshape(-1)
        if target.shape[0] != length:
            raise ValueError(
                "Target speed shape mismatch: expected ({},), got {}".format(
                    length, target.shape
                )
            )
        return target
    if trajectory.get("tar_speed") is None:
        raise KeyError("Velocity trajectory is missing tar_speed(_stacked)")
    return np.full(length, float(trajectory["tar_speed"]), dtype=np.float64)


def _target_direction_for_frames(
    trajectory: Mapping[str, Any], length: int
) -> np.ndarray:
    stacked = trajectory.get("tar_dir_stacked")
    if stacked is not None:
        target = np.asarray(stacked, dtype=np.float64)
        if target.shape != (length, 2):
            raise ValueError(
                "Target direction shape mismatch: expected ({}, 2), got {}".format(
                    length, target.shape
                )
            )
    else:
        direction = trajectory.get("tar_dir")
        if direction is None:
            # Old trajectory files always have scalar target speed, but some do
            # not carry direction.  Scalar speed metrics remain valid; vector
            # and heading metrics are reported as unavailable for those files.
            return np.empty((length, 0), dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64).reshape(-1)
        if direction.shape != (2,):
            raise ValueError(
                "Target direction shape mismatch: expected (2,), got {}".format(
                    direction.shape
                )
            )
        target = np.repeat(direction[None, :], length, axis=0)

    norm = np.linalg.norm(target, axis=1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("Target direction must be nonzero")
    return target / norm


def velocity_tracking_metrics(
    trajectories: Iterable[Mapping[str, Any]],
    total_steps: int = 200,
    ignore_steps: int = 90,
) -> Dict[str, Any]:
    """Compute cancellation-free velocity metrics over observed eval frames.

    The canonical speed MAE/RMSE include every trajectory that reaches the
    post-warm-up window, including trajectories that terminate before
    ``total_steps``.  Episodes ending before that window are retained in the
    coverage/survival denominator instead of being silently discarded.

    A legacy full-horizon ``abs(sum(signed errors)) / n`` statistic is returned
    only so historical NaP-paper reproduction output remains parseable.
    """

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if ignore_steps < 0 or ignore_steps >= total_steps:
        raise ValueError("ignore_steps must satisfy 0 <= ignore_steps < total_steps")

    trajectories = list(trajectories)
    speed_errors: List[np.ndarray] = []
    vector_error_norms: List[np.ndarray] = []
    velocity_direction_errors_deg: List[np.ndarray] = []
    body_heading_errors_deg: List[np.ndarray] = []
    per_episode_speed_mae: List[float] = []
    legacy_full_horizon: List[float] = []
    full_horizon = 0
    partial_post_warmup = 0
    no_post_warmup = 0

    for trajectory in trajectories:
        root_vel = trajectory.get("root_vel")
        if root_vel is None:
            raise KeyError("Velocity trajectory is missing root_vel")
        root_vel = np.asarray(root_vel, dtype=np.float64)
        if root_vel.ndim != 2 or root_vel.shape[1] < 2:
            raise ValueError(
                "Root velocity shape mismatch: expected (T, 2+) got {}".format(
                    root_vel.shape
                )
            )

        length = int(root_vel.shape[0])
        target_speed = _target_speed_for_frames(trajectory, length)
        target_direction = _target_direction_for_frames(trajectory, length)
        root_vel_2d = root_vel[:, :2]
        current_speed = np.linalg.norm(root_vel_2d, axis=1)

        end = min(length, total_steps)
        if length >= total_steps:
            full_horizon += 1
        elif end > ignore_steps:
            partial_post_warmup += 1

        if end <= ignore_steps:
            no_post_warmup += 1
            continue

        window = slice(ignore_steps, end)
        signed_speed_error = current_speed[window] - target_speed[window]
        speed_errors.append(signed_speed_error)
        per_episode_speed_mae.append(float(np.mean(np.abs(signed_speed_error))))

        if target_direction.shape[1] == 2:
            target_velocity = target_direction[window] * target_speed[window, None]
            vector_error = root_vel_2d[window] - target_velocity
            vector_error_norms.append(np.linalg.norm(vector_error, axis=1))

            moving = current_speed[window] > 1e-8
            if np.any(moving):
                current_direction = root_vel_2d[window][moving]
                current_direction = current_direction / np.linalg.norm(
                    current_direction, axis=1, keepdims=True
                )
                cos_angle = np.sum(
                    current_direction * target_direction[window][moving], axis=1
                )
                velocity_direction_errors_deg.append(
                    np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
                )

            root_rot = trajectory.get("root_rot")
            if root_rot is not None:
                root_rot = np.asarray(root_rot, dtype=np.float64)
                if root_rot.shape != (length, 4):
                    raise ValueError(
                        "Root rotation shape mismatch: expected ({}, 4), got {}".format(
                            length, root_rot.shape
                        )
                    )
                # Isaac Gym quaternions are stored xyzw.  Rotate the local +x
                # axis and compare its XY projection with the target heading,
                # matching nap.utils.torch_utils.calc_heading.
                quat = root_rot[window]
                quat_norm = np.linalg.norm(quat, axis=1, keepdims=True)
                valid_quat = quat_norm[:, 0] > 1e-12
                quat = quat / np.maximum(quat_norm, 1e-12)
                qx, qy, qz, qw = [quat[:, i] for i in range(4)]
                body_forward_xy = np.stack(
                    [
                        1.0 - 2.0 * (qy * qy + qz * qz),
                        2.0 * (qx * qy + qw * qz),
                    ],
                    axis=1,
                )
                forward_norm = np.linalg.norm(body_forward_xy, axis=1)
                valid_heading = valid_quat & (forward_norm > 1e-8)
                if np.any(valid_heading):
                    body_forward_xy = (
                        body_forward_xy[valid_heading]
                        / forward_norm[valid_heading, None]
                    )
                    cos_angle = np.sum(
                        body_forward_xy
                        * target_direction[window][valid_heading],
                        axis=1,
                    )
                    body_heading_errors_deg.append(
                        np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
                    )

        if length == total_steps:
            full_signed_error = (
                current_speed[ignore_steps:total_steps]
                - target_speed[ignore_steps:total_steps]
            )
            legacy_full_horizon.append(float(abs(np.sum(full_signed_error))))

    result: Dict[str, Any] = {
        "episodes_total": len(trajectories),
        "episodes_full_horizon": full_horizon,
        "episodes_partial_post_warmup": partial_post_warmup,
        "episodes_without_post_warmup": no_post_warmup,
        "episodes_with_post_warmup": len(speed_errors),
        "post_warmup_frames": int(sum(errors.size for errors in speed_errors)),
        "survival_rate": (
            float(full_horizon) / len(trajectories) if trajectories else float("nan")
        ),
        "legacy_full_horizon_episodes": len(legacy_full_horizon),
    }

    if speed_errors:
        all_speed_errors = np.concatenate(speed_errors)
        result.update(
            {
                "speed_mae": float(np.mean(np.abs(all_speed_errors))),
                "speed_rmse": float(np.sqrt(np.mean(np.square(all_speed_errors)))),
                "episode_mean_speed_mae": float(np.mean(per_episode_speed_mae)),
                "episode_std_speed_mae": float(np.std(per_episode_speed_mae)),
            }
        )
    else:
        result.update(
            {
                "speed_mae": float("nan"),
                "speed_rmse": float("nan"),
                "episode_mean_speed_mae": float("nan"),
                "episode_std_speed_mae": float("nan"),
            }
        )

    if vector_error_norms:
        all_vector_error_norms = np.concatenate(vector_error_norms)
        result["vector_error_mean"] = float(np.mean(all_vector_error_norms))
        result["vector_error_rmse"] = float(
            np.sqrt(np.mean(np.square(all_vector_error_norms)))
        )
    else:
        result["vector_error_mean"] = float("nan")
        result["vector_error_rmse"] = float("nan")

    if velocity_direction_errors_deg:
        all_direction_errors = np.concatenate(velocity_direction_errors_deg)
        result["velocity_direction_mae_deg"] = float(
            np.mean(all_direction_errors)
        )
        result["velocity_direction_frames"] = int(all_direction_errors.size)
    else:
        result["velocity_direction_mae_deg"] = float("nan")
        result["velocity_direction_frames"] = 0

    if body_heading_errors_deg:
        all_body_heading_errors = np.concatenate(body_heading_errors_deg)
        result["body_heading_mae_deg"] = float(
            np.mean(all_body_heading_errors)
        )
        result["body_heading_frames"] = int(all_body_heading_errors.size)
    else:
        result["body_heading_mae_deg"] = float("nan")
        result["body_heading_frames"] = 0

    if legacy_full_horizon:
        denom = total_steps - ignore_steps
        result["legacy_mean_abs_signed_sum"] = float(
            np.mean(legacy_full_horizon) / denom
        )
        result["legacy_std_abs_signed_sum"] = float(
            np.std(legacy_full_horizon) / denom
        )
    else:
        result["legacy_mean_abs_signed_sum"] = float("nan")
        result["legacy_std_abs_signed_sum"] = float("nan")

    return result
