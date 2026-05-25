"""
Animation utilities for visualizing trajectories.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# SMPL-like skeleton connectivity
SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # left leg
    (0, 5), (5, 6), (6, 7), (7, 8),        # right leg
    (0, 9), (9, 10), (10, 11), (11, 12),   # spine
    (12, 13), (13, 14), (14, 15),          # left arm
    (12, 16), (16, 17), (17, 18),          # right arm
]


def animate_velocity_control_trajectories(
    traj_list, lengths, root_pos_list, speed_list, tar_speeds, animate=True
):
    """
    Animate velocity control trajectories with speed and root height overlays.
    
    Args:
        traj_list: List of trajectory arrays, each shape (T, 24, 3)
        lengths: List of trajectory lengths
        root_pos_list: List of root positions (or None), each shape (T, 3)
        speed_list: List of speed arrays, each shape (T,)
        tar_speeds: List of target speeds (scalars)
        animate: Whether to show the animation
    """
    cum_lengths = np.cumsum(lengths)
    total_frames = int(cum_lengths[-1])

    # Compute global bounds
    all_xyz = np.concatenate([t.reshape(-1, 3) for t in traj_list], axis=0)
    x_min, y_min, z_min = all_xyz.min(axis=0)
    x_max, y_max, z_max = all_xyz.max(axis=0)
    max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
    cx, cy, cz = (x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Initialize scatter and line objects
    scat = ax.scatter([], [], [], c="b", s=20)
    lines = [ax.plot([], [], [], c="k")[0] for _ in SKELETON_EDGES]

    # Text overlays
    speed_text = ax.text2D(0.05, 0.95, "", transform=ax.transAxes)
    tar_speed_text = ax.text2D(0.05, 0.90, "", transform=ax.transAxes)
    pelvis_text = ax.text2D(0.05, 0.85, "", transform=ax.transAxes)
    traj_text = ax.text2D(0.05, 0.80, "", transform=ax.transAxes)

    ax.set_xlim(cx - max_range/2, cx + max_range/2)
    ax.set_ylim(cy - max_range/2, cy + max_range/2)
    ax.set_zlim(cz - max_range/2, cz + max_range/2)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("All trajectories (played one after another)")

    def get_traj_and_local_frame(global_f):
        """Map global frame index -> (trajectory index, trajectory array, local frame index)."""
        idx = int(np.searchsorted(cum_lengths, global_f, side="right"))
        start = 0 if idx == 0 else int(cum_lengths[idx - 1])
        local_f = int(global_f - start)
        return idx, traj_list[idx], local_f

    follow_range = 1.5

    def update(frame):
        traj_idx, traj_np, local_f = get_traj_and_local_frame(frame)
        joints = traj_np[local_f]  # (24, 3)
        xs, ys, zs = joints[:, 0], joints[:, 1], joints[:, 2]

        # Update scatter
        scat._offsets3d = (xs, ys, zs)

        # Update skeleton lines
        for line, (i, j) in zip(lines, SKELETON_EDGES):
            x_line = np.array([joints[i, 0], joints[j, 0]])
            y_line = np.array([joints[i, 1], joints[j, 1]])
            z_line = np.array([joints[i, 2], joints[j, 2]])
            line.set_data(x_line, y_line)
            line.set_3d_properties(z_line)

        # Camera follow: center on root joint
        if root_pos_list[traj_idx] is not None:
            root_x, root_y, root_z = root_pos_list[traj_idx][local_f]
        else:
            root_x, root_y, root_z = joints[0]
        ax.set_xlim(root_x - follow_range, root_x + follow_range)
        ax.set_ylim(root_y - follow_range, root_y + follow_range)
        ax.set_zlim(root_z - follow_range, root_z + follow_range)

        # Update overlay texts
        curr_speed = speed_list[traj_idx][local_f]
        tar_speed = tar_speeds[traj_idx]
        if root_pos_list[traj_idx] is not None:
            root_height = root_pos_list[traj_idx][local_f, 2]
        else:
            root_height = joints[0, 2]
        speed_text.set_text(f"Current speed: {curr_speed:.2f}")
        tar_speed_text.set_text(f"Target speed:  {tar_speed:.2f}")
        pelvis_text.set_text(f"Root height: {root_height:.3f}")
        traj_text.set_text(f"Trajectory: {traj_idx}")

        return [scat, *lines, speed_text, tar_speed_text, pelvis_text, traj_text]

    ani = FuncAnimation(fig, update, frames=total_frames, interval=30, blit=False)

    if animate:
        plt.show()
    
    return ani


def animate_sitting_fallen_trajectories(
    trajectories, fallen_indices, animate=True, ANIMATE_STATUS=None
):
    """
    Animate sitting fallen trajectories.
    
    Args:
        trajectories: List of trajectory dictionaries
        fallen_indices: List of indices of fallen trajectories
        animate: Whether to show the animation
    """
    if len(fallen_indices) == 0:
        print("No fallen trajectories found for sitting dataset.")
        return None

    fallen_traj_list = [
        np.asarray(trajectories[i]["rigid_body_pos"])
        for i in fallen_indices
    ]
    fallen_root_pos_list = [
        np.asarray(trajectories[i]["root_pos"]) if "root_pos" in trajectories[i] else None
        for i in fallen_indices
    ]
    fallen_lengths = [t.shape[0] for t in fallen_traj_list]
    fallen_cum_lengths = np.cumsum(fallen_lengths)
    fallen_total_frames = int(fallen_cum_lengths[-1])

    # Compute bounds
    fallen_all_xyz = np.concatenate(
        [t.reshape(-1, 3) for t in fallen_traj_list],
        axis=0,
    )
    x_min_f, y_min_f, z_min_f = fallen_all_xyz.min(axis=0)
    x_max_f, y_max_f, z_max_f = fallen_all_xyz.max(axis=0)
    max_range_f = max(
        x_max_f - x_min_f,
        y_max_f - y_min_f,
        z_max_f - z_min_f,
    )
    cx_f = (x_min_f + x_max_f) / 2
    cy_f = (y_min_f + y_max_f) / 2
    cz_f = (z_min_f + z_max_f) / 2

    fig_f = plt.figure()
    ax_f = fig_f.add_subplot(111, projection="3d")

    scat_f = ax_f.scatter([], [], [], c="r", s=20)
    lines_f = [ax_f.plot([], [], [], c="k")[0] for _ in SKELETON_EDGES]

    pelvis_text_f = ax_f.text2D(0.05, 0.95, "", transform=ax_f.transAxes)
    traj_text_f = ax_f.text2D(0.05, 0.90, "", transform=ax_f.transAxes)

    ax_f.set_xlim(cx_f - max_range_f / 2, cx_f + max_range_f / 2)
    ax_f.set_ylim(cy_f - max_range_f / 2, cy_f + max_range_f / 2)
    ax_f.set_zlim(cz_f - max_range_f / 2, cz_f + max_range_f / 2)
    ax_f.set_xlabel("X")
    ax_f.set_ylabel("Y")
    ax_f.set_zlabel("Z")
    ax_f.set_title(f"Sitting: {ANIMATE_STATUS} trajectories")

    def get_fallen_traj_and_local_frame(global_f):
        """Map global frame -> (fallen_list_idx, traj_array, local_frame)."""
        idx = int(np.searchsorted(fallen_cum_lengths, global_f, side="right"))
        start = 0 if idx == 0 else int(fallen_cum_lengths[idx - 1])
        local_f = int(global_f - start)
        return idx, fallen_traj_list[idx], local_f

    follow_range_f = 1.5

    def update_fallen(frame):
        f_idx, traj_np_f, local_f = get_fallen_traj_and_local_frame(frame)
        joints = traj_np_f[local_f]  # (24, 3)
        xs, ys, zs = joints[:, 0], joints[:, 1], joints[:, 2]

        scat_f._offsets3d = (xs, ys, zs)

        for line, (i, j) in zip(lines_f, SKELETON_EDGES):
            x_line = np.array([joints[i, 0], joints[j, 0]])
            y_line = np.array([joints[i, 1], joints[j, 1]])
            z_line = np.array([joints[i, 2], joints[j, 2]])
            line.set_data(x_line, y_line)
            line.set_3d_properties(z_line)

        # Follow root
        if fallen_root_pos_list[f_idx] is not None:
            root_x, root_y, root_z = fallen_root_pos_list[f_idx][local_f]
        else:
            root_x, root_y, root_z = joints[0]
        ax_f.set_xlim(root_x - follow_range_f, root_x + follow_range_f)
        ax_f.set_ylim(root_y - follow_range_f, root_y + follow_range_f)
        ax_f.set_zlim(root_z - follow_range_f, root_z + follow_range_f)

        # Root height
        if fallen_root_pos_list[f_idx] is not None:
            root_height_f = fallen_root_pos_list[f_idx][local_f, 2]
        else:
            root_height_f = joints[0, 2]
        pelvis_text_f.set_text(f"Root height: {root_height_f:.3f}")

        # Show original trajectory index
        orig_idx = fallen_indices[f_idx]
        traj_text_f.set_text(f"Fallen trajectory index: {orig_idx}")

        return [scat_f, *lines_f, pelvis_text_f, traj_text_f]

    ani_f = FuncAnimation(
        fig_f,
        update_fallen,
        frames=fallen_total_frames,
        interval=30,
        blit=False,
    )

    if animate:
        plt.show()
    
    return ani_f


def animate_goal_reaching_trajectories(
    trajectories, goal_reach_indices, animate=True
):
    """
    Animate goal-reaching trajectories with episode info overlays.
    
    Args:
        trajectories: List of trajectory dictionaries
        goal_reach_indices: List of indices of trajectories to animate
        animate: Whether to show the animation
    """
    if len(goal_reach_indices) == 0:
        print("No successful trajectories found for goal-reaching dataset.")
        return None

    goal_reach_traj_list = [
        np.asarray(trajectories[i]["rigid_body_pos"])
        for i in goal_reach_indices
    ]
    goal_reach_root_pos_list = [
        np.asarray(trajectories[i]["root_pos"]) if "root_pos" in trajectories[i] else None
        for i in goal_reach_indices
    ]
    goal_reach_lengths = [t.shape[0] for t in goal_reach_traj_list]
    goal_reach_episode_ids = [
        trajectories[i].get("episode_id", trajectories[i].get("id", i))
        for i in goal_reach_indices
    ]
    goal_reach_cum_lengths = np.cumsum(goal_reach_lengths)
    goal_reach_total_frames = int(goal_reach_cum_lengths[-1])

    # Compute bounds
    goal_reach_all_xyz = np.concatenate(
        [t.reshape(-1, 3) for t in goal_reach_traj_list],
        axis=0,
    )
    x_min_gr, y_min_gr, z_min_gr = goal_reach_all_xyz.min(axis=0)
    x_max_gr, y_max_gr, z_max_gr = goal_reach_all_xyz.max(axis=0)
    max_range_gr = max(
        x_max_gr - x_min_gr,
        y_max_gr - y_min_gr,
        z_max_gr - z_min_gr,
    )
    cx_gr = (x_min_gr + x_max_gr) / 2
    cy_gr = (y_min_gr + y_max_gr) / 2
    cz_gr = (z_min_gr + z_max_gr) / 2

    fig_gr = plt.figure()
    ax_gr = fig_gr.add_subplot(111, projection="3d")

    scat_gr = ax_gr.scatter([], [], [], c="g", s=20)
    lines_gr = [ax_gr.plot([], [], [], c="k")[0] for _ in SKELETON_EDGES]

    root_height_text_gr = ax_gr.text2D(0.05, 0.95, "", transform=ax_gr.transAxes)
    episode_id_text_gr = ax_gr.text2D(0.05, 0.90, "", transform=ax_gr.transAxes)
    episode_length_text_gr = ax_gr.text2D(0.05, 0.85, "", transform=ax_gr.transAxes)
    traj_text_gr = ax_gr.text2D(0.05, 0.80, "", transform=ax_gr.transAxes)

    ax_gr.set_xlim(cx_gr - max_range_gr / 2, cx_gr + max_range_gr / 2)
    ax_gr.set_ylim(cy_gr - max_range_gr / 2, cy_gr + max_range_gr / 2)
    ax_gr.set_zlim(cz_gr - max_range_gr / 2, cz_gr + max_range_gr / 2)
    ax_gr.set_xlabel("X")
    ax_gr.set_ylabel("Y")
    ax_gr.set_zlabel("Z")
    ax_gr.set_title("Goal-reaching: successful trajectories")

    def get_goal_reach_traj_and_local_frame(global_f):
        """Map global frame -> (goal_reach_list_idx, traj_array, local_frame)."""
        idx = int(np.searchsorted(goal_reach_cum_lengths, global_f, side="right"))
        start = 0 if idx == 0 else int(goal_reach_cum_lengths[idx - 1])
        local_f = int(global_f - start)
        return idx, goal_reach_traj_list[idx], local_f

    follow_range_gr = 1.5

    def update_goal_reach(frame):
        gr_idx, traj_np_gr, local_f = get_goal_reach_traj_and_local_frame(frame)
        joints = traj_np_gr[local_f]  # (24, 3)
        xs, ys, zs = joints[:, 0], joints[:, 1], joints[:, 2]

        scat_gr._offsets3d = (xs, ys, zs)

        for line, (i, j) in zip(lines_gr, SKELETON_EDGES):
            x_line = np.array([joints[i, 0], joints[j, 0]])
            y_line = np.array([joints[i, 1], joints[j, 1]])
            z_line = np.array([joints[i, 2], joints[j, 2]])
            line.set_data(x_line, y_line)
            line.set_3d_properties(z_line)

        # Follow root
        if goal_reach_root_pos_list[gr_idx] is not None:
            root_x, root_y, root_z = goal_reach_root_pos_list[gr_idx][local_f]
        else:
            root_x, root_y, root_z = joints[0]
        ax_gr.set_xlim(root_x - follow_range_gr, root_x + follow_range_gr)
        ax_gr.set_ylim(root_y - follow_range_gr, root_y + follow_range_gr)
        ax_gr.set_zlim(root_z - follow_range_gr, root_z + follow_range_gr)

        # Root height
        if goal_reach_root_pos_list[gr_idx] is not None:
            root_height_gr = goal_reach_root_pos_list[gr_idx][local_f, 2]
        else:
            root_height_gr = joints[0, 2]
        root_height_text_gr.set_text(f"Root height: {root_height_gr:.3f}")

        # Episode info
        episode_id = goal_reach_episode_ids[gr_idx]
        episode_length = goal_reach_lengths[gr_idx]
        episode_id_text_gr.set_text(f"Episode ID: {episode_id}")
        episode_length_text_gr.set_text(f"Episode length: {episode_length}")

        # Original trajectory index
        orig_idx = goal_reach_indices[gr_idx]
        traj_text_gr.set_text(f"Trajectory index: {orig_idx}")

        return [scat_gr, *lines_gr, root_height_text_gr, episode_id_text_gr, episode_length_text_gr, traj_text_gr]

    ani_gr = FuncAnimation(
        fig_gr,
        update_goal_reach,
        frames=goal_reach_total_frames,
        interval=30,
        blit=False,
    )

    if animate:
        plt.show()
    
    return ani_gr


