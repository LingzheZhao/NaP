"""Physics-based motion quality metrics (ported from CLoSD, no closd dependency)."""

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d


def calculate_skating_ratio(motions, feet_index, fps=20.0, z_axis=1):
    thresh_height = 0.05
    thresh_vel = 0.5
    avg_window = 5

    verts_feet = motions[:, feet_index, :, :].detach().cpu().numpy()
    verts_feet_plane_vel = (
        np.linalg.norm(
            verts_feet[:, :, [0, 2], 1:] - verts_feet[:, :, [0, 2], :-1],
            axis=2,
        )
        * fps
    )
    vel_avg = uniform_filter1d(
        verts_feet_plane_vel, axis=-1, size=avg_window, mode="constant", origin=0
    )

    verts_feet_height = verts_feet[:, :, z_axis, :]
    feet_contact = np.logical_and(
        verts_feet_height[:, :, :-1] < thresh_height,
        verts_feet_height[:, :, 1:] < thresh_height,
    )
    skating = np.logical_and(feet_contact, (verts_feet_plane_vel > thresh_vel))
    skating = np.logical_and(skating, (vel_avg > thresh_vel))
    skating = np.logical_or(skating[:, 0, :], skating[:, 1, :])
    skating_ratio = np.sum(skating, axis=1) / skating.shape[1]
    return skating_ratio, feet_contact * vel_avg


def calculate_mean_penetration(motions, mask=None, z_axis=2):
    joint_heights = motions[:, :, z_axis]
    penetration = torch.clamp(joint_heights, max=0)
    if mask is not None:
        penetration *= mask.view(mask.shape[0], 1, mask.shape[-1], 1)
    per_joint_frame_penalty = penetration.amin(dim=1).amin(dim=-1).sum() * -1.0
    return per_joint_frame_penalty.numpy() * 100.0


def calculate_penetration(motions, lengths, z_axis=2):
    penetration_list = []
    joint_heights = motions[:, :, z_axis, :]
    lowest_heights = joint_heights.min(dim=1)[0]
    tolerance = 0.005
    for i, motion_len in enumerate(lengths):
        penetration = (lowest_heights[i, :motion_len] + tolerance).clamp_max(0) * 1000 * -1.0
        penetration_list += penetration.tolist()
    return np.mean(penetration_list)


def calculate_floating(motions, lengths, z_axis=2):
    floating_list = []
    joint_heights = motions[:, :, z_axis, :]
    lowest_heights = joint_heights.min(dim=1)[0]
    tolerance = 0.005
    for i, motion_len in enumerate(lengths):
        floating = (lowest_heights[i, :motion_len] - tolerance).clamp_min(0) * 1000
        floating_list += floating.tolist()
    return np.mean(floating_list)


def calculate_foot_sliding(motions, lengths, z_axis=2):
    skating_list = []
    margin = 0.005
    for joints, motion_len in zip(motions, lengths):
        for t in range(motion_len - 1):
            contact_idx = joints[:, z_axis, t].min(dim=-1)[1]
            if (
                joints[contact_idx, z_axis, t] <= margin
                and joints[contact_idx, z_axis, t + 1] <= margin
            ):
                offset = joints[contact_idx, [0, 2], t + 1] - joints[contact_idx, [0, 2], t]
                skate_i = torch.norm(offset).mean().item() * 1000
            else:
                skate_i = 0.0
            skating_list.append(skate_i)
    return np.mean(skating_list)


def physical_metrics_pos(pred_motion, lengths, z_axis=2):
    mean_penetration = calculate_mean_penetration(pred_motion, z_axis=z_axis)
    penetration = calculate_penetration(pred_motion, lengths, z_axis=z_axis)
    floating = calculate_floating(pred_motion, lengths, z_axis=z_axis)
    skating = calculate_foot_sliding(pred_motion, lengths, z_axis=z_axis)
    return {
        "mean_penetration": torch.tensor(mean_penetration),
        "penetration": torch.tensor(penetration),
        "floating": torch.tensor(floating),
        "skating": torch.tensor(skating),
    }
