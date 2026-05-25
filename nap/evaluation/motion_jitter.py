"""Motion smoothness metrics (ported from CLoSD/evaluate/evaluate_motion_jitter.py)."""

import numpy as np
import torch


def compute_velocity_smoothness(positions):
    """Mean absolute acceleration; higher means more jitter."""
    velocities = np.diff(positions, axis=0)
    accelerations = np.diff(velocities, axis=0)
    return np.mean(np.abs(accelerations))


def compute_jerk(positions):
    velocities = np.diff(positions, axis=0)
    accelerations = np.diff(velocities, axis=0)
    jerk = np.diff(accelerations, axis=0)
    return np.mean(np.linalg.norm(jerk, axis=1))


def compute_jitter(predicted_position, fps=30):
    if not torch.is_tensor(predicted_position):
        predicted_position = torch.from_numpy(predicted_position)
    return (
        (
            predicted_position[3:]
            - 3 * predicted_position[2:-1]
            + 3 * predicted_position[1:-2]
            - predicted_position[:-3]
        )
        .norm(dim=1)
        .mean()
    )
