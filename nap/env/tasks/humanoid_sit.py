# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import torch
import numpy as np
import os
import time
import joblib

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import *

import env.tasks.humanoid_amp as humanoid_amp
import env.tasks.humanoid_amp_task as humanoid_amp_task
from utils import torch_utils


@torch.jit.script
def compute_humanoid_reset_sit(
    reset_buf,
    progress_buf,
    contact_buf,
    contact_body_ids,
    rigid_body_pos,
    max_episode_length: float,
    enable_early_termination: bool,
    termination_heights,
    sofa_states,
):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, float, bool, Tensor, Tensor) -> Tuple[Tensor, Tensor, Tensor]
    """Reset when episode times out, the character falls, or the sofa is unstable."""
    terminated = torch.zeros_like(reset_buf)
    # fall_reason codes for *fallen* episodes:
    # 0 = sofa_spinning_or_unstable
    # 1 = fall_contact_and_height
    fall_reason = torch.zeros_like(reset_buf)

    if enable_early_termination:
        masked_contact_buf = contact_buf.clone()
        masked_contact_buf[:, contact_body_ids, :] = 0
        fall_contact = torch.any(torch.abs(masked_contact_buf) > 0.1, dim=-1)
        fall_contact = torch.any(fall_contact, dim=-1)

        body_height = rigid_body_pos[..., 2]
        fall_height = body_height < termination_heights
        fall_height[:, contact_body_ids] = False
        fall_height = torch.any(fall_height, dim=-1)

        has_fallen = torch.logical_and(fall_contact, fall_height)

        # First timestep can sometimes still have nonzero contact forces
        # so only check after first couple of steps
        has_fallen *= progress_buf > 1
        terminated = torch.where(has_fallen, torch.ones_like(reset_buf), terminated)
        fall_reason = torch.where(has_fallen, torch.ones_like(fall_reason) * 1, fall_reason)

    # Reset if sofa angular velocity is too high (sofa is spinning/tipping)
    sofa_ang_vel = sofa_states[..., 10:13]  # angular velocity (x, y, z)
    sofa_ang_vel_mag = torch.norm(sofa_ang_vel, dim=-1)
    sofa_spinning = sofa_ang_vel_mag > 1.0
    terminated = torch.where(sofa_spinning, torch.ones_like(reset_buf), terminated)
    # Sofa instability should be code 0 (overrides other reasons if present)
    fall_reason = torch.where(sofa_spinning, torch.zeros_like(fall_reason), fall_reason)

    reset = torch.where(progress_buf >= max_episode_length - 1, torch.ones_like(reset_buf), terminated)

    return reset, terminated, fall_reason


class HumanoidSit(humanoid_amp_task.HumanoidAMPTask):
    """Sit on sofa task: reach and hold a sitting pose on the sofa seat."""

    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        # Visualization settings - must be set before super().__init__() since env creation needs them
        self.cfg = cfg
        self.headless = headless
        self.draw_goal_line = cfg['env'].get("draw_goal_line", False)
        self.show_goal_marker = cfg['env'].get("show_goal_marker", True)
        # Goal marker color (RGB values from 0.0 to 1.0) - matching humanoid_reach_terrain.py default
        self.goal_marker_color = cfg['env'].get("goal_marker_color", [0.0 /255, 204.0 /255, 204.0 /255])
        
        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)

        # Sofa and sitting goal
        self._sofa_handles = []
        self._build_sofa_tensors()
        
        # Goal markers for visualization (will be initialized after environments are created)
        if not self.headless and self.show_goal_marker:
            self._goal_marker_handles = []

        # Phase flag kept at 0 for checkpoint compatibility (sit-only; no transition to standing)
        self._phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._sit_success_timer = torch.zeros(self.num_envs, device=self.device)
        self._has_sit_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Goal tensor
        self._sitting_goal_pos = torch.zeros((self.num_envs, 3), device=self.device)

        # Sofa seat geometry (in sofa local frame)
        self._sofa_seat_height = cfg["env"].get("sofa_seat_height", 0.45)
        self._sofa_seat_local_center = torch.tensor(
            [0.0, 0.0, self._sofa_seat_height],
            dtype=torch.float, device=self.device
        )
        # Long axis of sofa (used for small lateral offsets of sitting goal)
        self._sofa_long_axis_local = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float, device=self.device)
        self._sit_goal_long_axis_offset_scale = cfg["env"].get("sit_goal_long_axis_offset_scale", 0.6)

        # Randomization ranges
        self._humanoid_sofa_min_dist = cfg["env"].get("humanoid_sofa_min_dist", 1.05)
        self._humanoid_sofa_max_dist = cfg["env"].get("humanoid_sofa_max_dist", 1.5)
        max_sofa_yaw_offset_deg = cfg["env"].get("max_sofa_yaw_offset_deg", 15.0)
        if cfg.get("test", False):
            max_sofa_yaw_offset_deg = 0.0
        self._max_sofa_yaw_offset_rad = max_sofa_yaw_offset_deg * np.pi / 180.0

        # Indices for pelvis, torso, thighs, hands for contact / posture checks
        self._pelvis_id = self.gym.find_actor_rigid_body_handle(self.envs[0], self.humanoid_handles[0], "Pelvis")
        self._torso_id = self.gym.find_actor_rigid_body_handle(self.envs[0], self.humanoid_handles[0], "Torso")
        self._left_thigh_id = self.gym.find_actor_rigid_body_handle(self.envs[0], self.humanoid_handles[0], "L_Hip")
        self._right_thigh_id = self.gym.find_actor_rigid_body_handle(self.envs[0], self.humanoid_handles[0], "R_Hip")
        self._left_hand_id = self.gym.find_actor_rigid_body_handle(self.envs[0], self.humanoid_handles[0], "L_Hand")
        self._right_hand_id = self.gym.find_actor_rigid_body_handle(self.envs[0], self.humanoid_handles[0], "R_Hand")
        self._seat_contact_ids = torch.tensor(
            [self._pelvis_id, self._left_thigh_id, self._right_thigh_id],
            dtype=torch.long, device=self.device
        )
        self._hand_ids = torch.tensor(
            [self._left_hand_id, self._right_hand_id],
            dtype=torch.long, device=self.device
        )

        # Per-component reward logging: [sit_dist, upright, sit_sparse]
        self.reward_raw = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float)

        # Track which environments succeeded or failed (set in _compute_reset, used in _reset_task)
        self._success_reset_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        self._fallen_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        # Reason for fall/termination (per env), filled in _compute_reset:
        # 0 = sofa_spinning_or_unstable, 1 = fall_contact_and_height
        self._fall_reason = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)

        # Hand contact penalty (non-self-contact only)
        self.hand_contact_force_threshold = cfg["env"].get("hand_contact_force_threshold", 50.0)
        self.hand_contact_penalty = cfg["env"].get("hand_contact_penalty", 0.05)

        # Sit success pose checks
        self._sit_dist_xy_threshold = cfg["env"].get("sit_dist_xy_threshold", 0.15)
        self._sit_height_threshold = cfg["env"].get("sit_height_threshold", 0.1)
        self._sit_success_duration = cfg["env"].get("sit_success_duration", 0.2)
        # Joint position collection for naturalness metrics (jerk, foot floating)
        self._collect_joint_positions = cfg["env"].get("collect_joint_positions", False)
        # Global frame buffer: list of per-frame data (all envs). We keep start
        # indices per env so we can save/clear per-env without touching others.
        self._joint_positions_buffer = []
        self._joint_positions_start_idx = [0] * self.num_envs
        mujoco_joint_names = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand']
        self._mujoco_joint_names = mujoco_joint_names
        
        # Goal tracking for data collection (maxEpisodesToCollect alias for compatibility)
        self._max_goals_to_collect = cfg["env"].get("maxGoalsToCollect", cfg["env"].get("maxEpisodesToCollect", 1000))
        self._total_goals_collected = 0
        self._goal_id_per_env = [0] * self.num_envs  # Track goal attempt ID per environment
        self._goal_status_per_env = [None] * self.num_envs  # Track success/failure status per env
        
        # Wall-clock timing for episodes
        self._episode_start_time = [None] * self.num_envs  # Track start time per environment
        
        # Accumulate all trajectories in a list before saving
        self._all_trajectories = []  # List to store all trajectory data
        
        # Debug print when joint position collection is enabled
        if self._collect_joint_positions:
            print(f"[DEBUG] Joint position collection enabled: maxGoalsToCollect={self._max_goals_to_collect}")

        # Simple power usage / smoothness penalty (optional)
        self.power_usage_reward = cfg["env"].get("power_usage_reward", False)
        self.power_coefficient = cfg["env"].get("power_coefficient", 0.0005)

        # Build goal marker state tensors after environments are created
        if not self.headless and self.show_goal_marker:
            self._build_goal_marker_state_tensors()

        return

    def get_task_obs_size(self):
        """Task observation: goal position + phase flag (for checkpoint compatibility)."""
        obs_size = 0
        if self._enable_task_obs:
            # [goal pos(3), phase flag(1)] — phase stays 0 in sit-only mode
            obs_size = 4
        return obs_size

    def post_physics_step(self):
        super().post_physics_step()
        
        # Collect joint positions for naturalness metrics
        if self._collect_joint_positions and self._total_goals_collected < self._max_goals_to_collect:
            # Set start time for environments that don't have one yet (first frame of episode)
            current_time = time.time()
            new_episodes = 0
            for env_id in range(self.num_envs):
                if self._episode_start_time[env_id] is None:
                    self._episode_start_time[env_id] = current_time
                    new_episodes += 1
            # if new_episodes > 0:
            #     print(f"[DEBUG] post_physics_step: Started {new_episodes} new episode(s), buffer size: {len(self._joint_positions_buffer)}")
            
            # _rigid_body_pos shape: (num_envs, num_bodies, 3)
            # Take first 24 bodies (joints) - assuming they're ordered correctly
            num_bodies = self._rigid_body_pos.shape[1]
            if num_bodies >= 24:
                joint_pos = self._rigid_body_pos[:, :24, :].cpu().numpy()  # (num_envs, 24, 3)
                joint_rot = self._rigid_body_rot[:, :24, :].cpu().numpy()  # (num_envs, 24, 4)
            else:
                joint_pos = self._rigid_body_pos.cpu().numpy()  # (num_envs, num_bodies, 3)
                joint_rot = self._rigid_body_rot.cpu().numpy()  # (num_envs, num_bodies, 4)
                print(f"Warning: Only {num_bodies} rigid bodies available, expected 24")
            
            # Also save root state for visualization
            root_pos = self._humanoid_root_states[:, 0:3].cpu().numpy()  # (num_envs, 3)
            root_rot = self._humanoid_root_states[:, 3:7].cpu().numpy()  # (num_envs, 4)
            root_vel = self._humanoid_root_states[:, 7:10].cpu().numpy()  # (num_envs, 3)
            root_ang_vel = self._humanoid_root_states[:, 10:13].cpu().numpy()  # (num_envs, 3)
            dof_pos = self._dof_pos.cpu().numpy()   # (num_envs, num_dof)
            dof_vel = self._dof_vel.cpu().numpy()   # (num_envs, num_dof)
            # Sofa root state (pos, quat, vel, ang_vel) for rendering later
            sofa_state = self._sofa_states.cpu().numpy()  # (num_envs, 13)
            frame_data = {
                "rigid_body_pos": joint_pos,
                "rigid_body_rot": joint_rot,
                "root_pos": root_pos,
                "root_rot": root_rot,
                "root_vel": root_vel,
                "root_ang_vel": root_ang_vel,
                "dof_pos": dof_pos,
                "dof_vel": dof_vel,
                "sofa_state": sofa_state,
            }
            self._joint_positions_buffer.append(frame_data)
        
        return

    def _reset_task_state(self, env_ids, refresh_tensors=False):
        """Common logic for resetting task state (sofa, goals, timers, flags).
        
        Args:
            env_ids: Environment IDs to reset
            refresh_tensors: Whether to refresh sim tensors before resetting (needed after episode reset)
        """
        if len(env_ids) == 0:
            return
        
        if refresh_tensors:
            self._refresh_sim_tensors()
        
        self._reset_sofa_and_humanoid(env_ids)
        self._reset_goals(env_ids)
        self._phase[env_ids] = 0
        self._sit_success_timer[env_ids] = 0.0
        self._has_sit_success[env_ids] = False
        
        # Update all actors (sofa + markers) together in a single call
        self._update_actors_after_reset(env_ids)
        return

    def _create_envs(self, num_envs, spacing, num_per_row):
        self._sofa_handles = []
        self._load_sofa_asset()
        
        if not self.headless and self.show_goal_marker:
            self._goal_marker_handles = []
            self._load_goal_marker_asset()

        super()._create_envs(num_envs, spacing, num_per_row)
        return

    def _build_env(self, env_id, env_ptr, humanoid_asset):
        super()._build_env(env_id, env_ptr, humanoid_asset)
        self._build_sofa(env_id, env_ptr)
        
        if not self.headless and self.show_goal_marker:
            self._build_goal_marker(env_id, env_ptr)
        return

    def _load_sofa_asset(self):
        asset_root = "nap/data/assets/urdf/"
        asset_file = "sofa.urdf"

        asset_options = gymapi.AssetOptions()
        asset_options.angular_damping = 0.01
        asset_options.linear_damping = 0.01
        asset_options.max_angular_velocity = 100.0
        # Sofa density (higher = heavier). Default 30.0, can be overridden in config
        sofa_density = self.cfg["env"].get("sofa_density", 1000.0)
        asset_options.density = sofa_density
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE

        self._sofa_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        return

    def _build_sofa(self, env_id, env_ptr):
        default_pose = gymapi.Transform()
        default_pose.p.x = 1.0

        sofa_handle = self.gym.create_actor(env_ptr, self._sofa_asset, default_pose, "sofa", env_id, 2)
        self._sofa_handles.append(sofa_handle)
        return

    def _load_goal_marker_asset(self):
        asset_root = "nap/data/assets/urdf/"
        asset_file = "location_marker.urdf"

        asset_options = gymapi.AssetOptions()
        asset_options.angular_damping = 0.01
        asset_options.linear_damping = 0.01
        asset_options.max_angular_velocity = 100.0
        asset_options.density = 1.0
        asset_options.fix_base_link = True
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE

        self._goal_marker_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        return

    def _build_goal_marker(self, env_id, env_ptr):
        default_pose = gymapi.Transform()
        # Goal marker is at actor index 2 (after humanoid at 0, sofa at 1)
        marker_handle = self.gym.create_actor(env_ptr, self._goal_marker_asset, default_pose, "goal_marker", env_id + self.num_envs, 2, 2)
        # Use configurable color (RGB values)
        color = gymapi.Vec3(self.goal_marker_color[0], self.goal_marker_color[1], self.goal_marker_color[2])
        self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL, color)
        self._goal_marker_handles.append(marker_handle)
        return

    def _build_goal_marker_state_tensors(self):
        if self.headless or not self.show_goal_marker:
            return
        num_actors = self.get_num_actors_per_env()
        # Goal marker is at index 2 (after humanoid at 0, sofa at 1)
        goal_index = 2
        self._goal_marker_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])[..., goal_index, :]
        self._goal_marker_pos = self._goal_marker_states[..., :3]
        # Actor IDs: humanoid is at base, goal marker is at base + 2
        self._goal_marker_actor_ids = self._humanoid_actor_ids + goal_index
        return

    def _update_marker_positions(self, env_ids, goal_positions):
        """Update marker positions for specific environments and push to simulator.
        
        Args:
            env_ids: Environment IDs to update
            goal_positions: Goal positions to set (shape: [len(env_ids), 3])
        """
        if self.headless or not self.show_goal_marker or not hasattr(self, "_goal_marker_states"):
            return
        if len(env_ids) == 0:
            return
        
        # Update marker positions
        self._goal_marker_pos[env_ids] = goal_positions
        # Reset marker orientation (identity quaternion [0, 0, 0, 1]) and velocities
        self._goal_marker_states[env_ids, 3:6] = 0.0  # quaternion x, y, z
        self._goal_marker_states[env_ids, 6] = 1.0    # quaternion w
        self._goal_marker_states[env_ids, 7:] = 0.0    # velocities
        
        # Write back to global root_states tensor
        num_actors = self.get_num_actors_per_env()
        root_states_all = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])
        marker_actor = 2
        root_states_all[env_ids, marker_actor, :] = self._goal_marker_states[env_ids]
        self._root_states[:] = root_states_all.view(-1, self._root_states.shape[-1])
        
        # Push to simulator
        marker_actor_ids = self._goal_marker_actor_ids[env_ids]
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self._root_states),
            gymtorch.unwrap_tensor(marker_actor_ids),
            len(marker_actor_ids),
        )
        return

    def _update_goal_marker(self):
        """Update marker positions to the sitting goal (for visualization during runtime)."""
        if self.headless or not self.show_goal_marker:
            return
        if not hasattr(self, "_goal_marker_pos"):
            return
        valid_mask = ~torch.isnan(self._sitting_goal_pos).any(dim=-1)
        if torch.any(valid_mask):
            valid_env_ids = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            self._update_marker_positions(valid_env_ids, self._sitting_goal_pos[valid_mask])
        return

    def _build_sofa_tensors(self):
        """Allocate sofa-related tensors using the same layout as root_states."""
        num_actors = self.get_num_actors_per_env()
        # actor index 1 is sofa (after humanoid)
        self._sofa_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])[..., 1, :]
        return

    def _reset_task(self, env_ids):
        """Reset task-specific elements (sofa, goals) when episodes terminate.
        
        This is called by HumanoidAMPTask._reset_envs after the base reset.
        At this point, the humanoid has been reset and tensors have been refreshed,
        so we can safely read the humanoid position to place the sofa.
        """
        if len(env_ids) == 0:
            return
        
        # Check which environments actually succeeded before resetting
        # Convert env_ids to tensor if needed
        if isinstance(env_ids, list):
            env_ids_tensor = torch.tensor(env_ids, device=self.device, dtype=torch.long)
            env_ids_list = env_ids
        elif isinstance(env_ids, torch.Tensor):
            env_ids_tensor = env_ids.to(self.device, dtype=torch.long)
            env_ids_list = env_ids.detach().cpu().tolist()
        else:
            env_ids_tensor = torch.tensor(env_ids, device=self.device, dtype=torch.long)
            env_ids_list = [int(env_ids)]
        
        # Detect success vs failure for each environment
        is_success_mask = self._success_reset_buf[env_ids_tensor]
        # Clear the success buffer for these environments after using it
        self._success_reset_buf[env_ids_tensor] = False
        
        # Check if reset was due to failure (terminated)
        is_failure_mask = self._fallen_buf[env_ids_tensor] > 0
        self._fallen_buf[env_ids_tensor] = False
        
        # Store status for each environment (log before _reset_task_state moves actors)
        for i, env_id in enumerate(env_ids_list):
            if is_success_mask[i]:
                self._goal_status_per_env[env_id] = "success"
            elif is_failure_mask[i]:
                self._goal_status_per_env[env_id] = "fallen"
            else:
                self._goal_status_per_env[env_id] = "timeout"
        
        # Refresh tensors to ensure humanoid pose is current before placing sofa/goals
        self._reset_task_state(env_ids, refresh_tensors=False)
        
        # Save joint positions if collecting and episodes are ending
        if self._collect_joint_positions and len(env_ids) > 0 and self._total_goals_collected < self._max_goals_to_collect:
            # print(f"[DEBUG] _reset_task: Calling _save_joint_positions for {len(env_ids)} envs (collect_enabled={self._collect_joint_positions}, total_collected={self._total_goals_collected}/{self._max_goals_to_collect})")
            self._save_joint_positions(env_ids)
        # elif self._collect_joint_positions:
        #     print(f"[DEBUG] _reset_task: NOT calling _save_joint_positions (collect_enabled={self._collect_joint_positions}, len(env_ids)={len(env_ids)}, total_collected={self._total_goals_collected}/{self._max_goals_to_collect})")
        
        # Increment goal IDs for next attempts and reset episode start times
        for env_id in env_ids_list:
            self._goal_id_per_env[env_id] += 1
            self._goal_status_per_env[env_id] = None  # Reset status for next goal
            self._episode_start_time[env_id] = None  # Reset start time for next episode
        
        return

    def _update_actors_after_reset(self, env_ids):
        """Update all actors (sofa + markers if they exist) together in a single call.
        
        Args:
            env_ids: Environment IDs to update
        """
        if len(env_ids) == 0:
            return
        
        num_actors = self.get_num_actors_per_env()
        actor_ids_list = []
        
        # Collect sofa actor IDs
        sofa_actor_ids = (1 + num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.int32))[env_ids]
        actor_ids_list.append(sofa_actor_ids)
        
        # Collect marker actor IDs if markers exist
        if not self.headless and self.show_goal_marker and hasattr(self, "_goal_marker_actor_ids"):
            marker_actor_ids = self._goal_marker_actor_ids[env_ids]
            actor_ids_list.append(marker_actor_ids)
        
        # Concatenate all actor IDs
        all_actor_ids = torch.cat(actor_ids_list, dim=0)
        
        # Update all actors in a single call
        if len(all_actor_ids) > 0:
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim,
                gymtorch.unwrap_tensor(self._root_states),
                gymtorch.unwrap_tensor(all_actor_ids),
                len(all_actor_ids),
            )
        return

    def _reset_sofa_and_humanoid(self, env_ids):
        """Place sofa behind humanoid based on humanoid's current position and orientation."""
        n = len(env_ids)
        if n == 0:
            return

        # Get current humanoid root states (should be set by base class reset)
        # Use _rigid_body_pos for pelvis position as it's more reliable
        pelvis_pos = self._rigid_body_pos[env_ids, self._pelvis_id, :]
        root_states = self._humanoid_root_states[env_ids]
        humanoid_rot = root_states[..., 3:7]

        # Sample distance to sofa
        dist = torch.rand(n, device=self.device) * (self._humanoid_sofa_max_dist - self._humanoid_sofa_min_dist) + self._humanoid_sofa_min_dist

        # Get humanoid's forward direction using heading quaternion (yaw only, more reliable)
        # Extract heading (yaw) rotation to get forward direction in xy plane
        forward_local = torch.zeros((n, 3), device=self.device)
        forward_local[..., 0] = 1.0  # Forward is +x
        forward_world = torch_utils.my_quat_rotate(humanoid_rot, forward_local)
        forward_world = torch.nn.functional.normalize(forward_world, dim=-1)

        # Place sofa behind humanoid (opposite to forward direction)
        # Use pelvis position as reference point for x, y, but set z to ground level (0.0)
        sofa_pos_xy = (pelvis_pos - forward_world * dist.unsqueeze(-1))[..., 0:2]
        sofa_pos = torch.zeros((n, 3), device=self.device)
        sofa_pos[..., 0:2] = sofa_pos_xy
        sofa_pos[..., 2] = 0.1  # Place on ground

        # Update sofa states
        self._sofa_states[env_ids, 0:3] = sofa_pos

        # Sofa orientation: rotated 90 degrees from humanoid's facing direction
        # so that the sofa's long side is perpendicular to humanoid's forward direction
        base_rotation_angle = 90.0 * np.pi / 180.0  # 90 degrees
        yaw_offset = base_rotation_angle + (
            (torch.rand(n, device=self.device) * 2.0 - 1.0) * self._max_sofa_yaw_offset_rad
        )
        z_axis = torch.zeros((n, 3), device=self.device)
        z_axis[..., 2] = 1.0
        delta_quat = quat_from_angle_axis(yaw_offset, z_axis)
        sofa_rot = quat_mul(delta_quat, humanoid_rot)
        self._sofa_states[env_ids, 3:7] = sofa_rot
        self._sofa_states[env_ids, 7:13] = 0.0  # zero velocities

        # Write back to global root_states tensor
        num_actors = self.get_num_actors_per_env()
        root_states_all = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])
        sofa_actor = 1
        root_states_all[env_ids, sofa_actor, :] = self._sofa_states[env_ids]
        self._root_states[:] = root_states_all.view(-1, self._root_states.shape[-1])

        return

    def _reset_goals(self, env_ids):
        """Initialize sitting goal on sofa seat."""
        if len(env_ids) == 0:
            return

        sofa_states = self._sofa_states[env_ids]
        sofa_pos = sofa_states[..., 0:3]
        sofa_rot = sofa_states[..., 3:7]
        n_envs = len(env_ids)

        # Sofa long axis in world (broadcast to batch dimension)
        sofa_long_axis_expanded = self._sofa_long_axis_local.unsqueeze(0).expand(n_envs, -1)
        long_axis_world = torch_utils.my_quat_rotate(sofa_rot, sofa_long_axis_expanded)

        # Small offset along sofa axis
        offset_scale = self._sit_goal_long_axis_offset_scale
        rand_alpha = (torch.rand(n_envs, device=self.device) * 2.0 - 1.0) * offset_scale

        # Seat center in world (broadcast to batch dimension)
        # the seat center is at the back of the sofa, so we need to add an offset in y direction to get the seat center in sitable area in world frame
        offset_y = 0.3
        sofa_seat_local_expanded = self._sofa_seat_local_center.unsqueeze(0).repeat(n_envs, 1)
        sofa_seat_local_expanded[..., 1] -= offset_y

        # Rotate only the x,y components to preserve the z-height
        # Create a vector with only x,y components (z=0) for rotation
        sofa_seat_local_xy = sofa_seat_local_expanded.clone()
        sofa_seat_local_xy[..., 2] = 0.0
        # Rotate the xy components
        seat_center_xy_rotated = torch_utils.my_quat_rotate(sofa_rot, sofa_seat_local_xy)
        # Add the rotated xy to sofa position xy
        seat_center_world = sofa_pos.clone()
        seat_center_world[..., 0:2] += seat_center_xy_rotated[..., 0:2]
        # Add lateral offset along sofa axis (project to horizontal plane to preserve z)
        long_axis_world_xy = long_axis_world.clone()
        long_axis_world_xy[..., 2] = 0.0
        # Normalize horizontal projection to get unit direction, then scale by rand_alpha
        long_axis_world_xy_norm = torch.norm(long_axis_world_xy, dim=-1, keepdim=True)
        long_axis_world_xy = long_axis_world_xy / (long_axis_world_xy_norm + 1e-8)  # Avoid division by zero
        seat_center_world[..., 0:2] += (rand_alpha.unsqueeze(-1) * long_axis_world_xy)[..., 0:2]
        # Set z directly to preserve the seat height (sofa_seat_local_expanded[..., 2] = _sofa_seat_height)
        seat_center_world[..., 2] = sofa_seat_local_expanded[..., 2]

        self._sitting_goal_pos[env_ids] = seat_center_world
        
        # Update marker positions to sitting goal (will be pushed to simulator in _update_actors_after_reset)
        if not self.headless and self.show_goal_marker and hasattr(self, "_goal_marker_states"):
            self._goal_marker_pos[env_ids] = seat_center_world
            # Reset marker orientation (identity quaternion [0, 0, 0, 1]) and velocities
            self._goal_marker_states[env_ids, 3:6] = 0.0  # quaternion x, y, z
            self._goal_marker_states[env_ids, 6] = 1.0    # quaternion w
            self._goal_marker_states[env_ids, 7:] = 0.0    # velocities
            
            # Write back to global root_states tensor
            num_actors = self.get_num_actors_per_env()
            root_states_all = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])
            marker_actor = 2
            root_states_all[env_ids, marker_actor, :] = self._goal_marker_states[env_ids]
            self._root_states[:] = root_states_all.view(-1, self._root_states.shape[-1])
        
        return

    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        return

    def _compute_task_obs(self, env_ids=None):
        """Task obs: sitting goal position and phase flag (phase always 0)."""
        if env_ids is None:
            env_ids = self.all_env_ids

        goal_pos = self._sitting_goal_pos[env_ids]
        phase_flag = self._phase[env_ids].float().unsqueeze(-1)
        obs = torch.cat([goal_pos, phase_flag], dim=-1)
        return obs

    def _compute_reward(self, actions):
        """Sitting reward: distance to goal, uprightness, sparse sit success, hand contact penalty."""
        self.rew_buf[:] = 0.0

        pelvis_pos = self._rigid_body_pos[:, self._pelvis_id, :]
        pelvis_vel = self._rigid_body_vel[:, self._pelvis_id, :]
        torso_rot = self._rigid_body_rot[:, self._torso_id, :]

        up = torch.zeros_like(torso_rot[..., 0:3])
        up[..., 2] = 1.0
        torso_up = quat_rotate(torso_rot, up)
        cos_tilt = (torso_up * up).sum(dim=-1).clamp(-1.0, 1.0)

        sit_dist_xy = torch.norm(
            pelvis_pos[..., 0:2] - self._sitting_goal_pos[..., 0:2], dim=-1
        )

        dist_scale_sit = self.cfg["env"].get("sit_pos_err_scale", 2.0)
        sit_dist_reward = torch.exp(-dist_scale_sit * sit_dist_xy * sit_dist_xy)

        w_upright = self.cfg["env"].get("w_upright", 0.2)
        w_dist = 1.0 - w_upright

        upright_reward = (cos_tilt + 1.0) * 0.5

        self.rew_buf += w_dist * sit_dist_reward
        self.rew_buf += w_upright * upright_reward

        sit_success = self._update_sit_success(pelvis_pos, pelvis_vel, torso_rot, cos_tilt)

        just_sit_success = sit_success & (~self._has_sit_success)
        r_sit = self.cfg["env"].get("reward_sit_success", 50.0)
        self.rew_buf[just_sit_success] += r_sit
        self._has_sit_success |= just_sit_success

        self._apply_hand_contact_penalty()

        if self.power_usage_reward:
            power = torch.abs(torch.multiply(self.dof_force_tensor, self._dof_vel)).sum(dim=-1)
            power_reward = -self.power_coefficient * power
            power_reward[self.progress_buf <= 3] = 0.0
            self.rew_buf += power_reward

        sit_sparse_term = just_sit_success.float() * r_sit
        self.reward_raw[:] = torch.stack(
            [sit_dist_reward, upright_reward, sit_sparse_term],
            dim=-1,
        )

        self.rew_buf[:] = torch.clamp(self.rew_buf, 0.0, 1.0)

        return

    def _update_sit_success(self, pelvis_pos, pelvis_vel, torso_rot, cos_tilt):
        """Update sit success timer and return success boolean."""
        goal_pos = self._sitting_goal_pos
        dist_xy = torch.norm(pelvis_pos[..., 0:2] - goal_pos[..., 0:2], dim=-1)
        height_err = torch.abs(pelvis_pos[..., 2] - goal_pos[..., 2])
        height_ok = height_err <= self._sit_height_threshold
        dist_ok = dist_xy <= self._sit_dist_xy_threshold
        pos_ok = dist_ok & height_ok

        tilt = torch.acos(cos_tilt.clamp(-1.0, 1.0))
        upright_ok = tilt <= (20.0 * np.pi / 180.0)
        lin_vel_ok = pelvis_vel.norm(dim=-1) <= 0.1
        ang_vel = self._rigid_body_ang_vel[:, self._pelvis_id, :]
        ang_vel_ok = ang_vel.norm(dim=-1) <= 0.2
        vel_ok = lin_vel_ok & ang_vel_ok

        seat_contact_ok, hand_contact_bad = self._compute_seat_and_hand_contacts()
        contact_ok = seat_contact_ok & (~hand_contact_bad)

        all_sit_ok = pos_ok  # & upright_ok & vel_ok & contact_ok

        self._sit_success_timer = torch.where(
            all_sit_ok, self._sit_success_timer + self.dt, torch.zeros_like(self._sit_success_timer)
        )
        sit_success = self._sit_success_timer >= self._sit_success_duration

        return sit_success

    def _compute_seat_and_hand_contacts(self):
        """Return (seat_contact_ok, hand_contact_bad) based on contact forces.

        - seat_contact_ok: True if pelvis/upper thighs have contact with sofa.
        - hand_contact_bad: True if hands have large contact force with sofa or environment (non-self-contact).
        """
        contact_forces = self._contact_forces  # (num_envs, num_bodies, 3)

        seat_forces = contact_forces[:, self._seat_contact_ids, :]
        seat_contact_ok = (seat_forces.abs().sum(dim=-1) > 0.1).any(dim=-1)

        hand_forces = contact_forces[:, self._hand_ids, :]
        hand_contact_bad = (hand_forces.abs().sum(dim=-1) > self.hand_contact_force_threshold).any(dim=-1)

        return seat_contact_ok, hand_contact_bad

    def _apply_hand_contact_penalty(self):
        _, hand_bad = self._compute_seat_and_hand_contacts()
        penalty = self.hand_contact_penalty * hand_bad.float()
        self.rew_buf -= penalty
        return

    def _compute_reset(self):
        self.reset_buf[:], self._terminate_buf[:], self._fall_reason[:] = compute_humanoid_reset_sit(
            self.reset_buf,
            self.progress_buf,
            self._contact_forces,
            self._contact_body_ids,
            self._rigid_body_pos,
            self.max_episode_length,
            self._enable_early_termination,
            self._termination_heights,
            self._sofa_states,
        )
        
        self._success_reset_buf[:] = self._has_sit_success
        self._fallen_buf[:] = self._terminate_buf
        
        return

    def _draw_task(self):
        if not self.draw_goal_line:
            return
        
        cols = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

        self.gym.clear_lines(self.viewer)

        starts = self._humanoid_root_states[..., 0:3]
        ends = self._sitting_goal_pos
        verts = torch.cat([starts, ends], dim=-1).cpu().numpy()

        for i, env_ptr in enumerate(self.envs):
            curr_verts = verts[i]
            curr_verts = curr_verts.reshape([1, 6])
            self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols)

        return

    def _save_joint_positions(self, env_ids):
        """Save collected joint positions for specific envs without clearing others."""
        # print(f"[DEBUG] _save_joint_positions called: {len(env_ids)} envs, buffer size: {len(self._joint_positions_buffer)}, accumulated: {len(self._all_trajectories)}, total_collected: {self._total_goals_collected}/{self._max_goals_to_collect}, collect_enabled: {self._collect_joint_positions}")
        
        if len(self._joint_positions_buffer) == 0:
            # print(f"[WARNING] Joint positions buffer is empty! No data collected. Check if collect_joint_positions=True and post_physics_step is collecting data.")
            return

        if isinstance(env_ids, torch.Tensor):
            env_ids_list = env_ids.detach().cpu().tolist()
        elif isinstance(env_ids, np.ndarray):
            env_ids_list = env_ids.tolist()
        elif isinstance(env_ids, list):
            env_ids_list = env_ids
        else:
            env_ids_list = [int(env_ids)]

        if len(env_ids_list) == 0:
            return

        if self._total_goals_collected >= self._max_goals_to_collect:
            return

        save_dir = os.path.join("output", "joint_positions", "sit")
        os.makedirs(save_dir, exist_ok=True)
        timestamp = int(time.time())

        for env_id in env_ids_list:
            if self._total_goals_collected >= self._max_goals_to_collect:
                print(f"Reached goal collection limit ({self._max_goals_to_collect}). Stopping collection.")
                break
                
            start_idx = self._joint_positions_start_idx[env_id]
            if start_idx >= len(self._joint_positions_buffer):
                continue

            rigid_body_pos_all = []
            rigid_body_rot_all = []
            root_pos_all = []
            root_rot_all = []
            root_vel_all = []
            root_ang_vel_all = []
            dof_pos_all = []
            dof_vel_all = []
            sofa_state_all = []

            for frame_data in self._joint_positions_buffer[start_idx:]:
                rigid_body_pos_all.append(frame_data["rigid_body_pos"][env_id])
                rigid_body_rot_all.append(frame_data["rigid_body_rot"][env_id])
                root_pos_all.append(frame_data["root_pos"][env_id])
                root_rot_all.append(frame_data["root_rot"][env_id])
                root_vel_all.append(frame_data["root_vel"][env_id])
                root_ang_vel_all.append(frame_data["root_ang_vel"][env_id])
                dof_pos_all.append(frame_data["dof_pos"][env_id])
                dof_vel_all.append(frame_data["dof_vel"][env_id])
                sofa_state_all.append(frame_data["sofa_state"][env_id])

            rigid_body_pos_stacked = np.stack(rigid_body_pos_all, axis=0)
            rigid_body_rot_stacked = np.stack(rigid_body_rot_all, axis=0)
            root_pos_stacked = np.stack(root_pos_all, axis=0)
            root_rot_stacked = np.stack(root_rot_all, axis=0)
            root_vel_stacked = np.stack(root_vel_all, axis=0)
            root_ang_vel_stacked = np.stack(root_ang_vel_all, axis=0)
            dof_pos_stacked = np.stack(dof_pos_all, axis=0)
            dof_vel_stacked = np.stack(dof_vel_all, axis=0)
            sofa_state_stacked = np.stack(sofa_state_all, axis=0)

            goal_status = self._goal_status_per_env[env_id]
            goal_id = self._goal_id_per_env[env_id]
            
            num_frames = rigid_body_pos_stacked.shape[0]
            current_time = time.time()
            start_time = self._episode_start_time[env_id]
            if start_time is not None:
                elapsed_wall_time = current_time - start_time
            else:
                elapsed_wall_time = num_frames * self.dt
            fps_measured = num_frames / elapsed_wall_time if elapsed_wall_time > 0 else 0.0
            total_time_sim = num_frames * self.dt
            fps_sim = 1.0 / self.dt if self.dt > 0 else 0.0
            
            fall_reason_code = int(self._fall_reason[env_id].detach().cpu().item()) if goal_status == "fallen" else -1
            fall_reason_map = {
                -1: "none_or_timeout",
                0: "sofa_spinning_or_unstable",
                1: "fall_contact_and_height",
            }
            fall_reason_str = fall_reason_map.get(fall_reason_code, "unknown")

            trajectory_data = {
                "rigid_body_pos": rigid_body_pos_stacked,
                "rigid_body_rot": rigid_body_rot_stacked,
                "root_pos": root_pos_stacked,
                "root_rot": root_rot_stacked,
                "root_vel": root_vel_stacked,
                "root_ang_vel": root_ang_vel_stacked,
                "dof_pos": dof_pos_stacked,
                "dof_vel": dof_vel_stacked,
                "sofa_state": sofa_state_stacked,
                "sofa_root_state": sofa_state_stacked[0].copy(),
                "dt": self.dt,
                "num_envs": 1,
                "num_frames": num_frames,
                "total_time": elapsed_wall_time,
                "fps": fps_measured,
                "total_time_sim": total_time_sim,
                "fps_sim": fps_sim,
                "env_id": env_id,
                "goal_id": goal_id,
                "goal_status": goal_status,
                "total_goal_index": self._total_goals_collected,
                "fall_reason_code": fall_reason_code,
                "fall_reason": fall_reason_str,
            }
            
            self._all_trajectories.append(trajectory_data)
            self._total_goals_collected += 1
            
            if self._total_goals_collected % 10 == 0 or self._total_goals_collected == self._max_goals_to_collect:
                print(f"[Progress] Collected {self._total_goals_collected}/{self._max_goals_to_collect} trajectories (accumulated: {len(self._all_trajectories)})")
            else:
                print(f"Collected goal {self._total_goals_collected}/{self._max_goals_to_collect}: env {env_id}, goal {goal_id}, status: {goal_status} ({num_frames} frames)")
            
            self._joint_positions_start_idx[env_id] = len(self._joint_positions_buffer)

        if self._total_goals_collected >= self._max_goals_to_collect:
            if len(self._all_trajectories) > 0:
                print(f"\n[SAVE] Reached collection limit! Saving {len(self._all_trajectories)} trajectories to file...")
                self._save_all_trajectories(save_dir, timestamp)
            else:
                print(f"\n[WARNING] Reached collection limit ({self._total_goals_collected}) but no trajectories accumulated!")
        else:
            if len(self._all_trajectories) > 0 and len(self._all_trajectories) % 50 == 0:
                print(f"[Status] Currently accumulated {len(self._all_trajectories)} trajectories in memory (total collected: {self._total_goals_collected}/{self._max_goals_to_collect})")

        min_start = min(self._joint_positions_start_idx)
        if min_start > 0:
            self._joint_positions_buffer = self._joint_positions_buffer[min_start:]
            self._joint_positions_start_idx = [idx - min_start for idx in self._joint_positions_start_idx]

        return

    def _save_all_trajectories(self, save_dir, timestamp):
        """Save all accumulated trajectories in a single file."""
        if len(self._all_trajectories) == 0:
            print("[WARNING] _save_all_trajectories called but no trajectories to save!")
            return
        
        save_path = os.path.join(save_dir, f"sit_{timestamp}.pkl")
        print(f"[SAVE] Starting save of {len(self._all_trajectories)} trajectories to: {save_path}")
        
        total_trajectories = len(self._all_trajectories)
        total_frames = sum(traj["num_frames"] for traj in self._all_trajectories)
        total_wall_time = sum(traj["total_time"] for traj in self._all_trajectories)
        
        status_counts = {}
        for traj in self._all_trajectories:
            status = traj["goal_status"]
            status_counts[status] = status_counts.get(status, 0) + 1
        
        all_data = {
            "trajectories": self._all_trajectories,
            "metadata": {
                "num_trajectories": total_trajectories,
                "total_frames": total_frames,
                "total_wall_time": total_wall_time,
                "avg_frames_per_trajectory": total_frames / total_trajectories if total_trajectories > 0 else 0,
                "avg_wall_time_per_trajectory": total_wall_time / total_trajectories if total_trajectories > 0 else 0,
                "status_counts": status_counts,
                "dt": self.dt,
                "timestamp": timestamp,
                "fps": total_frames / total_wall_time if total_wall_time > 0 else 0,
            }
        }
        
        joblib.dump(all_data, save_path)
        abs_save_path = os.path.abspath(save_path)
        print(f"\n[SUCCESS] Saved {total_trajectories} trajectories ({total_frames} total frames)")
        print(f"         File: {abs_save_path}")
        print(f"         Status breakdown: {status_counts}")
        print(f"         Average frames per trajectory: {all_data['metadata']['avg_frames_per_trajectory']:.1f}")
        print(f"         Average wall time per trajectory: {all_data['metadata']['avg_wall_time_per_trajectory']:.3f} seconds\n")
        
        self._all_trajectories = []
    
    def save_remaining_trajectories(self):
        """Public method to save any remaining accumulated trajectories."""
        if len(self._all_trajectories) == 0:
            print("No trajectories to save.")
            return
        
        save_dir = os.path.join("output", "joint_positions", "sit")
        os.makedirs(save_dir, exist_ok=True)
        timestamp = int(time.time())
        self._save_all_trajectories(save_dir, timestamp)


class HumanoidSitZ(HumanoidSit):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(cfg=cfg, sim_params=sim_params, physics_engine=physics_engine, device_type=device_type, device_id=device_id, headless=headless)
        self.initialize_z_models()
        return
    
    def step(self, actions):
        self.step_z(actions)
        return
     
    def _setup_character_props(self, key_bodies):
        super()._setup_character_props(key_bodies)
        super()._setup_character_props_z()
        
        return
