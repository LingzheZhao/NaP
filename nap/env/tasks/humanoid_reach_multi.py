# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from nap.utils.flags import flags
import torch
from torch import Tensor
import os
import time
import numpy as np
import joblib
from typing import Optional, Tuple

import env.tasks.humanoid as humanoid
import env.tasks.humanoid_amp as humanoid_amp
import env.tasks.humanoid_amp_task as humanoid_amp_task
from utils import torch_utils

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *

class HumanoidReach(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        self._tar_change_steps_min = cfg["env"]["tarChangeStepsMin"]
        self._tar_change_steps_max = cfg["env"]["tarChangeStepsMax"]
        self._tar_dist_max = cfg["env"]["tarDistMax"]
        self._tar_dist_min = cfg["env"].get("tarDistMin", 0.0)
        self._tar_height_min = cfg["env"]["tarHeightMin"]
        self._tar_height_max = cfg["env"]["tarHeightMax"]
        
        self._multi_task = cfg["env"].get("multi_task", False)
        # Set before super().__init__: Humanoid.__init__ calls get_obs_size() -> get_task_obs_size()
        # which needs these attributes even though tensors are created after super returns.
        self._task_embedding_dim = 32
        self._num_tasks = 3
        # Used in _create_envs during super().__init__ (create_sim); must exist before super().
        if self._multi_task:
            self._task_body_names = ["Pelvis", "L_Hand", "R_Hand"]
        
        # Text label conditioning
        self._use_text_label = cfg["env"].get("useTextLabel", False)
        self._text_label_value = cfg["env"].get("textLabelValue", 0.0)  # 0 or 1
        
        # Success-based goal reset parameters
        self._success_threshold = cfg["env"].get("successThreshold", 0.3)  # 30cm default
        self._success_duration = cfg["env"].get("successDuration", 0.2)  # 0.2 second default
        self._use_success_reset = cfg["env"].get("useSuccessReset", False)  # Enable success-based reset by default
        self._sequential_goals = cfg["env"].get("sequentialGoals", False)
        # When True: only save collected trajectory when episode ends (timeout/fall), not on goal change. Use with useSuccessReset=False for one long trajectory per episode.
        self._save_trajectory_only_on_episode_end = cfg["env"].get("save_trajectory_only_on_episode_end", False)
        
        # Orientation reward configuration
        self.orientation_reward = cfg["env"].get("orientation_reward", False)
        self.orientation_reward_weight = cfg["env"].get("orientation_reward_weight", 1.0)
        
        # Stability reward configuration
        self.stability_reward = cfg["env"].get("stability_reward", False)
        self.stability_reward_weight = cfg["env"].get("stabilityRewardWeight", 1.0)
        self._has_moderate_stability_penalty = cfg["env"].get("has_moderate_stability_penalty", False)
        
        # Sparse success reward configuration
        self._use_success_sparse_reward = cfg["env"].get("useSuccessSparseReward", False)
        self._sparse_success_offset = 0.0 if cfg.get("test", False) else cfg["env"].get("sparseSuccessOffset", 0.0)
        self.sparse_reward_weight = cfg["env"].get("sparseRewardWeight", 1.0)
        # For sparse reward: velocity thresholds for "standing still"
        self._sparse_vel_threshold = cfg["env"].get("sparseVelThreshold", 0.1)  # m/s
        self._sparse_ang_vel_threshold = cfg["env"].get("sparseAngVelThreshold", 0.1)  # rad/s
        self._sparse_reward_value = cfg["env"].get("sparseRewardValue", 10.0)  # High reward when criteria met
        self._sparse_only_xy_plane = cfg["env"].get("sparseOnlyXYPlane", False)
        
        # Visualization configuration
        self.draw_goal_line = cfg['env'].get("draw_goal_line", False)
        self.goal_line_thickness = max(1, int(cfg['env'].get("goal_line_thickness", 1)))
        self.goal_line_offset = float(cfg['env'].get("goal_line_offset", 0.015))
        # Goal marker color (RGB values from 0.0 to 1.0)
        self.goal_marker_color = cfg['env'].get("goal_marker_color", [0.0 /255, 204.0 /255, 204.0 /255])
        self._print_goal_status_inline = cfg["env"].get("print_goal_status_inline", cfg.get("test", False))
        self._print_success_threshold = cfg["env"].get("print_success_threshold", 0.3)
        self._debug_print_success_events = cfg["env"].get("debug_print_success_events", True)
        
        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)
        
        self._tar_change_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.int64)
        self._tar_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)

        # Multi-task learning: task embeddings and task IDs
        if self._multi_task:
            # Define fixed random task embeddings (seeds: 0, 1, 2)
            # Task 0: Pelvis reaching
            # Task 1: Left hand reaching
            # Task 2: Right hand reaching
            self._task_embeddings = torch.zeros([self._num_tasks, self._task_embedding_dim], device=self.device, dtype=torch.float)
            for i in range(self._num_tasks):
                torch.manual_seed(i)
                self._task_embeddings[i] = torch.randn(self._task_embedding_dim, device=self.device)
            
            # Track current task for each environment
            self._task_ids = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
            
            # Rigid-body indices per task (envs exist after super().__init__ / create_sim)
            self._reach_body_ids = torch.zeros([self._num_tasks], device=self.device, dtype=torch.long)
            for task_id, body_name in enumerate(self._task_body_names):
                self._reach_body_ids[task_id] = self._build_reach_body_id_tensor(
                    self.envs[0], self.humanoid_handles[0], body_name)

        # Timer to track how long each env has been within success threshold
        self._success_timer = torch.zeros([self.num_envs], device=self.device, dtype=torch.float)
        self._prev_within_threshold = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        
        # Track which environments succeeded (set in _compute_reset, used in _reset_task)
        self._success_reset_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        self._fallen_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        
        # Sparse success reward buffers
        self._sparse_success_timer = torch.zeros([self.num_envs], device=self.device, dtype=torch.float)
        self._sparse_reward_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.float)
        
        # Text label buffer - initialized with the configured value for all environments
        if self._use_text_label:
            self._text_label_buf = torch.ones([self.num_envs, 1], device=self.device, dtype=torch.float) * self._text_label_value
        
        # Initialize reward_raw buffer for tracking individual reward components
        self.reward_raw = torch.zeros((self.num_envs, 4)).to(self.device)

        # Only build single reach_body_id if not in multi-task mode
        if not self._multi_task:
            reach_body_name = cfg["env"]["reachBodyName"]
            self._reach_body_id = self._build_reach_body_id_tensor(self.envs[0], self.humanoid_handles[0], reach_body_name)
        
        if (not self.headless):
            self._build_marker_state_tensors()

        # Joint position collection for naturalness metrics (jerk, foot floating)
        self._collect_joint_positions = cfg["env"].get("collect_joint_positions", False)
        # Global frame buffer: list of per-frame data (all envs). We keep start
        # indices per env so we can save/clear per-env without touching others.
        self._joint_positions_buffer = []
        self._joint_positions_start_idx = [0] * self.num_envs
        mujoco_joint_names = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand']
        self._mujoco_joint_names = mujoco_joint_names
        
        # Goal tracking for data collection
        self._max_goals_to_collect = cfg["env"].get("maxGoalsToCollect", 1000)
        self._save_collected_trajectories = cfg["env"].get("saveCollectedTrajectories", True)
        self._total_goals_collected = 0
        self._goal_id_per_env = [0] * self.num_envs  # Track goal attempt ID per environment
        self._goal_status_per_env = [None] * self.num_envs  # Track success/failure status per env
        self._goal_task_id_per_env = [None] * self.num_envs  # Track completed task ID per env
        
        # Wall-clock timing for episodes
        self._episode_start_time = [None] * self.num_envs  # Track start time per environment
        
        # Accumulate all trajectories in a list before saving
        self._all_trajectories = []  # List to store all trajectory data
        
        # Debug print when joint position collection is enabled
        if self._collect_joint_positions:
            print(f"[DEBUG] Joint position collection enabled: maxGoalsToCollect={self._max_goals_to_collect}")
            if not self._save_collected_trajectories:
                print("[DEBUG] saveCollectedTrajectories=False, FPS/statistics will be computed but no .pkl file will be written.")

        return

    def _sample_ref_state(self, env_ids):
        motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel,  rb_pos, rb_rot, body_vel, body_ang_vel = super()._sample_ref_state(env_ids)
        root_pos[..., :2] = 0.0 # Set the root position to be zero
        return motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel,  rb_pos, rb_rot, body_vel, body_ang_vel

    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            obs_size = 3
            
            # Add text label dimension
            if self._use_text_label:
                obs_size += 1
            
            # Add task embedding dimension for multi-task learning
            if self._multi_task:
                obs_size += self._task_embedding_dim
        return obs_size
    
    def get_task_obs_size_detail(self):
        from typing import OrderedDict as OrderedDictType
        from collections import OrderedDict
        task_obs_detail = OrderedDict()
        
        if (self._enable_task_obs):
            task_obs_detail['traj'] = 3
        
        # Add text label dimension detail
        if self._use_text_label:
            task_obs_detail['text_label'] = 1
        
        # Add task embedding dimension detail
        if self._multi_task:
            task_obs_detail['task_embedding'] = self._task_embedding_dim
        
        return task_obs_detail

    def post_physics_step(self):
        super().post_physics_step()

        if (humanoid_amp.HACK_OUTPUT_MOTION):
            self._hack_output_motion_target()

        # Collect joint positions for naturalness metrics
        if self._collect_joint_positions and self._total_goals_collected < self._max_goals_to_collect:
            # Set start time for environments that don't have one yet (first frame of episode)
            current_time = time.time()
            new_episodes = 0
            for env_id in range(self.num_envs):
                if self._episode_start_time[env_id] is None:
                    self._episode_start_time[env_id] = current_time
                    new_episodes += 1
            if new_episodes > 0:
                print(f"[DEBUG] post_physics_step: Started {new_episodes} new episode(s), buffer size: {len(self._joint_positions_buffer)}")
            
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
            
            # DOF positions and velocities (scalar joint angles) for visualization
            dof_pos = self._dof_pos.cpu().numpy()  # (num_envs, num_dof)
            dof_vel = self._dof_vel.cpu().numpy()  # (num_envs, num_dof)
            
            # Goal position (target position) per frame
            goal_pos = self._tar_pos.cpu().numpy()  # (num_envs, 3)
            
            # Store as dict for easier access
            frame_data = {
                "rigid_body_pos": joint_pos,
                # "rigid_body_rot": joint_rot,
                # "root_pos": root_pos,
                # "root_rot": root_rot,
                # "root_vel": root_vel,
                # "root_ang_vel": root_ang_vel,
                # "dof_pos": dof_pos,
                # "dof_vel": dof_vel,
                # "goal_pos": goal_pos,
            }
            self._joint_positions_buffer.append(frame_data)

        return

    def _update_marker(self):
        self._marker_pos[..., :] = self._tar_pos
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                     gymtorch.unwrap_tensor(self._marker_actor_ids), len(self._marker_actor_ids))
        return

    def _create_envs(self, num_envs, spacing, num_per_row):
        if (not self.headless):
            self._marker_handles = []
            self._load_marker_asset()

        super()._create_envs(num_envs, spacing, num_per_row)
        
        return

    def _load_marker_asset(self):
        asset_root = "nap/data/assets/urdf/"
        asset_file = "location_marker.urdf"

        asset_options = gymapi.AssetOptions()
        asset_options.angular_damping = 0.01
        asset_options.linear_damping = 0.01
        asset_options.max_angular_velocity = 100.0
        asset_options.density = 1.0
        asset_options.fix_base_link = True
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE

        self._marker_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

        return

    def _build_env(self, env_id, env_ptr, humanoid_asset):
        super()._build_env(env_id, env_ptr, humanoid_asset)
        
        if (not self.headless):
            self._build_marker(env_id, env_ptr)

        return

    def _build_marker(self, env_id, env_ptr):
        default_pose = gymapi.Transform()
        
        marker_handle = self.gym.create_actor(env_ptr, self._marker_asset, default_pose, "marker", env_id + self.num_envs, 2, 2)
        # Use configurable color (RGB values)
        color = gymapi.Vec3(self.goal_marker_color[0], self.goal_marker_color[1], self.goal_marker_color[2])
        self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL, color)
        self._marker_handles.append(marker_handle)

        return

    def _build_marker_state_tensors(self):
        num_actors = self._root_states.shape[0] // self.num_envs
        self._marker_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])[..., 1, :]
        self._marker_pos = self._marker_states[..., :3]
        
        self._marker_actor_ids = self._humanoid_actor_ids + 1

        return
    
    def _build_reach_body_id_tensor(self, env_ptr, actor_handle, body_name):
        body_id = self.gym.find_actor_rigid_body_handle(env_ptr, actor_handle, body_name)
        assert(body_id != -1)
        body_id = to_torch(body_id, device=self.device, dtype=torch.long)
        return body_id

    def _update_task(self):
        # Multi-task learning: use the correct joint based on task ID
        if self._multi_task:
            reach_body_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
            for task_id in range(self._num_tasks):
                task_mask = self._task_ids == task_id
                if task_mask.any():
                    body_id = self._reach_body_ids[task_id]
                    reach_body_pos[task_mask] = self._rigid_body_pos[task_mask, body_id, :]
        else:
            reach_body_pos = self._rigid_body_pos[:, self._reach_body_id, :]

        pos_diff = self._tar_pos - reach_body_pos
        pos_dist = torch.norm(pos_diff, dim=-1)

        if self._print_goal_status_inline and self.num_envs > 0:
            curr_step = int(self.progress_buf[0].item())
            curr_dist = float(pos_dist[0].item())
            is_success_print = curr_dist <= self._print_success_threshold
            curr_dist_xy = float(torch.norm(pos_diff[0, 0:2], p=2).item())
            curr_task_id = int(self._task_ids[0].item()) if self._multi_task else 0
            curr_body_name = self._task_body_names[curr_task_id] if self._multi_task else "reach_body"
            dx = float(pos_diff[0, 0].item())
            dy = float(pos_diff[0, 1].item())
            dz = float(pos_diff[0, 2].item())
            is_success_reset = curr_dist < self._success_threshold
            curr_success_timer = float(self._success_timer[0].item())
            reset_pending = bool(curr_success_timer >= self._success_duration)
            print(
                f"\rstep: {curr_step} | task: {curr_task_id}:{curr_body_name} | "
                f"dist_xy: {curr_dist_xy:.4f} | dist_3d: {curr_dist:.4f} | "
                f"success(print<= {self._print_success_threshold:.3f}): {is_success_print} | "
                f"success(reset< {self._success_threshold:.3f}): {is_success_reset} | "
                f"timer: {curr_success_timer:.3f}/{self._success_duration:.3f} | "
                f"reset_pending: {reset_pending}",
                end="",
                flush=True,
            )

        # Handle sparse success reward tracking
        if self._use_success_sparse_reward:
            within_threshold = pos_dist < self._success_threshold - self._sparse_success_offset
            
            # Get velocities
            root_vel = self._rigid_body_vel[:, 0, :]
            root_vel_xy = root_vel[..., 0:2]
            root_vel_magnitude = torch.norm(root_vel_xy, dim=-1)
            root_ang_vel = self._rigid_body_ang_vel[:, 0, :]
            root_ang_vel_magnitude = torch.norm(root_ang_vel[..., :2] if self._sparse_only_xy_plane else root_ang_vel, dim=-1)

            # Check all conditions: close to target, low linear velocity, low angular velocity
            low_linear_vel = root_vel_magnitude < self._sparse_vel_threshold
            low_ang_vel = root_ang_vel_magnitude < self._sparse_ang_vel_threshold
            if self.headless and not flags.test:
                all_conditions_met = within_threshold & low_linear_vel & low_ang_vel
            else:
                all_conditions_met = within_threshold
            
            # Update timer: increment when all conditions met, reset otherwise
            self._sparse_success_timer[all_conditions_met] += self.dt
            self._sparse_success_timer[~all_conditions_met] = 0.0
            
            # Check if criteria fulfilled (1 second of meeting all conditions)
            sparse_success_mask = self._sparse_success_timer >= self._success_duration
            
            # Give sparse reward and reset goal for environments that met criteria
            sparse_success_envs = sparse_success_mask.nonzero(as_tuple=False).flatten()
            if len(sparse_success_envs) > 0:
                # Give sparse reward (will be added in _compute_reward)
                self._sparse_reward_buf[sparse_success_envs] = self._sparse_reward_value
                
                # Reset goal for successful environments (only goal position, not full task reset)
                is_success_mask = torch.ones(len(sparse_success_envs), dtype=torch.bool, device=self.device)
                self._reset_goal_task(sparse_success_envs, is_success_mask=is_success_mask)
                
                # Reset timer for these environments (reward buffer will be reset in _compute_reward)
                self._sparse_success_timer[sparse_success_envs] = 0.0
        
        if self._use_success_reset:
            # Success-based reset: check if reach body is within threshold and has been for required duration
            # Check which environments are within success threshold
            within_threshold = pos_dist < self._success_threshold
            entered_threshold = torch.logical_and(within_threshold, ~self._prev_within_threshold)
            self._prev_within_threshold[:] = within_threshold
            
            # Increment timer for environments within threshold, reset for those outside
            self._success_timer[within_threshold] += self.dt
            self._success_timer[~within_threshold] = 0.0
            
            # For sequential goals, success can trigger an in-episode goal change.
            # For normal episodes, let _compute_reset drive reset_buf and call _reset_task once.
            reset_task_mask = self._success_timer >= self._success_duration
            rest_env_ids = reset_task_mask.nonzero(as_tuple=False).flatten()
            if self._debug_print_success_events and self._print_goal_status_inline and self.num_envs > 0:
                if bool(entered_threshold[0].item()):
                    print(
                        f"\n[Success Debug] env=0 entered_threshold=True "
                        f"dist_3d={float(pos_dist[0].item()):.4f} "
                        f"timer={float(self._success_timer[0].item()):.4f}/{self._success_duration:.4f}"
                    )
                if bool(reset_task_mask[0].item()):
                    print(
                        f"\n[Success Debug] env=0 reset_triggered=True "
                        f"dist_3d={float(pos_dist[0].item()):.4f} "
                        f"timer={float(self._success_timer[0].item()):.4f}/{self._success_duration:.4f}"
                    )
            if len(rest_env_ids) > 0 and self._sequential_goals:
                is_success_mask = torch.ones(len(rest_env_ids), dtype=torch.bool, device=self.device)
                self._reset_goal_task(rest_env_ids, is_success_mask=is_success_mask)
        else:
            # Time-based reset (original behavior)
            reset_task_mask = self.progress_buf >= self._tar_change_steps
            rest_env_ids = reset_task_mask.nonzero(as_tuple=False).flatten()
            if len(rest_env_ids) > 0:
                self._reset_task(rest_env_ids)
        return

    def _reset_task(self, env_ids):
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
        is_success_mask = torch.zeros(len(env_ids_tensor), dtype=torch.bool, device=self.device)
        if self._use_success_reset:
            # Use the success information stored in _compute_reset (before environment was reset)
            is_success_mask = self._success_reset_buf[env_ids_tensor]

            # Clear the success buffer for these environments after using it
            self._success_reset_buf[env_ids_tensor] = False        
        # Check if reset was due to failure (terminated)
        is_failure_mask = self._fallen_buf[env_ids_tensor] > 0
        self._fallen_buf[env_ids_tensor] = False
        
        # Store status for each environment
        for i, env_id in enumerate(env_ids_list):
            if is_success_mask[i]:
                self._goal_status_per_env[env_id] = "success"
            elif is_failure_mask[i]:
                self._goal_status_per_env[env_id] = "fallen"
            else:
                # Timeout
                self._goal_status_per_env[env_id] = "timeout"
            if self._multi_task:
                self._goal_task_id_per_env[env_id] = int(self._task_ids[env_id].item())
            else:
                self._goal_task_id_per_env[env_id] = 0
            if self._debug_print_success_events and self._print_goal_status_inline and env_id == 0:
                # Print explicit reset reason for env 0 before sampling a new task/goal.
                if self._multi_task:
                    body_id_for_env = self._reach_body_ids[self._task_ids[env_id]]
                    reach_body_pos_env = self._rigid_body_pos[env_id, body_id_for_env, :]
                else:
                    reach_body_pos_env = self._rigid_body_pos[env_id, self._reach_body_id, :]
                pos_diff_env = self._tar_pos[env_id] - reach_body_pos_env
                dist_env = float(torch.norm(pos_diff_env, dim=-1).item())
                curr_step_env = int(self.progress_buf[env_id].item())
                curr_task_env = self._goal_task_id_per_env[env_id]
                curr_status = self._goal_status_per_env[env_id]
                print(
                    f"\n[Reset Debug] env=0 reason={curr_status} "
                    f"step={curr_step_env} task={curr_task_env} dist_3d={dist_env:.4f}"
                )

        n = len(env_ids)

        # Multi-task learning: sample task for each environment
        if self._multi_task:
            # Randomly sample task IDs for each environment
            self._task_ids[env_ids] = torch.randint(0, self._num_tasks, (n,), device=self.device, dtype=torch.long)
            
            # Sample goals based on task-specific constraints
            rand_pos = torch.zeros([n, 3], device=self.device)
            
            for task_id in range(self._num_tasks):
                task_mask = self._task_ids[env_ids] == task_id
                n_task = task_mask.sum().item()
                
                if n_task > 0:
                    if task_id == 0:  # Pelvis reaching
                        # XY distance within 6.0m, height 0.9-0.92m
                        theta = 2 * np.pi * torch.rand([n_task], device=self.device)
                        r = 6.0 * torch.rand([n_task], device=self.device)
                        rand_pos[task_mask, 0] = r * torch.cos(theta)
                        rand_pos[task_mask, 1] = r * torch.sin(theta)
                        rand_pos[task_mask, 2] = 0.9 + 0.02 * torch.rand([n_task], device=self.device)
                    else:  # Hand reaching (Left or Right)
                        # XY distance 0.5-2.0m, height 0.4-2.0m
                        theta = 2 * np.pi * torch.rand([n_task], device=self.device)
                        r = 0.5 + 1.5 * torch.rand([n_task], device=self.device)
                        rand_pos[task_mask, 0] = r * torch.cos(theta)
                        rand_pos[task_mask, 1] = r * torch.sin(theta)
                        rand_pos[task_mask, 2] = 0.4 + 1.6 * torch.rand([n_task], device=self.device)
        else:
            # Original goal sampling
            rand = torch.rand([n], device=self.device)
            theta = 2 * np.pi * torch.rand([n], device=self.device)

            r = (self._tar_dist_max - self._tar_dist_min) * rand + self._tar_dist_min

            rand_pos = torch.zeros([n, 3], device=self.device)
            rand_pos[:, 0] = r * torch.cos(theta)
            rand_pos[:, 1] = r * torch.sin(theta)
            rand_pos[:, 2] = (self._tar_height_max - self._tar_height_min) * torch.rand([n], device=self.device) + self._tar_height_min
        
        change_steps = torch.randint(low=self._tar_change_steps_min, high=self._tar_change_steps_max,
                                     size=(n,), device=self.device, dtype=torch.int64)

        self._tar_pos[env_ids, :] = rand_pos
        self._tar_change_steps[env_ids] = self.progress_buf[env_ids] + change_steps
        
        # Reset success timer when goal changes
        self._success_timer[env_ids] = 0.0
        
        # Reset sparse success timer when goal changes
        if self._use_success_sparse_reward:
            self._sparse_success_timer[env_ids] = 0.0
        
        # Save joint positions: when save_trajectory_only_on_episode_end, only save when this call is from episode end (progress_buf was just reset to 0), not on goal change
        from_episode_end = (self.progress_buf[env_ids_tensor] == 0).all().item()
        do_save = self._collect_joint_positions and len(env_ids) > 0 and self._total_goals_collected < self._max_goals_to_collect
        if self._save_trajectory_only_on_episode_end:
            do_save = do_save and from_episode_end
        if do_save:
            print(f"[DEBUG] _reset_task: Calling _save_joint_positions for {len(env_ids)} envs (collect_enabled={self._collect_joint_positions}, total_collected={self._total_goals_collected}/{self._max_goals_to_collect})")
            self._save_joint_positions(env_ids)
        elif self._collect_joint_positions:
            print(f"[DEBUG] _reset_task: NOT calling _save_joint_positions (collect_enabled={self._collect_joint_positions}, len(env_ids)={len(env_ids)}, total_collected={self._total_goals_collected}/{self._max_goals_to_collect})")
            
            # Increment goal IDs for next attempts and reset episode start times
            for env_id in env_ids_list:
                self._goal_id_per_env[env_id] += 1
                self._goal_status_per_env[env_id] = None  # Reset status for next goal
                self._goal_task_id_per_env[env_id] = None
                self._episode_start_time[env_id] = None  # Reset start time for next episode
        
        return
    
    def _reset_goal_task(self, env_ids, is_success_mask=None):
        """Reset only the goal position without tracking goal status or saving joint positions.
        Used when goal resets due to sparse success reward."""
        if len(env_ids) == 0:
            return
        if isinstance(env_ids, list):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            env_ids_tensor = env_ids.to(self.device, dtype=torch.long)
        else:
            env_ids_tensor = torch.tensor(env_ids, device=self.device, dtype=torch.long)

        n = env_ids_tensor.shape[0]

        rand_pos = torch.rand([n, 3], device=self.device)
        rand_pos[..., 0:2] = self._tar_dist_max * (2.0 * rand_pos[..., 0:2] - 1.0)
        rand_pos[..., 2] = (self._tar_height_max - self._tar_height_min) * rand_pos[..., 2] + self._tar_height_min
        
        change_steps = torch.randint(low=self._tar_change_steps_min, high=self._tar_change_steps_max,
                                     size=(n,), device=self.device, dtype=torch.int64)

        self._tar_pos[env_ids_tensor, :] = rand_pos
        self._tar_change_steps[env_ids_tensor] = self.progress_buf[env_ids_tensor] + change_steps
        self._success_timer[env_ids_tensor] = 0.0
        if self._use_success_sparse_reward:
            self._sparse_success_timer[env_ids_tensor] = 0.0
        
        return

    def _compute_task_obs(self, env_ids=None):
        if (env_ids is None):
            root_states = self._humanoid_root_states
            tar_pos = self._tar_pos
        else:
            root_states = self._humanoid_root_states[env_ids]
            tar_pos = self._tar_pos[env_ids]
        
        obs = compute_location_observations(root_states, tar_pos)
        
        # Append text label to observations
        if self._use_text_label:
            if env_ids is None:
                text_label = self._text_label_buf
            else:
                text_label = self._text_label_buf[env_ids]
            obs = torch.cat([obs, text_label], dim=1)
        
        # Append task embedding to observations for multi-task learning
        if self._multi_task:
            if env_ids is None:
                task_ids = self._task_ids
            else:
                task_ids = self._task_ids[env_ids]
            
            # Get task embeddings for the current tasks
            task_emb = self._task_embeddings[task_ids]
            obs = torch.cat([obs, task_emb], dim=1)
        
        return obs

    def _compute_reward(self, actions):
        root_pos = self._humanoid_root_states[..., 0:3]
        root_rot = self._humanoid_root_states[..., 3:7]
        
        # Multi-task learning: use the correct joint based on task ID
        if self._multi_task:
            reach_body_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
            for task_id in range(self._num_tasks):
                task_mask = self._task_ids == task_id
                if task_mask.any():
                    body_id = self._reach_body_ids[task_id]
                    reach_body_pos[task_mask] = self._rigid_body_pos[task_mask, body_id, :]
        else:
            reach_body_pos = self._rigid_body_pos[:, self._reach_body_id, :]
        
        # Location reward using compute_reach_reward
        location_reward, _ = compute_reach_reward(reach_body_pos, root_rot,
                                                   self._tar_pos, self.dt)
        
        # Orientation reward (ignore if multi-task)
        if self._multi_task:
            orientation_reward = torch.zeros_like(location_reward)
        else:
            orientation_reward = compute_orientation_reward(root_pos, root_rot, self._tar_pos) if self.orientation_reward else torch.zeros_like(location_reward)
        
        # Stability reward (ignore if multi-task)
        if self._multi_task:
            stability_penalty = torch.zeros_like(location_reward)
        else:
            root_vel = self._rigid_body_vel[:, 0, :]  # Root is body 0
            root_ang_vel = self._rigid_body_ang_vel[:, 0, :]  # Root angular velocity
            stability_penalty = compute_stability_reward(
                root_pos, root_vel, root_ang_vel, self._tar_pos, self._sparse_vel_threshold, 
                self._sparse_ang_vel_threshold, self._sparse_only_xy_plane, self._has_moderate_stability_penalty
            ) if self.stability_reward else torch.zeros_like(location_reward)
        
        # Add sparse reward if enabled
        sparse_reward = self._sparse_reward_buf.clone() if self._use_success_sparse_reward else torch.zeros_like(location_reward)
        
        # Set weights to 0 if rewards are disabled or multi-task
        if self.orientation_reward is False or self._multi_task:
            self.orientation_reward_weight = 0.0
        if self.stability_reward is False or self._multi_task:
            self.stability_reward_weight = 0.0
        if self._use_success_sparse_reward is False:
            self.sparse_reward_weight = 0.0
        
        # Combine all rewards
        self.rew_buf[:] = location_reward + self.orientation_reward_weight * orientation_reward + self.stability_reward_weight * stability_penalty + self.sparse_reward_weight * sparse_reward
        
        # Store raw rewards for debugging/analysis
        self.reward_raw[:] = torch.cat([location_reward[:, None], orientation_reward[:, None], stability_penalty[:, None], sparse_reward[:, None]], dim=-1)
        
        # Reset sparse reward buffer after adding to total reward
        if self._use_success_sparse_reward:
            self._sparse_reward_buf[:] = 0.0
        
        return

    def _draw_task(self):
        self._update_marker()
        
        # Skip drawing the line if disabled
        if not self.draw_goal_line:
            return
        
        cols = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

        self.gym.clear_lines(self.viewer)

        # Multi-task learning: use the correct joint based on task ID
        if self._multi_task:
            starts = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
            for task_id in range(self._num_tasks):
                task_mask = self._task_ids == task_id
                if task_mask.any():
                    body_id = self._reach_body_ids[task_id]
                    starts[task_mask] = self._rigid_body_pos[task_mask, body_id, :]
        else:
            starts = self._rigid_body_pos[:, self._reach_body_id, :]
        ends = self._tar_pos
        verts = torch.cat([starts, ends], dim=-1).cpu().numpy()

        for i, env_ptr in enumerate(self.envs):
            start = starts[i]
            end = ends[i]
            if self.goal_line_thickness <= 1:
                curr_verts = torch.cat([start, end], dim=0).reshape([1, 6]).cpu().numpy()
                self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols)
                continue

            # Approximate thickness by drawing parallel lines with small XY offsets.
            thick_verts = []
            side_count = max(1, self.goal_line_thickness - 1)
            radius = self.goal_line_offset
            for side_idx in range(side_count):
                angle = (2.0 * np.pi * side_idx) / side_count
                offset = torch.tensor(
                    [radius * np.cos(angle), radius * np.sin(angle), 0.0],
                    device=self.device,
                    dtype=start.dtype,
                )
                thick_verts.append(torch.cat([start + offset, end + offset], dim=0))
            thick_verts.append(torch.cat([start, end], dim=0))
            curr_verts = torch.stack(thick_verts, dim=0).cpu().numpy()
            self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols)

        return

    def _hack_output_motion_target(self):
        if (not hasattr(self, '_output_motion_target_pos')):
            self._output_motion_target_pos = []

        tar_pos = self._tar_pos[0].cpu().numpy()
        self._output_motion_target_pos.append(tar_pos)

        reset = self.reset_buf[0].cpu().numpy() == 1

        if (reset and len(self._output_motion_target_pos) > 1):
            output_data = np.array(self._output_motion_target_pos)
            np.save('output/record_tar_motion.npy', output_data)

            self._output_motion_target_pos = []

        return
    
    def _compute_reset(self):
        super()._compute_reset()

        # Check for success and reset if useSuccessReset is enabled
        if self._use_success_reset:
            # Multi-task learning: use the correct joint based on task ID
            if self._multi_task:
                reach_body_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
                for task_id in range(self._num_tasks):
                    task_mask = self._task_ids == task_id
                    if task_mask.any():
                        body_id = self._reach_body_ids[task_id]
                        reach_body_pos[task_mask] = self._rigid_body_pos[task_mask, body_id, :]
            else:
                reach_body_pos = self._rigid_body_pos[:, self._reach_body_id, :]
            pos_diff = self._tar_pos - reach_body_pos
            pos_dist = torch.norm(pos_diff, dim=-1)
            # Check if within success threshold
            success_mask = pos_dist < self._success_threshold
            # Store success information for later use in _reset_task
            self._success_reset_buf[:] = success_mask
            self._fallen_buf[:] = self._terminate_buf
            # Terminate episode on goal reach only when not using sequential goals
            if not self._sequential_goals:
                self.reset_buf[success_mask] = 1
                if self._debug_print_success_events and self._print_goal_status_inline and self.num_envs > 0 and bool(success_mask[0].item()):
                    print(
                        f"\n[Success Debug] env=0 success_reset=True "
                        f"dist_3d={float(pos_dist[0].item()):.4f} "
                        f"threshold={self._success_threshold:.4f}"
                    )
        else:
            # Clear success buffer if not using success reset
            self._success_reset_buf[:] = False
            self._fallen_buf[:] = False
    
    def _save_joint_positions(self, env_ids):
        """Save collected joint positions for specific envs without clearing others."""
        # Debug: print current state (even if buffer is empty, to help diagnose)
        print(f"[DEBUG] _save_joint_positions called: {len(env_ids)} envs, buffer size: {len(self._joint_positions_buffer)}, accumulated: {len(self._all_trajectories)}, total_collected: {self._total_goals_collected}/{self._max_goals_to_collect}, collect_enabled: {self._collect_joint_positions}")
        
        if len(self._joint_positions_buffer) == 0:
            print(f"[WARNING] Joint positions buffer is empty! No data collected. Check if collect_joint_positions=True and post_physics_step is collecting data.")
            return

        # Normalize env_ids to a Python list of ints
        if isinstance(env_ids, torch.Tensor):
            env_ids_list = env_ids.detach().cpu().tolist()
        elif isinstance(env_ids, np.ndarray):
            env_ids_list = env_ids.tolist()
        elif isinstance(env_ids, list):
            env_ids_list = env_ids
        else:
            env_ids_list = [int(env_ids)]

        # Nothing to save if env ids are empty
        if len(env_ids_list) == 0:
            return

        # Stop collecting if we've reached the limit
        if self._total_goals_collected >= self._max_goals_to_collect:
            return

        save_dir = os.path.join("output", "joint_positions", "reach_multi")
        os.makedirs(save_dir, exist_ok=True)
        timestamp = int(time.time())

        for env_id in env_ids_list:
            # Stop if we've collected enough goals
            if self._total_goals_collected >= self._max_goals_to_collect:
                print(f"Reached goal collection limit ({self._max_goals_to_collect}). Stopping collection.")
                break
                
            start_idx = self._joint_positions_start_idx[env_id]
            if start_idx >= len(self._joint_positions_buffer):
                # No new data for this env since last save/reset
                continue

            # Collect per-frame data for this env from start_idx to latest frame
            rigid_body_pos_all = []
            rigid_body_rot_all = []
            root_pos_all = []
            root_rot_all = []
            root_vel_all = []
            root_ang_vel_all = []
            dof_pos_all = []
            dof_vel_all = []
            goal_pos_all = []

            for frame_data in self._joint_positions_buffer[start_idx:]:
                rigid_body_pos_all.append(frame_data["rigid_body_pos"][env_id])
                rigid_body_rot_all.append(frame_data["rigid_body_rot"][env_id])
                root_pos_all.append(frame_data["root_pos"][env_id])
                root_rot_all.append(frame_data["root_rot"][env_id])
                root_vel_all.append(frame_data["root_vel"][env_id])
                root_ang_vel_all.append(frame_data["root_ang_vel"][env_id])
                dof_pos_all.append(frame_data["dof_pos"][env_id])
                dof_vel_all.append(frame_data["dof_vel"][env_id])
                goal_pos_all.append(frame_data["goal_pos"][env_id])

            # Stack to shape (T, ...)
            rigid_body_pos_stacked = np.stack(rigid_body_pos_all, axis=0)  # (T, 24, 3)
            rigid_body_rot_stacked = np.stack(rigid_body_rot_all, axis=0)  # (T, 24, 4)
            root_pos_stacked = np.stack(root_pos_all, axis=0)  # (T, 3)
            root_rot_stacked = np.stack(root_rot_all, axis=0)  # (T, 4)
            root_vel_stacked = np.stack(root_vel_all, axis=0)  # (T, 3)
            root_ang_vel_stacked = np.stack(root_ang_vel_all, axis=0)  # (T, 3)
            dof_pos_stacked = np.stack(dof_pos_all, axis=0)  # (T, num_dof)
            dof_vel_stacked = np.stack(dof_vel_all, axis=0)  # (T, num_dof)
            goal_pos_stacked = np.stack(goal_pos_all, axis=0)  # (T, 3)

            # Get goal status and ID
            goal_status = self._goal_status_per_env[env_id]
            goal_id = self._goal_id_per_env[env_id]
            task_id = self._goal_task_id_per_env[env_id]
            if task_id is None:
                task_id = int(self._task_ids[env_id].item()) if self._multi_task else 0
            task_name = self._task_body_names[task_id] if self._multi_task else "Reach"
            
            # Calculate timing information
            num_frames = rigid_body_pos_stacked.shape[0]
            # Calculate actual wall-clock elapsed time
            current_time = time.time()
            start_time = self._episode_start_time[env_id]
            if start_time is not None:
                elapsed_wall_time = current_time - start_time
            else:
                # Fallback: calculate from simulation timestep if start time wasn't recorded
                elapsed_wall_time = num_frames * self.dt
            # Calculate FPS from actual measured time
            fps_measured = num_frames / elapsed_wall_time if elapsed_wall_time > 0 else 0.0
            # Also keep simulation-based values for reference
            total_time_sim = num_frames * self.dt
            fps_sim = 1.0 / self.dt if self.dt > 0 else 0.0
            
            # Create trajectory data dictionary
            trajectory_data = {
                "rigid_body_pos": rigid_body_pos_stacked,
                "rigid_body_rot": rigid_body_rot_stacked,
                "root_pos": root_pos_stacked,
                "root_rot": root_rot_stacked,
                "root_vel": root_vel_stacked,
                "root_ang_vel": root_ang_vel_stacked,
                "dof_pos": dof_pos_stacked,
                "dof_vel": dof_vel_stacked,
                "goal_pos": goal_pos_stacked,
                "dt": self.dt,
                "num_envs": 1,
                "num_frames": num_frames,
                "total_time": elapsed_wall_time,  # Actual wall-clock elapsed time in seconds
                "fps": fps_measured,  # Measured FPS (num_frames / total_time)
                "total_time_sim": total_time_sim,  # Simulation time (num_frames * dt) for reference
                "fps_sim": fps_sim,  # Simulation FPS (1 / dt) for reference
                "env_id": env_id,
                "goal_id": goal_id,
                "goal_status": goal_status,  # "success", "fallen", or "timeout"
                "task_id": task_id,
                "task_name": task_name,
                "total_goal_index": self._total_goals_collected,
            }
            
            # Add trajectory to accumulation list
            self._all_trajectories.append(trajectory_data)
            
            # Increment total goals collected
            self._total_goals_collected += 1
            
            # Print progress every 10 trajectories or at milestones
            if self._total_goals_collected % 10 == 0 or self._total_goals_collected == self._max_goals_to_collect:
                print(
                    f"[Progress] Collected {self._total_goals_collected}/{self._max_goals_to_collect} "
                    f"trajectories (accumulated: {len(self._all_trajectories)}) | "
                )
            else:
                print(
                    f"Collected goal {self._total_goals_collected}/{self._max_goals_to_collect}: "
                    f"env {env_id}, goal {goal_id}, status: {goal_status} ({num_frames} frames) | "
                )
            
            # Advance start index for this env to mark data as saved
            self._joint_positions_start_idx[env_id] = len(self._joint_positions_buffer)

        # Save all trajectories if we've reached the limit
        if self._total_goals_collected >= self._max_goals_to_collect:
            if len(self._all_trajectories) > 0:
                total_frames = sum(traj["num_frames"] for traj in self._all_trajectories)
                total_wall_time = sum(traj["total_time"] for traj in self._all_trajectories)
                fps_aggregate = total_frames / total_wall_time if total_wall_time > 0 else 0.0
                print(
                    f"[FPS Summary] collected={len(self._all_trajectories)} "
                    f"total_frames={total_frames} total_time={total_wall_time:.3f}s "
                    f"fps_measured={fps_aggregate:.2f}"
                )
                if self._save_collected_trajectories:
                    print(f"\n[SAVE] Reached collection limit! Saving {len(self._all_trajectories)} trajectories to file...")
                    self._save_all_trajectories(save_dir, timestamp)
                else:
                    print(f"\n[SAVE] Reached collection limit ({self._total_goals_collected}) with saveCollectedTrajectories=False; skipping .pkl write.")
                    self._all_trajectories = []
            else:
                print(f"\n[WARNING] Reached collection limit ({self._total_goals_collected}) but no trajectories accumulated!")
        else:
            # Print status periodically
            if len(self._all_trajectories) > 0 and len(self._all_trajectories) % 50 == 0:
                print(f"[Status] Currently accumulated {len(self._all_trajectories)} trajectories in memory (total collected: {self._total_goals_collected}/{self._max_goals_to_collect})")

        # Optional memory cleanup: drop frames that are no longer needed by any env
        min_start = min(self._joint_positions_start_idx)
        if min_start > 0:
            # Remove leading frames and shift start indices
            self._joint_positions_buffer = self._joint_positions_buffer[min_start:]
            self._joint_positions_start_idx = [idx - min_start for idx in self._joint_positions_start_idx]

        return

    def _save_all_trajectories(self, save_dir, timestamp):
        """Save all accumulated trajectories in a single file."""
        if not self._save_collected_trajectories:
            print("[SAVE] saveCollectedTrajectories=False, skip writing .pkl file.")
            return
        if len(self._all_trajectories) == 0:
            print("[WARNING] _save_all_trajectories called but no trajectories to save!")
            return
        
        # Create a single file with all trajectories
        save_path = os.path.join(save_dir, f"reach_multi_{timestamp}.pkl")
        print(f"[SAVE] Starting save of {len(self._all_trajectories)} trajectories to: {save_path}")
        
        # Aggregate statistics
        total_trajectories = len(self._all_trajectories)
        total_frames = sum(traj["num_frames"] for traj in self._all_trajectories)
        total_wall_time = sum(traj["total_time"] for traj in self._all_trajectories)
        
        # Count by status
        status_counts = {}
        for traj in self._all_trajectories:
            status = traj["goal_status"]
            status_counts[status] = status_counts.get(status, 0) + 1

        # Per-task success statistics
        task_order = ["Pelvis", "R_Hand", "L_Hand"] if self._multi_task else ["Reach"]
        task_trial_stats = {
            task_name: {"total_trials": 0, "success_trials": 0, "success_rate": 0.0}
            for task_name in task_order
        }
        for traj in self._all_trajectories:
            task_name = traj.get("task_name", "Reach")
            if task_name not in task_trial_stats:
                task_trial_stats[task_name] = {"total_trials": 0, "success_trials": 0, "success_rate": 0.0}
            task_trial_stats[task_name]["total_trials"] += 1
            if traj.get("goal_status") == "success":
                task_trial_stats[task_name]["success_trials"] += 1
        for task_name, stats in task_trial_stats.items():
            if stats["total_trials"] > 0:
                stats["success_rate"] = stats["success_trials"] / stats["total_trials"]
        
        # Save all trajectories in a single dictionary
        all_data = {
            "trajectories": self._all_trajectories,  # List of all trajectory dictionaries
            "metadata": {
                "num_trajectories": total_trajectories,
                "total_frames": total_frames,
                "total_wall_time": total_wall_time,
                "avg_frames_per_trajectory": total_frames / total_trajectories if total_trajectories > 0 else 0,
                "avg_wall_time_per_trajectory": total_wall_time / total_trajectories if total_trajectories > 0 else 0,
                "status_counts": status_counts,
                "task_trial_stats": task_trial_stats,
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
        print("         Task trial stats:")
        for task_name in task_order:
            stats = task_trial_stats.get(task_name, {"total_trials": 0, "success_trials": 0, "success_rate": 0.0})
            print(
                f"           {task_name}: total={stats['total_trials']}, "
                f"success={stats['success_trials']}, rate={stats['success_rate'] * 100:.2f}%"
            )
        print(f"         Average frames per trajectory: {all_data['metadata']['avg_frames_per_trajectory']:.1f}")
        print(f"         Average wall time per trajectory: {all_data['metadata']['avg_wall_time_per_trajectory']:.3f} seconds\n")
        
        # Clear the accumulation list after saving
        self._all_trajectories = []
    
    def save_remaining_trajectories(self):
        """Public method to save any remaining accumulated trajectories.
        Useful for saving at the end of training or when stopping early."""
        if not self._save_collected_trajectories:
            print("saveCollectedTrajectories=False; skipping save_remaining_trajectories().")
            return
        if len(self._all_trajectories) == 0:
            print("No trajectories to save.")
            return
        
        save_dir = os.path.join("output", "joint_positions", "reach_multi")
        os.makedirs(save_dir, exist_ok=True)
        timestamp = int(time.time())
        self._save_all_trajectories(save_dir, timestamp)
    
class HumanoidReachZ(HumanoidReach):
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


class HumanoidMultiReachZ(HumanoidReach):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        # Enable multi-task mode
        cfg["env"]["multi_task"] = True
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

#####################################################################
###=========================jit functions=========================###
#####################################################################

@torch.jit.script
def compute_location_observations(root_states, tar_pos):
    # type: (Tensor, Tensor) -> Tensor
    root_pos = root_states[:, 0:3]
    root_rot = root_states[:, 3:7]
    
    heading_rot_inv = torch_utils.calc_heading_quat_inv(root_rot)
    local_tar_pos = tar_pos - root_pos
    
    local_tar_pos = torch_utils.my_quat_rotate(heading_rot_inv, local_tar_pos)

    obs = local_tar_pos
    return obs

@torch.jit.script
def compute_reach_reward(reach_body_pos, root_rot, tar_pos, dt):
    # type: (Tensor, Tensor, Tensor, float) -> Tuple[Tensor, Tensor]
    pos_diff = tar_pos - reach_body_pos
    pos_err = torch.sum(pos_diff * pos_diff, dim=-1)

    pos_err_scale = 4.0
    pos_reward = torch.exp(-pos_err_scale * pos_err)
    reward = pos_reward
    reward_raw = pos_reward[:, None]

    return reward, reward_raw

@torch.jit.script
def compute_orientation_reward(root_pos, root_rot, tar_pos, orientation_threshold=0.3):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    # Calculate direction from root to target (normalized, xy plane only)
    to_target = tar_pos - root_pos
    to_target_xy = to_target[..., 0:2]
    to_target_norm = torch.norm(to_target_xy, dim=-1, keepdim=True)
    # Avoid division by zero - if target is directly above/below, use small epsilon
    to_target_norm = torch.clamp(to_target_norm, min=1e-6)
    to_target_dir = to_target_xy / to_target_norm
    
    # Get forward direction from root rotation
    # Forward direction is [1, 0, 0] in local frame (x-axis)
    forward_local = torch.zeros_like(root_pos)
    forward_local[..., 0] = 1.0
    
    # Rotate forward direction to world frame using root rotation quaternion
    forward_world = torch_utils.my_quat_rotate(root_rot, forward_local)
    forward_world_xy = forward_world[..., 0:2]
    forward_world_norm = torch.norm(forward_world_xy, dim=-1, keepdim=True)
    forward_world_norm = torch.clamp(forward_world_norm, min=1e-6)
    forward_world_dir = forward_world_xy / forward_world_norm
    
    # Calculate alignment: dot product between forward direction and direction to target
    # Dot product ranges from -1 (opposite/backward) to 1 (perfectly aligned)
    alignment = torch.sum(forward_world_dir * to_target_dir, dim=-1)
    
    # Convert alignment to reward using exponential decay:
    # - alignment = 1.0 (perfectly aligned) -> reward = 1.0
    # - alignment = 0.0 (perpendicular) -> reward = exp(-2.0) ≈ 0.135
    # - alignment = -1.0 (backward) -> reward = exp(-4.0) ≈ 0.018
    # This strongly encourages facing the target and penalizes backward/sideways movement
    orientation_scale = 2.0
    reward = torch.exp(orientation_scale * (alignment - 1.0))

    # if pos_error is less than orientation_threshold * orientation_threshold, then reward is 1.0
    pos_diff = tar_pos[..., 0:2] - root_pos[..., 0:2]
    pos_err = torch.sum(pos_diff * pos_diff, dim=-1)
    reward[pos_err < orientation_threshold * orientation_threshold] = 1.0 # If within orientation_threshold radius around target, we don't care about orientation.

    return reward

@torch.jit.script
def compute_stability_reward(root_pos, root_vel, root_ang_vel, tar_pos, sparse_vel_threshold, sparse_ang_vel_threshold, sparse_only_xy_plane, has_moderate_stability_penalty):
    # type: (Tensor, Tensor, Tensor, Tensor, float, float, bool, bool) -> Tensor
    """
    Compute stability reward to prevent circling when close to target.
    
    Args:
        root_pos: Root position [num_envs, 3]
        root_vel: Root linear velocity [num_envs, 3]
        root_ang_vel: Root angular velocity [num_envs, 3]
        tar_pos: Target position [num_envs, 3]
    
    Returns:
        stability_penalty: Penalty for movement when close to target [num_envs]
    """
    # Get linear velocity in xy plane
    root_vel_xy = root_vel[..., 0:2]
    root_vel_magnitude = torch.norm(root_vel_xy, dim=-1)
    
    # Get angular velocity magnitude (rotation around z-axis is most relevant for circling)
    root_ang_vel_magnitude = torch.norm(root_ang_vel[..., :2] if sparse_only_xy_plane else root_ang_vel, dim=-1)
    
    # Calculate distance to target (xy plane only)
    pos_diff = tar_pos[..., 0:2] - root_pos[..., 0:2]
    dist_to_target = torch.norm(pos_diff, dim=-1)
    
    # Thresholds for distance-based penalties
    close_threshold = 1.2  # Very close threshold (meters)
    moderate_threshold = 6.0  # Moderately close threshold (meters)

    linear_vel_scale = 0.05
    ang_vel_scale = 0.15
    
    # Create distance-based masks
    close_mask = dist_to_target < close_threshold
    moderate_mask = (dist_to_target >= close_threshold) & (dist_to_target < moderate_threshold)
    
    # Initialize penalties
    stability_penalty = torch.zeros_like(root_vel_magnitude)
    
    # Apply linear velocity penalties (penalize translation when close)
    # don't penalize velocity if it's slower than walking speed
    stability_penalty[close_mask] = -linear_vel_scale * 2.0 * torch.clamp(root_vel_magnitude[close_mask], max=1.0)  # Strong penalty when very close
    stability_penalty[(root_vel_magnitude < sparse_vel_threshold) & close_mask] = 0.0
    if has_moderate_stability_penalty:
        stability_penalty[moderate_mask] = -linear_vel_scale * root_vel_magnitude[moderate_mask]  # Moderate penalty when moderately close
        stability_penalty[(root_vel_magnitude < (sparse_vel_threshold + 1.4)) & moderate_mask] = 0.0
    # Apply angular velocity penalties (penalize rotation when close - prevents circling)
    stability_penalty[close_mask] += -ang_vel_scale * 2.0 * torch.clamp(root_ang_vel_magnitude[close_mask], max=1.0)
    stability_penalty[(root_ang_vel_magnitude < sparse_ang_vel_threshold) & close_mask] = 0.0
    if has_moderate_stability_penalty:
        stability_penalty[moderate_mask] += -ang_vel_scale * torch.clamp(root_ang_vel_magnitude[moderate_mask], max=1.0)  # Moderate penalty for rotation when moderately close
        stability_penalty[(root_ang_vel_magnitude < (sparse_ang_vel_threshold + 0.3)) & moderate_mask] = 0.0
    return stability_penalty