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
import pickle
from torch import Tensor

import env.tasks.humanoid as humanoid
import env.tasks.humanoid_amp as humanoid_amp
import env.tasks.humanoid_amp_task as humanoid_amp_task
from utils import torch_utils

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *
from scipy.spatial.transform import Rotation as sRot
from nap.utils.flags import flags

TAR_ACTOR_ID = 1

class HumanoidVelocity(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        self._tar_speed_min = cfg["env"]["tarSpeedMin"]
        self._tar_speed_max = cfg["env"]["tarSpeedMax"]
        self._speed_change_steps_min = cfg["env"]["speedChangeStepsMin"]
        self._speed_change_steps_max = cfg["env"]["speedChangeStepsMax"]

        # Control whether episodes reset when target speed changes
        # When True (default): speed change triggers episode reset (saves data, increments episode ID)
        # When False: speed changes but episode continues (no data save, no episode ID increment)
        self._reset_episode_on_speed_change = cfg["env"].get("resetEpisodeOnSpeedChange", False)

        self._add_input_noise = cfg["env"].get("addInputNoise", False)

        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)
        
        self._speed_change_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.int64)
        self._prev_root_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
        self._tar_speed = torch.ones([self.num_envs], device=self.device, dtype=torch.float)
        
        # Target direction (2D unit vector in world frame)
        self._tar_dir = torch.zeros([self.num_envs, 2], device=self.device, dtype=torch.float)
        self._tar_dir[:, 0] = 1.0

        self.power_usage_reward = cfg["env"].get("power_usage_reward", False)
        reward_raw_num = 1
        if self.power_usage_reward:
            reward_raw_num += 1
        if self.power_reward:
            reward_raw_num += 1

        self.reward_raw = torch.zeros((self.num_envs, reward_raw_num)).to(self.device)
        self.power_coefficient = cfg["env"].get("power_coefficient", 0.0005)
        self.power_usage_coefficient = cfg["env"].get("power_usage_coefficient", 0.0025)
        self.power_acc = torch.zeros((self.num_envs, 2 )).to(self.device)
        
        # Joint position collection for evaluation metrics
        self._collect_joint_positions = cfg["env"].get("collect_joint_positions", False)
        
        # Debug print when joint position collection is enabled (early, before other initialization)
        if self._collect_joint_positions:
            print(f"[DEBUG] Joint position collection enabled: collect_joint_positions={self._collect_joint_positions}", flush=True)
        
        # Global frame buffer: list of per-frame data (all envs). We keep start
        # indices per env so we can save/clear per-env without touching others.
        self._joint_positions_buffer = []
        self._joint_positions_start_idx = [0] * self.num_envs
        mujoco_joint_names = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand']
        self._mujoco_joint_names = mujoco_joint_names
        
        # Episode tracking for data collection
        self._max_episodes_to_collect = cfg["env"].get("maxEpisodesToCollect", 1000)
        self._total_episodes_collected = 0
        self._episode_id_per_env = [0] * self.num_envs  # Track episode ID per environment
        
        # Wall-clock timing for episodes
        self._episode_start_time = [None] * self.num_envs  # Track start time per environment
        
        # Accumulate all trajectories in a list before saving
        self._all_trajectories = []  # List to store all trajectory data
        
        # Debug print when joint position collection is enabled (with full details)
        if self._collect_joint_positions:
            print(f"[DEBUG] Joint position collection initialized: maxEpisodesToCollect={self._max_episodes_to_collect}, num_envs={self.num_envs}", flush=True)
        
        if (not self.headless):
            self._build_marker_state_tensors()

        return

    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            obs_size = 3  # local_tar_dir (2D) + tar_speed (1D)

        if (self._add_input_noise):
            obs_size += 16
            
        if self.obs_v == 2:
            obs_size *= self.past_track_steps
        
        return obs_size

    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        self._prev_root_pos[:] = self._humanoid_root_states[..., 0:3]
        return

    def post_physics_step(self):
        super().post_physics_step()

        if (humanoid_amp.HACK_OUTPUT_MOTION):
            self._hack_output_motion_target()

        # Collect joint positions for evaluation metrics
        if self._collect_joint_positions and self._total_episodes_collected < self._max_episodes_to_collect:
            # Set start time for environments that don't have one yet (first frame of episode)
            current_time = time.time()
            for env_id in range(self.num_envs):
                if self._episode_start_time[env_id] is None:
                    self._episode_start_time[env_id] = current_time
            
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
            
            # Target velocity info per frame (for detecting target changes in visualization)
            tar_speed_frame = self._tar_speed.cpu().numpy()  # (num_envs,)
            tar_dir_frame = self._tar_dir.cpu().numpy()  # (num_envs, 2)
            
            # Store as dict for easier access
            frame_data = {
                "rigid_body_pos": joint_pos,
                "rigid_body_rot": joint_rot,
                "root_pos": root_pos,
                "root_rot": root_rot,
                "root_vel": root_vel,
                "root_ang_vel": root_ang_vel,
                "dof_pos": dof_pos,
                "dof_vel": dof_vel,
                "tar_speed": tar_speed_frame,
                "tar_dir": tar_dir_frame,
            }
            self._joint_positions_buffer.append(frame_data)

        return
    
    def _update_marker(self):
        humanoid_root_pos = self._humanoid_root_states[..., 0:3]
        self._marker_pos[..., 0:2] = humanoid_root_pos[..., 0:2]

        marker_dist = 0.5 + 0.2 * self._tar_speed
        self._marker_pos[..., 0] += self._tar_dir[..., 0] * marker_dist
        self._marker_pos[..., 1] += self._tar_dir[..., 1] * marker_dist

        move_theta = torch.atan2(self._tar_dir[..., 1], self._tar_dir[..., 0])
        self._marker_rot[:] = 0
        self._marker_rot[:, 2] = torch.sin(move_theta / 2)
        self._marker_rot[:, 3] = torch.cos(move_theta / 2)

        self._marker_pos[..., 2] = humanoid_root_pos[..., 2]

        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                     gymtorch.unwrap_tensor(self._marker_actor_ids),
                                                     len(self._marker_actor_ids))
        return
    
    def get_head_pose(self, env_ids=None):
        """Get the head position and rotation for positioning the velocity marker."""
        if self.humanoid_type in ["smpl", "smplh", "smplx"]:
            head_idx = self._body_names.index("Head")
        else:
            head_idx = 2
        head_pose = torch.cat([
            self._rigid_body_pos[:, head_idx], self._rigid_body_rot[:, head_idx]
        ], dim=1)
        if (env_ids is None):
            return head_pose
        else:
            return head_pose[env_ids]

    def _create_envs(self, num_envs, spacing, num_per_row):
        if (not self.headless):
            self._marker_handles = []
            self._load_marker_asset()

        super()._create_envs(num_envs, spacing, num_per_row)
        return

    def _load_marker_asset(self):
        asset_root = "nap/data/assets/urdf/"
        asset_file = "heading_marker.urdf"

        asset_options = gymapi.AssetOptions()
        asset_options.angular_damping = 0
        asset_options.linear_damping = 0
        asset_options.max_angular_velocity = 0
        asset_options.density = 0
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
        default_pose.p.x = 1.0
        default_pose.p.z = 0.0
        
        marker_handle = self.gym.create_actor(env_ptr, self._marker_asset, default_pose, "marker", self.num_envs + 10, 1, 0)
        self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.0, 0.0, 0.6))  # Blue
        self._marker_handles.append(marker_handle)
        return

    def _build_marker_state_tensors(self):
        num_actors = self._root_states.shape[0] // self.num_envs

        self._marker_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])[..., TAR_ACTOR_ID, :]
        self._marker_pos = self._marker_states[..., :3]
        self._marker_rot = self._marker_states[..., 3:7]
        self._marker_actor_ids = self._humanoid_actor_ids + to_torch(self._marker_handles, device=self.device, dtype=torch.int32)

        return

    def _update_task(self):
        reset_task_mask = self.progress_buf >= self._speed_change_steps
        rest_env_ids = reset_task_mask.nonzero(as_tuple=False).flatten()
        
        
        if len(rest_env_ids) > 0:
            self._reset_task(rest_env_ids)
        return

    def _reset_task(self, env_ids):
        n = len(env_ids)
        
        # Save joint positions and increment episode IDs only if resetting episodes
        if self._reset_episode_on_speed_change:
            # Save joint positions if collecting and episodes are ending
            if self._collect_joint_positions and len(env_ids) > 0 and self._total_episodes_collected < self._max_episodes_to_collect:
                self._save_joint_positions(env_ids)
        
        # Always change target speed/direction (task reset)
        tar_speed = (self._tar_speed_max - self._tar_speed_min) * torch.rand(n, device=self.device) + self._tar_speed_min
        change_steps = torch.randint(low=self._speed_change_steps_min, high=self._speed_change_steps_max,
                                     size=(n,), device=self.device, dtype=torch.int64)
        
        self._tar_speed[env_ids] = tar_speed
        self._speed_change_steps[env_ids] = self.progress_buf[env_ids] + change_steps
        
        rand_theta = (2 * np.pi * torch.rand(n, device=self.device) - np.pi)
        tar_dir = torch.stack([torch.cos(rand_theta), torch.sin(rand_theta)], dim=-1)
        self._tar_dir[env_ids] = tar_dir

        # Increment episode IDs and reset episode start times only if resetting episodes
        if self._reset_episode_on_speed_change:
            if isinstance(env_ids, torch.Tensor):
                env_ids_list = env_ids.detach().cpu().tolist()
            elif isinstance(env_ids, np.ndarray):
                env_ids_list = env_ids.tolist()
            elif isinstance(env_ids, list):
                env_ids_list = env_ids
            else:
                env_ids_list = [int(env_ids)]
            
            for env_id in env_ids_list:
                self._episode_id_per_env[env_id] += 1
                self._episode_start_time[env_id] = None  # Reset start time for next episode
            
        return
    
    def _compute_flip_task_obs(self, normal_task_obs, env_ids):
        flip_task_obs = normal_task_obs.clone()
        flip_task_obs[:, 1] = -flip_task_obs[:, 1]
        return flip_task_obs
    
    def _compute_task_obs(self, env_ids=None):
        if (env_ids is None):
            root_states = self._humanoid_root_states
            tar_speed = self._tar_speed
            tar_dir = self._tar_dir
        else:
            root_states = self._humanoid_root_states[env_ids]
            tar_speed = self._tar_speed[env_ids]
            tar_dir = self._tar_dir[env_ids]

        obs = compute_speed_observations(root_states, tar_speed, tar_dir)

        if self._add_input_noise:
            obs = torch.cat([obs, torch.randn((obs.shape[0], 16)).to(obs) * 0.1], dim=-1)

        return obs

    def _compute_reward(self, actions):
        root_pos = self._humanoid_root_states[..., 0:3]
        root_rot = self._humanoid_root_states[..., 3:7]
        
        # if False:
        if flags.test:
            root_pos = self._humanoid_root_states[..., 0:3]
            delta_root_pos = root_pos - self._prev_root_pos
            root_vel = delta_root_pos / self.dt
            tar_dir_speed = root_vel[..., 0]
            # print(self._tar_speed, tar_dir_speed)
        
        self.rew_buf[:] = self.reward_raw = compute_speed_reward(root_pos, self._prev_root_pos, root_rot,
                                                                 self._tar_speed, self._tar_dir, self.dt)
        self.reward_raw = self.reward_raw[:, None]

        # if True:
        if self.power_reward:
            power_all = torch.abs(torch.multiply(self.dof_force_tensor, self._dof_vel))
            power = power_all.sum(dim=-1)
            power_reward = -self.power_coefficient * power
            power_reward[self.progress_buf <= 3] = 0 # First 3 frame power reward should not be counted. since they could be dropped.

            self.rew_buf[:] += power_reward
            self.reward_raw = torch.cat([self.reward_raw, power_reward[:, None]], dim=-1)

        # if True:
        if self.power_usage_reward: 
            power_all = torch.abs(torch.multiply(self.dof_force_tensor, self._dof_vel))
            power_all = power_all.reshape(-1, 23, 3)
            left_power = power_all[:, self.left_indexes].reshape(self.num_envs, -1).sum(dim = -1)
            right_power = power_all[:, self.right_indexes].reshape(self.num_envs, -1).sum(dim = -1)
            self.power_acc[:, 0] += left_power
            self.power_acc[:, 1] += right_power
            power_usage_reward = self.power_acc/(self.progress_buf + 1)[:, None]
            # print((power_usage_reward[:, 0] - power_usage_reward[:, 1]).abs())
            power_usage_reward = - self.power_usage_coefficient * (power_usage_reward[:, 0] - power_usage_reward[:, 1]).abs()
            power_usage_reward[self.progress_buf <= 3] = 0 # First 3 frame power reward should not be counted. since they could be dropped. on the ground to balance.
            
            self.rew_buf[:] += power_usage_reward
            self.reward_raw = torch.cat([self.reward_raw, power_usage_reward[:, None]], dim=-1)
            

        return

    def _draw_task(self):
        self._update_marker()
        return
    
    def _reset_ref_state_init(self, env_ids):
        super()._reset_ref_state_init(env_ids)
        self.power_acc[env_ids] = 0
    
    def _sample_ref_state(self, env_ids):
        motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel, rb_pos, rb_rot, body_vel, body_ang_vel  = super()._sample_ref_state(env_ids)
        
        # ZL Hack: Forcing to always be facing the x-direction. 
        if not self._has_upright_start:
            heading_rot_inv = torch_utils.calc_heading_quat_inv(humanoid_amp.remove_base_rot(root_rot))
        else:
            heading_rot_inv = torch_utils.calc_heading_quat_inv(root_rot)
            
        
        
        heading_rot_inv_repeat = heading_rot_inv[:, None].repeat(1, len(self._body_names), 1)
        root_rot = quat_mul(heading_rot_inv, root_rot).clone()
        rb_pos = quat_apply(heading_rot_inv_repeat, rb_pos - root_pos[:, None, :]).clone() + root_pos[:, None, :]
        rb_rot = quat_mul(heading_rot_inv_repeat, rb_rot).clone()
        root_ang_vel = quat_apply(heading_rot_inv, root_ang_vel).clone()
        root_vel = quat_apply(heading_rot_inv, root_vel).clone()
        body_vel = quat_apply(heading_rot_inv_repeat, body_vel).clone()
        
        return motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel, rb_pos, rb_rot, body_vel, body_ang_vel 

    def _hack_output_motion_target(self):
        if (not hasattr(self, '_output_motion_target_speed')):
            self._output_motion_target_speed = []

        tar_speed = self._tar_speed[0].cpu().numpy()
        self._output_motion_target_speed.append(tar_speed)

        reset = self.reset_buf[0].cpu().numpy() == 1

        if (reset and len(self._output_motion_target_speed) > 1):
            output_data = np.array(self._output_motion_target_speed)
            np.save('output/record_tar_speed.npy', output_data)

            self._output_motion_target_speed = []

        return

    def _save_joint_positions(self, env_ids):
        """Save collected joint positions for specific envs without clearing others."""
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
        if self._total_episodes_collected >= self._max_episodes_to_collect:
            return

        save_dir = os.path.join("output", "joint_positions", "velocity")
        os.makedirs(save_dir, exist_ok=True)
        timestamp = int(time.time())

        for env_id in env_ids_list:
            # Stop if we've collected enough episodes
            if self._total_episodes_collected >= self._max_episodes_to_collect:
                print(f"Reached episode collection limit ({self._max_episodes_to_collect}). Stopping collection.")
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
            tar_speed_all = []
            tar_dir_all = []

            for frame_data in self._joint_positions_buffer[start_idx:]:
                rigid_body_pos_all.append(frame_data["rigid_body_pos"][env_id])
                rigid_body_rot_all.append(frame_data["rigid_body_rot"][env_id])
                root_pos_all.append(frame_data["root_pos"][env_id])
                root_rot_all.append(frame_data["root_rot"][env_id])
                root_vel_all.append(frame_data["root_vel"][env_id])
                root_ang_vel_all.append(frame_data["root_ang_vel"][env_id])
                dof_pos_all.append(frame_data["dof_pos"][env_id])
                dof_vel_all.append(frame_data["dof_vel"][env_id])
                tar_speed_all.append(frame_data["tar_speed"][env_id])
                tar_dir_all.append(frame_data["tar_dir"][env_id])

            # Stack to shape (T, ...)
            rigid_body_pos_stacked = np.stack(rigid_body_pos_all, axis=0)  # (T, 24, 3)
            rigid_body_rot_stacked = np.stack(rigid_body_rot_all, axis=0)  # (T, 24, 4)
            root_pos_stacked = np.stack(root_pos_all, axis=0)  # (T, 3)
            root_rot_stacked = np.stack(root_rot_all, axis=0)  # (T, 4)
            root_vel_stacked = np.stack(root_vel_all, axis=0)  # (T, 3)
            root_ang_vel_stacked = np.stack(root_ang_vel_all, axis=0)  # (T, 3)
            dof_pos_stacked = np.stack(dof_pos_all, axis=0)  # (T, num_dof)
            dof_vel_stacked = np.stack(dof_vel_all, axis=0)  # (T, num_dof)
            tar_speed_stacked = np.stack(tar_speed_all, axis=0)  # (T,)
            tar_dir_stacked = np.stack(tar_dir_all, axis=0)  # (T, 2)

            # Get episode ID
            episode_id = self._episode_id_per_env[env_id]
            
            # Determine episode status (timeout, fallen, or speed_change)
            # Check if episode ended due to termination (fallen) or timeout
            if hasattr(self, 'reset_buf') and env_id < len(self.reset_buf):
                if hasattr(self, '_terminate_buf') and env_id < len(self._terminate_buf):
                    episode_status = "fallen" if self._terminate_buf[env_id].cpu().item() else "timeout"
                else:
                    episode_status = "timeout"
            else:
                episode_status = "speed_change"  # Default for speed task resets
            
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
            # Target velocity info is constant for this env between speed-task resets,
            # so we store it once per trajectory (per episode for this env).
            tar_speed_np = float(self._tar_speed[env_id].detach().cpu().item()) if hasattr(self, "_tar_speed") else None
            tar_dir_np = self._tar_dir[env_id].detach().cpu().numpy() if hasattr(self, "_tar_dir") else None
            target_velocity_2d = None
            if tar_speed_np is not None and tar_dir_np is not None:
                target_velocity_2d = tar_dir_np * tar_speed_np

            trajectory_data = {
                "rigid_body_pos": rigid_body_pos_stacked,
                "rigid_body_rot": rigid_body_rot_stacked,
                "root_pos": root_pos_stacked,
                "root_rot": root_rot_stacked,
                "root_vel": root_vel_stacked,
                "root_ang_vel": root_ang_vel_stacked,
                "dof_pos": dof_pos_stacked,
                "dof_vel": dof_vel_stacked,
                # Target velocity info (per-trajectory summary)
                "tar_speed": tar_speed_np,                # scalar
                "tar_dir": tar_dir_np,                    # shape (2,)
                "target_velocity_2d": target_velocity_2d, # shape (2,), tar_dir * tar_speed
                # Per-frame target (for detecting target changes in visualization)
                "tar_speed_stacked": tar_speed_stacked,    # (T,)
                "tar_dir_stacked": tar_dir_stacked,       # (T, 2)
                "dt": self.dt,
                "num_envs": 1,
                "num_frames": num_frames,
                "total_time": elapsed_wall_time,  # Actual wall-clock elapsed time in seconds
                "fps": fps_measured,  # Measured FPS (num_frames / total_time)
                "total_time_sim": total_time_sim,  # Simulation time (num_frames * dt) for reference
                "fps_sim": fps_sim,  # Simulation FPS (1 / dt) for reference
                "env_id": env_id,
                "episode_id": episode_id,
                "episode_status": episode_status,  # "timeout", "fallen", or "speed_change"
                "total_episode_index": self._total_episodes_collected,
            }
            
            # Add trajectory to accumulation list
            self._all_trajectories.append(trajectory_data)
            
            # Increment total episodes collected
            self._total_episodes_collected += 1
            
            # Print progress every 10 episodes or at milestones
            if self._total_episodes_collected % 10 == 0 or self._total_episodes_collected == self._max_episodes_to_collect:
                print(f"[Progress] Collected {self._total_episodes_collected}/{self._max_episodes_to_collect} episodes (accumulated: {len(self._all_trajectories)})")
            else:
                print(f"Collected episode {self._total_episodes_collected}/{self._max_episodes_to_collect}: env {env_id}, episode {episode_id}, status: {episode_status} ({num_frames} frames)")
            
            # Advance start index for this env to mark data as saved
            self._joint_positions_start_idx[env_id] = len(self._joint_positions_buffer)

        # Save all trajectories if we've reached the limit
        if self._total_episodes_collected >= self._max_episodes_to_collect:
            if len(self._all_trajectories) > 0:
                print(f"\n[SAVE] Reached collection limit! Saving {len(self._all_trajectories)} trajectories to file...")
                self._save_all_trajectories(save_dir, timestamp)
            else:
                print(f"\n[WARNING] Reached collection limit ({self._total_episodes_collected}) but no trajectories accumulated!")
        else:
            # Print status periodically
            if len(self._all_trajectories) > 0 and len(self._all_trajectories) % 50 == 0:
                print(f"[Status] Currently accumulated {len(self._all_trajectories)} trajectories in memory (total collected: {self._total_episodes_collected}/{self._max_episodes_to_collect})")

        # Optional memory cleanup: drop frames that are no longer needed by any env
        min_start = min(self._joint_positions_start_idx)
        if min_start > 0:
            # Remove leading frames and shift start indices
            self._joint_positions_buffer = self._joint_positions_buffer[min_start:]
            self._joint_positions_start_idx = [idx - min_start for idx in self._joint_positions_start_idx]

        return

    def _save_all_trajectories(self, save_dir, timestamp):
        """Save all accumulated trajectories in a single file."""
        if len(self._all_trajectories) == 0:
            print("[WARNING] _save_all_trajectories called but no trajectories to save!")
            return
        
        # Create a single file with all trajectories
        save_path = os.path.join(save_dir, f"velocity_{timestamp}.pkl")
        print(f"[SAVE] Starting save of {len(self._all_trajectories)} trajectories to: {save_path}")
        
        # Aggregate statistics
        total_trajectories = len(self._all_trajectories)
        total_frames = sum(traj["num_frames"] for traj in self._all_trajectories)
        total_wall_time = sum(traj["total_time"] for traj in self._all_trajectories)
        
        # Count by status
        status_counts = {}
        for traj in self._all_trajectories:
            status = traj.get("episode_status", "unknown")
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # Create summary dictionary
        metadata = {
            "total_trajectories": total_trajectories,
            "total_frames": total_frames,
            "total_wall_time": total_wall_time,
            "avg_frames_per_trajectory": total_frames / total_trajectories if total_trajectories > 0 else 0,
            "avg_wall_time_per_trajectory": total_wall_time / total_trajectories if total_trajectories > 0 else 0,
            "status_counts": status_counts,
            "timestamp": timestamp,
        }
        
        # Save all trajectories and metadata
        save_data = {
            "trajectories": self._all_trajectories,
            "metadata": metadata,
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"[SAVE] Successfully saved {total_trajectories} trajectories to: {save_path}")
        print(f"[SAVE] Summary: {total_frames} total frames, {total_wall_time:.2f}s total time")
        print(f"[SAVE] Status breakdown: {status_counts}")
        
        return

class HumanoidVelocityZ(HumanoidVelocity):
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

#####################################################################
###=========================jit functions=========================###
#####################################################################

@torch.jit.script
def compute_speed_observations(root_states, tar_speed, tar_dir):
    # type: (Tensor, Tensor, Tensor) -> Tensor
    root_rot = root_states[:, 3:7]

    tar_dir3d = torch.zeros_like(root_states[..., 0:3])
    tar_dir3d[..., 0:2] = tar_dir

    heading_rot = torch_utils.calc_heading_quat_inv(root_rot)
    local_tar_dir = torch_utils.my_quat_rotate(heading_rot, tar_dir3d)
    local_tar_dir = local_tar_dir[..., 0:2]
    tar_speed = tar_speed.unsqueeze(-1)

    return torch.cat([local_tar_dir, tar_speed], dim=-1)

@torch.jit.script
def compute_speed_reward(root_pos, prev_root_pos, root_rot, tar_speed, tar_dir, dt):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, float) -> Tensor
    vel_err_scale = 0.25

    delta_root_pos = root_pos - prev_root_pos
    root_vel = delta_root_pos / dt
    root_vel_2d = root_vel[..., 0:2]

    tar_vel = tar_dir * tar_speed.unsqueeze(-1)
    vel_err = tar_vel - root_vel_2d
    vel_err_mag = torch.sum(vel_err * vel_err, dim=-1)
    vel_reward = torch.exp(-vel_err_scale * vel_err_mag)

    heading_rot = torch_utils.calc_heading_quat(root_rot)
    forward_dir = torch.zeros_like(root_pos)
    forward_dir[..., 0] = 1.0
    heading_dir = torch_utils.my_quat_rotate(heading_rot, forward_dir)[..., 0:2]
    heading_dot_tar = torch.sum(heading_dir * tar_dir, dim=-1)

    orientation_reward = (heading_dot_tar + 1.0) * 0.5
    orientation_error = 1.0 - orientation_reward
    alpha = orientation_error / (orientation_error + 0.05)

    return (1.0 - alpha) * vel_reward + alpha * orientation_reward