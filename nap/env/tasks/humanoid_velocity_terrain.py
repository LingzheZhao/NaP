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
from typing import Tuple
from torch import Tensor

import env.tasks.humanoid_amp_task as humanoid_amp_task
from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *
from env.tasks.humanoid_amp import remove_base_rot
from nap.utils.flags import flags
from utils import torch_utils
from nap.env.tasks.humanoid import compute_humanoid_observations_smpl_max, ENABLE_MAX_COORD_OBS
from nap.env.tasks.humanoid_reach_terrain import Terrain

TAR_ACTOR_ID = 1

class HumanoidVelocityTerrain(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        # Speed control parameters (from HumanoidVelocity)
        self._tar_speed_min = cfg["env"]["tarSpeedMin"]
        self._tar_speed_max = cfg["env"]["tarSpeedMax"]
        self._speed_change_steps_min = cfg["env"]["speedChangeStepsMin"]
        self._speed_change_steps_max = cfg["env"]["speedChangeStepsMax"]
        self._add_input_noise = cfg["env"].get("addInputNoise", False)

        # When True: speed change triggers save + episode ID increment (episode "ends" for collection).
        # When False: speed changes but episode continues (no save, no ID increment).
        self._reset_episode_on_speed_change = cfg["env"].get("resetEpisodeOnSpeedChange", False)
        
        # Terrain parameters (from HumanoidTrajTerrain)
        self.velocity_map = cfg["env"].get("velocity_map", False)
        self.device_type = cfg.get("device_type", "cuda")
        self.device_id = cfg.get("device_id", 0)
        self.device = "cpu"
        if self.device_type == "cuda" or self.device_type == "GPU":
            self.device = "cuda" + ":" + str(self.device_id)
        
        self.real_mesh = False
        self.load_humanoid_configs(cfg)
        self.load_smpl_configs(cfg)
        self.cfg = cfg
        self.num_envs = cfg["env"]["num_envs"]
        self.headless = cfg["headless"]
        self.sensor_extent = cfg["env"].get("sensor_extent", 2)
        self.sensor_res = cfg["env"].get("sensor_res", 32)
        self.power_reward = cfg["env"].get("power_reward", False)
        self.power_coefficient = cfg["env"].get("power_coefficient", 0.0005)
        self.fuzzy_target = cfg["env"].get("fuzzy_target", False)
        self._fail_dist = cfg["env"].get("fail_dist", 7.0)

        # Initialize terrain height points
        self.square_height_points = self.init_square_height_points()
        self.terrain_obs_type = self.cfg['env'].get("terrain_obs_type", "square")
        self.terrain_obs = self.cfg['env'].get("terrain_obs", False)
        self.terrain_obs_root = self.cfg['env'].get("terrain_obs_root", "pelvis")
        
        if self.terrain_obs_type == "fov":
            self.height_points = self.init_fov_height_points()
        elif self.terrain_obs_type == "square_fov":
            self.height_points = self.init_square_fov_height_points()
        elif self.terrain_obs_type == "square":
            self.height_points = self.square_height_points
            
        self.root_points = self.init_root_points()
        self.center_height_points = self.init_center_height_points()
        self.height_meas_scale = 5

        self.show_sensors = self.cfg['env'].get("show_sensors", False)
        if (not self.headless) and self.show_sensors:
            self._sensor_handles = [[] for _ in range(self.num_envs)]

        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)
        
        # Speed control state
        self._speed_change_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.int64)
        self._prev_root_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
        self._tar_speed = torch.ones([self.num_envs], device=self.device, dtype=torch.float)
        
        # Target direction (2D unit vector in world frame)
        self._tar_dir = torch.zeros([self.num_envs, 2], device=self.device, dtype=torch.float)
        self._tar_dir[:, 0] = 1.0

        # Reward tracking
        self.power_usage_reward = cfg["env"].get("power_usage_reward", False)
        reward_raw_num = 1
        if self.power_usage_reward:
            reward_raw_num += 1
        if self.power_reward:
            reward_raw_num += 1
        
        self.reward_raw = torch.zeros((self.num_envs, reward_raw_num)).to(self.device)
        self.power_usage_coefficient = cfg["env"].get("power_usage_coefficient", 0.0025)
        self.power_acc = torch.zeros((self.num_envs, 2)).to(self.device)
        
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
            if self.show_sensors:
                self._build_sensor_state_tensors()
            self._build_marker_state_tensors()

        return

    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            obs_size = 3  # Speed task observation (local_x, local_y, speed)

            if self._add_input_noise:
                obs_size += 16
                
            if self.terrain_obs:
                if self.velocity_map:
                    obs_size += self.num_height_points * 3
                else:
                    obs_size += self.num_height_points
                    
        return obs_size
    
    def get_task_obs_size_detail(self):
        from collections import OrderedDict
        task_obs_detail = OrderedDict()
        
        if (self._enable_task_obs):
            obs_size = 3  # Speed observations (local_x, local_y, speed)

            if self._add_input_noise:
                obs_size += 16
            task_obs_detail['traj'] = obs_size

        if self.terrain_obs:
            # Network builder expects 'heightmap' key specifically
            if self.velocity_map:
                task_obs_detail['heightmap'] = self.num_height_points * 3
            else:
                task_obs_detail['heightmap'] = self.num_height_points

        return task_obs_detail

    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        self._prev_root_pos[:] = self._humanoid_root_states[..., 0:3]
        return

    def post_physics_step(self):
        super().post_physics_step()
        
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
            if self.show_sensors:
                self._load_sensor_asset()
                self._build_sensor(env_id, env_ptr)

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
    
    def _build_sensor(self, env_id, env_ptr):
        from nap.utils.draw_utils import agt_color
        default_pose = gymapi.Transform()

        for i in range(self.num_height_points):
            marker_handle = self.gym.create_actor(env_ptr, self._sensor_asset,
                                                  default_pose, "marker",
                                                  self.num_envs + 1, 0, 0)
            self.gym.set_rigid_body_color(env_ptr, marker_handle, 0,
                                          gymapi.MESH_VISUAL,
                                          gymapi.Vec3(*agt_color(env_id)))
            self._sensor_handles[env_id].append(marker_handle)
        return

    def _build_sensor_state_tensors(self):
        num_actors = self._root_states.shape[0] // self.num_envs
        self._sensor_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])[..., 11:(11 + self.num_height_points), :]
        self._sensor_pos = self._sensor_states[..., :3]
        self._sensor_actor_ids = self._humanoid_actor_ids.unsqueeze(-1) + to_torch(self._sensor_handles, dtype=torch.int32, device=self.device)
        self._sensor_actor_ids = self._sensor_actor_ids.flatten()
        return

    def _load_sensor_asset(self):
        asset_root = "nap/data/assets/mjcf/"
        asset_file = "sensor_marker.urdf"

        asset_options = gymapi.AssetOptions()
        asset_options.angular_damping = 0.01
        asset_options.linear_damping = 0.01
        asset_options.max_angular_velocity = 100.0
        asset_options.density = 1.0
        asset_options.fix_base_link = True
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE

        self._sensor_asset = self.gym.load_asset(self.sim, asset_root,
                                                 asset_file, asset_options)
        return

    def _update_task(self):
        reset_task_mask = self.progress_buf >= self._speed_change_steps
        rest_env_ids = reset_task_mask.nonzero(as_tuple=False).flatten()
        
        if len(rest_env_ids) > 0:
            self._reset_task(rest_env_ids)
        return

    def _reset_task(self, env_ids):
        n = len(env_ids)
        env_ids_tensor = env_ids if isinstance(env_ids, torch.Tensor) else torch.tensor(env_ids, device=self.device, dtype=torch.long)
        # Called from base after env reset -> progress_buf[env_ids] is 0 (episode end: timeout/fall)
        from_episode_end = (self.progress_buf[env_ids_tensor] == 0).all().item()
        do_save = (from_episode_end or self._reset_episode_on_speed_change) and self._collect_joint_positions and len(env_ids) > 0 and self._total_episodes_collected < self._max_episodes_to_collect
        if do_save:
            self._save_joint_positions(env_ids)
        
        tar_speed = (self._tar_speed_max - self._tar_speed_min) * torch.rand(n, device=self.device) + self._tar_speed_min
        change_steps = torch.randint(low=self._speed_change_steps_min, high=self._speed_change_steps_max,
                                     size=(n,), device=self.device, dtype=torch.int64)
        
        self._tar_speed[env_ids] = tar_speed
        self._speed_change_steps[env_ids] = self.progress_buf[env_ids] + change_steps
        
        rand_theta = (2 * np.pi * torch.rand(n, device=self.device) - np.pi)
        tar_dir = torch.stack([torch.cos(rand_theta), torch.sin(rand_theta)], dim=-1)
        self._tar_dir[env_ids] = tar_dir

        # Increment episode IDs and reset episode start times when episode ended (timeout/fall) or when speed change counts as episode end
        if from_episode_end or self._reset_episode_on_speed_change:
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
        B, D = normal_task_obs.shape
        flip_task_obs = normal_task_obs.clone()
        flip_task_obs[:, 1] = -flip_task_obs[:, 1]
        return flip_task_obs
    
    def _compute_humanoid_obs(self, env_ids=None):
        if (ENABLE_MAX_COORD_OBS):
            if (env_ids is None):
                body_pos = self._rigid_body_pos.clone()
                body_rot = self._rigid_body_rot
                body_vel = self._rigid_body_vel
                body_ang_vel = self._rigid_body_ang_vel
            else:
                body_pos = self._rigid_body_pos[env_ids]
                body_rot = self._rigid_body_rot[env_ids]
                body_vel = self._rigid_body_vel[env_ids]
                body_ang_vel = self._rigid_body_ang_vel[env_ids]
                
            if self.humanoid_type in ["smpl", "smplh", "smplx"]:
                if (env_ids is None):
                    smpl_params = self.humanoid_shapes
                    limb_weights = self.humanoid_limb_and_weights
                else:
                    smpl_params = self.humanoid_shapes[env_ids]
                    limb_weights = self.humanoid_limb_and_weights[env_ids]

                if self._root_height_obs:
                    center_height = self.get_center_heights(torch.cat([body_pos[:, 0], body_rot[:, 0]], dim=-1), env_ids=env_ids).mean(dim=-1, keepdim=True)
                    body_pos[:, :, 2] = body_pos[:, :, 2] - center_height

                obs = compute_humanoid_observations_smpl_max(body_pos, body_rot, body_vel, body_ang_vel, smpl_params, limb_weights, self._local_root_obs, self._root_height_obs, self._has_upright_start, self._has_shape_obs, self._has_limb_weight_obs)
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError("Only MAX_COORD_OBS supported for terrain tasks")
        
        return obs
    
    def _compute_task_obs(self, env_ids=None):
        if (env_ids is None):
            root_states = self._humanoid_root_states
            tar_speed = self._tar_speed
            tar_dir = self._tar_dir
        else:
            root_states = self._humanoid_root_states[env_ids]
            tar_speed = self._tar_speed[env_ids]
            tar_dir = self._tar_dir[env_ids]

        num_envs = self.num_envs if env_ids is None else len(env_ids)

        obs = compute_speed_observations(root_states, tar_speed, tar_dir)

        if self._add_input_noise:
            obs = torch.cat([obs, torch.randn((obs.shape[0], 16)).to(obs) * 0.1], dim=-1)
        
        # Terrain observations
        if self.terrain_obs:
            if self.terrain_obs_root == "head":
                head_pose = self.get_head_pose(env_ids=env_ids)
                self.measured_heights = self.get_heights(root_states=head_pose, env_ids=env_ids)
            else:
                self.measured_heights = self.get_heights(root_states=root_states, env_ids=env_ids)

            if self.cfg['env'].get("use_center_height", False):
                center_heights = self.get_center_heights(root_states=root_states, env_ids=env_ids)
                center_heights = center_heights.mean(dim=-1, keepdim=True)

                if self.velocity_map:
                    measured_heights = self.measured_heights.view(num_envs, -1, 3)
                    measured_heights[..., 0] = center_heights - measured_heights[..., 0]
                    heights = measured_heights.view(num_envs, -1)
                else:
                    heights = center_heights - self.measured_heights
                heights = torch.clip(heights, -3, 3.) * self.height_meas_scale
            else:
                heights = torch.clip(root_states[:, 2:3] - self.measured_heights, -3, 3.) * self.height_meas_scale

            obs = torch.cat([obs, heights], dim=1)

        return obs
    
    def get_head_pose(self, env_ids=None):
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

    def _compute_reward(self, actions):
        root_pos = self._humanoid_root_states[..., 0:3]
        root_rot = self._humanoid_root_states[..., 3:7]
        
        self.rew_buf[:] = self.reward_raw = compute_speed_reward(root_pos, self._prev_root_pos, root_rot,
                                                                 self._tar_speed, self._tar_dir, self.dt)
        self.reward_raw = self.reward_raw[:, None]

        if self.power_reward:
            power_all = torch.abs(torch.multiply(self.dof_force_tensor, self._dof_vel))
            power = power_all.sum(dim=-1)
            power_reward = -self.power_coefficient * power
            power_reward[self.progress_buf <= 3] = 0

            self.rew_buf[:] += power_reward
            self.reward_raw = torch.cat([self.reward_raw, power_reward[:, None]], dim=-1)

        if self.power_usage_reward: 
            power_all = torch.abs(torch.multiply(self.dof_force_tensor, self._dof_vel))
            power_all = power_all.reshape(-1, 23, 3)
            left_power = power_all[:, self.left_indexes].reshape(self.num_envs, -1).sum(dim=-1)
            right_power = power_all[:, self.right_indexes].reshape(self.num_envs, -1).sum(dim=-1)
            self.power_acc[:, 0] += left_power
            self.power_acc[:, 1] += right_power
            power_usage_reward = self.power_acc / (self.progress_buf + 1)[:, None]
            power_usage_reward = -self.power_usage_coefficient * (power_usage_reward[:, 0] - power_usage_reward[:, 1]).abs()
            power_usage_reward[self.progress_buf <= 3] = 0
            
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
        motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel, rb_pos, rb_rot, body_vel, body_ang_vel = super()._sample_ref_state(env_ids)
        
        num_envs = env_ids.shape[0]
        
        # Sample valid locations on terrain
        new_root_xy = self.terrain.sample_valid_locations(self.num_envs, env_ids)
        
        if flags.fixed:
            new_root_xy[:, 0], new_root_xy[:, 1] = 84 + env_ids * 3, 143
        
        diff_xy = new_root_xy - root_pos[:, 0:2]
        root_pos[:, 0:2] = new_root_xy
        
        root_states = torch.cat([root_pos, root_rot], dim=1)
        center_height = self.get_center_heights(root_states, env_ids=env_ids).mean(dim=-1)
        
        if self.big_ankle:
            center_height += 0.05
            
        root_pos[:, 2] += center_height
        rb_pos[..., 0:2] += diff_xy[:, None, :]
        rb_pos[..., 2] += center_height[:, None]
        
        # Force facing forward (X-direction) like in HumanoidVelocity
        if not self._has_upright_start:
            heading_rot_inv = torch_utils.calc_heading_quat_inv(remove_base_rot(root_rot))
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

    def _compute_reset(self):
        root_states = self._humanoid_root_states
        center_height = self.get_center_heights(root_states, env_ids=None).mean(dim=-1, keepdim=True)

        # Simplified reset - no trajectory following, just collision detection
        self.reset_buf[:], self._terminate_buf[:] = compute_humanoid_reset_speed(
            self.reset_buf, self.progress_buf, self._contact_forces,
            self._contact_body_ids, center_height, self._rigid_body_pos,
            self.max_episode_length, self._enable_early_termination, 
            self._termination_heights, flags.no_collision_check)
        return
    
    def update_curriculum(self, mean_reward):
        """Update curriculum level based on mean reward. Call this from training loop.
        
        Curriculum progression:
        - mean_reward < 150: terrain difficulty 0 and 1 only
        - mean_reward >= 150: all terrain difficulties unlocked
        
        Args:
            mean_reward: Current mean reward across all environments
        """
        if hasattr(self, 'terrain') and hasattr(self.terrain, 'update_curriculum_level'):
            self.terrain.update_curriculum_level(mean_reward)
        return

    # Terrain helper functions (from HumanoidTrajTerrain)
    def init_center_height_points(self):
        y = torch.tensor(np.linspace(-0.2, 0.2, 3), device=self.device, requires_grad=False)
        x = torch.tensor(np.linspace(-0.1, 0.1, 3), device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')

        self.num_center_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_center_height_points, 3,
                             device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def init_square_height_points(self):
        y = torch.tensor(np.linspace(-self.sensor_extent, self.sensor_extent, self.sensor_res),
                         device=self.device, requires_grad=False)
        x = torch.tensor(np.linspace(-self.sensor_extent, self.sensor_extent, self.sensor_res),
                         device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3,
                             device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def init_square_fov_height_points(self):
        y = torch.tensor(np.linspace(-1, 1, 20), device=self.device, requires_grad=False)
        x = torch.tensor(np.linspace(-0.02, 1.98, 20), device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3,
                             device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def init_root_points(self):
        y = torch.tensor(np.linspace(-0.5, 0.5, 20), device=self.device, requires_grad=False)
        x = torch.tensor(np.linspace(-0.25, 0.25, 10), device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')

        self.num_root_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_root_points, 3,
                             device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def init_fov_height_points(self):
        rs = np.exp(np.arange(0.2, 2, 0.1)) - 0.9
        rs = rs / rs.max() * 2

        max_angle = 110
        phi = np.exp(np.linspace(0.1, 1.5, 12)) - 1
        phi = phi / phi.max() * max_angle
        phi = np.concatenate([-phi[::-1], [0], phi]) * np.pi / 180
        xs, ys = [], []
        for r in rs:
            xs.append(r * np.cos(phi))
            ys.append(r * np.sin(phi))

        xs, ys = np.concatenate(xs), np.concatenate(ys)
        xs, ys = torch.from_numpy(xs).to(self.device), torch.from_numpy(ys).to(self.device)

        self.num_height_points = xs.shape[0]
        points = torch.zeros(self.num_envs, self.num_height_points, 3,
                             device=self.device, requires_grad=False)
        points[:, :, 0] = xs
        points[:, :, 1] = ys
        return points

    def get_center_heights(self, root_states, env_ids=None):
        base_quat = root_states[:, 3:7]
        if self.cfg["env"]["terrain"]["terrainType"] == 'plane':
            return torch.zeros(self.num_envs, self.num_center_height_points,
                               device=self.device, requires_grad=False)
        elif self.cfg["env"]["terrain"]["terrainType"] == 'none':
            raise NameError("Can't measure height with terrain type 'none'")

        if self.humanoid_type in ["smpl", "smplh", "smplx"] and not self._has_upright_start:
            base_quat = remove_base_rot(base_quat)

        if env_ids is None:
            points = quat_apply_yaw(
                base_quat.repeat(1, self.num_center_height_points,),
                self.center_height_points) + (root_states[:, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(
                base_quat.repeat(1, self.num_center_height_points,),
                self.center_height_points[env_ids]) + (
                    root_states[:, :3]).unsqueeze(1)

        heights = self.terrain.sample_height_points(points.clone(), env_ids=env_ids)
        num_envs = self.num_envs if env_ids is None else len(env_ids)

        return heights.view(num_envs, -1)

    def get_heights(self, root_states, env_ids=None):
        base_quat = root_states[:, 3:7]
        if self.cfg["env"]["terrain"]["terrainType"] == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points,
                               device=self.device, requires_grad=False)
        elif self.cfg["env"]["terrain"]["terrainType"] == 'none':
            raise NameError("Can't measure height with terrain type 'none'")

        if self.humanoid_type in ["smpl", "smplh", "smplx"] and not self._has_upright_start:
            base_quat = remove_base_rot(base_quat)

        heading_rot = torch_utils.calc_heading_quat(base_quat)

        if env_ids is None:
            points = quat_apply(
                heading_rot.repeat(1, self.num_height_points).reshape(-1, 4),
                self.height_points) + (root_states[:, :3]).unsqueeze(1)
        else:
            points = quat_apply(
                heading_rot.repeat(1, self.num_height_points).reshape(-1, 4),
                self.height_points[env_ids]) + (
                    root_states[:, :3]).unsqueeze(1)

        if self.velocity_map:
            root_states_all = self._humanoid_root_states
        else:
            root_states_all = None

        heights = self.terrain.sample_height_points(
            points.clone(),
            root_states=root_states_all,
            root_points=None,
            env_ids=env_ids,
        )
        num_envs = self.num_envs if env_ids is None else len(env_ids)

        return heights.view(num_envs, -1)

    def _create_ground_plane(self):
        if self.real_mesh:
            self.create_mesh_ground()
        else:
            self.create_training_ground()

    def create_training_ground(self):
        if self.cfg["env"].get("small_terrain", False):
            self.cfg["env"]["terrain"]['mapLength'] = 8
            self.cfg["env"]["terrain"]['mapWidth'] = 8

        # Pass curriculum training settings to Terrain
        terrain_cfg = self.cfg["env"]["terrain"].copy()
        terrain_cfg["curriculum_training"] = self.cfg["env"].get("curriculum_training", False)
        terrain_cfg["curriculum_thresholds"] = self.cfg["env"].get("curriculum_thresholds", [50, 150])
        
        self.terrain = Terrain(terrain_cfg,
                               num_robots=self.num_envs,
                               device=self.device)

        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]
        tm_params.transform.p.x = 0
        tm_params.transform.p.y = 0
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg["env"]["terrain"]["staticFriction"]
        tm_params.dynamic_friction = self.cfg["env"]["terrain"]["dynamicFriction"]
        tm_params.restitution = self.cfg["env"]["terrain"]["restitution"]
        self.gym.add_triangle_mesh(self.sim,
                                   self.terrain.vertices.flatten(order='C'),
                                   self.terrain.triangles.flatten(order='C'),
                                   tm_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(
            self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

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

        save_dir = os.path.join("output", "joint_positions", "velocity_terrain")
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
                # Per-frame target (copied so stacked arrays reflect changes during episode)
                tar_speed_all.append(float(np.asarray(frame_data["tar_speed"][env_id]).item()))
                tar_dir_all.append(np.asarray(frame_data["tar_dir"][env_id], dtype=np.float64).copy())

            # Stack to shape (T, ...)
            rigid_body_pos_stacked = np.stack(rigid_body_pos_all, axis=0)  # (T, 24, 3)
            rigid_body_rot_stacked = np.stack(rigid_body_rot_all, axis=0)  # (T, 24, 4)
            root_pos_stacked = np.stack(root_pos_all, axis=0)  # (T, 3)
            root_rot_stacked = np.stack(root_rot_all, axis=0)  # (T, 4)
            root_vel_stacked = np.stack(root_vel_all, axis=0)  # (T, 3)
            root_ang_vel_stacked = np.stack(root_ang_vel_all, axis=0)  # (T, 3)
            dof_pos_stacked = np.stack(dof_pos_all, axis=0)  # (T, num_dof)
            dof_vel_stacked = np.stack(dof_vel_all, axis=0)  # (T, num_dof)
            tar_speed_stacked = np.array(tar_speed_all, dtype=np.float64)  # (T,) per-frame target speed
            tar_dir_stacked = np.stack(tar_dir_all, axis=0)  # (T, 2) per-frame target direction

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
            # Per-frame target: tar_speed_stacked (T,) and tar_dir_stacked (T, 2) are saved for every frame
            # and change when the target speed/direction changes during the episode (before timeout).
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
                # Target velocity: scalar = last frame only (backward compat); stacked = every frame
                "tar_speed": tar_speed_np,                # scalar (last frame)
                "tar_dir": tar_dir_np,                    # (2,) last frame
                "target_velocity_2d": target_velocity_2d, # (2,), tar_dir * tar_speed
                # Per-frame target speed and direction (vary when target changes during episode)
                "tar_speed_stacked": tar_speed_stacked,    # (T,) one value per frame
                "tar_dir_stacked": tar_dir_stacked,       # (T, 2) one vector per frame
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
        save_path = os.path.join(save_dir, f"velocity_terrain_{timestamp}.pkl")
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
        summary = {
            "total_trajectories": total_trajectories,
            "total_frames": total_frames,
            "total_wall_time": total_wall_time,
            "avg_frames_per_trajectory": total_frames / total_trajectories if total_trajectories > 0 else 0,
            "avg_wall_time_per_trajectory": total_wall_time / total_trajectories if total_trajectories > 0 else 0,
            "status_counts": status_counts,
            "timestamp": timestamp,
        }
        
        # Save all trajectories and summary
        save_data = {
            "trajectories": self._all_trajectories,
            "metadata": summary,
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"[SAVE] Successfully saved {total_trajectories} trajectories to: {save_path}")
        print(f"[SAVE] Summary: {total_frames} total frames, {total_wall_time:.2f}s total time")
        print(f"[SAVE] Status breakdown: {status_counts}")
        
        return


class HumanoidVelocityTerrainZ(HumanoidVelocityTerrain):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(cfg=cfg, sim_params=sim_params, physics_engine=physics_engine, 
                        device_type=device_type, device_id=device_id, headless=headless)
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

@torch.jit.script
def quat_apply_yaw(quat, vec):
    quat_yaw = quat.clone().view(-1, 4)
    quat_yaw[:, :2] = 0.
    quat_yaw = normalize(quat_yaw)
    return quat_apply(quat_yaw, vec)

@torch.jit.script
def compute_humanoid_reset_speed(reset_buf, progress_buf, contact_buf,
                           contact_body_ids, center_height, rigid_body_pos,
                           max_episode_length, enable_early_termination, 
                           termination_heights, disableCollision):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, bool, Tensor, bool) -> Tuple[Tensor, Tensor]
    terminated = torch.zeros_like(reset_buf)

    if (enable_early_termination):
        masked_contact_buf = contact_buf.clone()
        masked_contact_buf[:, contact_body_ids, :] = 0
        force_threshold = 50
        body_contact_force = torch.sqrt(torch.square(torch.abs(masked_contact_buf.sum(dim=-2))).sum(dim=-1)) > force_threshold

        has_fallen = body_contact_force
        has_fallen *= (progress_buf > 1)

        if disableCollision:
            has_fallen[:] = False

        terminated = torch.where(has_fallen, torch.ones_like(reset_buf), terminated)

    reset = torch.where(progress_buf >= max_episode_length - 1, torch.ones_like(reset_buf), terminated)

    return reset, terminated