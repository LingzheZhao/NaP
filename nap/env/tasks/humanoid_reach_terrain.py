# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from shutil import ExecError
import torch
from torch import Tensor
import numpy as np
import os
import time

import env.tasks.humanoid_amp_task as humanoid_amp_task
from isaacgym import gymapi
from isaacgym.torch_utils import *
from env.tasks.humanoid_amp import remove_base_rot
from nap.utils.flags import flags
from utils import torch_utils
from isaacgym import gymtorch
import joblib
from tqdm import tqdm
from typing import OrderedDict, Tuple, Optional
from nap.env.tasks.humanoid import compute_humanoid_observations_smpl_max, compute_humanoid_observations_smpl, ENABLE_MAX_COORD_OBS

HACK_MOTION_SYNC = False

class HumanoidReachTerrain(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id,
                 headless):
        self._fail_dist = cfg["env"].get("fail_dist", 7.0)
        ## ZL Hack to get the height map to load.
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
        self.orientation_reward = cfg["env"].get("orientation_reward", False)
        self.orientation_reward_weight = cfg["env"].get("orientation_reward_weight", 1.0)
        self.stability_reward = cfg["env"].get("stability_reward", False)
        self.stability_reward_weight = cfg["env"].get("stabilityRewardWeight", 1.0)
        self.fuzzy_target = cfg["env"].get("fuzzy_target", False)

        self._tar_change_steps_min = cfg["env"].get("tarChangeStepsMin", 100)
        self._tar_change_steps_max = cfg["env"].get("tarChangeStepsMax", 200)
        self._tar_dist_max_original = cfg["env"].get("tarDistMax", 1.0)  # Store original for curriculum
        self._curriculum_training = cfg["env"].get("curriculum_training", True)
        self._tar_dist_max = 1.0 if self._curriculum_training else self._tar_dist_max_original
        self._tar_height_min = cfg["env"].get("tarHeightMin", 0.5)
        self._tar_height_max = cfg["env"].get("tarHeightMax", 1.5)
        self.power_reward_weight = cfg["env"].get("powerRewardWeight", 0.5)
        self._use_success_sparse_reward = cfg["env"].get("useSuccessSparseReward", False)
        self._success_threshold = cfg["env"].get("successThreshold", 0.3)
        self._sparse_success_offset = 0.0 if cfg.get("test", False) else cfg["env"].get("sparseSuccessOffset", 0.0)
        self._success_duration = cfg["env"].get("successDuration", 0.1)
        self.sparse_reward_weight = cfg["env"].get("sparseRewardWeight", 1.0)
        
        # Text label conditioning
        self._use_text_label = cfg["env"].get("useTextLabel", False)
        self._text_label_value = cfg["env"].get("textLabelValue", 0.0)  # 0 or 1
        
        # For sparse reward: velocity thresholds for "standing still"
        self._sparse_vel_threshold = cfg["env"].get("sparseVelThreshold", 0.1)  # m/s
        self._sparse_ang_vel_threshold = cfg["env"].get("sparseAngVelThreshold", 0.1)  # rad/s
        self._sparse_reward_value = cfg["env"].get("sparseRewardValue", 10.0)  # High reward when criteria met
        self._sparse_only_xy_plane = cfg["env"].get("sparseOnlyXYPlane", False)
        self._use_success_reset = cfg["env"].get("useSuccessReset", False)

        self.square_height_points = self.init_square_height_points()
        self.terrain_obs_type = self.cfg['env'].get("terrain_obs_type","square")
        self.terrain_obs = self.cfg['env'].get("terrain_obs", False)
        self.terrain_obs_root = self.cfg['env'].get("terrain_obs_root", "pelvis")
        if self.terrain_obs_type == "fov":
            self.height_points = self.init_fov_height_points()
        elif self.terrain_obs_type == "square_fov":
            self.height_points = self.init_square_fov_height_points()
        elif self.terrain_obs_type == "square":
            self.height_points = self.square_height_points
        
        self.center_height_points = self.init_center_height_points()
        self.height_meas_scale = 5

        self.show_sensors = self.cfg['env'].get("show_sensors", False)
        if (not self.headless) and self.show_sensors:
            self._sensor_handles = [[] for _ in range(self.num_envs)]
        
        self.draw_goal_line = self.cfg['env'].get("draw_goal_line", False)
        
        # Goal marker color (RGB values from 0.0 to 1.0)
        # self.goal_marker_color = self.cfg['env'].get("goal_marker_color", [0.0 /255, 204.0 /255, 204.0 /255])  # 
        self.goal_marker_color = self.cfg['env'].get("goal_marker_color", [0.0 /255, 177.0 /255, 44.0 /255])  # light blue
        # self.goal_marker_color = self.cfg['env'].get("goal_marker_color", [1.0, 0.0, 0.0])  # Default: red
        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)

        self.reward_raw = torch.zeros((self.num_envs, 5)).to(self.device)

        self._tar_change_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.int64)
        self._tar_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
        self._success_timer = torch.zeros([self.num_envs], device=self.device, dtype=torch.float)
        self._sparse_success_timer = torch.zeros([self.num_envs], device=self.device, dtype=torch.float)
        self._sparse_reward_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.float)
        
        # Text label buffer - initialized with the configured value for all environments
        if self._use_text_label:
            self._text_label_buf = torch.ones([self.num_envs, 1], device=self.device, dtype=torch.float) * self._text_label_value
        # Track which environments succeeded (set in _compute_reset, used in _reset_task)
        self._success_reset_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        self._fallen_buf = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        reach_body_name = cfg["env"].get("reachBodyName", "Head")
        self._reach_body_name = reach_body_name
        self._reach_body_id = self._build_reach_body_id_tensor(self.envs[0], self.humanoid_handles[0], reach_body_name)
        # If we are tracking the wrist, dynamically fall back to pelvis when the
        # target is far (>= 1m) so the agent walks toward the goal before using
        # the wrist for fine positioning.
        self._dynamic_reach_body = reach_body_name.lower() == "hand"
        if self._dynamic_reach_body:
            self._pelvis_body_id = self._build_reach_body_id_tensor(self.envs[0], self.humanoid_handles[0], "Pelvis")
        self.dist_curriculum_thresholds = cfg["env"].get("dist_curriculum_thresholds", [50, 75, 120])
        self._has_moderate_stability_penalty = cfg["env"].get("has_moderate_stability_penalty", False)
        if (not self.headless):
            self._build_goal_marker_state_tensors()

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
        self._total_goals_collected = 0
        self._goal_id_per_env = [0] * self.num_envs  # Track goal attempt ID per environment
        self._goal_status_per_env = [None] * self.num_envs  # Track success/failure status per env
        
        # Wall-clock timing for episodes
        self._episode_start_time = [None] * self.num_envs  # Track start time per environment
        
        # Accumulate all trajectories in a list before saving
        self._all_trajectories = []  # List to store all trajectory data
        self._force_max_radius = cfg["env"].get("force_max_radius", False)

        return

    def _build_env(self, env_id, env_ptr, humanoid_asset):
        super()._build_env(env_id, env_ptr, humanoid_asset)

        if (not self.headless):
            self._build_goal_marker(env_id, env_ptr)

        if flags.add_proj:
            self._build_proj(env_id, env_ptr)

        return

    def _create_envs(self, num_envs, spacing, num_per_row):
        if (not self.headless):
            self._goal_marker_handles = []
            self._load_goal_marker_asset()

        if flags.add_proj:
            self._proj_handles = []
            self._load_proj_asset()

        super()._create_envs(num_envs, spacing, num_per_row)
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
        marker_handle = self.gym.create_actor(env_ptr, self._goal_marker_asset, default_pose, "goal_marker", env_id + self.num_envs * 2, 2, 2)
        # Use configurable color (RGB values)
        color = gymapi.Vec3(self.goal_marker_color[0], self.goal_marker_color[1], self.goal_marker_color[2])
        self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL, color)
        self._goal_marker_handles.append(marker_handle)
        return

    def _build_goal_marker_state_tensors(self):
        if self.headless:
            return
        num_actors = self._root_states.shape[0] // self.num_envs
        # Goal marker is at index 1 (right after humanoid at index 0)
        # No trajectory markers in reach task
        goal_index = 1
        self._goal_marker_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])[..., goal_index, :]
        self._goal_marker_pos = self._goal_marker_states[..., :3]
        self._goal_marker_actor_ids = self._humanoid_actor_ids + to_torch(self._goal_marker_handles, dtype=torch.int32, device=self.device)
        return

    def _build_reach_body_id_tensor(self, env_ptr, actor_handle, body_name):
        body_id = self.gym.find_actor_rigid_body_handle(env_ptr, actor_handle, body_name)
        assert body_id != -1
        body_id = to_torch(body_id, device=self.device, dtype=torch.long)
        return body_id

    def _get_reach_body_pos_pelvis(self):
        """Select reach body position dynamically when using wrist."""
        if not getattr(self, "_dynamic_reach_body", False):
            return self._rigid_body_pos[:, self._reach_body_id, :]

        wrist_pos = self._rigid_body_pos[:, self._reach_body_id, :]
        pelvis_pos = self._rigid_body_pos[:, self._pelvis_body_id, :]
        # Distance from pelvis/root to target in xy
        root_pos = self._humanoid_root_states[..., 0:3]
        dist_xy = torch.norm(self._tar_pos[:, 0:2] - root_pos[:, 0:2], dim=-1)
        use_pelvis = dist_xy >= 1.0
        reach_body_pos = torch.where(use_pelvis[:, None], pelvis_pos, wrist_pos)
        return reach_body_pos

    def _get_reach_body_pos_root(self):
        """Select reach body position dynamically when using wrist."""
        wrist_pos = self._rigid_body_pos[:, self._reach_body_id, :]
        root_pos = self._humanoid_root_states[..., 0:3]

        if not getattr(self, "_dynamic_reach_body", False):
            return root_pos

        dist_xy = torch.norm(self._tar_pos[:, 0:2] - root_pos[:, 0:2], dim=-1)
        # Use root when the goal is farther than 1m, wrist when within 1m.
        use_root = dist_xy >= 1.0
        reach_body_pos = torch.where(use_root[:, None], root_pos, wrist_pos)
        return reach_body_pos

    def _draw_task(self):
        self._update_goal_marker()
        
        # Skip drawing the line if disabled
        if not self.draw_goal_line:
            return
        
        cols = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

        self.gym.clear_lines(self.viewer)

        starts = self._get_reach_body_pos_pelvis()
        ends = self._tar_pos
        verts = torch.cat([starts, ends], dim=-1).cpu().numpy()

        for i, env_ptr in enumerate(self.envs):
            curr_verts = verts[i]
            curr_verts = curr_verts.reshape([1, 6])
            self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols)

        return

    def _update_goal_marker(self):
        if self.headless:
            return
        if not hasattr(self, "_goal_marker_pos"):
            return
        self._goal_marker_pos[:] = self._tar_pos
        self._goal_marker_states[..., 3:7] = 0.0
        self._goal_marker_states[..., 6] = 1.0  # set w component
        self._goal_marker_states[..., 7:] = 0.0
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self._root_states),
            gymtorch.unwrap_tensor(self._goal_marker_actor_ids),
            len(self._goal_marker_actor_ids))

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
                # obs = compute_humanoid_observations_max(body_pos, body_rot, body_vel, body_ang_vel, self._local_root_obs, self._root_height_obs)

        else:
            if (env_ids is None):
                root_pos = self._rigid_body_pos[:, 0, :]
                root_rot = self._rigid_body_rot[:, 0, :]
                root_vel = self._rigid_body_vel[:, 0, :]
                root_ang_vel = self._rigid_body_ang_vel[:, 0, :]
                dof_pos = self._dof_pos
                dof_vel = self._dof_vel
                key_body_pos = self._rigid_body_pos[:, self._key_body_ids, :]
            else:
                root_pos = self._rigid_body_pos[env_ids][:, 0, :]
                root_rot = self._rigid_body_rot[env_ids][:, 0, :]
                root_vel = self._rigid_body_vel[env_ids][:, 0, :]
                root_ang_vel = self._rigid_body_ang_vel[env_ids][:, 0, :]
                dof_pos = self._dof_pos[env_ids]
                dof_vel = self._dof_vel[env_ids]
                key_body_pos = self._rigid_body_pos[env_ids][:, self._key_body_ids, :]

            if self.humanoid_type in ["smpl", "smplh", "smplx"] and self.self.has_shape_obs:
                if (env_ids is None):
                    smpl_params = self.humanoid_shapes
                else:
                    smpl_params = self.humanoid_shapes[env_ids]
                obs = compute_humanoid_observations_smpl(root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel, key_body_pos, self._dof_obs_size, self._dof_offsets, smpl_params, self._local_root_obs, self._root_height_obs, self._has_upright_start, self._has_shape_obs)
            else:
                raise NotImplementedError
                # obs = compute_humanoid_observations(root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel, key_body_pos, self._local_root_obs, self._root_height_obs, self._dof_obs_size, self._dof_offsets)
        return obs

    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            obs_size = 3

            if self.terrain_obs:
                if self.velocity_map:
                    obs_size += self.num_height_points * 3
                else:
                    obs_size += self.num_height_points
            
            # Add text label dimension
            if self._use_text_label:
                obs_size += 1

        return obs_size

    def get_self_obs_size(self):
        return self._num_self_obs

    def get_task_obs_size_detail(self):
        task_obs_detail = OrderedDict()
        
        
        if (self._enable_task_obs):
            task_obs_detail['traj'] = 3

        if self.terrain_obs:
            if self.velocity_map:
                task_obs_detail['heightmap_velocity'] = self.num_height_points * 3
            else:
                task_obs_detail['heightmap'] = self.num_height_points
        
        # Add text label dimension detail
        if self._use_text_label:
            task_obs_detail['text_label'] = 1

        return task_obs_detail


    def get_head_pose(self, env_ids=None):
        if self.humanoid_type in ["smpl", "smplh", "smplx"]:
            head_idx = self._body_names.index("Head")
        else:
            head_idx = 2
        head_pose = torch.cat([
            self._rigid_body_pos[:, head_idx], self._rigid_body_rot[:,
                                                                    head_idx]
        ],
                              dim=1)
        if (env_ids is None):
            return head_pose
        else:
            return head_pose[env_ids]

    def _update_task(self):
        # Handle sparse success reward tracking
        if self._use_success_sparse_reward:
            reach_body_pos = self._get_reach_body_pos_pelvis()
            pos_diff = self._tar_pos - reach_body_pos
            pos_dist = torch.norm(pos_diff, dim=-1)
            within_threshold = pos_dist < self._success_threshold - self._sparse_success_offset
            
            # Get velocities
            root_vel = self._rigid_body_vel[:, 0, :]
            root_vel_xy = root_vel[..., 0:2]
            root_vel_magnitude = torch.norm(root_vel_xy, dim=-1)
            root_ang_vel = self._rigid_body_ang_vel[:, 0, :]
            root_ang_vel_magnitude = torch.norm(root_ang_vel[..., :2] if self._sparse_only_xy_plane else root_ang_vel, dim=-1)
            # print(f"root_vel_magnitude: {root_vel_magnitude.mean():.4f}, root_vel: x {root_vel[0, 0]:.4f} y {root_vel[0, 1]:.4f} z {root_vel[0, 2]:.4f}")
            # print(f"root_ang_vel_magnitude: {root_ang_vel_magnitude.mean():.4f}, root_ang_vel: x {root_ang_vel[0, 0]:.4f} y {root_ang_vel[0, 1]:.4f} z {root_ang_vel[0, 2]:.4f}")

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
                
                # Reset goal for successful environments
                is_success_mask = torch.ones(len(sparse_success_envs), dtype=torch.bool, device=self.device)
                self._reset_goal_task(sparse_success_envs, is_success_mask=is_success_mask)
                
                # Reset timer for these environments (reward buffer will be reset in _compute_reward)
                self._sparse_success_timer[sparse_success_envs] = 0.0
        
        return

    def post_physics_step(self):
        super().post_physics_step()
        
        # Collect joint positions for naturalness metrics
        if self._collect_joint_positions and self._total_goals_collected < self._max_goals_to_collect:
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
            
            # Goal position (can change during episode)
            goal_pos = self._tar_pos.cpu().numpy()  # (num_envs, 3)
            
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
                "goal_pos": goal_pos,
            }
            self._joint_positions_buffer.append(frame_data)
        
        return

    def _compute_task_obs(self, env_ids=None):
        if (env_ids is None):
            root_states = self._humanoid_root_states
            tar_pos = self._tar_pos
        else:
            root_states = self._humanoid_root_states[env_ids]
            tar_pos = self._tar_pos[env_ids]
        num_envs = self.num_envs if env_ids is None else len(env_ids)

        obs = compute_location_observations_single(root_states, tar_pos, self._has_upright_start)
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
                heights = torch.clip(heights, -3, 3.) * self.height_meas_scale  #

            else:
                heights = torch.clip(root_states[:, 2:3] - self.measured_heights, -3, 3.) * self.height_meas_scale  #

            obs = torch.cat([obs, heights], dim=1)
        
        # Append text label to observations
        if self._use_text_label:
            if env_ids is None:
                text_label = self._text_label_buf
            else:
                text_label = self._text_label_buf[env_ids]
            obs = torch.cat([obs, text_label], dim=1)

        return obs


    def _reset_goal_task(self, env_ids, is_success_mask=None):
        if len(env_ids) == 0:
            return
        if isinstance(env_ids, list):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            env_ids_tensor = env_ids.to(self.device, dtype=torch.long)
        else:
            env_ids_tensor = torch.tensor(env_ids, device=self.device, dtype=torch.long)

        n = env_ids_tensor.shape[0]

        # Sample goal relative to current humanoid position
        root_pos = self._humanoid_root_states[env_ids_tensor, 0:3]
        rand_offset = torch.rand([n, 3], device=self.device)
        # op1. random offset between 1m and target distance max
        # rand_offset[..., 0:2] = (self._tar_dist_max - 1.0) * rand_offset[..., 0:2] + 1.0

        # op2. random offset between 1m and target distance max in x direction, and 0 in y direction
        # rand_offset[..., 0] = (self._tar_dist_max - 1.0) * rand_offset[..., 0] + 1.0
        # rand_offset[..., 1] = 0.0

        # op3. random offset within target distance max
        # rand_offset[..., 0:2] = self._tar_dist_max * (2.0 * rand_offset[..., 0:2] - 1.0)
        
        # op4. random offset between 2m and target distance max, and angle range between -pi/4 and pi/4
        #    radius r ~ U[2, self._tar_dist_max]
        #    angle theta ~ U[-pi/4, pi/4], where 0 is along +x and +y is to the left
        if self._tar_dist_max > 2.0:
            r_min = 2.0
        else:
            r_min = 0.5
        r_max = max(self._tar_dist_max, r_min)
        radii = r_min + (r_max - r_min) * rand_offset[..., 0]  # reuse random values in rand_offset

        # Force all goals to use tarDistMax as radius.
        if self._force_max_radius:
            radii = self._tar_dist_max
        thetas = (0.25 * np.pi) * (rand_offset[..., 1] - 0.5)  # in [-pi/4, pi/4]
        # thetas = np.pi * (2.0 * rand_offset[..., 1] - 1.0)  # [-π, π]

        rand_offset[..., 0] = radii * torch.cos(thetas)
        rand_offset[..., 1] = radii * torch.sin(thetas)
        
        rand_offset[..., 2] = (self._tar_height_max - self._tar_height_min) * rand_offset[..., 2] + self._tar_height_min
        
        # Calculate target x, y position
        target_xy = root_pos[:, 0:2] + rand_offset[:, 0:2]
        
        # Sample terrain height at target x, y position
        # Create points tensor: (n, 1, 3) - z component will be replaced by sampled height
        target_points = torch.zeros([n, 1, 3], device=self.device)
        target_points[:, 0, 0:2] = target_xy
        target_points[:, 0, 2] = 0.0  # temporary z, will be replaced
        
        # Get terrain height at target position
        # When root_states=None, returns just heights with shape (n,) 
        # When root_states is provided, returns (n, 1, 3) with [height, vel_x, vel_y]
        terrain_heights = self.terrain.sample_height_points(target_points, root_states=None, env_ids=env_ids_tensor)
        # Extract height: if shape is (n, 1, 3), take [:, 0, 0]; if shape is (n,), use as is
        if terrain_heights.dim() == 3:
            # Has velocity info, extract just the height (first channel)
            target_height = terrain_heights[:, 0, 0]
        else:
            # Just heights, shape is (n,)
            target_height = terrain_heights
        
        # Set goal position: x, y from offset, z from terrain height + random height offset
        self._tar_pos[env_ids_tensor, 0:2] = target_xy
        self._tar_pos[env_ids_tensor, 2] = target_height + rand_offset[:, 2]
        
        change_steps = torch.randint(
            low=self._tar_change_steps_min,
            high=self._tar_change_steps_max,
            size=(n,),
            device=self.device,
            dtype=torch.int64,
        )
        self._tar_change_steps[env_ids_tensor] = self.progress_buf[env_ids_tensor] + change_steps
        self._success_timer[env_ids_tensor] = 0.0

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
        
        self._reset_goal_task(env_ids, is_success_mask=is_success_mask)

        # Save joint positions if collecting and episodes are ending
        if self._collect_joint_positions and len(env_ids) > 0 and self._total_goals_collected < self._max_goals_to_collect:
            self._save_joint_positions(env_ids)
            
            # Increment goal IDs for next attempts and reset episode start times
            for env_id in env_ids_list:
                self._goal_id_per_env[env_id] += 1
                self._goal_status_per_env[env_id] = None  # Reset status for next goal
                self._episode_start_time[env_id] = None  # Reset start time for next episode

        return


    def _sample_ref_state(self, env_ids, vel_min=1, vel_range=0.5):
        num_envs = env_ids.shape[0]
        motion_ids = self._motion_lib.sample_motions(num_envs)
        motion_times = self._sample_time(motion_ids)

        if self.humanoid_type in ["smpl", "smplh", "smplx"]:
            curr_gender_betas = self.humanoid_shapes[env_ids]
            root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel, rb_pos, rb_rot, body_vel, body_ang_vel = self._get_fixed_smpl_state_from_motionlib(
                motion_ids, motion_times, curr_gender_betas)
        else:
            root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel = self._motion_lib.get_motion_state(
                motion_ids, motion_times)
            rb_pos, rb_rot = None, None
            
        key_pos  = rb_pos[:, self._key_body_ids]

        return motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel, key_pos, rb_pos, rb_rot, body_vel, body_ang_vel

    def _reset_ref_state_init(self, env_ids):
        num_envs = env_ids.shape[0]
        motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel, key_pos, rb_pos, rb_rot, body_vel, body_ang_vel= self._sample_ref_state(env_ids)
        ## Randomrized location setting
        new_root_xy = self.terrain.sample_valid_locations(self.num_envs, env_ids)
        # joblib.dump(self.terrain.sample_valid_locations(100000, torch.arange(100000)).detach().cpu(), "new_root_xy.pkl")

        if flags.fixed:
     
            new_root_xy[:, 0], new_root_xy[:, 1] = 84 + env_ids * 3, 143
     
        if flags.server_mode:
            new_traj = self._traj_gen.input_new_trajs(env_ids)
            new_root_xy[:, 0], new_root_xy[:, 1] = new_traj[:, 0, 0], new_traj[:, 0,  1]



        diff_xy = new_root_xy - root_pos[:, 0:2]
        root_pos[:, 0:2] = new_root_xy

        root_states = torch.cat([root_pos, root_rot], dim=1)

        center_height = self.get_center_heights(root_states, env_ids=env_ids).mean(dim=-1)
        
        if self.big_ankle: # Big ankle needs a bit more room. 
            center_height += 0.05
            
        root_pos[:, 2] += center_height
        key_pos[..., 0:2] += diff_xy[:, None, :]
        key_pos[...,  2] += center_height[:, None]
        rb_pos[..., 0:2] += diff_xy[:, None, :]
        key_pos[..., 2] += center_height[:, None]

        self._set_env_state(env_ids=env_ids,
                            root_pos=root_pos,
                            root_rot=root_rot,
                            dof_pos=dof_pos,
                            root_vel=root_vel,
                            root_ang_vel=root_ang_vel,
                            dof_vel=dof_vel,
                            rigid_body_pos=rb_pos,
                            rigid_body_rot=rb_rot, 
                            rigid_body_vel=body_vel,
                            rigid_body_ang_vel=body_ang_vel,
                            
                            )

        self._reset_ref_env_ids = env_ids
        self._reset_ref_motion_ids = motion_ids
        self._reset_ref_motion_times = motion_times
        if flags.follow:
            self.start = True  ## Updating camera when reset

        return

    def init_center_height_points(self):
        # center_height_points
        y =  torch.tensor(np.linspace(-0.2, 0.2, 3),device=self.device,requires_grad=False)
        x =  torch.tensor(np.linspace(-0.1, 0.1, 3),device=self.device,requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_center_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs,
                             self.num_center_height_points,
                             3,
                             device=self.device,
                             requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def init_square_height_points(self):
        # 4mx4m square
        y =  torch.tensor(np.linspace(-self.sensor_extent, self.sensor_extent, self.sensor_res),device=self.device,requires_grad=False)
        x = torch.tensor(np.linspace(-self.sensor_extent, self.sensor_extent,
                                     self.sensor_res),
                         device=self.device,
                         requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs,
                             self.num_height_points,
                             3,
                             device=self.device,
                             requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def init_square_fov_height_points(self):
        y = torch.tensor(np.linspace(-1, 1, 20),device=self.device,requires_grad=False)
        x =  torch.tensor(np.linspace(-0.02, 1.98, 20),device=self.device,requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs,
                             self.num_height_points,
                             3,
                            device=self.device,
                             requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def init_fov_height_points(self):
        # 3m x 3m fan shaped area
        rs =  np.exp(np.arange(0.2, 2, 0.1)) - 0.9
        rs = rs/rs.max() * 2

        max_angle = 110
        phi = np.exp(np.linspace(0.1, 1.5, 12)) - 1
        phi = phi/phi.max() * max_angle
        phi = np.concatenate([-phi[::-1],[0], phi]) * np.pi/180
        xs, ys = [], []
        for r in rs:
            xs.append(r * np.cos(phi)); ys.append(r * np.sin(phi))

        xs, ys = np.concatenate(xs), np.concatenate(ys)

        xs, ys = torch.from_numpy(xs).to(self.device), torch.from_numpy(ys).to(
            self.device)

        self.num_height_points = xs.shape[0]
        points = torch.zeros(self.num_envs,
                             self.num_height_points,
                             3,
                             device=self.device,
                             requires_grad=False)
        points[:, :, 0] = xs
        points[:, :, 1] = ys
        return points

    def get_center_heights(self, root_states, env_ids=None):
        base_quat = root_states[:, 3:7]
        if self.cfg["env"]["terrain"]["terrainType"] == 'plane':
            return torch.zeros(self.num_envs,
                               self.num_center_height_points,
                               device=self.device,
                               requires_grad=False)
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
            return torch.zeros(self.num_envs,
                               self.num_height_points,
                               device=self.device,
                               requires_grad=False)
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
        self.create_training_ground()

    def create_training_ground(self):
        if self.cfg["env"].get("small_terrain", False):
            self.cfg["env"]["terrain"]['mapLength'] = 8
            self.cfg["env"]["terrain"]['mapWidth'] = 8

        # Pass curriculum_training from env config to Terrain
        terrain_cfg = self.cfg["env"]["terrain"].copy()
        terrain_cfg["curriculum_training"] = self.cfg["env"].get("curriculum_training", True)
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
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

        # plane_params = gymapi.PlaneParams()
        # plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        # plane_params.distance = 0
        # plane_params.static_friction = self.plane_static_friction
        # plane_params.dynamic_friction = self.plane_dynamic_friction
        # plane_params.restitution = self.plane_restitution
        # self.gym.add_ground(self.sim, plane_params)
        # print("using plain ground");print("using plain ground");print("using plain ground");print("using plain ground");print("using plain ground");

    def _compute_reset(self):
        root_states = self._humanoid_root_states
        center_height = self.get_center_heights(
            root_states, env_ids=None).mean(dim=-1, keepdim=True)

        self.reset_buf[:], self._terminate_buf[:] = compute_humanoid_reset(
            self.reset_buf, self.progress_buf, self._contact_forces,
            self._contact_body_ids, center_height, self._rigid_body_pos,
            self._tar_pos, self.max_episode_length, self._fail_dist,
            self._enable_early_termination, self._termination_heights, flags.no_collision_check)
        
        # Check for success and reset if useSuccessReset is enabled
        if self._use_success_reset:
            reach_body_pos = self._get_reach_body_pos_pelvis()
            pos_diff = self._tar_pos - reach_body_pos
            pos_dist = torch.norm(pos_diff, dim=-1)
            # Check if within success threshold
            success_mask = pos_dist < self._success_threshold
            # Store success information for later use in _reset_task
            self._success_reset_buf[:] = success_mask
            self._fallen_buf[:] = self._terminate_buf
            # Set reset_buf for successful environments
            self.reset_buf[success_mask] = 1
        else:
            # Clear success buffer if not using success reset
            self._success_reset_buf[:] = False
            self._fallen_buf[:] = False
        
        return

    def _init_camera(self):
        """Initialize camera near the first valid spawn location on the terrain."""
        self.gym.refresh_actor_root_state_tensor(self.sim)

        # At init time the humanoids sit at origin before the first terrain reset,
        # so use the terrain's walkable coordinates directly instead of root states.
        if hasattr(self, 'terrain') and hasattr(self.terrain, 'coord_x_scale'):
            t = self.terrain
            if hasattr(t, 'coord_levels'):
                level0 = torch.where(t.coord_levels == 0)[0]
                idxs = level0 if len(level0) > 0 else torch.arange(t.num_samples)
            else:
                idxs = torch.arange(t.num_samples)
            mid = idxs[len(idxs) // 2]
            ox = t.coord_x_scale[mid].item()
            oy = t.coord_y_scale[mid].item()
            init_pos = np.array([ox, oy, 1.0])
        else:
            self.gym.refresh_actor_root_state_tensor(self.sim)
            init_pos = self._humanoid_root_states[0, 0:3].cpu().numpy()

        cam_pos = gymapi.Vec3(init_pos[0] + 8.0, init_pos[1] - 8.0, 6.0)
        cam_target = gymapi.Vec3(init_pos[0], init_pos[1], 1.0)

        if self.viewer:
            self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

        if hasattr(self, 'recorder_camera_handle') and self.recorder_camera_handle is not None:
            self.gym.set_camera_location(self.recorder_camera_handle, self.envs[0], cam_pos, cam_target)

        self._cam_prev_char_pos = init_pos.copy()
        return

    def _update_camera(self):
        """Update camera to stay above the humanoid (top-down view)"""
        self.gym.refresh_actor_root_state_tensor(self.sim)
        char_root_pos = self._humanoid_root_states[self.viewing_env_idx, 0:3].cpu().numpy()
        
        # Keep camera above the humanoid: x offset by 1m, z offset by 5m
        cam_x = char_root_pos[0] + 5.0  # 1m offset in x direction
        cam_y = char_root_pos[1] + 2.0 # Same y position
        cam_z = char_root_pos[2] + 2.0  # 5m above humanoid root height
        cam_pos = gymapi.Vec3(cam_x, cam_y, cam_z)
        cam_target = gymapi.Vec3(char_root_pos[0], char_root_pos[1], char_root_pos[2])
        
        if hasattr(self, 'recorder_camera_handle') and self.recorder_camera_handle is not None:
            self.gym.set_camera_location(self.recorder_camera_handle, self.envs[self.viewing_env_idx], cam_pos, cam_target)
        
        if self.viewer:
            if flags.follow:
                self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)
        
        self._cam_prev_char_pos[:] = char_root_pos
        return

    def _compute_reward(self, actions):
        root_pos = self._humanoid_root_states[..., 0:3]
        root_rot = self._humanoid_root_states[..., 3:7]
        reach_body_pos = self._get_reach_body_pos_root()

        # Position reward: encapsulated in helpers (handles near wrist logic).
        dist_xy = torch.norm(self._tar_pos[:, 0:2] - root_pos[:, 0:2], dim=-1)
        near_mask = (dist_xy < 1.0) & getattr(self, "_dynamic_reach_body", False)
        if self.fuzzy_target:
            location_reward = compute_location_reward_fuzzy(root_pos, self._tar_pos, reach_body_pos, near_mask)
        else:
            location_reward = compute_location_reward(root_pos, self._tar_pos, reach_body_pos, near_mask)

        orientation_reward = compute_orientation_reward(root_pos, root_rot, self._tar_pos)
        power = torch.abs(torch.multiply(self.dof_force_tensor, self._dof_vel)).sum(dim = -1)
        # power_reward = -0.00005 * (power ** 2)
        power_reward = torch.clamp(-self.power_coefficient * power, -1, 1)
        power_reward[self.progress_buf <= 3] = 0 # First 3 frame power reward should not be counted. since they could be dropped.

        # Compute stability reward to prevent circling when close to target
        root_vel = self._rigid_body_vel[:, 0, :]  # Root is body 0
        root_ang_vel = self._rigid_body_ang_vel[:, 0, :]  # Root angular velocity
        stability_penalty = compute_stability_reward(
            root_pos, root_vel, root_ang_vel, self._tar_pos, self._sparse_vel_threshold, self._sparse_ang_vel_threshold, self._sparse_only_xy_plane, self._has_moderate_stability_penalty
        )

        # Add sparse reward if enabled
        sparse_reward = self._sparse_reward_buf.clone() if self._use_success_sparse_reward else torch.zeros_like(location_reward)

        if self.power_reward is False:
            self.power_reward_weight = 0.0
        if self.orientation_reward is False:
            self.orientation_reward_weight = 0.0
        if self.stability_reward is False:
            self.stability_reward_weight = 0.0
        if self._use_success_sparse_reward is False:
            self.sparse_reward_weight = 0.0
        self.rew_buf[:] = location_reward + self.power_reward_weight * power_reward + self.orientation_reward_weight * orientation_reward + self.stability_reward_weight * stability_penalty + self.sparse_reward_weight * sparse_reward
        
        self.reward_raw[:] = torch.cat([location_reward[:, None], power_reward[:, None], orientation_reward[:, None], stability_penalty[:, None], sparse_reward[:, None]], dim = -1)
        # Reset sparse reward buffer after adding to total reward
        if self._use_success_sparse_reward:
            self._sparse_reward_buf[:] = 0.0

        return
    
    def update_curriculum(self, mean_reward):
        """Update curriculum level and target distance based on mean reward. Call this from training loop."""
        # Update terrain curriculum level
        if hasattr(self, 'terrain') and self.terrain.curriculum_training:
            self.terrain.update_curriculum_level(mean_reward)
        
        # Update target distance curriculum
        if self._curriculum_training:
            old_tar_dist_max = self._tar_dist_max
            if mean_reward >= self.dist_curriculum_thresholds[2]:
                new_tar_dist_max = self._tar_dist_max_original
            elif mean_reward >= self.dist_curriculum_thresholds[1]:
                new_tar_dist_max = 2.0  # Easier: closer targets
            elif mean_reward >= self.dist_curriculum_thresholds[0]:
                new_tar_dist_max = 1.0  # Easier: closer targets
            else:
                new_tar_dist_max = 0.5

            # Only move to harder setting (larger max distance); never go back to easier ones
            if new_tar_dist_max > old_tar_dist_max:
                self._tar_dist_max = new_tar_dist_max
                print(f"Target distance curriculum updated: {old_tar_dist_max:.2f} -> {self._tar_dist_max:.2f} (mean_reward: {mean_reward:.2f})")

    def _save_joint_positions(self, env_ids):
        """Save collected joint positions for specific envs without clearing others."""
        if len(self._joint_positions_buffer) == 0:
            return
        
        # Debug: print current state
        print(f"[DEBUG] _save_joint_positions called: {len(env_ids)} envs, buffer size: {len(self._joint_positions_buffer)}, accumulated: {len(self._all_trajectories)}, total_collected: {self._total_goals_collected}/{self._max_goals_to_collect}")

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

        save_dir = os.path.join("output", "joint_positions", "reach_terrain")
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
                "goal_pos": goal_pos_stacked,  # Goal position per frame (can change during episode)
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
                "total_goal_index": self._total_goals_collected,
            }
            
            # Add trajectory to accumulation list
            self._all_trajectories.append(trajectory_data)
            
            # Increment total goals collected
            self._total_goals_collected += 1
            
            # Print progress every 10 trajectories or at milestones
            if self._total_goals_collected % 10 == 0 or self._total_goals_collected == self._max_goals_to_collect:
                print(f"[Progress] Collected {self._total_goals_collected}/{self._max_goals_to_collect} trajectories (accumulated: {len(self._all_trajectories)})")
            else:
                print(f"Collected goal {self._total_goals_collected}/{self._max_goals_to_collect}: env {env_id}, goal {goal_id}, status: {goal_status} ({num_frames} frames)")
            
            # Advance start index for this env to mark data as saved
            self._joint_positions_start_idx[env_id] = len(self._joint_positions_buffer)

        # Save all trajectories if we've reached the limit
        if self._total_goals_collected >= self._max_goals_to_collect:
            if len(self._all_trajectories) > 0:
                print(f"\n[SAVE] Reached collection limit! Saving {len(self._all_trajectories)} trajectories to file...")
                self._save_all_trajectories(save_dir, timestamp)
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
        if len(self._all_trajectories) == 0:
            print("[WARNING] _save_all_trajectories called but no trajectories to save!")
            return
        
        # Create a single file with all trajectories
        save_path = os.path.join(save_dir, f"reach_terrain_{timestamp}.pkl")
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
        
        # Clear the accumulation list after saving
        self._all_trajectories = []
    
    def save_remaining_trajectories(self):
        """Public method to save any remaining accumulated trajectories.
        Useful for saving at the end of training or when stopping early."""
        if len(self._all_trajectories) == 0:
            print("No trajectories to save.")
            return
        
        save_dir = os.path.join("output", "joint_positions", "reach_terrain")
        os.makedirs(save_dir, exist_ok=True)
        timestamp = int(time.time())
        self._save_all_trajectories(save_dir, timestamp)


from isaacgym.terrain_utils import *
from nap.utils.draw_utils import *


def poles_terrain(terrain, difficulty=1):
    """
    Generate stairs

    Parameters:
        terrain (terrain): the terrain
        step_width (float):  the width of the step [meters]
        step_height (float): the step_height [meters]
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    height = 0
    start_x = 0
    stop_x = terrain.width
    start_y = 0
    stop_y = terrain.length

    img = np.zeros((terrain.width, terrain.length), dtype=int)
    # disk, circle, curve, poly, ellipse
    base_prob = 1 / 2
    # probs = np.array([0.7, 0.7, 0.4, 0.5, 0.5]) * ((1 - base_prob) * difficulty + base_prob)
    probs = np.array([0.9, 0.4, 0.5, 0.5]) * ((1 - base_prob) * difficulty + base_prob)
    low, high = 200, 500
    num_mult = int(stop_x // 80)

    for i in range(len(probs)):
        p = probs[i]
        if i == 0:
            for _ in range(10 * num_mult):
                if np.random.binomial(1, p):
                    img += draw_disk(img_size=terrain.width, max_r = 7) * int(np.random.uniform(low, high))
        # elif i == 1 and np.random.binomial(1, p):
        #     for _ in range(5 * num_mult):
        #         if np.random.binomial(1, p):

        #             img += draw_circle(img_size=terrain.width, max_r=5) * int(
        #                 np.random.uniform(low, high))
        elif i == 1 and np.random.binomial(1, p):
            for _ in range(3 * num_mult):
                if np.random.binomial(1, p):
                    img += draw_curve(img_size=terrain.width) * int(np.random.uniform(low, high))
        elif i == 2 and np.random.binomial(1, p):
            for _ in range(1 * num_mult):
                if np.random.binomial(1, p):
                    img += draw_polygon(img_size=terrain.width, max_sides=5) * int(np.random.uniform(low, high))
        elif i == 3 and np.random.binomial(1, p):
            for _ in range(5 * num_mult):
                if np.random.binomial(1, p):
                    img += draw_ellipse(img_size=terrain.width,
                                        max_size=5) * int(
                                            np.random.uniform(low, high))

    terrain.height_field_raw[start_x:stop_x, start_y:stop_y] = img

    return terrain

class HumanoidReachTerrainZ(HumanoidReachTerrain):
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

class Terrain:
    def __init__(self, cfg, num_robots, device) -> None:

        self.type = cfg["terrainType"]
        self.device = device
        if self.type in ["none", 'plane']:
            return
        self.horizontal_scale = 0.1 # resolution 0.1
        self.vertical_scale = 0.005
        self.border_size = 50
        self.env_length = cfg["mapLength"]
        self.env_width = cfg["mapWidth"]
        self.proportions = [
            np.sum(cfg["terrainProportions"][:i + 1])
            for i in range(len(cfg["terrainProportions"]))
        ]

        self.env_rows = cfg["numLevels"]
        self.env_cols = cfg["numTerrains"]
        self.num_maps = self.env_rows * self.env_cols
        self.env_origins = np.zeros((self.env_rows, self.env_cols, 3))

        self.width_per_env_pixels = int(self.env_width / self.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length /
                                         self.horizontal_scale)

        self.border = int(self.border_size / self.horizontal_scale)
        self.tot_cols = int(
            self.env_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(
            self.env_rows * self.length_per_env_pixels) + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        self.walkable_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        if cfg["curriculum"]:
            self.curiculum(num_robots,
                           num_terrains=self.env_cols,
                           num_levels=self.env_rows)
        else:
            self.randomized_terrain()
        self.heightsamples = torch.from_numpy(self.height_field_raw).to(self.device) # ZL: raw height field, first dimension is x, second is y
        self.walkable_field = torch.from_numpy(self.walkable_field_raw).to(self.device)
        self.vertices, self.triangles = convert_heightfield_to_trimesh(self.height_field_raw, self.horizontal_scale, self.vertical_scale,cfg["slopeTreshold"])
        self.sample_extent_x = int((self.tot_rows - self.border * 2) * self.horizontal_scale)
        self.sample_extent_y = int((self.tot_cols - self.border * 2) * self.horizontal_scale)
        
        # Curriculum learning: track current max and min level
        self.curriculum_enabled = cfg.get("curriculum", False)
        self.curriculum_training = cfg.get("curriculum_training", True)
        # Allow overriding min/max curriculum level from config. Defaults preserve old behavior.
        default_max_level = 0 if self.curriculum_training else self.env_rows
        self.max_curriculum_level = int(cfg.get("max_curriculum_level", default_max_level))
        # Minimum level used when sampling valid locations (inclusive).
        # Default 0 means all levels are allowed unless curriculum_training restricts via max_curriculum_level.
        self.min_curriculum_level = int(cfg.get("min_curriculum_level", 0))
        # Thresholds: [level 1, level 2]
        # Default: [50, 100] means >=50 unlocks level 1, >=100 unlocks level 2
        self.curriculum_thresholds = cfg.get("curriculum_thresholds", [50, 100])
        print(f"curriculum_thresholds: {self.curriculum_thresholds}")
        print(f"curriculum_training: {self.curriculum_training}")

        coord_x, coord_y = torch.where(self.walkable_field == 0)
        coord_x_scale = coord_x * self.horizontal_scale
        coord_y_scale = coord_y * self.horizontal_scale
        walkable_subset = torch.logical_and(
                torch.logical_and(coord_y_scale < coord_y_scale.max() - self.border * self.horizontal_scale, coord_x_scale < coord_x_scale.max() - self.border * self.horizontal_scale),
                torch.logical_and(coord_y_scale > coord_y_scale.min() + self.border * self.horizontal_scale, coord_x_scale > coord_x_scale.min() +  self.border * self.horizontal_scale)
            )

        self.coord_x_scale = coord_x_scale[walkable_subset]
        self.coord_y_scale = coord_y_scale[walkable_subset]
        
        # Always map coordinates to terrain levels (needed for curriculum_training filtering)
        # This allows filtering by level even if terrain was generated without curriculum
        self.coord_levels = self._map_coordinates_to_levels(self.coord_x_scale, self.coord_y_scale)
        
        self.num_samples = self.coord_x_scale.shape[0]


    def _map_coordinates_to_levels(self, coord_x, coord_y):
        """Map world coordinates to terrain level (0 to numLevels-1)"""
        # Calculate which level each coordinate belongs to based on x position
        # Levels are arranged along x-axis, each level is env_length wide
        # Level 0 starts at border * horizontal_scale
        level_start = self.border * self.horizontal_scale
        levels = ((coord_x - level_start) / self.env_length).long()
        levels = torch.clamp(levels, 0, self.env_rows - 1)
        return levels
    
    def update_curriculum_level(self, mean_reward):
        """Update curriculum level based on mean reward
        
        Progression:
        - < threshold[0]: level 0 only
        - >= threshold[0]: levels 0, 1
        - >= threshold[1]: all levels
        """
        if not self.curriculum_training:
            return
        
        old_level = self.max_curriculum_level

        # Propose new max level based on performance
        if mean_reward >= self.curriculum_thresholds[1]:  # >= threshold[1]: all levels
            new_level = self.env_rows - 1
        elif mean_reward >= self.curriculum_thresholds[0]:  # >= threshold[0]: levels 0, 1
            new_level = 1
        else:  # < threshold[0]: level 0 only
            new_level = 0

        # Only allow curriculum to progress to harder levels (higher indices)
        if new_level > old_level:
            self.max_curriculum_level = new_level
            print(f"Curriculum level updated: {old_level} -> {self.max_curriculum_level} (mean_reward: {mean_reward:.2f})")
    
    
    def sample_valid_locations(self, max_num_envs, env_ids, group_num_people = 16, sample_groups = False):
        num_envs = env_ids.shape[0]
        
        # Always filter by curriculum levels if coord_levels is available
        if self.coord_levels is not None:
            # Filter coordinates to only those in allowed curriculum levels
            allowed_mask = (self.coord_levels <= self.max_curriculum_level) & (self.coord_levels >= self.min_curriculum_level)
            allowed_indices = torch.where(allowed_mask)[0].cpu().numpy()
            
            if len(allowed_indices) == 0:
                # Fallback: if no allowed locations, use all (shouldn't happen)
                allowed_indices = np.arange(self.num_samples)
            
            # Sample from allowed indices
            idxes = np.random.choice(allowed_indices, size=num_envs, replace=True)
            valid_locs = torch.stack([self.coord_x_scale[idxes], self.coord_y_scale[idxes]], dim = -1)
        else:
            # Original behavior: sample from all locations (all terrain levels)
            idxes = np.random.randint(0, self.num_samples, size=num_envs)
            valid_locs = torch.stack([self.coord_x_scale[idxes], self.coord_y_scale[idxes]], dim = -1)
        
        return valid_locs

    def world_points_to_map(self, points):
        points = (points / self.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.heightsamples.shape[0] - 2)
        py = torch.clip(py, 0, self.heightsamples.shape[1] - 2)
        return px, py


    def sample_height_points(self, points, root_states = None, root_points=None, env_ids = None, num_group_people = 512, group_ids = None):
        B, N, _ = points.shape
        px, py = self.world_points_to_map(points)
        heightsamples = self.heightsamples.clone()
        if env_ids is None:
            env_ids = torch.arange(B).to(points).long()

        heights1 = heightsamples[px, py]
        heights2 = heightsamples[px + 1, py + 1]
        heights = torch.min(heights1, heights2)

        if root_states is None:
            return heights * self.vertical_scale

        velocity_map = torch.zeros((B, N, 2)).to(points)
        linear_vel = root_states[env_ids, 7:10]
        root_rot = root_states[env_ids, 3:7]
        heading_rot = torch_utils.calc_heading_quat_inv(root_rot)
        linear_vel_ego = torch_utils.my_quat_rotate(heading_rot, linear_vel)
        velocity_map[:] = velocity_map[:] - linear_vel_ego[:, None, :2]
        heights = (heights * self.vertical_scale).view(B, -1, 1)
        return torch.cat([heights, velocity_map], dim = -1)

    def randomized_terrain(self):
        for k in range(self.num_maps):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.env_rows, self.env_cols))

            # Heightfield coordinate system from now on
            start_x = self.border + i * self.length_per_env_pixels
            end_x = self.border + (i + 1) * self.length_per_env_pixels
            start_y = self.border + j * self.width_per_env_pixels
            end_y = self.border + (j + 1) * self.width_per_env_pixels

            terrain = SubTerrain("terrain",
                                 width=self.width_per_env_pixels,
                                 length=self.width_per_env_pixels,
                                 vertical_scale=self.vertical_scale,
                                 horizontal_scale=self.horizontal_scale)
            choice = np.random.uniform(0, 1)
            difficulty = np.random.uniform(0.1, 1)
            slope = difficulty * 0.7
            discrete_obstacles_height = 0.025 + difficulty * 0.15
            stepping_stones_size = 2 - 1.8 * difficulty
            step_height = 0.05 + 0.175 * difficulty
            if choice < self.proportions[0]:
                if choice < 0.05:
                    slope *= -1
                pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
            elif choice < self.proportions[1]:
                if choice < 0.15:
                    slope *= -1
                pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
                random_uniform_terrain(terrain,
                                       min_height=-0.1,
                                       max_height=0.1,
                                       step=0.025,
                                       downsampled_scale=0.2)
            elif choice < self.proportions[3]:
                if choice < self.proportions[2]:
                    step_height *= -1
                pyramid_stairs_terrain(terrain,
                                       step_width=0.4,
                                       step_height=step_height,
                                       platform_size=3.)
            elif choice < self.proportions[4]:
                discrete_obstacles_terrain(terrain,
                                           discrete_obstacles_height,
                                           1.,
                                           2.,
                                           40,
                                           platform_size=3.)
            elif choice < self.proportions[5]:
                stepping_stones_terrain(terrain,
                                        stone_size=stepping_stones_size,
                                        stone_distance=0.1,
                                        max_height=0.,
                                        platform_size=3.)
            elif choice < self.proportions[6]:
                poles_terrain(terrain=terrain, difficulty=difficulty)
                self.walkable_field_raw[start_x:end_x, start_y:end_y] = (terrain.height_field_raw != 0)

            elif choice < self.proportions[7]:
                # plain walking terrain
                pass

            self.height_field_raw[start_x:end_x, start_y:end_y] = terrain.height_field_raw

            env_origin_x = (i + 0.5) * self.env_length
            env_origin_y = (j + 0.5) * self.env_width
            x1 = int((self.env_length / 2. - 1) / self.horizontal_scale)
            x2 = int((self.env_length / 2. + 1) / self.horizontal_scale)
            y1 = int((self.env_width / 2. - 1) / self.horizontal_scale)
            y2 = int((self.env_width / 2. + 1) / self.horizontal_scale)
            env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2]) * self.vertical_scale
            self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]
        self.walkable_field_raw = ndimage.binary_dilation(self.walkable_field_raw, iterations=3).astype(int)

    def curiculum(self, num_robots, num_terrains, num_levels):
        num_robots_per_map = int(num_robots / num_terrains)
        left_over = num_robots % num_terrains
        idx = 0
        for j in tqdm(range(num_terrains)):
            for i in range(num_levels):
                terrain = SubTerrain("terrain",
                                     width=self.width_per_env_pixels,
                                     length=self.width_per_env_pixels,
                                     vertical_scale=self.vertical_scale,
                                     horizontal_scale=self.horizontal_scale)
                max_difficulty = 0.6
                min_difficulty = 0.01
                difficulty = min_difficulty + (max_difficulty - min_difficulty) * i / num_levels
                choice = j / num_terrains

                # Add minimum base slope to prevent first level from being completely flat
                # Base slope of 0.2 gives minimum slope of 0.14, scaling up to 0.7 at max level
                min_slope = 0.2  # Minimum base difficulty for first level
                slope = (min_slope + difficulty * (1.0 - min_slope)) * 0.7
                step_height = 0.05 + 0.175 * difficulty
                discrete_obstacles_height = 0.025 + difficulty * 0.15
                stepping_stones_size = 2 - 1.8 * difficulty

                start_x = self.border + i * self.length_per_env_pixels
                end_x = self.border + (i + 1) * self.length_per_env_pixels
                start_y = self.border + j * self.width_per_env_pixels
                end_y = self.border + (j + 1) * self.width_per_env_pixels

                if choice < self.proportions[0]:
                    if choice < 0.05:
                        slope *= -1
                    pyramid_sloped_terrain(terrain,
                                           slope=slope,
                                           platform_size=3.)
                elif choice < self.proportions[1]:
                    if choice < 0.15:
                        slope *= -1
                    pyramid_sloped_terrain(terrain,
                                           slope=slope,
                                           platform_size=3.)
                    random_uniform_terrain(terrain,
                                           min_height=-0.1,
                                           max_height=0.1,
                                           step=0.025,
                                           downsampled_scale=0.2)
                elif choice < self.proportions[3]:
                    if choice < self.proportions[2]:
                        step_height *= -1
                    pyramid_stairs_terrain(terrain,
                                           step_width=0.4,
                                           step_height=step_height,
                                           platform_size=3.)
                elif choice < self.proportions[4]:
                    discrete_obstacles_terrain(terrain,
                                               discrete_obstacles_height,
                                               1.,
                                               2.,
                                               40,
                                               platform_size=3.)
                elif choice < self.proportions[5]:
                    stepping_stones_terrain(terrain,
                                            stone_size=stepping_stones_size,
                                            stone_distance=0.1,
                                            max_height=0.,
                                            platform_size=3.)
                elif choice < self.proportions[6]:
                    poles_terrain(terrain=terrain, difficulty=difficulty)
                    self.walkable_field_raw[start_x:end_x, start_y:end_y] = (terrain.height_field_raw != 0)
                    # self.walkable_field_raw[start_x:end_x, start_y:end_y] = 1
                elif choice < self.proportions[7]:
                    # plain walking terrain
                    pass

                # Heightfield coordinate system
                self.height_field_raw[start_x:end_x, start_y:end_y] = terrain.height_field_raw

                robots_in_map = num_robots_per_map
                if j < left_over:
                    robots_in_map += 1

                env_origin_x = (i + 0.5) * self.env_length
                env_origin_y = (j + 0.5) * self.env_width
                x1 = int((self.env_length / 2. - 1) / self.horizontal_scale)
                x2 = int((self.env_length / 2. + 1) / self.horizontal_scale)
                y1 = int((self.env_width / 2. - 1) / self.horizontal_scale)
                y2 = int((self.env_width / 2. + 1) / self.horizontal_scale)
                env_origin_z = np.max(
                    terrain.height_field_raw[x1:x2,
                                             y1:y2]) * self.vertical_scale
                self.env_origins[i, j] = [
                    env_origin_x, env_origin_y, env_origin_z
                ]

        self.walkable_field_raw = ndimage.binary_dilation(self.walkable_field_raw, iterations=3).astype(int)




@torch.jit.script
def compute_humanoid_reset(reset_buf, progress_buf, contact_buf,
                           contact_body_ids, center_height, rigid_body_pos,
                           tar_pos, max_episode_length, fail_dist,
                           enable_early_termination, termination_heights, disableCollision):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, float, bool, Tensor, bool) -> Tuple[Tensor, Tensor]
    terminated = torch.zeros_like(reset_buf)

    if (enable_early_termination):
        masked_contact_buf = contact_buf.clone()
        masked_contact_buf[:, contact_body_ids, :] = 0
        ## torch.sum to disable self-collision.
        # force_threshold = 200
        force_threshold = 50
        body_contact_force = torch.sqrt(torch.square(torch.abs(masked_contact_buf.sum(dim=-2))).sum(dim=-1)) > force_threshold

        # has_fallen = torch.logical_and(body_contact_force, fall_height)
        has_fallen = body_contact_force
        # first timestep can sometimes still have nonzero contact forces
        # so only check after first couple of steps
        has_fallen *= (progress_buf > 1)

        root_pos = rigid_body_pos[..., 0, :]
        tar_delta = tar_pos[..., 0:2] - root_pos[...,0:2]  # also reset if toooo far away from the target trajectory
        tar_dist_sq = torch.sum(tar_delta * tar_delta, dim=-1)
        tar_fail = tar_dist_sq > fail_dist * fail_dist

        has_failed = torch.logical_or(has_fallen, tar_fail)
        # if has_fallen.any():
        #     import ipdb
        #     ipdb.set_trace()

        if disableCollision:
            has_failed[:] = False

        ############################## Debug ##############################
        # if torch.sum(has_fallen) > 0:
        #     import ipdb; ipdb.set_trace()
        #     print("???")
        # mujoco_joint_names = np.array(['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand'])
        # print( mujoco_joint_names[masked_contact_buf[0, :, 0].nonzero().cpu().numpy()])
        ############################## Debug ##############################


        # has_failed[:] = False

        terminated = torch.where(has_failed, torch.ones_like(reset_buf), terminated)


        # if torch.sum(terminated) > 0:
        #     termianted_progress = progress_buf[torch.where(terminated)]
        #     print(torch.where(termianted_progress < 30), termianted_progress[termianted_progress < 30])

    reset = torch.where(progress_buf >= max_episode_length - 1, torch.ones_like(reset_buf), terminated)

    return reset, terminated


@torch.jit.script
def quat_apply_yaw(quat, vec):
    quat_yaw = quat.clone().view(-1, 4)
    quat_yaw[:, :2] = 0.
    quat_yaw = normalize(quat_yaw)
    return quat_apply(quat_yaw, vec)


@torch.jit.script
def wrap_to_pi(angles):
    angles %= 2 * np.pi
    angles -= 2 * np.pi * (angles > np.pi)
    return angles


# Task-location: single target position (for reach tasks)
@torch.jit.script
def compute_location_observations_single(root_states, tar_pos, upright):
    # type: (Tensor, Tensor, bool) -> Tensor
    root_pos = root_states[:, 0:3]
    root_rot = root_states[:, 3:7]
    if not upright:
        root_rot = remove_base_rot(root_rot)
    heading_rot_inv = torch_utils.calc_heading_quat_inv(root_rot)
    local_tar_pos = tar_pos - root_pos
    local_tar_pos = torch_utils.my_quat_rotate(heading_rot_inv, local_tar_pos)
    obs = local_tar_pos
    return obs

# Task-location: trajectory samples (for trajectory following tasks)
@torch.jit.script
def compute_location_observations(root_states, traj_samples, upright):
    # type: (Tensor, Tensor, bool) -> Tensor
    root_pos = root_states[:, 0:3]
    root_rot = root_states[:, 3:7]
    if not upright:
        root_rot = remove_base_rot(root_rot)
    heading_rot = torch_utils.calc_heading_quat_inv(root_rot)

    heading_rot_exp = torch.broadcast_to(
        heading_rot.unsqueeze(-2),
        (heading_rot.shape[0], traj_samples.shape[1], heading_rot.shape[1]))
    heading_rot_exp = torch.reshape(
        heading_rot_exp, (heading_rot_exp.shape[0] * heading_rot_exp.shape[1],
                          heading_rot_exp.shape[2]))
    traj_samples_delta = traj_samples - root_pos.unsqueeze(-2)
    traj_samples_delta_flat = torch.reshape(
        traj_samples_delta,
        (traj_samples_delta.shape[0] * traj_samples_delta.shape[1],
         traj_samples_delta.shape[2]))

    local_traj_pos = torch_utils.my_quat_rotate(heading_rot_exp,
                                                traj_samples_delta_flat)
    local_traj_pos = local_traj_pos[..., 0:2]

    obs = torch.reshape(local_traj_pos,
                        (traj_samples.shape[0],
                         traj_samples.shape[1] * local_traj_pos.shape[1]))

    return obs



@torch.jit.script
def compute_location_reward(root_pos: Tensor, tar_pos: Tensor, reach_body_pos: Optional[Tensor] = None, near_mask: Optional[Tensor] = None):
    # type: (Tensor, Tensor, Optional[Tensor], Optional[Tensor]) -> Tensor
    pos_err_scale = 2.0

    if (reach_body_pos is None) or (near_mask is None):
        pos_diff = tar_pos[..., 0:2] - root_pos[..., 0:2]
        pos_err = torch.sum(pos_diff * pos_diff, dim=-1)
    else:
        far_err = torch.sum((tar_pos[..., 0:2] - root_pos[..., 0:2]) * (tar_pos[..., 0:2] - root_pos[..., 0:2]), dim=-1)
        near_err = torch.sum((tar_pos - reach_body_pos) * (tar_pos - reach_body_pos), dim=-1)
        pos_err = torch.where(near_mask, near_err, far_err)

    reward = torch.exp(-pos_err_scale * pos_err)
    return reward

@torch.jit.script
def compute_location_reward_fuzzy(root_pos: Tensor, tar_pos: Tensor, reach_body_pos: Optional[Tensor] = None, near_mask: Optional[Tensor] = None):
    # type: (Tensor, Tensor, Optional[Tensor], Optional[Tensor]) -> Tensor
    pos_err_scale = 2.0
    radius = 0.0025

    if (reach_body_pos is None) or (near_mask is None):
        pos_diff = tar_pos[..., 0:2] - root_pos[..., 0:2]
        pos_err = torch.sum(pos_diff * pos_diff, dim=-1)
    else:
        far_err = torch.sum((tar_pos[..., 0:2] - root_pos[..., 0:2]) * (tar_pos[..., 0:2] - root_pos[..., 0:2]), dim=-1)
        near_err = torch.sum((tar_pos - reach_body_pos) * (tar_pos - reach_body_pos), dim=-1)
        pos_err = torch.where(near_mask, near_err, far_err)

    pos_err = torch.where(pos_err < radius, torch.zeros_like(pos_err), pos_err)
    reward = torch.exp(-pos_err_scale * pos_err)
    return reward

@torch.jit.script
def compute_orientation_reward(root_pos, root_rot, tar_pos, orientation_threshold=0.3): # 0.4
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
        orientation_weight: Weight for orientation reward based on distance [num_envs]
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
    close_threshold = 1.2  # Very close threshold (meters) # 0.3
    moderate_threshold = 6.0  # Moderately close threshold (meters)

    linear_vel_scale = 0.05 # 0.1
    ang_vel_scale = 0.15
    
    # Create distance-based masks
    close_mask = dist_to_target < close_threshold
    moderate_mask = (dist_to_target >= close_threshold) & (dist_to_target < moderate_threshold)
    
    # Initialize penalties
    stability_penalty = torch.zeros_like(root_vel_magnitude)
    
    # Apply linear velocity penalties (penalize translation when close)
    # Maximum penalty when very close: -0.1 * 2.0 * 1.0 = -0.2 (for 1 m/s velocity)

    # don't penalize velocity if it's slower than walking speed
    stability_penalty[close_mask] = -linear_vel_scale * 2.0 * torch.clamp(root_vel_magnitude[close_mask], max=1.0)  # Strong penalty when very close
    stability_penalty[(root_vel_magnitude < sparse_vel_threshold) & close_mask] = 0.0
    if has_moderate_stability_penalty:
        stability_penalty[moderate_mask] = -linear_vel_scale * root_vel_magnitude[moderate_mask]  # Moderate penalty when moderately close
        stability_penalty[(root_vel_magnitude < (sparse_vel_threshold + 1.4)) & moderate_mask] = 0.0
    # Apply angular velocity penalties (penalize rotation when close - prevents circling)
    # Maximum penalty when very close: -0.15 * 2.0 * 1.0 = -0.3 (for 1 rad/s angular velocity)
    # Combined max: -0.2 - 0.3 = -0.5, which is acceptable when location_reward ≈ 0.835
    stability_penalty[close_mask] += -ang_vel_scale * 2.0 * torch.clamp(root_ang_vel_magnitude[close_mask], max=1.0)  # Reduced from 3.0 to 2.0
    stability_penalty[(root_ang_vel_magnitude < sparse_ang_vel_threshold) & close_mask] = 0.0
    if has_moderate_stability_penalty:
        stability_penalty[moderate_mask] += -ang_vel_scale * torch.clamp(root_ang_vel_magnitude[moderate_mask], max=1.0)  # Moderate penalty for rotation when moderately close
        stability_penalty[(root_ang_vel_magnitude < (sparse_ang_vel_threshold + 0.3)) & moderate_mask] = 0.0
    return stability_penalty
