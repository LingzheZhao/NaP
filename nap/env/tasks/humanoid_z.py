import torch
import nap.env.tasks.humanoid as humanoid
from typing import OrderedDict

from isaacgym.torch_utils import *
from rl_games.algos_torch import torch_ext

from nap.learning.network_loader import load_z_decoder

from UniPhys.uniphys.algorithms.diffusion_forcing.df_humanoid_helper import DiffusionForcingHumanoid
import numpy as np
HACK_MOTION_SYNC = False

class HumanoidZ(humanoid.Humanoid):

    def initialize_z_models(self):
        self.z_type = "vae"

        check_points = [torch_ext.load_checkpoint(ck_path) for ck_path in self.models_path]
        
        self.z_all = self.cfg['env'].get("z_all", False)
        self._diff_exec_step = 4
        self.embedding_size = self.cfg['env'].get("embedding_size", 254)
        self.decoder = load_z_decoder(check_points[0], activation="silu", z_type=self.z_type, device=self.device)
            
        self.power_acc = torch.zeros((self.num_envs, 2)).to(self.device)
        self.power_usage_coefficient = self.cfg["env"].get("power_usage_coefficient", 0.005)

        self.running_mean, self.running_var = check_points[-1]['running_mean_std']['running_mean'], check_points[-1]['running_mean_std']['running_var']

        stats_path = self.cfg['env'].get("uniphys_global_stats_path")
        if stats_path is None:
            raise ValueError("uniphys_global_stats_path must be set in env config")
        stats = np.load(stats_path, allow_pickle=True)[()]
        self.state_mean = stats['Mean']
        self.state_std = stats['Std']
        self.action_mean = stats['ActionMean']
        self.action_std = stats['ActionStd']
        self.z_mean = stats['zMean']
        self.z_std = stats['zStd']
        self._load_uniphys_model()


    def _load_uniphys_model(self):
        """Load UniPhys diffusion model for prior generation"""
        try:
            uniphys_model_path = self.cfg['env'].get("uniphys_model_path", None)
            uniphys_config = self.cfg['env'].get("uniphys_config", None)
            
            if uniphys_model_path is None or uniphys_config is None:
                raise ValueError("No UniPhys model path or config specified")
                
            self.uniphys_model = DiffusionForcingHumanoid(uniphys_config)
            self.uniphys_model.load_checkpoint(uniphys_model_path)
            print("[UniPhys] UniPhys model loaded")
            # Set normalization stats
            self.uniphys_model.set_normalization_stats(
                action_mean=self.z_mean,
                action_std=self.z_std,
                state_mean=self.state_mean,
                state_std=self.state_std
            )
            print(f"[UniPhys] UniPhys model normalization stats set")
            self.uniphys_model.num_envs = self.num_envs
            self.uniphys_model.to(self.device)
            self.uniphys_model.eval()
            # self.uniphys_model = torch.compile(self.uniphys_model)
            self.uniphys_model._clear_hist_buffer()
            self._diff_exec_step = getattr(self.uniphys_model, "exec_step", 4)
            self._diff_chunk_size = getattr(self.uniphys_model, "chunk_size", 4)

        except Exception as e:
            import traceback
            print("[UniPhys] Error loading UniPhys model:", repr(e))
            traceback.print_exc()
            raise

    def get_diffusion_exec_step(self):
        return int(getattr(self, "_diff_exec_step", 4))
    
    def get_diffusion_chunk_size(self):
        return int(getattr(self, "_diff_chunk_size", 4))

    def sample_diffusion_chunk(self, noise_chunk):
        chunk_size = self.get_diffusion_chunk_size()
        exec_step = self.get_diffusion_exec_step()
        if noise_chunk.dim() == 2:
            noise_chunk = noise_chunk.unsqueeze(0).repeat(chunk_size, 1, 1)
        if noise_chunk.shape[0] != chunk_size:
            raise ValueError(f"Expected chunk length {chunk_size}, got {noise_chunk.shape[0]}")

        noise_chunk = noise_chunk.to(self.device)
        actions_chunk, _ = self.uniphys_model.predict_chunk(chunk_noise=noise_chunk, num_steps=exec_step)

        return actions_chunk

    def _update_state_buffers(self):
        """Update all state buffers with current environment state - called after each step"""
        try:
            # Update buffers with current state (similar to UniPhys interact function)
            self.uniphys_model.root_state_buffer.add(self._root_states[self._humanoid_actor_ids].clone())
            self.uniphys_model.dof_state_buffer.add(self._dof_state.reshape(self.num_envs, -1, 2).clone())
            self.uniphys_model.joint_pos_buffer.add(self._rigid_body_pos.clone())
            self.uniphys_model.action_buffer.add(self.action_z.clone())
                
        except Exception as e:
            print(f"Error updating state buffers: {e}")
            print(f"Buffer lengths: root={len(self.uniphys_model.root_state_buffer.buffer)}, dof={len(self.uniphys_model.dof_state_buffer.buffer)}")

    def _setup_character_props_z(self):
        self.embedding_size = self.cfg['env'].get("embedding_size", 254)
        self._num_actions = self.embedding_size
        return

    def get_task_obs_size_detail(self):
        task_obs_detail = super().get_task_obs_size_detail()
        task_obs_detail.update(self.get_task_obs_size_detail_z())
        return task_obs_detail

    def get_task_obs_size_detail_z(self):
        task_obs_detail = OrderedDict()

        task_obs_detail['proj_norm'] = self.cfg['env'].get("proj_norm", True)
        task_obs_detail['embedding_norm'] = self.cfg['env'].get("embedding_norm", 3)
        task_obs_detail['embedding_size'] = self.cfg['env'].get("embedding_size", 256)
        task_obs_detail['z_readout'] = self.cfg['env'].get("z_readout", False)
        task_obs_detail['z_type'] = "vae"
        task_obs_detail['num_unique_motions'] = self._motion_lib._num_unique_motions
        return task_obs_detail

    def _get_normalized_self_obs(self):
        self_obs_size = self.get_self_obs_size()
        mean = self.running_mean.float()[:self_obs_size]
        var = self.running_var.float()[:self_obs_size]
        return (self.obs_buf[:, :self_obs_size] - mean) / torch.sqrt(var + 1e-5)

    def _decode_action_z(self, action_z, self_obs):
        if self.z_all:
            return self.decoder.decoder(action_z)
        self_obs = torch.clamp(self_obs, min=-5.0, max=5.0)
        return self.decoder.decoder(torch.cat([self_obs, action_z], dim=-1))

    def compute_z_actions(self, action_z):
        with torch.no_grad():
            self_obs = self._get_normalized_self_obs()
            return self._decode_action_z(action_z, self_obs)
    
    def step_z(self, action_z):
        self.action_z = action_z

        actions = self.compute_z_actions(action_z)

        # apply actions
        self.pre_physics_step(actions)

        # step physics and render each frame
        self._physics_step()

        # to fix!
        if self.device == 'cpu':
            self.gym.fetch_results(self.sim, True)

        # compute observations, rewards, resets, ...
        self.post_physics_step()
        self._update_state_buffers()
        

        if self.dr_randomizations.get('observations', None):
            self.obs_buf = self.dr_randomizations['observations']['noise_lambda'](self.obs_buf)

    def _reset_envs(self, env_ids):
        """For clearing uniphys state buffers on episode reset"""
        end_env_ids = env_ids

        # Call parent reset method (resets sim state and clears flags)
        super()._reset_envs(env_ids)

        # Overwrite UniPhys buffers ONLY for ended envs with the new reset state;
        # also put mean z-action for those envs.
        if len(self.uniphys_model.root_state_buffer.buffer) > 0:
            try:
                # ensure end_env_ids is a tensor
                if not isinstance(end_env_ids, torch.Tensor):
                    end_env_ids = torch.tensor(end_env_ids, device=self.device, dtype=torch.long)
                if end_env_ids.numel() > 0:
                    # Current post-reset states
                    curr_root_state = self._root_states[self._humanoid_actor_ids].clone()
                    curr_dof_state = self._dof_state.reshape(self.num_envs, -1, 2).clone()
                    curr_joint_pos = self._rigid_body_pos.clone()

                    # Zero action z for all failed envs
                    emb_size = self.cfg['env'].get("embedding_size", 32)
                    mean_z = torch.from_numpy(self.uniphys_model.a_mean).cuda().repeat(self.num_envs, 1)

                    # Helper to overwrite per-timestep buffers at failed env indices
                    def _overwrite_buffer(buffer_list, new_tensor):
                        for t in range(len(buffer_list)):
                            buf_t = buffer_list[t]
                            buf_t[end_env_ids] = new_tensor[end_env_ids]

                    _overwrite_buffer(self.uniphys_model.root_state_buffer.buffer, curr_root_state)
                    _overwrite_buffer(self.uniphys_model.dof_state_buffer.buffer, curr_dof_state)
                    _overwrite_buffer(self.uniphys_model.joint_pos_buffer.buffer, curr_joint_pos)
                    _overwrite_buffer(self.uniphys_model.action_buffer.buffer, mean_z)
            except Exception as e:
                print(f"[UniPhys] Buffer overwrite on reset failed: {e}")