from nap.utils.running_mean_std import RunningMeanStd
from rl_games.algos_torch import torch_ext
from rl_games.common import a2c_common
from rl_games.common import schedulers
from rl_games.common import vecenv

from isaacgym.torch_utils import *

import time
from datetime import datetime
import numpy as np
from torch import optim
import torch
from torch import nn
from nap.env.tasks.humanoid_amp_task import HumanoidAMPTask

import learning.common_agent as common_agent

from tensorboardX import SummaryWriter
import copy
from nap.utils.torch_utils import project_to_norm
import learning.task_datasets as task_datasets
from smpl_sim.utils.math_utils import LinearAnneal

def load_my_state_dict(target, saved_dict):
    for name, param in saved_dict.items():
        if name not in target:
            continue

        if target[name].shape == param.shape:
            target[name].copy_(param)


class TaskAgent(common_agent.CommonAgent):

    def __init__(self, base_name, config):
        super().__init__(base_name, config)
        if self.config.get('use_seq_rl', False):
            # Use the is_rnn to force the dataset to have sequencal format. 
            self.dataset = task_datasets.TaskDataset(self.batch_size, self.minibatch_size, self.is_discrete, True, self.ppo_device, self.seq_len)
        else:
            self.dataset = task_datasets.TaskDataset(self.batch_size, self.minibatch_size, self.is_discrete, self.is_rnn, self.ppo_device, self.seq_len)


        if self.normalize_value:
            self.value_mean_std = RunningMeanStd((1,)).to(self.ppo_device)  # Override and get new value

        self.temp_running_mean = self.vec_env.env.task.temp_running_mean # use temp running mean to make sure the obs used for training is the same as calc gradient.

        # ZL Hack
        if self.vec_env.env.task.fitting:
            print("#################### Fitting and freezing!! ####################")
            checkpoint = torch_ext.load_checkpoint(self.vec_env.env.task.models_path[0])
            
            self.set_stats_weights(checkpoint)  # loads mean std. essential for distilling knowledge. will not load if has a shape mismatch.
            self.freeze_state_weights()  # freeze the mean stds.
            load_my_state_dict(self.model.state_dict(), checkpoint['model'])  # loads everything (model, std, ect.). that can be load from the last model.
            # self.value_mean_std # not freezing value function though.
        
        return
    
    def set_weights(self, weights):
        model_state = {k: v for k, v in weights['model'].items() if '_disc_' not in k}
        self.model.load_state_dict(model_state, strict=False)
        self.set_stats_weights(weights)
        return

    def set_stats_weights(self, weights):
        if self.normalize_input:
            if weights['running_mean_std']['running_mean'].shape == self.running_mean_std.state_dict()['running_mean'].shape:
                self.running_mean_std.load_state_dict(weights['running_mean_std'])
            else:
                print("shape mismatch, can not load input mean std")
                
        if self.normalize_value:
            self.value_mean_std.load_state_dict(weights['reward_mean_std'])

        if self.has_central_value:
            self.central_value_net.set_stats_weights(weights['assymetric_vf_mean_std'])
 
        if self.mixed_precision and 'scaler' in weights:
            self.scaler.load_state_dict(weights['scaler'])
            
    def freeze_state_weights(self):
        if self.normalize_input:
            self.running_mean_std.freeze()
        if self.normalize_value:
            self.value_mean_std.freeze()
        if self.has_central_value:
            raise NotImplementedError()
        if self.mixed_precision:
            raise NotImplementedError()

    def unfreeze_state_weights(self):
        if self.normalize_input:
            self.running_mean_std.unfreeze()
        if self.normalize_value:
            self.value_mean_std.unfreeze()
        if self.has_central_value:
            raise NotImplementedError()
        if self.mixed_precision:
            raise NotImplementedError()

    def init_tensors(self):
        super().init_tensors()

        if self.vec_env.env.task.z_type == "vae":
            B, S, _ = self.experience_buffer.tensor_dict['obses'].shape
            self.experience_buffer.tensor_dict['z_noise'] = torch.zeros(B, S, self.actions_num).to(self.experience_buffer.tensor_dict['obses'])
            self.tensor_list += ['z_noise']
            
        return

    def set_eval(self):
        super().set_eval()
        return

    def set_train(self):
        super().set_train()
        return

    def get_stats_weights(self):
        return super().get_stats_weights()
    

    def play_steps_rnn(self):
        self.set_eval()
        mb_rnn_states = []
        epinfos = []
        self.experience_buffer.tensor_dict['values'].fill_(0)
        self.experience_buffer.tensor_dict['rewards'].fill_(0)
        self.experience_buffer.tensor_dict['dones'].fill_(1)
        step_time = 0.0

        update_list = self.update_list

        batch_size = self.num_agents * self.num_actors
        mb_rnn_masks = None

        mb_rnn_masks, indices, steps_mask, steps_state, play_mask, mb_rnn_states = self.init_rnn_step(batch_size, mb_rnn_states) # mb_rnn_states means "memory bank" rnn states

        ### ZL
        done_indices = []
        terminated_flags = torch.zeros(self.num_actors, device=self.device)
        reward_raw = torch.zeros(1, device=self.device)

        for n in range(self.horizon_length):
            
            
            
            self.obs = self.env_reset(done_indices)
            
            # self.rnn_states[0][:, :, -1] = n; print('debugg!!!!')
            # self.rnn_states[0][:, :, -2] = torch.arange(self.num_actors)
            
            seq_indices, full_tensor = self.process_rnn_indices(mb_rnn_masks, indices, steps_mask, steps_state, mb_rnn_states)  # this should upate mb_rnn_states
            if full_tensor:
                break
            
            if self.has_central_value:
                self.central_value_net.pre_step_rnn(self.last_rnn_indices, self.last_state_indices)

            if self.use_action_masks:
                masks = self.vec_env.get_action_masks()
                res_dict = self.get_masked_action_values(self.obs, masks)
            else:
                res_dict = self.get_action_values(self.obs)
            
            self.rnn_states = res_dict['rnn_states']
            self.experience_buffer.update_data_rnn('obses', indices, play_mask, self.obs['obs'])

            for k in update_list:
                self.experience_buffer.update_data_rnn(k, indices, play_mask, res_dict[k])

            if self.has_central_value:
                self.experience_buffer.update_data_rnn('states', indices[::self.num_agents], play_mask[::self.num_agents] // self.num_agents, self.obs['states'])

            self.obs, rewards, self.dones, infos = self.env_step(res_dict['actions'])
            
                
            shaped_rewards = self.rewards_shaper(rewards)

            if self.value_bootstrap and 'time_outs' in infos:
                shaped_rewards += self.gamma * res_dict['values'] * self.cast_obs(infos['time_outs']).unsqueeze(1).float()
            self.experience_buffer.update_data_rnn('rewards', indices, play_mask, shaped_rewards)
            self.experience_buffer.update_data_rnn('next_obses', indices, play_mask, self.obs['obs'])
            self.experience_buffer.update_data_rnn('dones', indices, play_mask, self.dones.byte())

            ### ZL
            terminated = infos['terminate'].float()
            terminated_flags += terminated
            reward_raw_mean = infos['reward_raw'].mean(dim=0)

            if reward_raw.shape != reward_raw_mean.shape:
                reward_raw = reward_raw_mean
            else:
                reward_raw += reward_raw_mean

            terminated = terminated.unsqueeze(-1)
            input_dict = {"obs": self.obs['obs'], "rnn_states": self.rnn_states}
            next_vals = self._eval_critic(input_dict)  # ZL this has issues? (maybe not, since we are passing the states in.)
            next_vals *= (1.0 - terminated)
            self.experience_buffer.update_data_rnn('next_values', indices, play_mask, next_vals)

            self.current_rewards += rewards
            self.current_lengths += 1
            all_done_indices = self.dones.nonzero(as_tuple=False)
            done_indices = all_done_indices[::self.num_agents]

            self.process_rnn_dones(all_done_indices, indices, seq_indices)

            if self.has_central_value:
                self.central_value_net.post_step_rnn(all_done_indices)

            self.algo_observer.process_infos(infos, done_indices)

            fdones = self.dones.float()
            not_dones = 1.0 - self.dones.float()

            self.game_rewards.update(self.current_rewards[done_indices])
            self.game_lengths.update(self.current_lengths[done_indices])

            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones
            
            done_indices = done_indices[:, 0]
            

        mb_fdones = self.experience_buffer.tensor_dict['dones'].float()
        mb_values = self.experience_buffer.tensor_dict['values']
        mb_next_values = self.experience_buffer.tensor_dict['next_values']

        mb_rewards = self._task_reward_w * self.experience_buffer.tensor_dict['rewards']

        mb_advs = self.discount_values(mb_fdones, mb_values, mb_rewards, mb_next_values)
        mb_returns = mb_advs + mb_values
        
        # self.experience_buffer.tensor_dict['actions']: is num_env, Batch, feat. That's why we swap and flatten, mb_rnn_states is already in that format. 
        batch_dict = self.experience_buffer.get_transformed_list(a2c_common.swap_and_flatten01, self.tensor_list) # swap to step, num_envs, feat
        batch_dict['returns'] = a2c_common.swap_and_flatten01(mb_returns)
        batch_dict['rnn_states'] = mb_rnn_states
        
        batch_dict['rnn_masks'] = mb_rnn_masks # ZL: this should be swap and flattened, but it's all ones for now
        batch_dict['terminated_flags'] = terminated_flags
        batch_dict['reward_raw'] =reward_raw / self.horizon_length
        
        batch_dict['played_frames'] = n * self.num_actors * self.num_agents
        batch_dict['step_time'] = step_time
        

        batch_dict['mb_rewards'] = a2c_common.swap_and_flatten01(mb_rewards)
        
        return batch_dict

    def play_steps(self):
        self.set_eval()
        humanoid_env = self.vec_env.env.task

        epinfos = []
        done_indices = []
        update_list = self.update_list
        terminated_flags = torch.zeros(self.num_actors, device=self.device)
        reward_raw = torch.zeros(1, device=self.device)
        exec_step = humanoid_env.get_diffusion_exec_step()
        chunk_size = humanoid_env.get_diffusion_chunk_size()

        for n in range(self.horizon_length):

            self.obs = self.env_reset(done_indices)
            self.experience_buffer.update_data('obses', n, self.obs['obs'])

            if self.use_action_masks:
                masks = self.vec_env.get_action_masks()
                res_dict = self.get_masked_action_values(self.obs, masks)
            else:
                res_dict = self.get_action_values(self.obs)
            
            if self.epoch_num == 1:
                res_dict['actions'] = torch.randn_like(res_dict['actions'])

            if self.action_bound and hasattr(self, 'actions_low') and hasattr(self, 'actions_high'):
                res_dict['actions'] = torch.clamp(res_dict['actions'], self.actions_low, self.actions_high)

            latent_seed = res_dict['actions']
            chunk_noise = latent_seed.unsqueeze(0).repeat(chunk_size, 1, 1)
            chunk_actions = humanoid_env.sample_diffusion_chunk(chunk_noise)

            for k in update_list:
                self.experience_buffer.update_data(k, n, res_dict[k])

            if self.has_central_value:
                self.experience_buffer.update_data('states', n, self.obs['states'])

            if 'z_noise' in self.experience_buffer.tensor_dict:
                self.experience_buffer.update_data('z_noise', n, latent_seed)

            total_chunk_steps = chunk_actions.shape[0]
            num_envs = chunk_actions.shape[1]
            chunk_done = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
            chunk_terminate_any = torch.zeros_like(chunk_done)
            chunk_lengths = torch.zeros_like(self.current_lengths)
            done_step_idx = torch.full((num_envs,), total_chunk_steps - 1, dtype=torch.long, device=self.device)
            chunk_reward = None
            chunk_raw_reward = None
            obs_history = []
            reward_raw_chunk = None
            last_infos = None

            for step_idx in range(total_chunk_steps):
                action = chunk_actions[step_idx]
                self.obs, rewards, self.dones, infos = self.env_step(action)
                last_infos = infos

                obs_history.append(self.obs['obs'].clone())

                reward_raw_mean = infos['reward_raw'].mean(dim=0)
                if reward_raw_chunk is None:
                    reward_raw_chunk = reward_raw_mean
                else:
                    reward_raw_chunk += reward_raw_mean

                shaped_rewards = self.rewards_shaper(rewards)
                if chunk_reward is None:
                    chunk_reward = torch.zeros_like(shaped_rewards)
                    chunk_raw_reward = torch.zeros_like(rewards)

                active_mask_scalar = (~chunk_done).float()
                chunk_lengths += active_mask_scalar

                if not self.enable_discounted_reward:
                    gamma = 1.0
                else:
                    gamma = self.gamma
                discount_factor = gamma ** step_idx
                discounted_rewards = shaped_rewards * discount_factor

                if discounted_rewards.dim() > 1:
                    chunk_reward = chunk_reward + discounted_rewards * active_mask_scalar.unsqueeze(-1)
                else:
                    chunk_reward = chunk_reward + discounted_rewards * active_mask_scalar

                if rewards.dim() > 1:
                    chunk_raw_reward = chunk_raw_reward + rewards * active_mask_scalar.unsqueeze(-1)
                else:
                    chunk_raw_reward = chunk_raw_reward + rewards * active_mask_scalar

                current_dones = self.dones.bool().view(-1)
                newly_done = (~chunk_done) & current_dones
                done_step_idx[newly_done] = step_idx
                chunk_done = chunk_done | current_dones

                chunk_terminate_any = chunk_terminate_any | infos['terminate'].bool().view(-1)

                if chunk_done.all():
                    break

            obs_stack = torch.stack(obs_history, dim=0)
            max_obs_idx = obs_stack.shape[0] - 1
            gather_idx = done_step_idx.clamp(max=max_obs_idx)
            env_range = torch.arange(obs_stack.shape[1], device=self.device)
            chunk_next_obs = obs_stack[gather_idx, env_range]

            self.experience_buffer.update_data('rewards', n, chunk_reward)
            dones_to_store = chunk_done.unsqueeze(-1) if self.dones.dim() > 1 else chunk_done
            self.experience_buffer.update_data('dones', n, dones_to_store)
            self.experience_buffer.update_data('next_obses', n, chunk_next_obs)

            next_vals = self._eval_critic(self.obs)
            terminate_mask = chunk_terminate_any.float()
            while terminate_mask.dim() < next_vals.dim():
                terminate_mask = terminate_mask.unsqueeze(-1)
            next_vals *= (1.0 - terminate_mask)
            self.experience_buffer.update_data('next_values', n, next_vals)

            self.current_rewards += chunk_raw_reward
            self.current_lengths += chunk_lengths

            all_done_indices = chunk_done.nonzero(as_tuple=False)
            sliced_done = all_done_indices[::self.num_agents]
            if sliced_done.numel() > 0:
                self.game_rewards.update(self.current_rewards[sliced_done])
                self.game_lengths.update(self.current_lengths[sliced_done])

            if last_infos is not None:
                self.algo_observer.process_infos(last_infos, sliced_done)

            not_dones = 1.0 - chunk_done.float()
            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones

            if sliced_done.numel() > 0:
                done_indices = sliced_done[:, 0]
            else:
                done_indices = []

            terminated_flags += chunk_terminate_any.float()

            if reward_raw_chunk is not None:
                if reward_raw.shape != reward_raw_chunk.shape:
                    reward_raw = reward_raw_chunk
                else:
                    reward_raw += reward_raw_chunk

        mb_fdones = self.experience_buffer.tensor_dict['dones'].float()
        mb_values = self.experience_buffer.tensor_dict['values']
        mb_next_values = self.experience_buffer.tensor_dict['next_values']

        mb_rewards = self._task_reward_w * self.experience_buffer.tensor_dict['rewards']
        mb_advs = self.discount_values(mb_fdones, mb_values, mb_rewards, mb_next_values, exec_step)
        mb_returns = mb_advs + mb_values

        batch_dict = self.experience_buffer.get_transformed_list(a2c_common.swap_and_flatten01, self.tensor_list)
        batch_dict['returns'] = a2c_common.swap_and_flatten01(mb_returns)
        batch_dict['terminated_flags'] = terminated_flags
        batch_dict['reward_raw'] =reward_raw / self.horizon_length
        batch_dict['played_frames'] = self.batch_size
        
        batch_dict['mb_rewards'] = a2c_common.swap_and_flatten01(mb_rewards)
        
        return batch_dict

    def prepare_dataset(self, batch_dict):
        dataset_dict = super().prepare_dataset(batch_dict)

        if self.vec_env.env.task.z_type == "vae":
            dataset_dict['z_noise'] = batch_dict['z_noise']
            
        self.dataset.update_values_dict(dataset_dict, rnn_format = True, horizon_length = self.horizon_length, num_envs = self.num_actors)
        # self.dataset.update_values_dict(dataset_dict)

        return

    def train_epoch(self):
        self.pre_epoch(self.epoch_num)
        play_time_start = time.time()

        ### ZL: do not update state weights during play

        with torch.no_grad():
            if self.is_rnn:
                batch_dict = self.play_steps_rnn()
            else:
                batch_dict = self.play_steps()

        play_time_end = time.time()
        update_time_start = time.time()
        rnn_masks = batch_dict.get('rnn_masks', None)

        self.set_train()

        self.curr_frames = batch_dict.pop('played_frames')
        
        self.prepare_dataset(batch_dict)
        self.algo_observer.after_steps()

        if self.has_central_value:
            self.train_central_value()

        train_info = None

        # if self.is_rnn:
        # frames_mask_ratio = rnn_masks.sum().item() / (rnn_masks.nelement())

        for _ in range(0, self.mini_epochs_num):
            ep_kls = []
            for i in range(len(self.dataset)):
                curr_train_info = self.train_actor_critic(self.dataset[i])

                if self.schedule_type == 'legacy':
                    if self.multi_gpu:
                        curr_train_info['kl'] = self.hvd.average_value(curr_train_info['kl'], 'ep_kls')
                    self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, 0, curr_train_info['kl'].item())
                    self.update_lr(self.last_lr)

                if (train_info is None):
                    train_info = dict()
                    for k, v in curr_train_info.items():
                        train_info[k] = [v]
                else:
                    for k, v in curr_train_info.items():
                        train_info[k].append(v)

            av_kls = torch_ext.mean_list(train_info['kl'])

            if self.schedule_type == 'standard':
                if self.multi_gpu:
                    av_kls = self.hvd.average_value(av_kls, 'ep_kls')
                self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, 0, av_kls.item())
                self.update_lr(self.last_lr)

        if self.schedule_type == 'standard_epoch':
            if self.multi_gpu:
                av_kls = self.hvd.average_value(torch_ext.mean_list(train_info['kl']), 'ep_kls')
            self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, 0, av_kls.item())
            self.update_lr(self.last_lr)
            
        update_time_end = time.time()
        play_time = play_time_end - play_time_start
        update_time = update_time_end - update_time_start
        total_time = update_time_end - play_time_start

        train_info['play_time'] = play_time
        train_info['update_time'] = update_time
        train_info['total_time'] = total_time
        train_info['terminated_flags'] = batch_dict['terminated_flags']
        train_info['reward_raw'] = batch_dict['reward_raw']
        train_info['mb_rewards'] = batch_dict['mb_rewards']
        train_info['returns'] = batch_dict['returns']
        self._record_train_batch_info(batch_dict, train_info)
        self.post_epoch(self.epoch_num)
        
        return train_info

    def pre_epoch(self, epoch_num):
        # print("freeze running mean/std")

        if self.vec_env.env.task.humanoid_type in ["smpl", "smplh", "smplx"]:
            humanoid_env = self.vec_env.env.task
            if (epoch_num > 1) and epoch_num % humanoid_env.shape_resampling_interval == 1: # + 1 to evade the evaluations. 
            # if (epoch_num > 0) and epoch_num % humanoid_env.shape_resampling_interval == 0 and not (epoch_num % (self.save_freq)): # Remove the resampling for this. 
                # Different from AMP, always resample motion no matter the motion type.
                print("Resampling Shape")
                humanoid_env.resample_motions()
                # self.current_rewards # Fixing these values such that they do not get whacked by the
                # self.current_lengths
            if humanoid_env.getup_schedule:
                humanoid_env.update_getup_schedule(epoch_num, getup_udpate_epoch=humanoid_env.getup_udpate_epoch)
                if epoch_num > humanoid_env.getup_udpate_epoch:
                    self._task_reward_w = 0.5
                else:
                    self._task_reward_w = 0

        self.running_mean_std_temp = copy.deepcopy(self.running_mean_std)  # Freeze running mean/std, so that the actor does not use the updated mean/std
        self.running_mean_std_temp.freeze()

    def post_epoch(self, epoch_num):
        self.running_mean_std_temp = copy.deepcopy(self.running_mean_std)  # Unfreeze running mean/std
        self.running_mean_std_temp.freeze()
        

    def _preproc_obs(self, obs_batch, use_temp=False):
        if type(obs_batch) is dict:
            for k, v in obs_batch.items():
                obs_batch[k] = self._preproc_obs(v, use_temp = use_temp)
        else:
            if obs_batch.dtype == torch.uint8:
                obs_batch = obs_batch.float() / 255.0

        if self.normalize_input:
            obs_batch_proc = obs_batch[:, :self.running_mean_std.mean_size]
            if use_temp:
                obs_batch_out = self.running_mean_std_temp(obs_batch_proc)
                obs_batch_orig = self.running_mean_std(obs_batch_proc)  # running through mean std, but do not use its value. use temp
            else:
                obs_batch_out = self.running_mean_std(obs_batch_proc)  # running through mean std, but do not use its value. use temp
            obs_batch_out = torch.cat([obs_batch_out, obs_batch[:, self.running_mean_std.mean_size:]], dim=-1)

        return obs_batch_out

    def calc_gradients(self, input_dict):
        self.set_train()

        value_preds_batch = input_dict['old_values']
        old_action_log_probs_batch = input_dict['old_logp_actions']
        advantage = input_dict['advantages']
        old_mu_batch = input_dict['mu']
        old_sigma_batch = input_dict['sigma']
        return_batch = input_dict['returns']
        actions_batch = input_dict['actions']
        obs_batch = input_dict['obs']
        obs_batch_processed = self._preproc_obs(obs_batch, use_temp=self.temp_running_mean)
        input_dict['obs_processed'] = obs_batch_processed

        lr = self.last_lr
        kl = 1.0
        lr_mul = 1.0
        curr_e_clip = lr_mul * self.e_clip
        
        self.train_result = {}
        batch_dict = {
            'is_train': True,
            'prev_actions': actions_batch,
            'obs': obs_batch_processed,
            "obs_orig": obs_batch,
        }
    
        rnn_masks = None
        rnn_len = self.horizon_length
        rnn_len = 1
        if self.is_rnn:
            rnn_masks = input_dict['rnn_masks']
            batch_dict['rnn_states'] = input_dict['rnn_states']
            batch_dict['seq_length'] = rnn_len
            
            
        with torch.cuda.amp.autocast(enabled=self.mixed_precision):
            res_dict = self.model(batch_dict) # current model if RNN, has BPTT enabled. 
            
            action_log_probs = res_dict['prev_neglogp']
            values = res_dict['values']
            entropy = res_dict['entropy']
            mu = res_dict['mus']
            sigma = res_dict['sigmas']

            if not rnn_masks is None:
                rnn_mask_bool = rnn_masks.squeeze().bool()
                old_action_log_probs_batch, action_log_probs, advantage, values, entropy, mu, sigma, return_batch, old_mu_batch, old_sigma_batch = \
                    old_action_log_probs_batch[rnn_mask_bool], action_log_probs[rnn_mask_bool], advantage[rnn_mask_bool], values[rnn_mask_bool], \
                        entropy[rnn_mask_bool], mu[rnn_mask_bool], sigma[rnn_mask_bool], return_batch[rnn_mask_bool], old_mu_batch[rnn_mask_bool], old_sigma_batch[rnn_mask_bool]
                
                # flatten values for computing loss
                
            a_info = self._actor_loss(old_action_log_probs_batch, action_log_probs, advantage, curr_e_clip)
            a_loss = a_info['actor_loss']

            c_info = self._critic_loss(value_preds_batch, values, curr_e_clip, return_batch, self.clip_value)
            c_loss = c_info['critic_loss']

            b_loss = self.bound_loss(mu)

            a_loss = torch.mean(a_loss)
            c_loss = torch.mean(c_loss)
            b_loss = torch.mean(b_loss)
            entropy = torch.mean(entropy)

            loss = a_loss + self.critic_coef * c_loss - self.entropy_coef * entropy + self.bounds_loss_coef * b_loss
            
            a_clip_frac = torch.mean(a_info['actor_clipped'].float())

            a_info['actor_loss'] = a_loss
            a_info['actor_clip_frac'] = a_clip_frac
            c_info['critic_loss'] = c_loss

            if self.multi_gpu:
                self.optimizer.zero_grad()
            else:
                for param in self.model.parameters():
                    param.grad = None

        self.scaler.scale(loss).backward()
        
        with torch.no_grad():
            reduce_kl = not self.is_rnn
            kl_dist = torch_ext.policy_kl(mu.detach(), sigma.detach(), old_mu_batch, old_sigma_batch, reduce_kl)
            if self.is_rnn:
                kl_dist = kl_dist.mean()
        
        #TODO: Refactor this ugliest code of the year
        if self.truncate_grads:
            if self.multi_gpu:
                self.optimizer.synchronize()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
                with self.optimizer.skip_synchronize():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            else:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
        else:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        
        self.train_result.update( {'entropy': entropy, 'kl': kl_dist, 'last_lr': self.last_lr, 'lr_mul': lr_mul, 'b_loss': b_loss})
        self.train_result.update(a_info)
        self.train_result.update(c_info)

        return

    def _load_config_params(self, config):
        super()._load_config_params(config)

        self._task_reward_w = config.get('task_reward_w', 1.0)
        self.enable_discounted_reward = config.get('enable_discounted_reward', True)
        return

    def _build_net_config(self):
        config = super()._build_net_config()
        config['task_obs_size_detail'] = self.vec_env.env.task.get_task_obs_size_detail()
        if self.vec_env.env.task.has_task:
            config['self_obs_size'] = self.vec_env.env.task.get_self_obs_size()
            config['task_obs_size'] = self.vec_env.env.task.get_task_obs_size()

        return config

    def _oracle_loss(self, obs):
        oracle_a, _ = self.oracle_model.a2c_network.eval_actor({"obs": obs})
        model_a, _ = self.model.a2c_network.eval_actor({"obs": obs})
        oracle_loss = (oracle_a - model_a).pow(2).mean(dim=-1) * 50
        return {'oracle_loss': oracle_loss}

    def _get_reward_names(self, num_rewards):
        """Get informative names for reward components based on task type."""
        try:
            task = self.vec_env.env.task
            task_class_name = task.__class__.__name__
            
            # Try to get reward names from task if it has a method
            if hasattr(task, 'get_reward_names'):
                names = task.get_reward_names()
                if names and len(names) == num_rewards:
                    return names
            
            # Map task class names to reward component names
            reward_name_map = {
                'HumanoidReach': ['reach_pos'],
                'HumanoidReachZ': ['reach_pos'] + (['orientation'] if hasattr(task, 'orientation_reward') and task.orientation_reward else []) + (['stability'] if hasattr(task, 'stability_reward') and task.stability_reward else []) + (['sparse_success_bonus'] if hasattr(task, 'use_success_sparse_reward') and task.use_success_sparse_reward else []),
                'HumanoidSpeed': ['speed'] + (['power'] if hasattr(task, 'power_reward') and task.power_reward else []) + (['power_usage'] if hasattr(task, 'power_usage_reward') and task.power_usage_reward else []),
                'HumanoidVelocity': ['speed'] + (['power'] if hasattr(task, 'power_reward') and task.power_reward else []) + (['power_usage'] if hasattr(task, 'power_usage_reward') and task.power_usage_reward else []),
                'HumanoidVelocityZ': ['speed'] + (['power'] if hasattr(task, 'power_reward') and task.power_reward else []) + (['power_usage'] if hasattr(task, 'power_usage_reward') and task.power_usage_reward else []),
                'HumanoidVelocityTerrain': ['speed'] + (['power'] if hasattr(task, 'power_reward') and task.power_reward else []) + (['power_usage'] if hasattr(task, 'power_usage_reward') and task.power_usage_reward else []),
                'HumanoidVelocityTerrainZ': ['speed'] + (['power'] if hasattr(task, 'power_reward') and task.power_reward else []) + (['power_usage'] if hasattr(task, 'power_usage_reward') and task.power_usage_reward else []),
                'HumanoidTrajTerrain': ['location', 'power'],
                'HumanoidTrajTerrainZ': ['location', 'power'],
                'HumanoidReachTerrain': ['location', 'power'],
                'HumanoidReachTerrainZ': ['location', 'power', 'orientation', 'stability', 'sparse_success_bonus'],
                'HumanoidSit': ['sit_dist', 'upright', 'sit_sparse'],
                'HumanoidSitZ': ['sit_dist', 'upright', 'sit_sparse'],
            }
            
            if task_class_name in reward_name_map:
                names = reward_name_map[task_class_name]
                # Adjust length if needed
                if len(names) == num_rewards:
                    return names
                elif len(names) < num_rewards:
                    # Pad with generic names if we have more rewards than expected
                    return names + [f'reward_{i}' for i in range(len(names), num_rewards)]
                else:
                    # Truncate if we have fewer rewards than expected
                    return names[:num_rewards]
            
            # Fallback: use generic names based on common patterns
            return [f'reward_{i}' for i in range(num_rewards)]
        except Exception as e:
            # If anything fails, return generic names
            return [f'reward_{i}' for i in range(num_rewards)]
    
    def _assemble_train_info(self, train_info, frame):
        train_info_dict = super()._assemble_train_info(train_info, frame)
        
        # Get exec_step for normalization
        humanoid_env = self.vec_env.env.task
        exec_step = humanoid_env.get_diffusion_exec_step() if hasattr(humanoid_env, "get_diffusion_exec_step") else 1

        # Returns
        if "returns" in train_info:
            train_info_dict['returns/mean'] = train_info['returns'].mean().item() / exec_step
            
        # Rewards
        if "mb_rewards" in train_info:
            train_info_dict['rewards/mb_rewards'] = train_info['mb_rewards'].mean().item() / exec_step
        
        # if 'terminated_flags' in train_info:
        #     train_info_dict["success_rate"] =  1 - torch.mean((train_info['terminated_flags'] > 0).float()).item()
        
        # Individual reward components
        if "reward_raw" in train_info:
            reward_raw = train_info['reward_raw']
            if isinstance(reward_raw, torch.Tensor):
                # Handle different tensor dimensions
                if reward_raw.dim() == 0:
                    # Scalar tensor
                    reward_values = [reward_raw.cpu().numpy().item()]
                    num_rewards = 1
                elif reward_raw.dim() == 1:
                    # 1D tensor: [num_reward_components] - already averaged or single env
                    reward_values = reward_raw.cpu().numpy().tolist()
                    num_rewards = len(reward_values)
                elif reward_raw.dim() == 2:
                    # 2D tensor: [num_envs, num_reward_components] - need to average across envs
                    # Take mean across environments (dim 0) to get [num_reward_components]
                    reward_mean = reward_raw.mean(dim=0)  # Shape: [num_reward_components]
                    reward_values = reward_mean.cpu().numpy().tolist()
                    num_rewards = len(reward_values)
                else:
                    # Higher dimensions - flatten or take mean as needed
                    reward_values = reward_raw.cpu().numpy().flatten().tolist()
                    num_rewards = len(reward_values)
            else:
                reward_values = reward_raw if isinstance(reward_raw, list) else [reward_raw]
                num_rewards = len(reward_values)
            
            reward_names = self._get_reward_names(num_rewards)
            for idx, v in enumerate(reward_values):
                reward_name = reward_names[idx] if idx < len(reward_names) else f'reward_{idx}'
                train_info_dict[f"rewards/{reward_name}"] = v / exec_step
        
        # Losses
        if "sym_loss" in train_info:
            train_info_dict['losses/sym_loss'] = torch_ext.mean_list(train_info['sym_loss']).item()
        return train_info_dict
