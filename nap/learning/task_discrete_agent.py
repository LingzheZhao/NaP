"""F4 categorical (quantized-eta) PPO navigator agent.

Derives from the DISCRETE lineage (``CommonDiscreteAgent`` ==
``a2c_discrete.DiscreteA2CAgent``), NOT from the continuous ``TaskAgent``: the
env's ``embedding_size: [M]`` builds a one-element ``Tuple(Discrete(M))``, so
rl_games sets ``actions_num == [M]``, ``is_multi_discrete == True`` and the
Box-only continuous ``_setup_action_space`` / continuous experience buffer /
continuous dataset would fail at construction. See
``docs/team/gpt_5_6_sol_max_v4_build_design_review.md`` findings 1-3.

This agent PORTS the distribution-neutral ``TaskAgent`` behavior explicitly onto
the discrete lifecycle:

* prefix-only ``_preproc_obs`` + a TASK-sized ``RunningMeanStd``
  (``get_running_mean_size()``), NOT the discrete base's full-observation
  normalizer -- so the task/hint tail the F4 comparison holds fixed is treated
  identically to the continuous arm;
* the chunk rollout with reward / effective-discount GAE (``exec_step`` aware);
* the task hooks (pre/post epoch running-mean freeze, motion resampling) and
  logging;
* a FROZEN categorical approximate-KL scalar for ``train_info['kl']`` (the
  KL-adaptive schedule always needs a scalar, even under the constant schedule).

The PPO gradient uses the pinned rl_games 1.1.4 multi-discrete distribution
(through the stock ``ModelA2CMultiDiscrete`` -- Categorical log-prob / entropy)
with the SAME actor / critic / entropy weighting as the continuous
``CommonAgent`` (minus the Gaussian bounds term, which has no discrete analogue),
and adapts the result into NaP's train-info dict.

The frozen F4 recipe REFUSES RNN, ``use_seq_rl``, oracle/fitting, action masks,
central-value and multi-GPU (assert-off) -- none are implemented/validated here.

Python-3.8 compatible. Imports only ``learning.common_agent`` (rl_games, no
isaacgym) + the torch-only chunk helper, so ``discrete_ppo_losses`` and the
model/network are unit-testable on CPU without the Isaac Gym env.
"""

import copy
import time

import numpy as np
import torch
from torch import nn
from torch import optim

from rl_games.algos_torch import torch_ext
from rl_games.common import a2c_common

import learning.common_agent as common_agent
import learning.task_datasets as task_datasets
from learning.task_discrete_chunk import build_discrete_chunk_actions
from nap.utils.running_mean_std import RunningMeanStd


def discrete_ppo_losses(res_dict, old_neglogp, advantage, value_preds, returns,
                        curr_e_clip, clip_value, critic_coef, entropy_coef):
    """rl_games 1.1.4 multi-discrete PPO objective -> NaP train-info sub-dict.

    ``res_dict`` is the ``ModelA2CMultiDiscrete`` ``is_train=True`` output
    (``prev_neglogp`` == categorical NEGATIVE log-prob, ``values``, ``entropy``).
    The clip math is the pinned rl_games / NaP PPO actor+critic loss; the loss
    assembly keeps the continuous arm's ``critic_coef`` / ``entropy_coef``
    weighting so only the head distribution differs (no Gaussian bounds term).

    Returns ``(loss, info)`` where ``info`` carries scalar tensors
    ``actor_loss / critic_loss / entropy / actor_clip_frac / kl`` (module-level
    so a synthetic optimizer-update test can exercise it without the env).
    """
    action_neglogp = res_dict['prev_neglogp']
    values = res_dict['values']
    entropy = res_dict['entropy']

    ratio = torch.exp(old_neglogp - action_neglogp)
    surr1 = advantage * ratio
    surr2 = advantage * torch.clamp(ratio, 1.0 - curr_e_clip, 1.0 + curr_e_clip)
    a_loss = torch.max(-surr1, -surr2)
    clipped = (torch.abs(ratio - 1.0) > curr_e_clip).detach()

    if clip_value:
        value_pred_clipped = value_preds + \
            (values - value_preds).clamp(-curr_e_clip, curr_e_clip)
        value_losses = (values - returns) ** 2
        value_losses_clipped = (value_pred_clipped - returns) ** 2
        c_loss = torch.max(value_losses, value_losses_clipped)
    else:
        c_loss = (returns - values) ** 2

    a_loss = torch.mean(a_loss)
    c_loss = torch.mean(c_loss)
    entropy = torch.mean(entropy)

    loss = a_loss + critic_coef * c_loss - entropy_coef * entropy

    with torch.no_grad():
        # frozen categorical approximate-KL (rl_games 1.1.4 discrete proxy):
        # 0.5 * E[(old_neglogp - new_neglogp)^2]. The KL-adaptive scheduler
        # always calls .item() on this, even under the constant schedule.
        kl = torch.mean(0.5 * (old_neglogp - action_neglogp) ** 2)
        clip_frac = torch.mean(clipped.float())

    info = {
        'actor_loss': a_loss,
        'critic_loss': c_loss,
        'entropy': entropy,
        'actor_clip_frac': clip_frac,
        'kl': kl,
    }
    return loss, info


class TaskDiscreteAgent(common_agent.CommonDiscreteAgent):

    def __init__(self, base_name, config):
        # Discrete lifecycle: DiscreteA2CBase sets is_discrete=True,
        # is_multi_discrete + actions_num=[M] from the Tuple action space, and
        # builds the vec_env.
        a2c_common.DiscreteA2CBase.__init__(self, base_name, config)
        self.cfg = config
        self.exp_name = self.cfg['train_dir'].split('/')[-1]

        self._load_config_params(config)
        self._setup_action_space()
        self.bounds_loss_coef = config.get('bounds_loss_coef', None)
        self.clip_actions = config.get('clip_actions', True)
        self._save_intermediate = config.get('save_intermediate', False)

        task = self.vec_env.env.task
        self._refuse_unsupported(config, task)

        net_config = self._build_net_config()

        # PREFIX-ONLY task-sized normalizer (get_running_mean_size()), matching
        # TaskAgent -- NOT the discrete base's full-observation normalizer. Must
        # be built BEFORE self.network.build: the z-reader network reads
        # mean_std.running_mean/var at construction.
        if not self.normalize_input:
            raise AssertionError(
                "F4 discrete recipe requires normalize_input=True (the z-reader "
                "network consumes mean_std.running_mean at build time)")
        obs_shape = torch_ext.shape_whc_to_cwh(task.get_running_mean_size())
        self.running_mean_std = RunningMeanStd(obs_shape).to(self.ppo_device)
        net_config['mean_std'] = self.running_mean_std

        self.model = self.network.build(net_config)
        self.model.to(self.ppo_device)
        self.states = None

        self.init_rnn_from_model(self.model)
        if self.is_rnn:
            raise AssertionError("F4 discrete recipe is non-RNN only")
        self.last_lr = float(self.last_lr)
        self.optimizer = optim.Adam(
            self.model.parameters(), float(self.last_lr), eps=1e-08,
            weight_decay=self.weight_decay)

        self.use_experimental_cv = self.config.get('use_experimental_cv', True)
        self.dataset = task_datasets.TaskDataset(
            self.batch_size, self.minibatch_size, self.is_discrete,
            self.is_rnn, self.ppo_device, self.seq_len)

        # value normalizer, matching the continuous TaskAgent override.
        if self.normalize_value:
            self.value_mean_std = RunningMeanStd((1,)).to(self.ppo_device)

        # freeze running-mean during calc_gradient (use_temp), like TaskAgent.
        self.temp_running_mean = task.temp_running_mean

        self.algo_observer.after_init(self)
        self._last_action_stats = None

        self._assert_discrete_contract(task)
        return

    # ------------------------------------------------------------------ guards
    def _refuse_unsupported(self, config, task):
        if config.get('use_seq_rl', False):
            raise AssertionError("F4 discrete recipe refuses use_seq_rl")
        if self.use_action_masks:
            raise AssertionError("F4 discrete recipe refuses action masks")
        if self.has_central_value:
            raise AssertionError("F4 discrete recipe refuses a central value net")
        if self.multi_gpu:
            raise AssertionError("F4 discrete recipe refuses multi_gpu")
        if getattr(task, 'fitting', False):
            raise AssertionError("F4 discrete recipe refuses oracle/fitting")
        detail = task.get_task_obs_size_detail()
        if detail.get('vae_prior_policy', False):
            raise AssertionError(
                "F4 discrete recipe forbids vae_prior_policy (Gaussian branch)")

    def _assert_discrete_contract(self, task):
        action_space = self.env_info['action_space']
        from gym import spaces
        if not isinstance(action_space, spaces.Tuple):
            raise AssertionError(
                "F4 requires a Tuple(Discrete(M)) action space; got {}".format(
                    type(action_space)))
        if len(action_space) != 1:
            raise AssertionError(
                "F4 requires a ONE-element Tuple(Discrete(M)); got Tuple len "
                "{}".format(len(action_space)))
        if not (isinstance(self.actions_num, list) and len(self.actions_num) == 1):
            raise AssertionError(
                "expected actions_num == [M]; got {!r}".format(self.actions_num))
        if not self.is_multi_discrete:
            raise AssertionError("expected is_multi_discrete=True")
        m = int(self.actions_num[0])
        net = self.model.a2c_network
        if int(getattr(net, 'codebook_M', -1)) != m:
            raise AssertionError(
                "network codebook_M {} != actions_num[0] {}".format(
                    getattr(net, 'codebook_M', None), m))
        # codebook M equality against the INSTALLED serving prior (the patched
        # PhysNavCategoricalPrior); num_codes is the frozen eta codebook size.
        prior = getattr(task, 'uniphys_model', None)
        num_codes = getattr(prior, 'num_codes', None)
        if num_codes is not None and int(num_codes) != m:
            raise AssertionError(
                "installed codebook M {} != Discrete(M={}) action space".format(
                    int(num_codes), m))
        print("[task_discrete] agent contract OK | Tuple(Discrete(M={})) | "
              "actions_num={} | is_multi_discrete={} | prefix-normalizer size="
              "{} | codebook M (prior)={}".format(
                  m, self.actions_num, self.is_multi_discrete,
                  self.running_mean_std.mean_size, num_codes))

    # ------------------------------------------------------- weights / normalize
    def set_weights(self, weights):
        model_state = {k: v for k, v in weights['model'].items()
                       if '_disc_' not in k}
        self.model.load_state_dict(model_state, strict=False)
        self.set_stats_weights(weights)
        return

    def set_stats_weights(self, weights):
        if self.normalize_input:
            if weights['running_mean_std']['running_mean'].shape == \
                    self.running_mean_std.state_dict()['running_mean'].shape:
                self.running_mean_std.load_state_dict(weights['running_mean_std'])
            else:
                print("shape mismatch, can not load input mean std")
        if self.normalize_value:
            self.value_mean_std.load_state_dict(weights['reward_mean_std'])
        if self.mixed_precision and 'scaler' in weights:
            self.scaler.load_state_dict(weights['scaler'])

    def get_stats_weights(self):
        return super().get_stats_weights()

    def freeze_state_weights(self):
        if self.normalize_input:
            self.running_mean_std.freeze()
        if self.normalize_value:
            self.value_mean_std.freeze()

    def unfreeze_state_weights(self):
        if self.normalize_input:
            self.running_mean_std.unfreeze()
        if self.normalize_value:
            self.value_mean_std.unfreeze()

    # ------------------------------------------------------------------ tensors
    def init_tensors(self):
        # Discrete experience buffer (actions stored as long [H, N, 1]); the
        # continuous ``z_noise`` field is OMITTED for the categorical arm.
        super().init_tensors()
        return

    # -------------------------------------------------------------- preproc obs
    def _preproc_obs(self, obs_batch, use_temp=False):
        if type(obs_batch) is dict:
            for k, v in obs_batch.items():
                obs_batch[k] = self._preproc_obs(v, use_temp=use_temp)
        else:
            if obs_batch.dtype == torch.uint8:
                obs_batch = obs_batch.float() / 255.0

        if self.normalize_input:
            # normalize ONLY the donor running-mean prefix; append the
            # task/hint tail RAW (identical to the continuous TaskAgent).
            obs_batch_proc = obs_batch[:, :self.running_mean_std.mean_size]
            if use_temp:
                obs_batch_out = self.running_mean_std_temp(obs_batch_proc)
                # run the live normalizer too (updates stats) but discard its
                # value -- training/calc-gradient use the frozen temp copy.
                _ = self.running_mean_std(obs_batch_proc)
            else:
                obs_batch_out = self.running_mean_std(obs_batch_proc)
            obs_batch_out = torch.cat(
                [obs_batch_out, obs_batch[:, self.running_mean_std.mean_size:]],
                dim=-1)
            return obs_batch_out
        return obs_batch

    # -------------------------------------------------------------- rollout
    def play_steps(self):
        self.set_eval()
        humanoid_env = self.vec_env.env.task

        done_indices = []
        update_list = self.update_list
        terminated_flags = torch.zeros(self.num_actors, device=self.device)
        reward_raw = torch.zeros(1, device=self.device)
        exec_step = humanoid_env.get_diffusion_exec_step()
        chunk_size = humanoid_env.get_diffusion_chunk_size()

        for n in range(self.horizon_length):
            self.obs = self.env_reset(done_indices)
            self.experience_buffer.update_data('obses', n, self.obs['obs'])

            res_dict = self.get_action_values(self.obs)

            # categorical action: ONE Discrete(M) index per env, [N, 1] long.
            # No Gaussian epoch-1 randn overwrite (integer actions) and no
            # z_noise (the categorical head emits an index, not a vector).
            latent_seed = res_dict['actions']
            chunk_actions = build_discrete_chunk_actions(
                humanoid_env, latent_seed, chunk_size)

            for k in update_list:
                self.experience_buffer.update_data(k, n, res_dict[k])

            total_chunk_steps = chunk_actions.shape[0]
            num_envs = chunk_actions.shape[1]
            chunk_done = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
            chunk_terminate_any = torch.zeros_like(chunk_done)
            chunk_lengths = torch.zeros_like(self.current_lengths)
            done_step_idx = torch.full(
                (num_envs,), total_chunk_steps - 1, dtype=torch.long,
                device=self.device)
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

                gamma = self.gamma if self.enable_discounted_reward else 1.0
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
        batch_dict['reward_raw'] = reward_raw / self.horizon_length
        batch_dict['played_frames'] = self.batch_size
        batch_dict['mb_rewards'] = a2c_common.swap_and_flatten01(mb_rewards)
        return batch_dict

    # ------------------------------------------------------- effective-discount
    def discount_values(self, mb_fdones, mb_values, mb_rewards, mb_next_values, exec_step=1):
        lastgaelam = 0
        mb_advs = torch.zeros_like(mb_rewards)

        # gamma^exec_step / tau^exec_step: exec_step env steps per policy
        # decision (action chunking), identical to the continuous arm.
        gamma_eff = self.gamma ** exec_step
        tau_eff = self.tau ** exec_step

        for t in reversed(range(self.horizon_length)):
            not_done = 1.0 - mb_fdones[t]
            not_done = not_done.unsqueeze(1)
            delta = mb_rewards[t] + gamma_eff * mb_next_values[t] - mb_values[t]
            lastgaelam = delta + gamma_eff * tau_eff * not_done * lastgaelam
            mb_advs[t] = lastgaelam
        return mb_advs

    # ------------------------------------------------------------ dataset build
    def prepare_dataset(self, batch_dict):
        obses = batch_dict['obses']
        returns = batch_dict['returns']
        values = batch_dict['values']
        actions = batch_dict['actions']
        neglogpacs = batch_dict['neglogpacs']
        rnn_states = batch_dict.get('rnn_states', None)
        rnn_masks = batch_dict.get('rnn_masks', None)

        if actions.numel() > 0:
            self._last_action_stats = {
                "max": actions.max().item(), "min": actions.min().item()}
        else:
            self._last_action_stats = None

        advantages = self._calc_advs(batch_dict)

        if self.normalize_value:
            values = self.value_mean_std(values)
            returns = self.value_mean_std(returns)

        dataset_dict = {}
        dataset_dict['old_values'] = values
        dataset_dict['old_logp_actions'] = neglogpacs
        dataset_dict['advantages'] = advantages
        dataset_dict['returns'] = returns
        dataset_dict['actions'] = actions
        dataset_dict['obs'] = obses
        dataset_dict['rnn_states'] = rnn_states
        dataset_dict['rnn_masks'] = rnn_masks
        # NO 'mu'/'sigma' -- the categorical policy has no Gaussian parameters.

        self.dataset.update_values_dict(
            dataset_dict, rnn_format=True,
            horizon_length=self.horizon_length, num_envs=self.num_actors)
        return dataset_dict

    # -------------------------------------------------------------- gradients
    def calc_gradients(self, input_dict):
        self.set_train()

        value_preds_batch = input_dict['old_values']
        old_action_log_probs_batch = input_dict['old_logp_actions']
        advantage = input_dict['advantages']
        return_batch = input_dict['returns']
        actions_batch = input_dict['actions']
        obs_batch = input_dict['obs']
        obs_batch_processed = self._preproc_obs(obs_batch, use_temp=self.temp_running_mean)
        input_dict['obs_processed'] = obs_batch_processed

        lr_mul = 1.0
        curr_e_clip = lr_mul * self.e_clip

        batch_dict = {
            'is_train': True,
            'prev_actions': actions_batch,
            'obs': obs_batch_processed,
            'obs_orig': obs_batch,
        }

        with torch.cuda.amp.autocast(enabled=self.mixed_precision):
            res_dict = self.model(batch_dict)
            loss, a_info = discrete_ppo_losses(
                res_dict, old_action_log_probs_batch, advantage,
                value_preds_batch, return_batch, curr_e_clip, self.clip_value,
                self.critic_coef, self.entropy_coef)

            for param in self.model.parameters():
                param.grad = None

        self.scaler.scale(loss).backward()

        if self.truncate_grads:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.scaler.step(self.optimizer)
            self.scaler.update()

        self.train_result = {
            'entropy': a_info['entropy'],
            'kl': a_info['kl'],
            'last_lr': self.last_lr,
            'lr_mul': lr_mul,
            'b_loss': torch.zeros((), device=self.ppo_device),
        }
        self.train_result['actor_loss'] = a_info['actor_loss']
        self.train_result['actor_clip_frac'] = a_info['actor_clip_frac']
        self.train_result['critic_loss'] = a_info['critic_loss']
        return

    # ------------------------------------------------------------- train epoch
    def train_epoch(self):
        self.pre_epoch(self.epoch_num)
        play_time_start = time.time()

        with torch.no_grad():
            batch_dict = self.play_steps()

        play_time_end = time.time()
        update_time_start = time.time()

        self.set_train()
        self.curr_frames = batch_dict.pop('played_frames')
        self.prepare_dataset(batch_dict)
        self.algo_observer.after_steps()

        train_info = None
        for _ in range(0, self.mini_epochs_num):
            for i in range(len(self.dataset)):
                curr_train_info = self.train_actor_critic(self.dataset[i])

                if self.schedule_type == 'legacy':
                    self.last_lr, self.entropy_coef = self.scheduler.update(
                        self.last_lr, self.entropy_coef, self.epoch_num, 0,
                        curr_train_info['kl'].item())
                    self.update_lr(self.last_lr)

                if train_info is None:
                    train_info = dict()
                    for k, v in curr_train_info.items():
                        train_info[k] = [v]
                else:
                    for k, v in curr_train_info.items():
                        train_info[k].append(v)

            av_kls = torch_ext.mean_list(train_info['kl'])
            if self.schedule_type == 'standard':
                self.last_lr, self.entropy_coef = self.scheduler.update(
                    self.last_lr, self.entropy_coef, self.epoch_num, 0,
                    av_kls.item())
                self.update_lr(self.last_lr)

        if self.schedule_type == 'standard_epoch':
            self.last_lr, self.entropy_coef = self.scheduler.update(
                self.last_lr, self.entropy_coef, self.epoch_num, 0,
                torch_ext.mean_list(train_info['kl']).item())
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
        if self.vec_env.env.task.humanoid_type in ["smpl", "smplh", "smplx"]:
            humanoid_env = self.vec_env.env.task
            if (epoch_num > 1) and epoch_num % humanoid_env.shape_resampling_interval == 1:
                print("Resampling Shape")
                humanoid_env.resample_motions()
            if humanoid_env.getup_schedule:
                humanoid_env.update_getup_schedule(
                    epoch_num, getup_udpate_epoch=humanoid_env.getup_udpate_epoch)
                if epoch_num > humanoid_env.getup_udpate_epoch:
                    self._task_reward_w = 0.5
                else:
                    self._task_reward_w = 0

        self.running_mean_std_temp = copy.deepcopy(self.running_mean_std)
        self.running_mean_std_temp.freeze()

    def post_epoch(self, epoch_num):
        self.running_mean_std_temp = copy.deepcopy(self.running_mean_std)
        self.running_mean_std_temp.freeze()

    # ------------------------------------------------------------- config/net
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

    # -------------------------------------------------------------- logging
    def _assemble_train_info(self, train_info, frame):
        train_info_dict = super()._assemble_train_info(train_info, frame)

        humanoid_env = self.vec_env.env.task
        exec_step = humanoid_env.get_diffusion_exec_step() \
            if hasattr(humanoid_env, "get_diffusion_exec_step") else 1

        if "returns" in train_info:
            train_info_dict['returns/mean'] = train_info['returns'].mean().item() / exec_step
        if "mb_rewards" in train_info:
            train_info_dict['rewards/mb_rewards'] = train_info['mb_rewards'].mean().item() / exec_step

        if "reward_raw" in train_info:
            reward_raw = train_info['reward_raw']
            if isinstance(reward_raw, torch.Tensor):
                if reward_raw.dim() == 0:
                    reward_values = [reward_raw.cpu().numpy().item()]
                elif reward_raw.dim() == 1:
                    reward_values = reward_raw.cpu().numpy().tolist()
                elif reward_raw.dim() == 2:
                    reward_values = reward_raw.mean(dim=0).cpu().numpy().tolist()
                else:
                    reward_values = reward_raw.cpu().numpy().flatten().tolist()
            else:
                reward_values = reward_raw if isinstance(reward_raw, list) else [reward_raw]
            for idx, v in enumerate(reward_values):
                train_info_dict["rewards/reward_{}".format(idx)] = v / exec_step
        return train_info_dict
