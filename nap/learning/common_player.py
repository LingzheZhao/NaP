import torch
import time

from rl_games.algos_torch import players
from rl_games.algos_torch import torch_ext
from nap.utils.running_mean_std import RunningMeanStd
from rl_games.common.player import BasePlayer

import numpy as np
import gc
from gym import spaces


class EvalFpsMeter:
    """Rolling eval FPS stats for the first N completed episodes (see eval_fps_episodes)."""

    def __init__(self, eval_fps_n):
        self.eval_fps_n = int(eval_fps_n)
        self.accum_frames = 0
        self.accum_start = None
        self.episodes_done = 0
        self.last_milestone = 0
        self.printing_active = self.eval_fps_n > 0

    def on_env_step(self, batch_size, current_dones):
        n = self.eval_fps_n
        if n <= 0:
            return
        if self.accum_start is None:
            self.accum_start = time.perf_counter()
        self.accum_frames += int(batch_size)
        if isinstance(current_dones, torch.Tensor):
            self.episodes_done += int(current_dones.sum().item())
        else:
            self.episodes_done += int(np.asarray(current_dones, dtype=bool).sum())

        if not self.printing_active:
            return
        accum_time_s = time.perf_counter() - self.accum_start
        fps = self.accum_frames / accum_time_s if accum_time_s > 0 else 0.0
        ed = self.episodes_done

        while self.last_milestone + 10 <= ed and self.last_milestone + 10 < n:
            self.last_milestone += 10
            print("[eval_fps] episodes_done={:d} accum_frames={:d} accum_time_s={:.4f} fps={:.2f}".format(
                ed, self.accum_frames, accum_time_s, fps))

        if ed >= n:
            print("[eval_fps] episodes_done={:d} accum_frames={:d} accum_time_s={:.4f} fps={:.2f} | end of {:d}-episode FPS window".format(
                ed, self.accum_frames, accum_time_s, fps, n))
            self.printing_active = False
        return


class CommonPlayer(players.PpoPlayerContinuous):

    def __init__(self, config):
        BasePlayer.__init__(self, config)
        self.network = config['network']

        self._setup_action_space()
        self.mask = [False]

        self.normalize_input = self.config['normalize_input']

        net_config = self._build_net_config()
        self._build_net(net_config)
        self.first = True
        return

    def run(self):
        n_games = self.games_num
        render = self.render_env
        n_game_life = self.n_game_life
        is_determenistic = self.is_determenistic
        sum_rewards = 0
        sum_steps = 0
        sum_game_res = 0
        n_games = n_games * n_game_life
        games_played = 0
        fps_meter = EvalFpsMeter(self.config.get("eval_fps_episodes", 0))
        has_masks = False
        has_masks_func = getattr(self.env, "has_action_mask", None) is not None

        op_agent = getattr(self.env, "create_agent", None)
        if op_agent:
            agent_inited = True

        if has_masks_func:
            has_masks = self.env.has_action_mask()

        need_init_rnn = self.is_rnn
        for t in range(n_games):
            if games_played >= n_games:
                break

            obs_dict = self.env_reset()

            batch_size = 1
            batch_size = self.get_batch_size(obs_dict['obs'], batch_size)

            if need_init_rnn:
                self.init_rnn()
                need_init_rnn = False

            cr = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            steps = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

            print_game_res = False

            done_indices = torch.tensor([], dtype=torch.long, device=self.device)

            with torch.no_grad():
                # Get exec_step for action chunking
                humanoid_env = getattr(self.env, 'task', None)
                exec_step = 1
                chunk_size = 1
                if humanoid_env is not None and hasattr(humanoid_env, "get_diffusion_exec_step"):
                    exec_step = humanoid_env.get_diffusion_exec_step()
                    chunk_size = humanoid_env.get_diffusion_chunk_size()
                chunk_step_counter = 0
                chunk_pending_reset = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                
                # Iterate over chunks (not individual steps)
                n = 0
                chunk_num = 0
                while n < self.max_steps:
                    # Only reset if there are done environments or it's the first step
                    needs_reset = False
                    reset_ids_tensor = None
                    
                    # Check for done indices from previous chunk
                    if done_indices.numel() > 0:
                        reset_ids_tensor = done_indices
                        needs_reset = True
                    
                    # Check for pending resets
                    if chunk_pending_reset.any():
                        pending_ids = chunk_pending_reset.nonzero(as_tuple=False).flatten()
                        if reset_ids_tensor is not None:
                            # Combine with done_indices
                            reset_ids_tensor = torch.cat([reset_ids_tensor, pending_ids])
                            reset_ids_tensor = torch.unique(reset_ids_tensor)
                        else:
                            reset_ids_tensor = pending_ids
                        needs_reset = True
                        chunk_pending_reset.zero_()
                    
                    chunk_num += 1
                    
                    # Reset only if needed (or first step)
                    if needs_reset or n == 0:
                        # Pass tensor directly (or None) - env_reset will handle conversion if needed
                        reset_ids = reset_ids_tensor if reset_ids_tensor is not None and reset_ids_tensor.numel() > 0 else None
                        obs_dict = self.env_reset(reset_ids)
                    #     if n == 0:
                    #         # print(f"[Player] Chunk {chunk_num}, Step {n}: Initial reset")
                    #     elif reset_ids is not None:
                    #         reset_ids_list = reset_ids.cpu().tolist() if isinstance(reset_ids, torch.Tensor) else reset_ids
                    #         print(f"[Player] Chunk {chunk_num}, Step {n}: Reset {len(reset_ids_list)} env(s): {reset_ids_list[:5]}{'...' if len(reset_ids_list) > 5 else ''}")
                    # else:
                    #     # No reset needed - obs_dict from last step should still be valid
                    #     # But ensure it's properly formatted (should be from last env_step call)
                    #     if chunk_num % 10 == 1:  # Print occasionally when not resetting
                    #         print(f"[Player] Chunk {chunk_num}, Step {n}: No reset needed (no done envs)")
                    #     # obs_dict should already be set from the last env_step in previous chunk
                    #     # If not, this will cause an error - but it should be set
                    
                    # if chunk_num % 10 == 0 or n == 0 or (chunk_num <= 5):
                    #     print(f"[Player] Chunk {chunk_num}, Step {n}/{self.max_steps} (exec_step={exec_step}, chunk_counter={chunk_step_counter})")

                    # # Debug: check obs shape (obs_dict should be properly formatted from last env_step)
                    # if chunk_num <= 3:
                    #     if 'obs' in obs_dict:
                    #         obs_shape = obs_dict['obs'].shape if isinstance(obs_dict['obs'], torch.Tensor) else "not tensor"
                    #         print(f"[Player] Chunk {chunk_num}: obs_dict['obs'] shape: {obs_shape}")
                    #     else:
                    #         print(f"[Player] WARNING: obs_dict missing 'obs' key at chunk {chunk_num}, step {n}")
                    #         # This shouldn't happen, but if it does, reset to get observation
                    #         obs_dict = self.env_reset(None)
                    #         print(f"[Player] Fallback: reset all envs to get observation")

                    # Get action from policy (only once per chunk)
                    if has_masks:
                        masks = self.env.get_action_mask()
                        action = self.get_masked_action(obs_dict, masks, is_determenistic)
                    else:
                        action = self.get_action(obs_dict, is_determenistic)

                    latent_seed = action
                    chunk_noise = latent_seed.unsqueeze(0).repeat(chunk_size, 1, 1)
                    chunk_actions = humanoid_env.sample_diffusion_chunk(chunk_noise)
                    
                    total_chunk_steps = chunk_actions.shape[0]
                    chunk_done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

                    # Execute chunk actions step by step
                    for step_idx in range(total_chunk_steps):
                        chunk_action = chunk_actions[step_idx]
                        obs_result, r, done, info = self.env_step(self.env, chunk_action)
                        
                        # Handle both tensor and dict observation formats
                        if self.is_tensor_obses:
                            # When is_tensor_obses is True, env_step returns obs directly
                            obs_dict = {'obs': obs_result}
                        else:
                            # When is_tensor_obses is False, env_step returns obs_dict
                            obs_dict = obs_result

                        cr += r
                        steps += 1
                        n += 1  # Count actual steps

                        self._post_step(info)

                        if render:
                            self.env.render(mode='human')
                            time.sleep(self.render_sleep)

                        current_dones = done.bool().view(-1) if isinstance(done, torch.Tensor) else torch.tensor(done, dtype=torch.bool, device=self.device)
                        chunk_done = chunk_done | current_dones
                        chunk_pending_reset = chunk_pending_reset | current_dones
                        fps_meter.on_env_step(batch_size, current_dones)
                        
                        # Progress print that updates in place
                        num_fall_env = chunk_done.sum().item()
                        # print(f"\rsteps: {n % 1000}, reset: {num_fall_env}/{batch_size}, ", end='', flush=True)
                        if chunk_done.all() or n >= self.max_steps:
                            break

                    # Process done indices at chunk boundaries (after executing the chunk)
                    all_done_indices = chunk_done.nonzero(as_tuple=False)
                    done_indices = all_done_indices[::self.num_agents]
                    done_count = len(done_indices)
                    games_played += done_count

                    if done_count > 0:
                        if self.is_rnn:
                            for s in self.states:
                                s[:, all_done_indices, :] = s[:, all_done_indices, :] * 0.0

                        cur_rewards = cr[done_indices].sum().item()
                        cur_steps = steps[done_indices].sum().item()

                        cr = cr * (1.0 - chunk_done.float())
                        steps = steps * (1.0 - chunk_done.float())
                        sum_rewards += cur_rewards
                        sum_steps += cur_steps

                        game_res = 0.0
                        if isinstance(info, dict):
                            if 'battle_won' in info:
                                print_game_res = True
                                game_res = info.get('battle_won', 0.5)
                            if 'scores' in info:
                                print_game_res = True
                                game_res = info.get('scores', 0.5)
                        # if self.print_stats:
                        #     if print_game_res:
                        #         print('reward:', cur_rewards / done_count, 'steps:', cur_steps / done_count, 'w:', game_res)
                        #     else:
                        #         print('reward:', cur_rewards / done_count, 'steps:', cur_steps / done_count)

                        sum_game_res += game_res
                        if games_played >= n_games:
                            break

                        done_indices = done_indices[:, 0] if done_indices.numel() > 0 else torch.tensor([], dtype=torch.long, device=self.device)

        print(sum_rewards)
        if print_game_res:
            print('av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life, 'winrate:', sum_game_res / games_played * n_game_life)
        else:
            print('av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life)

        return

    def obs_to_torch(self, obs):
        obs = super().obs_to_torch(obs)
        obs_dict = {'obs': obs}
        return obs_dict

    def get_action(self, obs_dict, is_determenistic=False):
        output = super().get_action(obs_dict['obs'], is_determenistic)
        return output

    def env_step(self, env, actions):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()

        obs, rewards, dones, infos = env.step(actions)

        if hasattr(obs, 'dtype') and obs.dtype == np.float64:
            obs = np.float32(obs)
        if self.value_size > 1:
            rewards = rewards[0]
        if self.is_tensor_obses:
            return obs, rewards.to(self.device), dones.to(self.device), infos
        else:
            if np.isscalar(dones):
                rewards = np.expand_dims(np.asarray(rewards), 0)
                dones = np.expand_dims(np.asarray(dones), 0)
            return self.obs_to_torch(obs), torch.from_numpy(rewards), torch.from_numpy(dones), infos

    def _build_net(self, config):
        if self.normalize_input:
            if "env" in self.__dict__:
                obs_shape = torch_ext.shape_whc_to_cwh(self.env.task.get_running_mean_size())
            else:
                obs_shape = torch_ext.shape_whc_to_cwh(self.obs_shape)
            self.running_mean_std = RunningMeanStd(obs_shape).to(self.device)
            self.running_mean_std.eval()
        config['mean_std'] = self.running_mean_std
        self.model = self.network.build(config)
        self.model.to(self.device)
        self.model.eval()
        self.is_rnn = self.model.is_rnn()

        return

    def env_reset(self, env_ids=None):
        # Convert list/array to tensor if needed (reset function expects tensor)
        if env_ids is not None and isinstance(env_ids, list):
            env_ids = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        elif env_ids is not None and isinstance(env_ids, (np.ndarray, np.generic)):
            env_ids = torch.from_numpy(np.asarray(env_ids)).long().to(self.device)
        obs = self.env.reset(env_ids)
        return self.obs_to_torch(obs)

    def _post_step(self, info):
        return

    def restore(self, fn):
        checkpoint = torch_ext.load_checkpoint(fn)
        model_state = {k: v for k, v in checkpoint['model'].items() if '_disc_' not in k}
        self.model.load_state_dict(model_state, strict=False)
        if self.normalize_input and 'running_mean_std' in checkpoint:
            self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
        return

    def _build_net_config(self):
        obs_shape = torch_ext.shape_whc_to_cwh(self.obs_shape)
        config = {'actions_num': self.actions_num, 'input_shape': obs_shape, 'num_seqs': self.num_agents}
        return config

    def _setup_action_space(self):
        self.actions_num = self.action_space.shape[0]
        self.actions_low = torch.from_numpy(self.action_space.low.copy()).float().to(self.device)
        self.actions_high = torch.from_numpy(self.action_space.high.copy()).float().to(self.device)
        return
    
class CommonPlayerDiscrete(players.PpoPlayerDiscrete):

    def __init__(self, config):
        BasePlayer.__init__(self, config)
        self.network = config['network']

        self._setup_action_space()
        self.mask = [False]

        self.normalize_input = self.config['normalize_input']

        net_config = self._build_net_config()
        self._build_net(net_config)
        self.first = True
        return

    def run(self):
        n_games = self.games_num
        render = self.render_env
        n_game_life = self.n_game_life
        is_determenistic = self.is_determenistic
        sum_rewards = 0
        sum_steps = 0
        sum_game_res = 0
        n_games = n_games * n_game_life
        games_played = 0
        fps_meter = EvalFpsMeter(self.config.get("eval_fps_episodes", 0))
        has_masks = False
        has_masks_func = getattr(self.env, "has_action_mask", None) is not None

        op_agent = getattr(self.env, "create_agent", None)
        if op_agent:
            agent_inited = True

        if has_masks_func:
            has_masks = self.env.has_action_mask()

        need_init_rnn = self.is_rnn
        for t in range(n_games):
            if games_played >= n_games:
                break

            obs_dict = self.env_reset()

            batch_size = 1
            batch_size = self.get_batch_size(obs_dict['obs'], batch_size)

            if need_init_rnn:
                self.init_rnn()
                need_init_rnn = False

            cr = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            steps = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

            print_game_res = False

            done_indices = []

            with torch.no_grad():
                for n in range(self.max_steps):

                    obs_dict = self.env_reset(done_indices)

                    if has_masks:
                        masks = self.env.get_action_mask()
                        action = self.get_masked_action(obs_dict, masks, is_determenistic)
                    else:
                        action = self.get_action(obs_dict, is_determenistic)

                    # print(obs_dict[0].cpu().numpy())
                    # print("needing a very very fine comb here. ")
                    # import joblib; joblib.dump(obs_dict[0].cpu().numpy(), "a.pkl")
                    # np.abs(joblib.load("a.pkl") - obs_dict[0].cpu().numpy()).sum()

                    # import joblib; joblib.dump(obs_dict['obs'].detach().cpu().numpy(), "a.pkl")
                    # import joblib; np.abs(joblib.load("a.pkl")[0] - obs_dict['obs'][0].detach().cpu().numpy()).sum()
                    # joblib.dump(action, "a.pkl")
                    # joblib.load("a.pkl")[0] - action[0]
                    obs_dict, r, done, info = self.env_step(self.env, action)

                    cr += r
                    steps += 1
                    cur_done = done.bool().view(-1) if isinstance(done, torch.Tensor) else torch.tensor(done, dtype=torch.bool, device=self.device)
                    fps_meter.on_env_step(batch_size, cur_done)

                    self._post_step(info)

                    if render:
                        self.env.render(mode='human')
                        time.sleep(self.render_sleep)

                    all_done_indices = done.nonzero(as_tuple=False)
                    done_indices = all_done_indices[::self.num_agents]
                    done_count = len(done_indices)
                    games_played += done_count

                    if done_count > 0:
                        if self.is_rnn:
                            for s in self.states:
                                s[:, all_done_indices, :] = s[:, all_done_indices, :] * 0.0

                        cur_rewards = cr[done_indices].sum().item()
                        cur_steps = steps[done_indices].sum().item()

                        cr = cr * (1.0 - done.float())
                        steps = steps * (1.0 - done.float())
                        sum_rewards += cur_rewards
                        sum_steps += cur_steps

                        game_res = 0.0
                        if isinstance(info, dict):
                            if 'battle_won' in info:
                                print_game_res = True
                                game_res = info.get('battle_won', 0.5)
                            if 'scores' in info:
                                print_game_res = True
                                game_res = info.get('scores', 0.5)
                        if self.print_stats:
                            if print_game_res:
                                print('reward:', cur_rewards / done_count, 'steps:', cur_steps / done_count, 'w:', game_res)
                            else:
                                print('reward:', cur_rewards / done_count, 'steps:', cur_steps / done_count)

                        sum_game_res += game_res
                        # if batch_size//self.num_agents == 1 or games_played >= n_games:
                        if games_played >= n_games:
                            break

                    done_indices = done_indices[:, 0]

        print(sum_rewards)
        if print_game_res:
            print('av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life, 'winrate:', sum_game_res / games_played * n_game_life)
        else:
            print('av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life)

        return

    def obs_to_torch(self, obs):
        obs = super().obs_to_torch(obs)
        obs_dict = {'obs': obs}
        return obs_dict

    def get_action(self, obs_dict, is_determenistic=False):
        output = super().get_action(obs_dict['obs'], is_determenistic)
        return output

    def env_step(self, env, actions):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()

        obs, rewards, dones, infos = env.step(actions)

        if hasattr(obs, 'dtype') and obs.dtype == np.float64:
            obs = np.float32(obs)
        if self.value_size > 1:
            rewards = rewards[0]
        if self.is_tensor_obses:
            return obs, rewards.to(self.device), dones.to(self.device), infos
        else:
            if np.isscalar(dones):
                rewards = np.expand_dims(np.asarray(rewards), 0)
                dones = np.expand_dims(np.asarray(dones), 0)
            return self.obs_to_torch(obs), torch.from_numpy(rewards), torch.from_numpy(dones), infos

    def _build_net(self, config):
        if self.normalize_input:
            obs_shape = torch_ext.shape_whc_to_cwh(self.env.task.get_running_mean_size())
            self.running_mean_std = RunningMeanStd(obs_shape).to(self.device)
            self.running_mean_std.eval()
        config['mean_std'] = self.running_mean_std
        self.model = self.network.build(config)
        self.model.to(self.device)
        self.model.eval()
        self.is_rnn = self.model.is_rnn()

        return

    def env_reset(self, env_ids=None):
        # Convert list/array to tensor if needed (reset function expects tensor)
        if env_ids is not None and isinstance(env_ids, list):
            env_ids = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        elif env_ids is not None and isinstance(env_ids, (np.ndarray, np.generic)):
            env_ids = torch.from_numpy(np.asarray(env_ids)).long().to(self.device)
        obs = self.env.reset(env_ids)
        return self.obs_to_torch(obs)

    def _post_step(self, info):
        return

    def _build_net_config(self):
        obs_shape = torch_ext.shape_whc_to_cwh(self.obs_shape)
        config = {'actions_num': self.actions_num, 'input_shape': obs_shape, 'num_seqs': self.num_agents}
        return config

    def restore(self, fn):
        checkpoint = torch_ext.load_checkpoint(fn)
        model_state = {k: v for k, v in checkpoint['model'].items() if '_disc_' not in k}
        self.model.load_state_dict(model_state, strict=False)
        if self.normalize_input and 'running_mean_std' in checkpoint:
            self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
        return

    def _setup_action_space(self):
        action_space = self.env_info['action_space']
        self.actions_num = action_space.shape
        
        if type(action_space) is spaces.Discrete:
            self.actions_num = action_space.n
            self.is_multi_discrete = False
        if type(action_space) is spaces.Tuple:
            self.actions_num = [action.n for action in action_space]
            self.is_multi_discrete = True
        return
    
    def _change_char_color(self, env_ids):
        base_col = np.array([0.4, 0.4, 0.4])
        range_col = np.array([0.0706, 0.149, 0.2863])
        range_sum = np.linalg.norm(range_col)

        rand_col = np.random.uniform(0.0, 1.0, size=3)
        rand_col = range_sum * rand_col / np.linalg.norm(rand_col)
        rand_col += base_col
        self.vec_env.env.task.set_char_color(rand_col, env_ids)
        return