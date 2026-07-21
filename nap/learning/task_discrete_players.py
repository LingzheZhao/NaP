"""F4 categorical navigator PLAYER: a chunk-aware discrete player.

The stock ``CommonPlayerDiscrete.run`` sends the discrete index straight to
``env_step`` (``common_player.py:352-430``) -- it never calls
``sample_diffusion_chunk``, so it bypasses the prior/chunk serving path
entirely. This player overrides ``run`` to mirror the chunk-aware
``CommonPlayer.run`` (``common_player.py:183-200``): once per chunk it draws ONE
``Discrete(M)`` index, maps it to the frozen iMF chunk through the SAME
distribution-neutral helper the training rollout uses
(``build_discrete_chunk_actions``), and steps the env over the chunk.

Evaluation is DETERMINISTIC (argmax): ``CommonPlayerDiscrete.get_action`` ->
``PpoPlayerDiscrete.get_action`` returns ``stack([argmax(logit)], dim=-1)`` ==
``[N, 1]`` for a single multi-discrete head when ``is_determenistic`` is True
(the frozen F4 val/test rule).

Everything else (task-sized ``get_running_mean_size`` normalizer, discrete
action-space setup, checkpoint restore) is inherited from
``CommonPlayerDiscrete`` unchanged.
"""

import time

import numpy as np
import torch

import learning.common_player as common_player
from learning.task_discrete_chunk import build_discrete_chunk_actions


class TaskPlayerDiscreteChunk(common_player.CommonPlayerDiscrete):

    def _build_net_config(self):
        config = super()._build_net_config()
        if hasattr(self, 'env'):
            config['task_obs_size_detail'] = self.env.task.get_task_obs_size_detail()
            if self.env.task.has_task:
                config['self_obs_size'] = self.env.task.get_self_obs_size()
                config['task_obs_size'] = self.env.task.get_task_obs_size()
        return config

    def run(self):
        # Mirrors CommonPlayer.run (chunk-aware) but keeps the discrete
        # get_action (deterministic argmax -> [N, 1]) and routes the index
        # through build_discrete_chunk_actions -> sample_diffusion_chunk.
        n_games = self.games_num
        render = self.render_env
        n_game_life = self.n_game_life
        is_determenistic = self.is_determenistic
        sum_rewards = 0
        sum_steps = 0
        sum_game_res = 0
        n_games = n_games * n_game_life
        games_played = 0
        has_masks = False
        has_masks_func = getattr(self.env, "has_action_mask", None) is not None
        if has_masks_func:
            has_masks = self.env.has_action_mask()
        if has_masks:
            raise AssertionError("F4 discrete player refuses action masks")

        need_init_rnn = self.is_rnn
        for _ in range(n_games):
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
                humanoid_env = getattr(self.env, 'task', None)
                chunk_size = 1
                if humanoid_env is not None and hasattr(humanoid_env, "get_diffusion_chunk_size"):
                    chunk_size = humanoid_env.get_diffusion_chunk_size()
                chunk_pending_reset = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

                n = 0
                while n < self.max_steps:
                    needs_reset = False
                    reset_ids_tensor = None
                    if done_indices.numel() > 0:
                        reset_ids_tensor = done_indices
                        needs_reset = True
                    if chunk_pending_reset.any():
                        pending_ids = chunk_pending_reset.nonzero(as_tuple=False).flatten()
                        if reset_ids_tensor is not None:
                            reset_ids_tensor = torch.unique(torch.cat([reset_ids_tensor, pending_ids]))
                        else:
                            reset_ids_tensor = pending_ids
                        needs_reset = True
                        chunk_pending_reset.zero_()

                    if needs_reset or n == 0:
                        reset_ids = reset_ids_tensor if reset_ids_tensor is not None and reset_ids_tensor.numel() > 0 else None
                        obs_dict = self.env_reset(reset_ids)

                    # ONE categorical index per env (deterministic argmax for
                    # val/test); reshape defensively to [N, 1].
                    action = self.get_action(obs_dict, is_determenistic)
                    if action.dim() == 1:
                        action = action.unsqueeze(-1)
                    action = action.view(batch_size, -1)

                    chunk_actions = build_discrete_chunk_actions(
                        humanoid_env, action, chunk_size)
                    total_chunk_steps = chunk_actions.shape[0]
                    chunk_done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

                    for step_idx in range(total_chunk_steps):
                        chunk_action = chunk_actions[step_idx]
                        obs_result, r, done, info = self.env_step(self.env, chunk_action)
                        if self.is_tensor_obses:
                            obs_dict = {'obs': obs_result}
                        else:
                            obs_dict = obs_result

                        cr += r
                        steps += 1
                        n += 1
                        self._post_step(info)

                        if render:
                            self.env.render(mode='human')
                            time.sleep(self.render_sleep)

                        current_dones = done.bool().view(-1) if isinstance(done, torch.Tensor) else torch.tensor(done, dtype=torch.bool, device=self.device)
                        chunk_done = chunk_done | current_dones
                        chunk_pending_reset = chunk_pending_reset | current_dones
                        if chunk_done.all() or n >= self.max_steps:
                            break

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
                        sum_game_res += game_res
                        if games_played >= n_games:
                            break
                        done_indices = done_indices[:, 0] if done_indices.numel() > 0 else torch.tensor([], dtype=torch.long, device=self.device)

        print(sum_rewards)
        if games_played == 0:
            games_played = 1
        if print_game_res:
            print('av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life, 'winrate:', sum_game_res / games_played * n_game_life)
        else:
            print('av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life)
        return
