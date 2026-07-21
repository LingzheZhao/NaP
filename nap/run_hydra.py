# Copyright (c) 2018-2023, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import os
import os.path as osp
import sys

os.environ["OMP_NUM_THREADS"] = "1"

_ROOT = os.getcwd()
sys.path.extend([
    _ROOT,
    os.path.join(_ROOT, "UniPhys"),
    os.path.join(_ROOT, "UniPhys/uniphys"),
])

# Isaac Gym must be imported before PyTorch (see isaacgym.gymdeps).
from isaacgym import gymapi, gymutil

from nap.utils.config import SIM_TIMESTEP, set_np_formatting, set_seed
from nap.utils.flags import flags
from nap.utils.parse_task import parse_task

import hydra
import torch
import wandb
from easydict import EasyDict
from omegaconf import DictConfig, OmegaConf
from rl_games.algos_torch import torch_ext
from rl_games.common import env_configurations, vecenv
from rl_games.common.algo_observer import AlgoObserver
from rl_games.torch_runner import Runner

from env.tasks import humanoid_amp_task
from learning import (
    task_agent,
    task_discrete_agent,
    task_discrete_model,
    task_discrete_network_builder,
    task_discrete_players,
    task_models,
    task_network_builder,
    task_network_sept_builder,
    task_network_z_reader_builder,
    task_players,
)

# Populated in main() before the RL runner creates environments.
_run_ctx = {"cfg": None, "cfg_train": None}


def _parse_sim_params(cfg):
    sim_params = gymapi.SimParams()
    sim_params.dt = SIM_TIMESTEP
    sim_params.num_client_threads = cfg.sim.slices
    use_gpu = cfg.sim.pipeline in ["gpu"]

    if cfg.sim.use_flex:
        if use_gpu:
            print("WARNING: Using Flex with GPU instead of PHYSX!")
        sim_params.use_flex.shape_collision_margin = 0.01
        sim_params.use_flex.num_outer_iterations = 4
        sim_params.use_flex.num_inner_iterations = 10
    else:
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 4
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.num_threads = 4
        sim_params.physx.use_gpu = use_gpu
        sim_params.physx.num_subscenes = cfg.sim.subscenes
        max_pairs = 4 * 1024 * 1024 if flags.test and not flags.im_eval else 16 * 1024 * 1024
        sim_params.physx.max_gpu_contact_pairs = max_pairs

    sim_params.use_gpu_pipeline = use_gpu
    sim_params.physx.use_gpu = use_gpu

    if "sim" in cfg:
        gymutil.parse_sim_config(cfg["sim"], sim_params)

    if not cfg.sim.use_flex and cfg.sim.physx.num_threads > 0:
        sim_params.physx.num_threads = cfg.sim.physx.num_threads

    return sim_params


def _apply_horovod_rank(cfg, cfg_train):
    import horovod.torch as hvd

    rank = hvd.rank()
    print("Horovod rank:", rank)

    cfg_train["params"]["seed"] = cfg_train["params"]["seed"] + rank
    cfg.device = "cuda"
    cfg.device_id = rank
    cfg.rl_device = f"cuda:{rank}"
    cfg.rank = rank


def _create_rlgpu_env(**_kwargs):
    cfg = _run_ctx["cfg"]
    cfg_train = _run_ctx["cfg_train"]

    if cfg_train["params"]["config"].get("multi_gpu", False):
        _apply_horovod_rank(cfg, cfg_train)

    sim_params = _parse_sim_params(cfg)
    task_args = EasyDict({
        "task": cfg.env.task,
        "device_id": cfg.device_id,
        "rl_device": cfg.rl_device,
        "physics_engine": gymapi.SIM_FLEX if cfg.sim.use_flex else gymapi.SIM_PHYSX,
        "headless": cfg.headless,
        "device": cfg.device,
    })
    task, env = parse_task(task_args, cfg, cfg_train, sim_params)

    print(env.num_envs, env.num_actions, env.num_obs, env.num_states)
    return env


class RLGPUAlgoObserver(AlgoObserver):
    def __init__(self, use_successes=True):
        self.use_successes = use_successes

    def after_init(self, algo):
        self.algo = algo
        self.consecutive_successes = torch_ext.AverageMeter(1, algo.games_to_track).to(algo.ppo_device)
        self.writer = algo.writer

    def process_infos(self, infos, done_indices):
        if not isinstance(infos, dict):
            return
        if not self.use_successes and "consecutive_successes" in infos:
            self.consecutive_successes.update(infos["consecutive_successes"].clone().to(self.algo.ppo_device))
        elif self.use_successes and "successes" in infos:
            self.consecutive_successes.update(infos["successes"][done_indices].clone().to(self.algo.ppo_device))

    def after_clear_stats(self):
        if hasattr(self, "mean_scores"):
            self.mean_scores.clear()

    def after_print_stats(self, frame, epoch_num, total_time):
        if self.consecutive_successes.current_size == 0:
            return
        mean_con_successes = self.consecutive_successes.get_mean()
        self.writer.add_scalar("successes/consecutive_successes/mean", mean_con_successes, frame)
        self.writer.add_scalar("successes/consecutive_successes/iter", mean_con_successes, epoch_num)
        self.writer.add_scalar("successes/consecutive_successes/time", mean_con_successes, total_time)


class RLGPUEnv(vecenv.IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        self.env = env_configurations.configurations[config_name]["env_creator"](**kwargs)
        self.use_global_obs = self.env.num_states > 0
        self.full_state = {}
        self.full_state["obs"] = self.reset()
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()

    def step(self, action):
        next_obs, reward, is_done, info = self.env.step(action)
        self.full_state["obs"] = next_obs
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()
            return self.full_state, reward, is_done, info
        return self.full_state["obs"], reward, is_done, info

    def reset(self, env_ids=None):
        self.full_state["obs"] = self.env.reset(env_ids)
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()
            return self.full_state
        return self.full_state["obs"]

    def get_number_of_agents(self):
        return self.env.get_number_of_agents()

    def get_env_info(self):
        info = {
            "action_space": self.env.action_space,
            "observation_space": self.env.observation_space,
            "task_obs_size": (
                self.env.task.get_task_obs_size()
                if isinstance(self.env.task, humanoid_amp_task.HumanoidAMPTask)
                else 0
            ),
        }
        if self.use_global_obs:
            info["state_space"] = self.env.state_space
            print(info["action_space"], info["observation_space"], info["state_space"])
        else:
            print(info["action_space"], info["observation_space"])
        return info


def _register_env():
    vecenv.register(
        "RLGPU",
        lambda config_name, num_actors, **kwargs: RLGPUEnv(config_name, num_actors, **kwargs),
    )
    env_configurations.register(
        "rlgpu",
        {"env_creator": _create_rlgpu_env, "vecenv_type": "RLGPU"},
    )


def _build_alg_runner(algo_observer):
    runner = Runner(algo_observer)
    runner.algo_factory.register_builder("task", lambda **kwargs: task_agent.TaskAgent(**kwargs))
    runner.player_factory.register_builder(
        "task", lambda **kwargs: task_players.TaskPlayerContinuous(**kwargs)
    )
    runner.model_builder.model_factory.register_builder(
        "task", lambda network, **kwargs: task_models.ModelTaskContinuous(network)
    )
    runner.model_builder.network_factory.register_builder(
        "task", lambda **kwargs: task_network_builder.TaskBuilder()
    )
    runner.model_builder.network_factory.register_builder(
        "task_sept", lambda **kwargs: task_network_sept_builder.TaskSeptBuilder()
    )
    runner.model_builder.network_factory.register_builder(
        "task_z_reader", lambda **kwargs: task_network_z_reader_builder.TaskZReaderBuilder()
    )

    # --- F4 categorical (quantized-eta) discrete family (additive; every
    # continuous "task" registration above is untouched -> zero regression
    # risk). Selected by learning=flat_discrete (algo/model/network/player=
    # task_discrete) for env=velocity_pn_imf_cat. ---
    runner.algo_factory.register_builder(
        "task_discrete", lambda **kwargs: task_discrete_agent.TaskDiscreteAgent(**kwargs)
    )
    runner.player_factory.register_builder(
        "task_discrete", lambda **kwargs: task_discrete_players.TaskPlayerDiscreteChunk(**kwargs)
    )
    runner.model_builder.model_factory.register_builder(
        "task_discrete", lambda network, **kwargs: task_discrete_model.ModelTaskDiscrete(network)
    )
    runner.model_builder.network_factory.register_builder(
        "task_discrete", lambda **kwargs: task_discrete_network_builder.TaskZReaderDiscreteBuilder()
    )
    return runner


def _apply_flags(cfg):
    flags.debug = cfg.debug
    flags.follow = cfg.follow
    flags.fixed = False
    flags.divide_group = False
    flags.no_collision_check = False
    flags.fixed_path = False
    flags.real_path = False
    flags.show_traj = True
    flags.server_mode = cfg.server_mode
    flags.slow = False
    flags.real_traj = False
    flags.im_eval = cfg.im_eval
    flags.no_virtual_display = cfg.no_virtual_display
    flags.render_o3d = cfg.render_o3d
    flags.test = cfg.test
    flags.add_proj = cfg.add_proj
    flags.has_eval = cfg.has_eval
    flags.trigger_input = False

    if cfg.server_mode:
        flags.follow = True
        cfg.follow = True
        flags.fixed = True
        cfg.fixed = True
        flags.no_collision_check = True
        flags.show_traj = True
        cfg.env.episode_length = 99999999999999

    if cfg.real_traj:
        cfg.env.episode_length = 99999999999999
        flags.real_traj = True

    cfg.train = not cfg.test


def _init_wandb(cfg):
    if cfg.no_log or cfg.test or cfg.debug:
        return
    wandb_kwargs = {
        "project": cfg.get("project_name", "NaP"),
        "resume": cfg.resume_str is not None,
        "id": cfg.resume_str,
        "notes": cfg.get("notes", "no notes"),
    }
    if cfg.get("wandb_entity") is not None:
        wandb_kwargs["entity"] = cfg.wandb_entity
    wandb.init(**wandb_kwargs)
    wandb.config.update(cfg, allow_val_change=True)
    wandb.run.name = cfg.exp_name
    wandb.run.save()


def _configure_training(cfg, cfg_train):
    cfg_train["params"]["config"]["network_path"] = cfg.output_path
    cfg_train["params"]["config"]["train_dir"] = cfg.output_path
    cfg_train["params"]["config"]["num_actors"] = cfg.env.num_envs
    cfg_train["params"]["config"]["eval_fps_episodes"] = int(cfg.get("eval_fps_episodes", 0))

    ckpt_name = cfg_train["params"]["config"]["name"]
    if cfg.epoch > 0:
        cfg_train["params"]["load_checkpoint"] = True
        cfg_train["params"]["load_path"] = osp.join(
            cfg.output_path, f"{ckpt_name}_{str(cfg.epoch).zfill(8)}.pth"
        )
        return

    if cfg.epoch != -1:
        return

    path = osp.join(cfg.output_path, f"{ckpt_name}.pth")
    if osp.exists(path):
        cfg_train["params"]["load_path"] = path
        cfg_train["params"]["load_checkpoint"] = True
    else:
        print(path)
        print("no file to resume!!!!")


_register_env()


@hydra.main(version_base=None, config_path="data/cfg", config_name="config")
def main(cfg_hydra: DictConfig) -> None:
    cfg = EasyDict(OmegaConf.to_container(cfg_hydra, resolve=True))
    _run_ctx["cfg"] = cfg
    _run_ctx["cfg_train"] = cfg.learning

    set_np_formatting()
    _apply_flags(cfg)
    _init_wandb(cfg)
    set_seed(cfg.get("seed", -1), cfg.get("torch_deterministic", False))

    _configure_training(cfg, _run_ctx["cfg_train"])
    os.makedirs(cfg.output_path, exist_ok=True)

    runner = _build_alg_runner(RLGPUAlgoObserver())
    runner.load(_run_ctx["cfg_train"])
    runner.reset()
    runner.run(cfg)


if __name__ == "__main__":
    main()
