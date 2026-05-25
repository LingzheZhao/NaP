#!/usr/bin/env bash

python nap/run_hydra.py env=traj \
    exp_name=traj learning=terrain_path \
    headless=False test=True follow=True no_virtual_display=True epoch=-1 \
    env.num_envs=1 eval_fps_episodes=50
