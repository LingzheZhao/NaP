#!/usr/bin/env bash

python nap/run_hydra.py env=sit \
    exp_name=sit learning=flat \
    headless=False test=True no_virtual_display=True epoch=-1 \
    env.num_envs=1 eval_fps_episodes=50
