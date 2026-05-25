#!/usr/bin/env bash
# hand reaching on flat

python nap/run_hydra.py env=agile_goal \
    exp_name=agile_goal learning=flat \
    headless=False test=True follow=True no_virtual_display=True epoch=-1 \
    env.num_envs=1 eval_fps_episodes=50