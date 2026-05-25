#!/usr/bin/env bash

python nap/run_hydra.py env=far_goal_terrain \
    exp_name=far_goal_terrain learning=terrain \
    headless=False test=True follow=True no_virtual_display=True epoch=-1 \
    env.num_envs=1 eval_fps_episodes=50 \
    env.curriculum_training=False env.terrain.max_curriculum_level=1 \