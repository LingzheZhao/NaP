#!/usr/bin/env bash

python nap/run_hydra.py env=agile_goal_terrain \
    exp_name=agile_goal_terrain learning=terrain \
    headless=True test=True follow=True no_virtual_display=True epoch=-1 \
    env.collect_joint_positions=True env.num_envs=500 \
    env.curriculum_training=False env.terrain.min_curriculum_level=1 env.terrain.max_curriculum_level=1 \
    env.useSuccessReset=True
