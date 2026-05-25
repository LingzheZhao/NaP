#!/usr/bin/env bash

python nap/run_hydra.py env=velocity_terrain \
    exp_name=velocity_terrain learning=terrain \
    headless=True test=True follow=True no_virtual_display=True epoch=-1 \
    env.collect_joint_positions=True env.num_envs=500 \
    env.tarSpeedMin=0.0 env.tarSpeedMax=3.0 \
    env.speedChangeStepsMin=200 env.speedChangeStepsMax=201 \
    env.terrain.min_curriculum_level=1 env.terrain.max_curriculum_level=1 env.episode_length=401
