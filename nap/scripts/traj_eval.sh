#!/usr/bin/env bash

python nap/run_hydra.py env=traj \
    exp_name=traj learning=terrain_path \
    headless=True test=True follow=True no_virtual_display=True epoch=-1 \
    env.num_envs=500 env.collect_joint_positions=True
