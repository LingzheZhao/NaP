#!/usr/bin/env bash

python nap/run_hydra.py env=far_goal \
    exp_name=far_goal learning=flat \
    headless=True test=True follow=True no_virtual_display=True epoch=-1 \
    env.useSuccessReset=True env.collect_joint_positions=True \
    env.num_envs=500
