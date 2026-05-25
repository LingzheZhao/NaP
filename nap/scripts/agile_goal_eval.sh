#!/usr/bin/env bash
# hand reaching on flat

python nap/run_hydra.py env=agile_goal \
    exp_name=agile_goal learning=flat \
    headless=True test=True follow=True no_virtual_display=True epoch=-1 \
    env.collect_joint_positions=True env.useSuccessReset=True \
    env.num_envs=500