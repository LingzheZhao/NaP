#!/usr/bin/env bash

python nap/run_hydra.py env=sit \
    exp_name=sit learning=flat \
    headless=True test=True no_virtual_display=True epoch=-1 \
    env.collect_joint_positions=True env.num_envs=500 env.maxEpisodesToCollect=1000 \
    +env.humanoid_sofa_max_dist=1.05