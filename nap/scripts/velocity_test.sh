#!/usr/bin/env bash

python nap/run_hydra.py env=velocity \
    exp_name=velocity learning=flat \
    headless=False test=True follow=True no_virtual_display=True epoch=-1 \
    env.tarSpeedMin=0.0 env.tarSpeedMax=3.0 \
    env.speedChangeStepsMin=100 env.speedChangeStepsMax=300 \
    eval_fps_episodes=50 env.num_envs=1
