#!/usr/bin/env bash

python nap/run_hydra.py env=velocity \
    exp_name=velocity learning=flat env.num_envs=256
