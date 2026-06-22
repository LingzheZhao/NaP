<p align="center">
<h1 align="center"<strong>NaP-Control: Navigating Diffusion Prior for Versatile and Fast Character Control</strong></h1>
  <p align="center">
    Chia-Wen Chen
    ·
    <a href='https://wuyan01.github.io/' target='_blank'>Yan Wu</a>
    ·
    <a href='https://korrawe.github.io/' target='_blank'>Korrawe Karunratanakul</a>
    ·
    <a href='https://vlg.inf.ethz.ch/team/Prof-Dr-Siyu-Tang.html' target='_blank'>Siyu Tang</a>
    <br>
    ETH Zurich
  </p>
</p>
<p align="center">
  <a href='https://arxiv.org/abs/2605.20209'>
    <img src='https://img.shields.io/badge/arXiv-2605.20209-A42C25?style=flat&logo=arXiv&logoColor=A42C25'></a>
  <a href='https://arxiv.org/pdf/2605.20209'>
    <img src='https://img.shields.io/badge/Paper-PDF-yellow?style=flat&logo=arXiv&logoColor=yellow'></a>
  <a href='https://chiawenchen.github.io/nap-control-project/'>
    <img src='https://img.shields.io/badge/Project-Page-green?style=flat&logo=Google%20chrome&logoColor=green'></a>
</p>

## 🏠 About
<div style="text-align: center;">
    <img src="./assets/teaser.png" width=100% >
</div>
NaP-Control is a latent noise optimization framework that combines reinforcement learning (RL) with a task-agnostic diffusion-based motion prior to achieve precise, whole-body character control. Instead of relying on slow, iterative gradient guidance at test-time, it learns to navigate the diffusion prior’s input noise space to generate task-driven, physically plausible behaviors.

## 🚀 Getting Started

### Dependencies

Follow the following instructions:

1. Clone repo and download submodule:
```
git clone -b main --recursive git@github.com:chiawenchen/NaP.git
# please check whether `./UniPhys` exists before proceeding
```

2. Create new conda environment and install pytroch
```
conda create python=3.8 -n "nap"
conda activate nap
conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-cuda=12.1 -c pytorch -c nvidia
```

3. Install [IsaacGym Preview 4](https://developer.nvidia.com/isaac-gym)
```
cd IsaacGym_Preview_4_Package/isaacgym/python
pip install -e .
# cd back to project's root, "NaP"

# add your conda env path to ~/.bashrc
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

4. install requirements
```
pip install -r requirements.txt
cd poselib && pip install -e . && cd ..
```

5. Download data:
```
bash download_data.sh
```

6. Download [SMPL body models](https://smpl.is.tue.mpg.de/) and organize them as follows:
```
|-- assets
|-- data
    |-- smpl
        |-- SMPL_FEMALE.pkl
        |-- SMPL_MALE.pkl
        |-- SMPL_NEUTRAL.pkl
        |-- ...
|-- nap
|-- output
```

## 🎮 Play NaP-Control!
* Far Goal Reaching
```bash
# test
sh nap/scripts/far_goal_test.sh
# train
sh nap/scripts/far_goal_train.sh

# terrain - test
sh nap/scripts/terrain_far_goal_test.sh
# terrain - train
sh nap/scripts/terrain_far_goal_train.sh
```

* Agile Right Hand Reaching
```bash
# test
sh nap/scripts/agile_goal_test.sh
# train
sh nap/scripts/agile_goal_train.sh

# terrain - test
sh nap/scripts/terrain_agile_goal_test.sh
# terrain - train
sh nap/scripts/terrain_agile_goal_train.sh
```

* Velocity Control
```bash
# test
sh nap/scripts/velocity_test.sh
# train
sh nap/scripts/velocity_train.sh

# terrain - test
sh nap/scripts/terrain_velocity_test.sh
# terrain - train
sh nap/scripts/terrain_velocity_train.sh
```

* Object Interaction
```bash
# test
sh nap/scripts/sit_test.sh
# train
sh nap/scripts/sit_train.sh
```

* Multi Goal Interaction
```bash
# test
sh nap/scripts/multi_goal_test.sh
# train
sh nap/scripts/multi_goal_train.sh
```

* Path Following (trajectory)
```bash
# test
sh nap/scripts/traj_test.sh
# train
sh nap/scripts/traj_train.sh
```

* Evaluation

Eval scripts follow the same naming as training (`*_eval.sh` for flat tasks, `terrain_*_eval.sh` for terrain). To collect trajectories for metrics, run an eval script (e.g. `sh nap/scripts/far_goal_eval.sh`). It saves a motion `.pkl` under `output/joint_positions/`. Then run:

```bash
python nap/evaluation/run_evaluate.py --data-path <saved_motion_file_path>
```

To measure inference speed, use the corresponding `*_test.sh` scripts with `headless=True`.

`./train_singularity_velocity.sh` and `submit_velocity.sh` provide a workflow to submit training jobs on a cluster using Singularity containers and SLURM job scheduling.

### Viewer Shortcuts

When running with the Isaac Gym viewer (`headless=False`), the following keyboard shortcuts are available (defined in `nap/env/tasks/base_task.py`):

| Key | Action |
| --- | --- |
| `L` | Toggle video recording |
| `;` | Cancel video recording and clear the recording buffer |
| `R` | Reset the environment |
| `F` | Toggle follow camera |

## 🔗 Citation
If you find our work helpful, please cite:

```bibtex
@misc{chen2026napcontrolnavigatingdiffusionprior,
      title={NaP-Control: Navigating Diffusion Prior for Versatile and Fast Character Control},
      author={Chia-Wen Chen and Yan Wu and Korrawe Karunratanakul and Siyu Tang},
      year={2026},
      eprint={2605.20209},
      archivePrefix={arXiv},
      primaryClass={cs.GR},
      url={https://arxiv.org/abs/2605.20209},
}
```

```bibtex
@inproceedings{wu2025uniphys,
  title={UniPhys: Unified Planner and Controller with Diffusion for Flexible Physics-Based Character Control},
  author={Wu, Yan and Karunratanakul, Korrawe and Luo, Zhengyi and Tang, Siyu},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2025}
}
```

This repository builds upon the following awesome open-source projects:
- [rl_games](https://github.com/Denys88/rl_games): Contributes to the reinforcement learning code  
- [PULSE](https://github.com/ZhengyiLuo/PULSE): Contributes to the simulation environment setup and decoder code  
