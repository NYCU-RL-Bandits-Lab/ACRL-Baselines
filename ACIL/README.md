# ACIL

Implementation of DTWIL.
## Installation

### Install MuJoCo

Pleaase follow instructions below or refer to [this](https://github.com/openai/mujoco-py) official instruction.

1. Download the MuJoCo version 2.1 binaries for
   [Linux](https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz) or
   [OSX](https://mujoco.org/download/mujoco210-macos-x86_64.tar.gz).
1. Extract the downloaded `mujoco210` directory into `~/.mujoco/mujoco210`.

### Action-Constrained Imitation Learning
To install ACIL library from scratch using Anaconda, please install prerequisite by following this guideline.
After installing the prerequistie, use the following commands.
```
conda env create -f environment.yml
conda activate DTWIL
pip install tensorboard==1.15.0
```
After installing tensorboard, conda will tell you that there is a conflict caused by tensorboard and tensorflow. Just ignore the warning.
Let's keep going on.
```
cd d4rl
pip install -e .
cd ../ACIL/dbc/rl-toolkit
pip install -e .
cd ../../opolo-baselines
pip install -e .
pip install mpi4py

```

## Running 
Run the following 2 commands each time opening a new terminal
```
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/jimmywu/.mujoco/mujoco210/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
```

### DTWIL
To generate surrogate expert data (the MPC part), run mbexp_dtwil.py.
Take halfcheetah environments with box constraint for example.

```
cd ACIL
python mbexp_dtwil.py -env halfcheetah -constraint_ub 0.5 -constraint_type box -criteria dtw -obs_clip 17 -arc_beta 0 -arc_step 0 -seed 0
```
### BC
First of all, setup Weights and Biases by first logging in with wandb login <YOUR_API_KEY> and then editing config.yaml with your W&B username and project name.
To run BC with original expert data, go into /dbc and run bash file in dbc/runs:

```
cd ACIL/dbc
bash runs/halfcheetah/bc_box.sh # BC using original expert data
```
To run BC with surrogate expert data, you need to move the surrogate expert data from /log to /dbc/expert_datasets first. Then, you go into /dbc and run bash file in dbc/runs, and also make sure the file path of expert data is correct in the bash file:

```
cd ACIL/dbc
bash runs/halfcheetah/dtwil_box.sh # BC using surrogate expert data
```


### BCO/GAIfO/OPOLO
Run BCO on the HalfCheetah-v2 task with box constraint, using 5 expert trajectories, seed = 1:
```
cd ACIL/opolo-baselines/run
python train_agent.py --env HalfCheetah-v2 --seed 1 --algo td3bco  --task td3-bco --n-episodes 5 --log-dir your/absolute/log/path  --n-timesteps -1 --constraint_val 0.5 --constraint_type box
```

Run GAIfO on the Hopper-v2 task with H+M constraint, using 5 expert trajectories, seed = 2:
```
cd ACIL/opolo-baselines/run
python train_agent.py --env Hopper-v2 --seed 2 --algo trpogaifo  --task trpo-gaifo --n-episodes 5 --log-dir your/absolute/log/path  --n-timesteps -1 --constraint_val 10 --constraint_type H_M
```

Run OPOLO on the maze2d-medium-v1 task with M+O constraint, using 100 expert trajectories, seed = 3:
```
cd ACIL/opolo-baselines/run
python train_agent.py --env maze2d-medium-v1 --seed 3 --algo opolo  --task td3-opolo-idm-decay-reg --n-episodes 100 --log-dir your/absolute/log/path --n-timesteps -1 --constraint_val 0.5 --constraint_type M_O
```
If you complete BCO/GAIfO/OPOLO training using above commands, you can run the following commands to evaluate the resulting model:
```
cd ACIL/opolo-baselines/run
python train_agent.py --env HalfCheetah-v2 --seed 1 --algo td3bco  --task eval-td3-bco --n-episodes 5 --log-dir your/absolute/log/path  --n-timesteps -1 --constraint_val 0.5 --constraint_type box # evalutate BCO model
python train_agent.py --env Hopper-v2 --seed 2 --algo trpogaifo  --task eval-trpo-gaifo --n-episodes 5 --log-dir your/absolute/log/path  --n-timesteps -1 --constraint_val 10 --constraint_type H_M # evalutate GAIfO model
python train_agent.py --env maze2d-medium-v1 --seed 3 --algo opolo  --task eval-td3-opolo-idm-decay-reg --n-episodes 100 --log-dir your/absolute/log/path --n-timesteps -1 --constraint_val 0.5 --constraint_type M_O # evalutate OPOLO model
```
The commands are the same as for training, but the ```--task``` flag should be changed to: ```eval-``` + ```<task-used-for-training>.```".
