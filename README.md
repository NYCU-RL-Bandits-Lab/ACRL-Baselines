# ACRL-Baselines

ACRL-Baselines is a library of Action-Constrained Reinforcement Learning (ACRL) and Action-Constrained Imitation Learning (ACIL) algorithms.

## Implemented Algorithms

Most of Imitation Learning Method do not consider action-constrained setting. We modify existing IL methods to follow action-constrained setting by incorporating a projection layer for these methods.

| **Names** | ACRL/ ACIL | Paper |
|-----------|------|------|
| DTWIL | ACIL | [Paper] |
| BC    | ACIL | [Paper] |
| BCO   | ACIL | [Paper] |
| GAIfO | ACIL | [Paper] |
| OPOLO | ACIL | [Paper] |
| ARAM  | ACRL | [Paper] |

## Implemented Action Constraint

| Environment | Task | Constraint |
|-----------|------|---------|
| Maze2d| M + B<br>M + O | $$\|a_i\| < 0.1, \quad \forall i$$ <br> $$\sum_{i=1}^2\|v_ia_i\|\leq 0.5 $$ |
| Hopper | H + B<br>H + M | $$\|a_i\| < 0.9, \quad \forall i$$ <br> $$\sum_{i=1}^3\max (w_ia_i,0)\leq 10$$ |
| HalfCheetah | HC + B<br>HC + O | $$\|a_i\| < 0.5, \quad \forall i$$ <br> $$\sum_{i=1}^6\|w_ia_i\|\leq 10$$ |
| Wipe | W + B<br>W + L2 | $$a_1^2+a_2^2+a_3^2\leq 0.5,$$ <br> $$a_4^2+a_5^2+a_6^2\leq 0.05$$ |

## Installation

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
cd ../opolo-baselines
pip install -e .
pip install mpi4py

```

## Running 

### DTWIL
To generate surrogate expert data (the MPC part), run mbexp_dtwil.py.
Take halfcheetah environments with box constraint for example.

```
cd ACIL
python mbexp_dtwil.py -env halfcheetah -constraint_ub 0.5 -constraint_type box -criteria dtw -obs_clip 17 -arc_beta 0 -arc_step 0 -seed 0
```
### BC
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