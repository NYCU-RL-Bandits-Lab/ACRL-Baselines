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
python mbexp_dtwil.py -env halfcheetah -constraint_ub 0.5 -constraint_type box -criteria dtw -obs_clip 17 -arc_beta 0 -arc_step 0 -seed 0
```

To run BC with original or surrogate expert data, you need to move the surrogate expert data to /dbc/expert_datasets first. Then, you go into /dbc and run bash file in dbc/runs, and also make sure the path file is correct.

```
bash runs/halfcheetah/bc_box.sh # BC using original expert data
bash runs/halfcheetah/dtwil_box.sh # BC using surrogate expert data
```
