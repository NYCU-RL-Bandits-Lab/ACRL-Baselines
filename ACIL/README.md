# ACIL

Implementation of DTWIL (MPCIL).
## Installation

1. To install from scratch using Anaconda, use the following
   commands.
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
cd ../dbc/rl-toolkit
pip install -e .
```

To generate surrogate expert data (the MPC part), run mbexp_dtwil.py.
Take halfcheetah environments with box constraint for example.

```
python mbexp_dtwil.py -env halfcheetah -constraint_ub 0.5 -constraint_type box -criteria dtw -obs_clip 17 -arc_beta 0 -arc_step 0 -seed 0
```

To run BC with original or surrogate expert data, you need to move the surrogate expert data to /dbc/expert_datasets first. Then, you go into /dbc and run bash file in dbc/runs, and also make sure the path file is correct.

```
bash runs/DTWIL_halfcheetah_box.sh
cd dbc
bash runs/halfcheetah/bc_box.sh # BC using original expert data
bash runs/halfcheetah/dtwil_box.sh # BC using surrogate expert data
```

