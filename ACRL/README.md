
# ARAM: Efficient Action-Constrained Reinforcement Learning via Acceptance-Rejection Method and Augmented MDPs

**Efficient Action-Constrained Reinforcement Learning via Acceptance-Rejection Method and Augmented MDPs**

Wei Hung, [Shao-Hua Sun](https://shaohua0116.github.io/), [Ping-Chun Hsieh](https://pinghsieh.github.io/)

![The complete training process of ARAM.](https://github.com/user-attachments/assets/142c0c0a-21ce-43c7-9b53-780d967e0cc9)

  When an action is sampled from the policy, if it belongs to the feasible set, the transition is stored in the Replay Buffer (blue). Otherwise, the corresponding penalty transition is stored in the Augmented Replay Buffer, and another action is resampled (red). These stored transitions are then used to update the policy and critic networks.

---

## Code Structure

The codebase is organized as follows:

- `main.py`: Entry point for training ARAM.
- `models/`: Contains neural network implementations for policy and value networks.
- `environments/`: Includes custom environments and action constraints.
- `utils/`: Utility functions for batch operations.
- `Constraint_Check.py`: Used to verify if actions satisfy the constraints.
- `Constraint_Proj.py`: Ensures actions interacting with the environment strictly adhere to constraints using QP computations.

---

### Action-Constrained Reinforcement Learning
To install ACRL library from scratch using Anaconda, please install prerequisite by following this guideline.
After installing the prerequistie, use the following commands.
```
conda env create -f environment.yml
conda activate ACRL
pip install git+https://github.com/ku2482/rltorch
git clone https://github.com/benelot/pybullet-gym.git && cd pybullet-gym && pip install -e . && cd ..
```

## Basic Usage

### Training

Run the following command to train the model with a specific problem setup:

```bash
python main.py --env_id MO_reacher_L2_005-v0 --prob_id Re+L2_005 --start_steps 1000 --seed 1
```
- The `env_id` corresponds to a specific environment.
- The `prob_id` corresponds to a specific environment and its associated action constraints.

### Testing

To evaluate a trained model, use:

```bash
python eval.py --env_id MO_reacher_L2_005-v0 --prob_id Re+L2_005 --pref 0.1 0.9 --model_path /tmp/policy.pth 
```

- The `env_id` corresponds to a specific environment.
- The `prob_id` corresponds to a specific environment and its associated action constraints.
- The `pref` defines two preference weights for multi-objective evaluation.

---

## Problem Setup

Define a custom problem by specifying the environment and action constraints. The following table shows the action constraints for various environments:

| **Environment** | **prob_id** | **Action Constraint** |
|------------------|------------------------|-------------|
| HopperVel        | H+M_10 | $\sum_{i=1}^3 \max(w_i a_i, 0) \leq 10$ | 
| Hopper           | H+M_10 | $\sum_{i=1}^3 \max(w_i a_i, 0) \leq 10$ | 
| Reacher          | Re+L2_005 | $a_1^2 + a_2^2 \leq 0.05$ | 
| HalfCheetah      | HC+O_20 | $\sum_{i=1}^6 \|w_i a_i\| \leq 20$ |
| Ant              | An+L2_2 | $\sum_{i=1}^8 \|a_i * a_i\| \leq 2$ | 
| NSFnet           | NSFnetV2+S | $\sum_{i \in \text{link}_j} a_i \leq 50$ | 
| BSS3z            | BSS3z+S+D40 | $\|\sum_{i=1}^5 a_i - 90\| \leq 5, \ a_i \leq 40$ | 
| BSS5z            | BSS5z+S+D40 | $\|\sum_{i=1}^3 a_i - 150\| \leq 5, \ a_i \leq 40$ | 


---

## Baseline Algorithms

The repository contains the following algorithms for action-constrained reinforcement learning.  
Our implementation is built on top of [Stable Baselines3](https://stable-baselines3.readthedocs.io/en/master).  
For the details of the algorithms, please refer to our forthcoming paper.

### TD3 Family

| Algorithm | Description |
|----------|-------------|
| **DPro**     | TD3 with critic trained using projected actions |
| **DPro+**    | DPro with the penalty term |
| **DPre**     | TD3 with pre-projected actions |
| **DPre+**    | DPre with penalty term |
| **DOpt**     | TD3 with optimization layer |
| **DOpt+**    | DOpt with penalty term |
| **NFW**      | NFWPO with TD3 techniques [NFWPO](https://proceedings.mlr.press/v161/lin21b.html) |
| **DAlpha**   | TD3 with α-projection |
| **DRad**     | TD3 with radial squashing |

### SAC Family

| Algorithm | Description |
|----------|-------------|
| **SPre**     | SAC with pre-projected actions |
| **SPre+**    | SPre with penalty term |
| **SAlpha**   | SAC with α-projection |
| **SRad**     | SAC with radial squashing |

---

## Examples

### Running

You can run any algorithm on a specified problem with logging by executing:

```bash
python3 -m train --log_dir <log_dir> --prob_id <problem_id> --algo_id <algorithm_id> --seed <seed>
```


## Reference

- [rltorch](https://github.com/toshikwa/rltorch): A simple framework for reinforcement learning in PyTorch.
- [action-constrained benchmark](https://github.com/omron-sinicx/action-constrained-RL-benchmark/tree/master): The action-constrained benchmark.

## Citation

If you think our program is helpful, you can cite our work:

```
@inproceedings{hungefficient,
  title={Efficient Action-Constrained Reinforcement Learning via Acceptance-Rejection Method and Augmented MDPs},
  author={Hung, Wei and Sun, Shao-Hua and Hsieh, Ping-Chun},
  booktitle={The Thirteenth International Conference on Learning Representations}
}
```
