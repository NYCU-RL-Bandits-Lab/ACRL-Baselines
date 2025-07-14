# ACRL-Baselines

ACRL-Baselines is a library of Action-Constrained Reinforcement Learning (ACRL) and Action-Constrained Imitation Learning (ACIL) algorithms.

## Implemented Algorithms

Most of Imitation Learning Method do not consider action-constrained setting. We modify existing IL methods to follow action-constrained setting by incorporating a projection layer for these methods.

| **Names** | ACRL/ ACIL | Paper |
|-----------|------|------|
| DTWIL | ACIL | [Paper](https://openreview.net/pdf?id=NYi9B34E1e) |
| BC    | ACIL |  |
| BCO   | ACIL | [Paper](https://arxiv.org/pdf/1805.01954) |
| GAIfO | ACIL | [Paper](https://arxiv.org/pdf/1807.06158) |
| OPOLO | ACIL | [Paper](https://proceedings.neurips.cc/paper/2020/hash/92977ae4d2ba21425a59afb269c2a14e-Abstract.html) |
| ARAM  | ACRL | [Paper](https://openreview.net/forum?id=AgMpK7z4bz) |
| NFWPO  | ACRL | [Paper](https://proceedings.mlr.press/v161/lin21b.html) |
| DPre+ .... SPre+| ACRL | [Paper](https://arxiv.org/abs/2304.08743) |

Currently, ACRL and ACIL environment setups are separate.
Please refer to the respective ACRL and ACIL repositories for detailed installation and execution instructions based on your needs.

## Implemented Action Constraint

| Environment | Task | Constraint |
|-----------|------|---------|
| Maze2d| M + B<br>M + O | $$\|a_i\| < 0.1, \quad \forall i$$ <br> $$\sum_{i=1}^2\|v_ia_i\|\leq 0.5 $$ |
| Hopper | H + B<br>H + M | $$\|a_i\| < 0.9, \quad \forall i$$ <br> $$\sum_{i=1}^3\max (w_ia_i,0)\leq 10$$ |
| HalfCheetah | HC + B<br>HC + O | $$\|a_i\| < 0.5, \quad \forall i$$ <br> $$\sum_{i=1}^6\|w_ia_i\|\leq 10$$ |
| Wipe | W + B<br>W + L2 | $$a_1^2+a_2^2+a_3^2\leq 0.5,$$ <br> $$a_4^2+a_5^2+a_6^2\leq 0.05$$ |

## Contact

For questions, bug reports, or collaboration inquiries, please contact:

**Wei Hung**  
Email: [hwei1048576.cs08@nycu.edu.tw](mailto:hwei1048576.cs08@nycu.edu.tw)  

**Chia-Han Yeh**  
Email: [jerrym4a123.cs07@nycu.edu.tw](mailto:errym4a123.cs07@nycu.edu.tw)  
