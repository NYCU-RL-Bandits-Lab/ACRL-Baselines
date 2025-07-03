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