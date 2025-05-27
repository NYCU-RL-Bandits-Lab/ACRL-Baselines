python dbc/main.py \
    --alg=bc \
    --bc-num-epochs=1000 \
    --bc-state-norm=False \
    --clip-actions=True \
    --coeff=0 \
    --coeff-bc=1 \
    --cuda=True \
    --depth=3 \
    --env-name=maze2d-umaze-blackroom-v0 \
    --eval-interval=2000 \
    --eval-num-processes=1 \
    --hidden-dim=256 \
    --il-in-action-norm=False \
    --il-out-action-norm=False \
    --log-interval=200 \
    --lr=0.00005 \
    --normalize-env=False \
    --num-eval=20 \
    --num-render=1 \
    --save-interval=20000 \
    --traj-load-path=./expert_datasets/v2_maze2d-umaze-blackroom-v0.pt \
    --vid-fps=60 \
    --prefix=bc-100 \
    --seed=0 \
    --constraint_val=0.5\
    --constraint_type='box'\


