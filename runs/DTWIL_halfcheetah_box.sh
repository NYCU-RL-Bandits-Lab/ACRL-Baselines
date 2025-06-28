for ((seed=0;seed<=2;seed+=1))
do

python mbexp_dtwil.py -env halfcheetah -constraint_ub 0.5 -constraint_type box -criteria dtw -obs_clip 17 -arc_beta 0 -arc_step 0 -seed $seed -logdir dbc/surrogate_expert

wait
"
python dbc/dbc/main.py \
    --alg=bc \
    --bc-num-epochs=2000 \
    --bc-state-norm=True \
    --clip-actions=True \
    --cuda=True \
    --env-name=HalfCheetah-v3 \
    --eval-interval=4000 \
    --eval-num-processes=10 \
    --log-interval=200 \
    --lr=0.0001 \
    --normalize-env=False \
    --num-eval=10 \
    --num-render=0 \
    --prefix=bc \
    --save-interval=100000 \
    --traj-load-path=./log/MBRLHalfCheetah-v0_box_curve9.pth \
    --traj-load-path=./log/MBRLHalfCheetah-v0_box_seed$seed/MBRLHalfCheetah-v0_box_final.pth \
    --hidden-dim 256 \
    --seed=$seed \
    --constraint_val=0.5\
    --constraint_type='box'"

done

