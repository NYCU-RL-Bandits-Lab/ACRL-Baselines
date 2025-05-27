for ((seed=0;seed<=4;seed+=1))
do

python mbexp_dtwil.py -env hopper -constraint_ub 10 -constraint_type H_M -criteria dtw -obs_clip 11 -arc_beta 0.05 -arc_step 5 -seed $seed

wait

python dbc/main.py \
    --alg=bc \
    --bc-num-epochs=2000 \
    --bc-state-norm=True \
    --clip-actions=True \
    --cuda=True \
    --env-name=Hopper-v2 \
    --eval-interval=4000 \
    --eval-num-processes=10 \
    --log-interval=200 \
    --lr=0.0001 \
    --normalize-env=False \
    --num-eval=10 \
    --num-render=0 \
    --prefix=bc \
    --save-interval=100000 \
    --traj-load-path=./log/MBRLHopper-v0_H_M_seed$seed/MBRLHopper-v0_H_M_final.pth \
    --hidden-dim 256 \
    --seed=$seed \
    --constraint_val=10 \
    --constraint_type='state'

done

