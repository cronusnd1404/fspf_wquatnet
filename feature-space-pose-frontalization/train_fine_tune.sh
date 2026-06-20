export DATA_DIR=/data
mkdir -p log/log_fine_tune
python -m scripts.train \
    --dataset_config_file ./config/data_config.yaml \
    --model_config_file ./config/model_config.yaml \
    --dataset_ids ms1mv3_pose_invariant ms1m_pose_simulated_pose_invariant \
    --model_id fine_tune_frontalization_module \
    --epoches 24 \
    --lr 0.0001 \
    --batch_size 256 \
    --momentum 0.9 \
    --weight_decay 0.0001 \
    --ce_loss 0.5 \
    --mse_loss 2 \
    --ada_loss \
    --pytorch_seed 42 \
    --device cuda:0 \
    --print_freq 200 \
    --log_dir log/log_fine_tune \
    --model_output_dir models/out_dir_fine_tune \
    --tensorboardx_log_dir mv-fspfm \
    2>&1 | tee log/log_fine_tune/log.log
