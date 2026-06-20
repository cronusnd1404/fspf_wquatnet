export DATA_DIR=/data
mkdir -p log/log_pre_train
python -m scripts.train \
    --dataset_config_file ./config/data_config.yaml \
    --model_config_file ./config/model_config.yaml \
    --dataset_ids ms1mv3 ms1m_pose_simulated \
    --model_id pre_train_model \
    --epoches 18 \
    --lr 0.1 \
    --lr_step 10:0.1 13:0.1 16:0.1 \
    --batch_size 256 \
    --momentum 0.9 \
    --weight_decay 0.0001 \
    --ce_loss 1 \
    --pytorch_seed 42 \
    --device cuda:0 \
    --print_freq 200 \
    --log_dir log/log_pre_train \
    --model_output_dir models/out_dir_pre_train \
    --tensorboardx_log_dir mv-fspfm \
    2>&1 | tee log/log_pre_train/log.log
