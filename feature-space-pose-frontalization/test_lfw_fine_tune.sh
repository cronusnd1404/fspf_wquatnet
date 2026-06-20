export DATA_DIR=/data
mkdir -p log/log_evaluate_fine_tune
python -m scripts.test_lfw \
    --dataset_config_file ./config/data_config.yaml \
    --model_config_file ./config/model_config.yaml \
    --test_set_ids cplfw cfp_fp lfw calfw agedb30 \
    --model_id test_model \
    --model_paths ./models/out_dir_fine_tune/ \
    --roc_dir ./roc/roc_fine_tune \
    --batch_size 512 \
    --device cuda:0 \
    2>&1 | tee log/log_evaluate_fine_tune/log.log
