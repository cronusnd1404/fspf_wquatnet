export DATA_DIR=/data
mkdir -p log/log_data_pre_processing
python -m scripts.pre_process_ms1m_pose_sim \
    --dataset_file ${DATA_DIR}/train_dataset/simulated_img_with_pose.txt \
    --old_image_dir /home/junyang/ \
    --image_dir ${DATA_DIR}/train_dataset \
    --ms1m_dataset_file ${DATA_DIR}/ms1m-retinaface-t1/train.lst \
    --processed_dataset_file ${DATA_DIR}/processed_train_dataset/simulated_img_with_pose.txt \
    --processed_image_dir ${DATA_DIR}/processed_train_dataset \
    --angles_to_include -35 -25 -15 -5 5 15 25 35 \
    --face_detection_model face_detection_1.0 \
    --face_alignment_model face_alignment_1.0 \
    --device cuda:0 \
    2>&1 | tee log/log_data_pre_processing/log_ms1m_pose_sim.log
python -m scripts.pre_process_pose_invariant_data \
    --dataset_config_file ./config/data_config.yaml \
    --model_config_file ./config/model_config.yaml \
    --dataset_ids ms1mv3 ms1m_pose_simulated \
    --processed_dataset_image_list_files ${DATA_DIR}/ms1m-retinaface-t1/train_pose_invariant.idx ${DATA_DIR}/processed_train_dataset/simulated_img_with_pose_pose_invariant.txt \
    --batch_size 1024 \
    --device cuda:0 \
    2>&1 | tee log/log_data_pre_processing/log_pose_invariant_data.log
