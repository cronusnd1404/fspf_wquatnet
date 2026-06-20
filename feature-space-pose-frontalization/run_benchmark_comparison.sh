#!/usr/bin/env bash
# run_benchmark_comparison.sh
# So sánh InsightFace (buffalo_l) vs model FSPF fine-tuned trên các tập eval chuẩn.
# Chỉnh các biến dưới đây cho phù hợp với môi trường.

# Thư mục chứa các file .bin eval (cplfw.bin, cfp_fp.bin, lfw.bin, calfw.bin, agedb_30.bin ...)
VAL_DIR=/media/edabk/edabk1_500gb/Bocchi/Face_Recognition/AdaDistill/data/val

# DATA_DIR dùng cho FSPF pipeline — pose embeddings sẽ được lưu tại ${DATA_DIR}/pose/
export DATA_DIR=/media/edabk/edabk1_500gb/Bocchi/Face_Recognition/AdaDistill/data

FSPF_MODEL_PATH=./models/fine-tuning.pt
INSIGHTFACE_NAME=buffalo_l        # hoặc buffalo_s, buffalo_m, ...
TEST_SET_IDS="cplfw cfp_fp lfw calfw"
BATCH_SIZE=512
DEVICE=cuda:0

python3 -m scripts.benchmark_comparison \
    --val_dir             "${VAL_DIR}" \
    --dataset_config_file ./config/data_config.yaml \
    --model_config_file   ./config/model_config.yaml \
    --fspf_model_path     "${FSPF_MODEL_PATH}" \
    --insightface_name    "${INSIGHTFACE_NAME}" \
    --test_set_ids        ${TEST_SET_IDS} \
    --batch_size          ${BATCH_SIZE} \
    --device              ${DEVICE} \
    2>/dev/null
