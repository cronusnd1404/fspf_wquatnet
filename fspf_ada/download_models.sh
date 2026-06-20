#!/bin/bash
# ==============================================================
# Setup script: Face Recognition Pipeline
# SCRFD (InsightFace) + WQuatNet + AdaFace
# ==============================================================
set -e

cd "$(dirname "$0")"

echo "==================================================="
echo " SETUP PIPELINE NHẬN DIỆN KHUÔN MẶT GÓC NGHIÊNG"
echo "==================================================="

# Tạo thư mục cần thiết
mkdir -p weights/wquatnet
mkdir -p weights/models
mkdir -p data/reference_faces
mkdir -p data/database

echo ""
echo "[1/3] CÀI ĐẶT THƯ VIỆN"
echo "---------------------------------------------------"

# Cài PyTorch với CUDA 12.1 (thay cu121 bằng cu118 nếu cần)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q
echo "  -> PyTorch (CUDA) đã cài."

# Cài các thư viện còn lại
pip install -r requirements.txt -q
echo "  -> Tất cả thư viện đã cài xong."

echo ""
echo "[2/3] TẢI SCRFD MODEL (InsightFace buffalo_l)"
echo "---------------------------------------------------"
python3 -c "
from insightface.app import FaceAnalysis
app = FaceAnalysis(name='buffalo_l', root='./weights', allowed_modules=['detection'])
app.prepare(ctx_id=0, det_size=(640, 640))
print('  -> buffalo_l đã tải.')
"

echo ""
echo "[3/3] TẢI WQUATNET WEIGHTS"
echo "---------------------------------------------------"
python3 -c "
import gdown, os

files = {
    'weights/wquatnet/RepVGG-D2se-200epochs-train.pth': '1agFhy7QiMZWaB4q13_8W9jHeTy2-DyRx',
    'weights/wquatnet/CMU_WQuatNet.pth':               '1EzVFYVCjFmZrbK3bwlyIvF2swtUWzdqd',
    'weights/wquatnet/300W_LP_WQuatNet.pth':           '1n5SOdH8eg29vmE7uTRuUKzjAuM-Hl6Fe',
}

for out, fid in files.items():
    if os.path.exists(out):
        print(f'  -> {os.path.basename(out)} đã tồn tại, bỏ qua.')
        continue
    print(f'  -> Đang tải {os.path.basename(out)}...')
    gdown.download(f'https://drive.google.com/uc?id={fid}', out, quiet=False)
    print(f'  -> Tải xong!')
"

echo ""
echo "==================================================="
echo " NOTE: AdaFace weights (adaface_ir50_ms1mv2.ckpt)"
echo " Tải tại: https://huggingface.co/VishalMishraTss/AdaFace"
echo " Lưu vào: weights/adaface_ir50_ms1mv2.ckpt"
echo "==================================================="
echo " HOÀN TẤT! Kích hoạt venv: source .venv/bin/activate"
echo " Chạy pipeline: python main.py"
echo "==================================================="
