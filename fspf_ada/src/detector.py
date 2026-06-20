"""Face detector wrapper (SCRFD) using insightface."""

from insightface.app import FaceAnalysis

from src.paths import WEIGHTS_DIR


class FaceDetector:
    def __init__(self, gpu_id: int = 0, det_size=(1280, 1280), det_thresh: float = 0.35):
        # Khởi tạo SCRFD, dùng onnxruntime-gpu
        self.app = FaceAnalysis(
            name="buffalo_l",
            root=str(WEIGHTS_DIR),
            allowed_modules=["detection"],
        )
        self.app.prepare(ctx_id=gpu_id, det_size=det_size, det_thresh=det_thresh)

    def detect(self, img):
        # Phát hiện và trả về danh sách các khuôn mặt (chứa bounding box và landmarks)
        faces = self.app.get(img)
        return faces
