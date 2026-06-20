"""Head pose estimator wrapper (WQuatNet).

Sử dụng kiến trúc WQuatNet với backbone RepVGG để ước lượng góc đầu (Yaw, Pitch, Roll).
Model được load dưới dạng deployed (reparameterized), không cần backbone weights riêng.

Cách dùng:
    estimator = PoseEstimator()
    yaw, pitch, roll = estimator.estimate(face_img_bgr)
"""

import sys
import os
import numpy as np
import torch
import torch.nn.functional as F
import cv2

from src.paths import WQUATNET_WEIGHT_PATH

# Thêm src/WQuatNet vào path để import backbone và utils
_WQUATNET_DIR = os.path.join(os.path.dirname(__file__), "WQuatNet")
if _WQUATNET_DIR not in sys.path:
    sys.path.insert(0, _WQUATNET_DIR)


def _rotation_matrix_to_euler(rot_mat: torch.Tensor):
    """Chuyển rotation matrix 3x3 sang góc Euler (yaw, pitch, roll) theo độ.

    Convention: YXZ (Yaw → Pitch → Roll)
    """
    # rot_mat shape: (B, 3, 3)
    # Lấy các phần tử cần thiết
    sy = torch.sqrt(rot_mat[:, 0, 0] ** 2 + rot_mat[:, 1, 0] ** 2)
    singular = sy < 1e-6

    # Tính pitch (X-axis rotation)
    pitch = torch.where(
        singular,
        torch.atan2(-rot_mat[:, 1, 2], rot_mat[:, 1, 1]),
        torch.atan2(rot_mat[:, 2, 1], rot_mat[:, 2, 2]),
    )

    # Tính yaw (Y-axis rotation)
    yaw = torch.where(
        singular,
        torch.atan2(-rot_mat[:, 2, 0], sy),
        torch.atan2(-rot_mat[:, 2, 0], sy),
    )

    # Tính roll (Z-axis rotation)
    roll = torch.where(
        singular,
        torch.zeros_like(pitch),
        torch.atan2(rot_mat[:, 1, 0], rot_mat[:, 0, 0]),
    )

    # Chuyển sang độ
    yaw = torch.rad2deg(yaw)
    pitch = torch.rad2deg(pitch)
    roll = torch.rad2deg(roll)

    return yaw, pitch, roll


class PoseEstimator:
    """Ước lượng góc đầu dùng WQuatNet.

    Args:
        weight_path: Đường dẫn đến file weights đã deploy (.pth).
                     Mặc định dùng CMU_WQuatNet.pth (full-range: ±180°).
        backbone_name: Tên backbone RepVGG (mặc định 'RepVGG-D2se').
        deploy: True nếu dùng model đã reparameterized (inference mode).
    """

    # Input size của WQuatNet
    INPUT_SIZE = 224
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        weight_path=None,
        backbone_name: str = "RepVGG-D2se",
        deploy: bool = True,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model_loaded = False
        if weight_path is None:
            weight_path = WQUATNET_WEIGHT_PATH
        weight_path = str(weight_path)

        try:
            from model import WQuatNet

            # Deploy mode: model đã được reparameterized, không cần backbone_file
            self.model = WQuatNet(
                backbone_name=backbone_name,
                backbone_file="",   # Không cần khi deploy=True và load full state_dict
                deploy=deploy,
                pretrained=False,   # Sẽ load thủ công từ weight_path
                dim_out=4,
                normalize_output=True,
            )

            if not os.path.exists(weight_path):
                print(
                    f"[PoseEstimator] CẢNH BÁO: Không tìm thấy weights tại '{weight_path}'. "
                    "Chạy setup.sh hoặc download_models.sh để tải về. "
                    "Sẽ trả về giá trị mặc định (0, -15, 0)."
                )
                return

            checkpoint = torch.load(weight_path, map_location=self.device, weights_only=False)

            # Xử lý nhiều định dạng checkpoint
            if isinstance(checkpoint, dict):
                if "state_dict" in checkpoint:
                    state = checkpoint["state_dict"]
                elif "model_state_dict" in checkpoint:
                    state = checkpoint["model_state_dict"]
                else:
                    state = checkpoint
                # Loại bỏ prefix 'module.' nếu train với DataParallel
                state = {k.replace("module.", ""): v for k, v in state.items()}
            else:
                state = checkpoint

            self.model.load_state_dict(state, strict=False)
            self.model.to(self.device).eval()
            self._model_loaded = True
            print(f"[PoseEstimator] WQuatNet đã tải từ: {weight_path} ({self.device})")

        except Exception as e:
            print(f"[PoseEstimator] Lỗi khi tải WQuatNet: {e}")
            print("[PoseEstimator] Sẽ sử dụng giá trị mockup.")

    def _preprocess(self, bgr_img: np.ndarray) -> torch.Tensor:
        """Tiền xử lý ảnh khuôn mặt BGR → tensor chuẩn hóa ImageNet."""
        # Resize về 224x224
        img = cv2.resize(bgr_img, (self.INPUT_SIZE, self.INPUT_SIZE))
        # BGR → RGB
        img = img[:, :, ::-1].astype(np.float32) / 255.0
        # Chuẩn hóa ImageNet
        img = (img - self.MEAN) / self.STD
        # HWC → CHW → BCHW
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
        return tensor.to(self.device)

    def _preprocess_batch(self, bgr_imgs) -> torch.Tensor:
        """Tiền xử lý nhiều crop khuôn mặt thành một batch tensor."""
        tensors = []
        for bgr_img in bgr_imgs:
            img = cv2.resize(bgr_img, (self.INPUT_SIZE, self.INPUT_SIZE))
            img = img[:, :, ::-1].astype(np.float32) / 255.0
            img = (img - self.MEAN) / self.STD
            tensors.append(img.transpose(2, 0, 1))

        batch = np.stack(tensors, axis=0)
        return torch.from_numpy(batch).float().to(self.device)

    def estimate(self, face_img: np.ndarray):
        """Ước lượng góc đầu từ ảnh khuôn mặt (BGR).

        Args:
            face_img: Ảnh BGR crop khuôn mặt (numpy array).

        Returns:
            Tuple[float, float, float]: (yaw, pitch, roll) theo độ.
                - yaw:   âm = nhìn trái, dương = nhìn phải
                - pitch: âm = cúi xuống, dương = ngước lên
                - roll:  góc nghiêng đầu
        """
        if not self._model_loaded:
            return 0.0, -15.0, 0.0

        if face_img is None or face_img.size == 0:
            return 0.0, -15.0, 0.0

        try:
            with torch.inference_mode():
                tensor = self._preprocess(face_img)
                # WQuatNet trả về quaternion đã normalize (w, x, y, z)
                quat = self.model(tensor)  # (1, 4)

                # Chuyển quaternion → rotation matrix
                rot_mat = self._quat_to_rotmat(quat)  # (1, 3, 3)

                # Chuyển rotation matrix → Euler angles
                yaw, pitch, roll = _rotation_matrix_to_euler(rot_mat)

                return (
                    float(yaw[0].cpu()),
                    float(pitch[0].cpu()),
                    float(roll[0].cpu()),
                )
        except Exception as e:
            print(f"[PoseEstimator] Lỗi inference: {e}")
            return 0.0, -15.0, 0.0

    def estimate_batch(self, face_imgs):
        """Ước lượng góc đầu cho nhiều crop khuôn mặt trong một lần forward.

        Returns:
            List tuple (yaw, pitch, roll), cùng thứ tự với face_imgs.
        """
        if not face_imgs:
            return []

        default_pose = (0.0, -15.0, 0.0)
        if not self._model_loaded:
            return [default_pose for _ in face_imgs]

        valid_imgs = []
        valid_indexes = []
        results = [default_pose for _ in face_imgs]

        for idx, face_img in enumerate(face_imgs):
            if face_img is not None and face_img.size != 0:
                valid_imgs.append(face_img)
                valid_indexes.append(idx)

        if not valid_imgs:
            return results

        try:
            with torch.inference_mode():
                tensor = self._preprocess_batch(valid_imgs)
                quat = self.model(tensor)
                rot_mat = self._quat_to_rotmat(quat)
                yaw, pitch, roll = _rotation_matrix_to_euler(rot_mat)

                poses = torch.stack((yaw, pitch, roll), dim=1).detach().cpu().numpy()

            for idx, pose in zip(valid_indexes, poses):
                results[idx] = (float(pose[0]), float(pose[1]), float(pose[2]))
            return results
        except Exception as e:
            print(f"[PoseEstimator] Lỗi batch inference: {e}")
            return results

    @staticmethod
    def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
        """Chuyển quaternion (batch) thành rotation matrix.

        Args:
            q: Tensor shape (B, 4), thứ tự [w, x, y, z] hoặc [x, y, z, w].
               WQuatNet output là (w, x, y, z).

        Returns:
            Rotation matrix (B, 3, 3).
        """
        # Normalize an toàn
        q = F.normalize(q, p=2, dim=1)
        # WQuatNet output (Rotation.from_quat) dùng [x, y, z, w]
        x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

        B = q.shape[0]
        rot = torch.stack(
            [
                1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
            ],
            dim=1,
        ).reshape(B, 3, 3)
        return rot
