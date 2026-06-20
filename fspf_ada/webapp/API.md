# API contract — Jetson AGX Edge Service

Tài liệu này đặc tả các HTTP API endpoints của `edge_service.py` chạy trên Jetson AGX.

## Cấu hình Cổng & Xác thực
- **Port mặc định**: `8000`
- **Xác thực**: Sử dụng Bearer Token ở header hoặc tham số URL `token` nếu biến `API_TOKEN` được thiết lập.
  - Header: `Authorization: Bearer <API_TOKEN>`
  - URL Query: `?token=<API_TOKEN>`

---

## 1. Video Stream
### `GET /video_feed`
Phát luồng video MJPEG thời gian thực từ camera đã được xử lý qua AttendancePipeline.

- **Response Header**: `Content-Type: multipart/x-mixed-replace; boundary=frame`
- **URL Parameter (tùy chọn)**: `?token=<API_TOKEN>` (dành cho thẻ `<img>` của trình duyệt)

---

## 2. API Endpoints

### `GET /api/status`
Lấy trạng thái hiện tại của camera pipeline và số lượng sự kiện log.

- **Response JSON**:
  ```json
  {
    "camera": "rtsp",
    "event_counts": {
      "pose_rejected": 12,
      "recognized": 184,
      "too_small": 4,
      "unknown": 48
    },
    "fps": 18.5,
    "live": true,
    "recognizer": "fspf_finetune",
    "status": "Running (rtsp)"
  }
  ```

### `POST /api/config/apply`
Cập nhật nóng (Hot-reload) tham số của pipeline đang chạy mà không ngắt camera.

- **Request JSON**:
  ```json
  {
    "threshold": 0.68,
    "match_margin": 0.05,
    "det_thresh": 0.30,
    "event_log_cooldown": 15
  }
  ```
- **Response JSON**:
  ```json
  {
    "config": {
      "det_thresh": 0.3,
      "event_log_cooldown": 15,
      "match_margin": 0.05,
      "threshold": 0.68
    },
    "status": "applied"
  }
  ```

### `POST /api/pipeline/control`
Bắt đầu, tạm dừng hoặc khởi động lại luồng camera.

- **Request JSON**:
  ```json
  {
    "command": "start"
  }
  ```
  *(Các lệnh hợp lệ: `"start"`, `"stop"`, `"restart"`)*
- **Response JSON**:
  ```json
  {
    "status": "started"
  }
  ```

### `POST /api/rebuild`
Kích hoạt chạy ngầm kịch bản `register_faces.py` để nhúng lại toàn bộ ảnh khuôn mặt cơ sở dữ liệu.

- **Response JSON**:
  ```json
  {
    "status": "rebuilding"
  }
  ```

### `GET /api/persons`
Liệt kê danh sách các mã định danh người dùng đã đăng ký và số lượng mẫu nhúng tương ứng.

- **Response JSON**:
  ```json
  [
    { "person_id": "dat_bui", "num_samples": 4 },
    { "person_id": "nguyen_van_a", "num_samples": 1 }
  ]
  ```

### `POST /api/persons/add`
Đăng ký khuôn mặt mới bằng cách tải ảnh lên. Ghi đè hoặc tạo mới thư mục và tự động nhúng lại cơ sở dữ liệu.

- **Content-Type**: `multipart/form-data`
- **Form Data**:
  - `person_id`: Tên định danh (ví dụ: `dat_bui`)
  - `image`: File ảnh tải lên
- **Response JSON**:
  ```json
  {
    "file_saved": "my_face.jpg",
    "person_id": "dat_bui",
    "status": "added"
  }
  ```

### `GET /api/events`
Đọc danh sách sự kiện điểm danh từ file CSV log.

- **Request Params**:
  - `limit`: Số lượng sự kiện tối đa cần lấy (mặc định `50`).
  - `decision`: Bộ lọc quyết định (`"recognized"`, `"unknown"`, `"pose_rejected"`, `"too_small"`, `"all"`).
- **Response JSON**:
  ```json
  [
    {
      "timestamp": "2026-06-19T12:00:00.123456Z",
      "camera_id": "rtsp",
      "person_id": "dat_bui",
      "decision": "recognized",
      "distance": "0.142512",
      "margin": "0.325612",
      "yaw": "1.2",
      "pitch": "-2.3",
      "roll": "0.8",
      "bbox": "320,180,450,310",
      "det_score": "0.985612",
      "reject_reason": "",
      "recognizer": "fspf_finetune",
      "snapshot_path": ""
    }
  ]
  ```

### `POST /api/ptz`
Điều khiển quay quét PTZ của camera thông qua các script trong `cam_controller`.

- **Request JSON**:
  ```json
  {
    "action": "up",
    "speed": 3,
    "duration": 0.5
  }
  ```
  *(Các hành động hợp lệ: `"up"`, `"down"`, `"left"`, `"right"`, `"in"`, `"out"`, `"near"`, `"far"`, `"auto"`, `"manual"`)*
- **Response JSON**:
  ```json
  {
    "action": "up",
    "status": "executing"
  }
  ```
