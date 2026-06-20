# TỔNG HỢP DỰ ÁN PHỤC VỤ ĐỒ ÁN TỐT NGHIỆP

> Tài liệu được tổng hợp tự động dựa trên mã nguồn và tài liệu hiện có trong repository, tuân thủ quy tắc trong `AGENTS.md`. Các thông tin chưa xác định được đánh dấu `TODO` hoặc `Cần xác minh`. Không có số liệu thực nghiệm nào được bịa ra; mọi con số đều trích dẫn nguồn trong repository.
>
> Ngày tổng hợp: 2026-06-17 (cập nhật benchmark 2026-06-20). Nguồn chính: `workspace_project_report.txt`, `TASKS.md`, `fspf_ada/` (mã nguồn ứng dụng tích hợp), `feature-space-pose-frontalization/`, `AdaDistill/`, `AdaFace/`, `cam_controller/`.

---

## Mục lục

| # | Mục | Dùng cho chương đồ án |
| - | --- | --------------------- |
| 0 | [Tóm tắt nhanh (one-page)](#0-tóm-tắt-nhanh-one-page) | Tóm tắt / bảo vệ |
| 1 | [Tổng quan dự án](#1-tổng-quan-dự-án) | Chương 1 |
| 2 | [Công nghệ sử dụng](#2-công-nghệ-sử-dụng) | Chương 2, 4.1 |
| 3 | [Cấu trúc thư mục](#3-cấu-trúc-thư-mục) | Chương 4.2 |
| 4 | [Kiến trúc hệ thống](#4-kiến-trúc-hệ-thống) | Chương 3.4 |
| 5 | [Module chức năng chính](#5-các-module-chức-năng-chính) | Chương 3.3, 4.3 |
| 6 | [Database / schema](#6-phân-tích-database--schema) | Chương 3.5 |
| 7 | [Tài liệu API](#7-tài-liệu-api) | Chương 3.6 |
| 8 | [Frontend & giao diện](#8-phân-tích-frontend-và-giao-diện) | Chương 3.7, 4.4 |
| 9 | [Các luồng xử lý chính](#9-các-luồng-xử-lý-chính) | Chương 4.3 |
| 10 | [Kiểm thử & benchmark](#10-kế-hoạch-kiểm-thử) | Chương 5 |
| 11 | [Hạn chế & hướng phát triển](#11-hạn-chế-và-hướng-phát-triển) | Chương 6 |
| 12 | [Dàn ý báo cáo + bảng FR/NFR](#12-dàn-ý-báo-cáo-đồ-án-tốt-nghiệp-đề-xuất) | Toàn bộ |

> **Quy ước đọc tài liệu:** `Cần xác minh` = thông tin suy luận, cần bạn kiểm chứng trước khi viết vào đồ án. `TODO`/`BLOCKED_HW` = phần chưa hoàn thiện trong dự án (ghi đúng trạng thái, không tô hồng). Mọi số benchmark đều trích file nguồn — không bịa.

---

## 0. Tóm tắt nhanh (one-page)

Bảng chốt để mở đầu khi viết/bảo vệ. Chi tiết + nguồn ở các mục tương ứng.

| Hạng mục | Nội dung chốt | Mục chi tiết |
| -------- | ------------- | ------------ |
| Tên dự án (thư mục) | `fspf_ada` — hệ điểm danh nhận diện khuôn mặt, tối ưu camera góc cao / mặt nghiêng | 1.1 |
| Bài toán | Recognizer thường sụt mạnh khi mặt nghiêng (pose lớn) → cần pipeline pose-invariant | 1.3 |
| Pipeline runtime | SCRFD detect → WQuatNet pose filter → FSPF embed 512D → cosine + margin → log CSV | 4, 5.1 |
| Recognizer chính | FSPF `fine-tuning.pt` (ResNet50 IR + frontalization + HopeNet) | 2.6, 10.3 |
| Tech stack | Python, Flask, PyTorch, InsightFace, ONNX Runtime, OpenCV/GStreamer | 2 |
| Database | File-based: `embeddings.npz`+`.json` (schema v2) + `attendance_events.csv` — KHÔNG RDBMS | 6 |
| API | 15 endpoint REST (`webapp/API.md`), auth Bearer token tùy chọn | 7 |
| Triển khai | All-in-one HOẶC phân tán Jetson edge (:8000) ↔ PC control (:8080) | 4.4, 9.3 |
| Kiểm thử | 51 hàm pytest / 13 file — `TASKS.md` ghi 51 passed | 10.1 |
| Benchmark | AdaDistill (KD), FSPF vs buffalo_l, pose-by-angle, WQuatNet MAE — trích nguồn thật | 10.3 |
| Điểm mạnh đo được | FSPF vượt buffalo_l ở pose cực trị (+0.017 avg \|angle\|≥70°); WQuatNet MAE tốt nhất nhóm dải rộng | 10.3.5–6 |

**Cần bạn bổ sung trước khi nộp:** (1) tên đề tài chính thức, sinh viên, GVHD; (2) benchmark camera thật (đang `BLOCKED_HW`); (3) rebuild DB cho khớp 7 người (hiện `num_people=3`).

---

## 1. Tổng quan dự án

### 1.1. Tên dự án

`Cần xác minh: chưa có tên đề tài chính thức trong repository.`

Tên gợi ý dựa trên chức năng (suy luận từ source code): **Hệ thống điểm danh bằng nhận diện khuôn mặt tối ưu cho camera góc cao, bất biến với tư thế đầu (pose-invariant)**. Thư mục ứng dụng tích hợp được đặt tên `fspf_ada` (Feature-Space Pose Frontalization + AdaDistill).

### 1.2. Loại dự án

Suy luận từ source code: **AI/ML application** kết hợp **Full-stack system** (pipeline thị giác máy tính + web dashboard + chế độ phân tán edge–control).

### 1.3. Bài toán cần giải quyết

Hệ thống nhận diện khuôn mặt thông thường suy giảm độ chính xác mạnh khi khuôn mặt bị nghiêng (pose lớn, góc nhìn từ trên cao). Bằng chứng trong repository: benchmark của AdaDistill cho thấy student iResNet18 yếu rõ rệt trên các tập dữ liệu có biến thiên tư thế lớn (CFP-FP và CPLFW), trong khi vẫn tốt trên tập chính diện (LFW, CFP-FF) — xem mục 6.

Dự án xây dựng một pipeline nhận diện khuôn mặt thời gian thực từ camera (đặc biệt camera PTZ đặt cao, đối tượng ở xa, mặt nghiêng), kết hợp:
- Khử ảnh hưởng tư thế trong không gian đặc trưng (FSPF).
- Ước lượng góc đầu để lọc các khung hình quá khuất (WQuatNet).
- Ghi nhận sự kiện điểm danh và quản lý qua giao diện web.

### 1.4. Mục tiêu dự án

**Mục tiêu tổng quát:** Xây dựng hệ thống điểm danh/nhận diện khuôn mặt hoạt động ổn định với khuôn mặt nghiêng và ở xa, triển khai được trên thiết bị biên (Jetson AGX) với giao diện điều khiển từ PC.

**Mục tiêu cụ thể (suy luận từ TASKS.md và mã nguồn):**
- Huấn luyện mô hình nhận diện nhẹ bằng Knowledge Distillation (AdaDistill).
- Áp dụng kỹ thuật Feature-Space Pose Frontalization để tăng độ bền với tư thế.
- Xây dựng pipeline runtime: phát hiện (SCRFD) → ước lượng pose (WQuatNet) → căn chỉnh → trích đặc trưng (FSPF) → so khớp.
- Cung cấp web dashboard: xem video trực tiếp, quản lý người đăng ký, tinh chỉnh ngưỡng, điều khiển PTZ.
- Tách kiến trúc thành 2 nút: Jetson (edge, xử lý) và PC (control, giao diện).

### 1.5. Đối tượng sử dụng

`Cần xác minh: hệ thống chưa có cơ chế đăng nhập/phân quyền người dùng (xem mục 11).` Phân vai dưới đây suy luận từ chức năng giao diện.

| Nhóm người dùng | Vai trò trong hệ thống | Chức năng thường dùng |
| --------------- | ---------------------- | --------------------- |
| Người vận hành / quản trị | Cấu hình và giám sát hệ thống | Xem live video, quản lý người, tinh chỉnh ngưỡng, điều khiển PTZ, rebuild database |
| Đối tượng được điểm danh | Bị động (được nhận diện) | Xuất hiện trước camera; được đăng ký ảnh tham chiếu |
| Kỹ sư ML | Huấn luyện và đánh giá mô hình | Chạy script train/benchmark trong AdaDistill, FSPF, AdaFace |

### 1.6. Phạm vi dự án

**Trong phạm vi (đã có trong mã nguồn):**
- Pipeline nhận diện thời gian thực `fspf_ada`.
- Web dashboard (3 trang: điểm danh, quản lý người, tuning).
- Chế độ phân tán Jetson edge ↔ PC control qua HTTP API.
- Đăng ký khuôn mặt có kiểm tra chất lượng ảnh.
- Ghi log sự kiện điểm danh ra CSV.
- Bộ công cụ train/distill/benchmark (AdaDistill, FSPF, AdaFace).
- Điều khiển camera PTZ (`cam_controller`).

**Ngoài phạm vi (chưa hoàn thiện — theo `TASKS.md`, trạng thái `BLOCKED_HW`/`TODO`):**
- Xác thực/phân quyền người dùng đầy đủ (chỉ có Bearer token tùy chọn cho API mạng; `SEC-01` còn `TODO`).
- Benchmark recognizer/pose filter trên camera thật (`ML-01`, `ML-02`, `ML-03-BENCH` — `BLOCKED_HW`).
- Đẩy sự kiện real-time (SSE/WebSocket) — `NET-06` `TODO`.
- Đóng gói triển khai 2 nút (systemd, `DEPLOY.md`) — `DEPLOY-01` `TODO`.
- Tối ưu TensorRT trên Jetson AGX — `EDGE-01`/`PERF-03` `BLOCKED_HW`.

---

## 2. Công nghệ sử dụng

> Repository không có `requirements.txt` được điền đầy đủ ở thư mục gốc (`fspf_ada/requirements.txt` rỗng). Thông tin phiên bản dưới đây trích từ "Deployment log" trong `TASKS.md` (môi trường Jetson) và import trong mã nguồn. `Cần xác minh` phiên bản trên máy PC.

### 2.1. Ngôn ngữ & nền tảng
- **Python** (chính). Web dùng **Flask** (`from flask import Flask, ...` trong `webapp/app.py`).
- Giao diện web: **HTML/CSS/JavaScript thuần** nhúng trực tiếp trong `app.py` qua `render_template_string` (không dùng framework JS frontend).

### 2.2. Frontend
- HTML tĩnh nhúng (`_DASHBOARD_HTML`, `_PERSONS_HTML`, `_TUNING_HTML`), JS thuần gọi REST API bằng `fetch`, vẽ histogram bằng `<canvas>`.
- Video trực tiếp qua MJPEG (`multipart/x-mixed-replace`).

### 2.3. Backend
- **Flask** (web app + edge service headless).
- Kiến trúc module hóa trong `fspf_ada/src/` (detector, pose, recognizer, matcher, pipeline, database).

### 2.4. Database
- **Không dùng hệ quản trị CSDL quan hệ.** Lưu trữ dựa trên file:
  - Embedding: `data/database/embeddings.npz` (+ `.npy` legacy) — mảng NumPy.
  - Metadata: `embeddings.json` / `embeddings_meta.json`.
  - Log điểm danh: `data/attendance_events.csv`.
  - Ảnh tham chiếu: `data/reference_faces/<person_id>/*.jpg`.
- Chi tiết schema ở mục 6.

### 2.5. Authentication / Authorization
- API mạng (edge ↔ control) hỗ trợ **Bearer token** tùy chọn qua biến môi trường `API_TOKEN` (bỏ qua khi không set — `webapp/API.md`).
- `Cần xác minh`: không có hệ thống tài khoản người dùng cuối.

### 2.6. Công nghệ AI/ML
- **PyTorch** (torch 2.3 CUDA trên Jetson — `TASKS.md`).
- **InsightFace 0.7.3** — bộ phát hiện SCRFD `buffalo_l` (`det_10g.onnx`) và recognizer ONNX `w600k_r50`.
- **ONNX Runtime 1.23** (TensorRT + CUDA providers).
- **OpenCV (cv2 4.5)** — đọc/giải mã frame, encode MJPEG.
- Mô hình tự huấn luyện/tinh chỉnh:
  - **FSPF** (Feature-Space Pose Frontalization) — recognizer chính (`fspf_finetune`), nền ResNet50 IR + module frontalization + HopeNet.
  - **WQuatNet** — ước lượng head pose (yaw/pitch/roll) bằng quaternion, backbone RepVGG.
  - **AdaDistill** — Knowledge Distillation (teacher InsightFace `buffalo_l`/`w600k_r50` → student iResNet18/34, MobileFaceNet).
  - **AdaFace** — baseline/source recognizer IR50.
  - **HopeNet** (`hopenet_robust_alpha1.pkl`) — pose embedding cho FSPF.

### 2.7. Camera / Streaming
- **GStreamer** (RTSP H264/H265, NVDEC hardware decode) trong `cam_controller` và `src/video_source.py`, fallback OpenCV URL.
- Điều khiển PTZ qua RPC (`cam_controller/PTZ/mtrpc_client.py`).

### 2.8. Kiểm thử & công cụ
- **pytest** (51 hàm test trong `fspf_ada/tests/`).
- `tools/check_environment.py`, `tools/aggregate_benchmarks.py`, `tools/export_onnx.py`, `tools/migrate_database.py`.

---

## 3. Cấu trúc thư mục

Cấu trúc thực tế ở thư mục gốc `Face_Recognition/`:

```text
Face_Recognition/
├── fspf_ada/                       # ★ Ứng dụng tích hợp (runtime + webapp). Source of truth deploy.
│   ├── main.py                     # CLI pipeline điểm danh
│   ├── register_faces.py           # Đăng ký khuôn mặt → build database embedding
│   ├── pipeline_config.json        # Cấu hình detector/runtime/pose/recognizer/database
│   ├── PIPELINE.md, README.md, SOURCES.md, WEIGHTS_MANIFEST.md
│   ├── src/                        # Lõi pipeline
│   │   ├── detector.py             #   SCRFD (InsightFace buffalo_l)
│   │   ├── pose_estimator.py       #   WQuatNet wrapper
│   │   ├── fspf_recognizer.py      #   FSPFRecognizer (recognizer chính)
│   │   ├── recognizer.py / recognizer_factory.py
│   │   ├── tracker_matcher.py      #   Matcher cosine + tracking IoU
│   │   ├── ann_index.py            #   numpy brute-force / FAISS index
│   │   ├── face_database.py        #   Schema DB embedding (.npz/.json)
│   │   ├── face_quality.py         #   Chấm chất lượng ảnh đăng ký
│   │   ├── attendance_pipeline.py  #   ★ Pipeline chính (detect→pose→recog→match→log→draw)
│   │   ├── attendance_overlay.py, overlay.py
│   │   ├── video_source.py, threaded_capture.py, camera*.py
│   │   ├── runtime_config.py, runtime_stats.py, paths.py
│   │   ├── AdaFace/                #   AdaFace vendored (IR50 build)
│   │   └── WQuatNet/               #   WQuatNet source (model, backbone RepVGG)
│   ├── webapp/
│   │   ├── app.py                  #   ★ Flask app (all-in-one HOẶC PC client)
│   │   ├── edge_service.py         #   Flask headless trên Jetson
│   │   ├── runner.py               #   LivePipelineRunner (camera→pipeline→JPEG)
│   │   ├── data_access.py          #   Đọc dữ liệu local
│   │   ├── remote_data_access.py   #   HTTP client gọi Jetson
│   │   └── API.md                  #   Hợp đồng API edge↔control
│   ├── tools/                      # check_environment, aggregate_benchmarks, export_onnx, migrate_database
│   ├── tests/                      # 13 file test, 51 hàm test (pytest)
│   ├── utils/                      # logger (AttendanceLogger), image_processing
│   └── data/                       # reference_faces/, database/, attendance_events.csv
├── feature-space-pose-frontalization/  # FSPF: train/eval pose-invariant, model fine-tuning.pt
│   ├── core/ (data, model, loss, evaluate, utils)
│   ├── config/ (data_config.yaml, model_config.yaml)
│   ├── models/ (fine-tuning.pt, hopenet_robust_alpha1.pkl)
│   ├── scripts/, inference_video.py
├── AdaDistill/                     # Knowledge Distillation training (114G, gồm data)
│   ├── train/ (train_AdaDistill.py, train_AMLDistill.py, train_standalone.py)
│   ├── eval/ (comprehensive_benchmark.py, benchmark_pose_sim.py, verification.py)
│   ├── backbones/, config/config.py, teacher/, student/, data/, docs/, report/
├── AdaFace/                        # AdaFace baseline/source (net, head, train_val, evaluate_utils)
├── cam_controller/                 # Camera/PTZ: camera.py, record.py, PTZ/*
├── backup/                         # Bản sao dự phòng AdaFace/FSPF/output (không phải source chính)
├── workspace_project_report.txt    # Báo cáo tổng hợp workspace (2026-05-31)
├── TASKS.md                        # Backlog & trạng thái triển khai (Phase 1–6)
├── AGENTS.md                       # Hướng dẫn cho AI agent
├── device.csv, .env, .env.example
```

> Lưu ý: thư mục `fspf_ada` được rename từ `wquatnet_ada` ở Phase 6 (`TASKS.md`). Một số tài liệu cũ và `.env.example` vẫn còn tham chiếu `wquatnet_ada` / `adadistill_iresnet18` — xem mục 11 (Hạn chế).

---

## 4. Kiến trúc hệ thống

### 4.1. Kiểu kiến trúc
- **Pipeline xử lý suy luận AI (AI inference pipeline)** nhiều tầng cho phần nhận diện.
- **Client–server / kiến trúc 2 nút (edge–control)**: Jetson edge (xử lý) ↔ PC control (giao diện) qua REST/HTTP. Khi không tách, chạy **all-in-one** trên một máy.
- **Layered/Modular**: tách rõ detector / pose / recognizer / matcher / pipeline / database / webapp.

### 4.2. Thành phần chính

| Thành phần | Vai trò | Công nghệ | Ghi chú |
| ---------- | ------- | --------- | ------- |
| Camera input | Lấy frame từ webcam/RTSP | OpenCV, GStreamer (NVDEC) | `video_source.py`, `threaded_capture.py` |
| Face Detector | Phát hiện mặt + 5 landmark | InsightFace SCRFD `buffalo_l` (ONNX) | `detector.py`, det_size 1280, thresh 0.35 |
| Pose Estimator | Ước lượng yaw/pitch/roll | WQuatNet (RepVGG) | `pose_estimator.py`, `CMU_WQuatNet.pth` |
| Recognizer | Trích embedding 512D | FSPF `fspf_finetune` (ResNet50 IR + HopeNet) | `fspf_recognizer.py` |
| Matcher | So khớp cosine + margin | NumPy / FAISS | `tracker_matcher.py`, `ann_index.py` |
| Database | Lưu embedding + metadata | NumPy `.npz` + JSON | `face_database.py` |
| Attendance logger | Ghi sự kiện điểm danh | CSV + cooldown | `utils/logger.py` |
| Web backend | API + dashboard | Flask | `webapp/app.py`, `edge_service.py` |
| PTZ control | Điều khiển camera | RPC | `cam_controller/PTZ/mtrpc_client.py` |

### 4.3. Sơ đồ thành phần (Mermaid)

```mermaid
flowchart TD
    Cam[Camera / RTSP] --> VS[VideoSource / ThreadedCapture]
    VS --> Pipe[AttendancePipeline]
    subgraph Pipe[AttendancePipeline]
        Det[SCRFD Detector] --> Pose[WQuatNet Pose]
        Pose --> Pre[Pre-decision: lọc nhỏ/pose/cache]
        Pre --> Rec[FSPF Recognizer 512D]
        Rec --> Match[Matcher cosine + margin]
    end
    Match --> DB[(embeddings.npz/.json)]
    Match --> Log[AttendanceLogger CSV]
    Pipe --> Runner[LivePipelineRunner -> JPEG]
    Runner --> Web[Flask Webapp]
    Web --> UI[Dashboard / Persons / Tuning]
    Web -. client mode .-> Edge[Jetson edge_service]
    Web --> PTZ[PTZ Controller]
```

### 4.4. Sơ đồ triển khai phân tán (Phase 5)

```mermaid
flowchart LR
    subgraph Jetson[Jetson AGX - edge :8000]
        ES[edge_service.py] --- P[AttendancePipeline]
        P --- DBj[(DB + reference + CSV)]
        ES --- CAM[Camera/RTSP]
    end
    subgraph PC[PC - control :8080]
        APP[app.py JETSON_HOST set]
        RDA[RemoteDataAccess]
    end
    APP --> RDA -->|HTTP REST + Bearer token| ES
    ES -->|MJPEG /video_feed| APP
```

---

## 5. Các module chức năng chính

| Module | Chức năng | File/thư mục | Tác nhân |
| ------ | --------- | ------------ | -------- |
| Pipeline nhận diện | detect→pose→recognize→match→log→draw | `src/attendance_pipeline.py` | Hệ thống |
| Đăng ký khuôn mặt | Quét ảnh tham chiếu, chấm chất lượng, build DB | `register_faces.py`, `src/face_quality.py`, `src/face_database.py` | Người vận hành |
| Quản lý database embedding | Lưu/đọc/migrate embedding + metadata | `src/face_database.py`, `tools/migrate_database.py` | Hệ thống |
| So khớp định danh | Cosine + margin top1/top2 + ANN index | `src/tracker_matcher.py`, `src/ann_index.py` | Hệ thống |
| Theo dõi (tracking) | Gán track theo IoU, cache pose & identity | `src/attendance_pipeline.py` | Hệ thống |
| Ghi sự kiện điểm danh | Log CSV có cooldown chống spam | `utils/logger.py` | Hệ thống |
| Web dashboard | Live video, status, danh sách sự kiện | `webapp/app.py` (`/`) | Người vận hành |
| Quản lý người | Liệt kê/thêm người, upload ảnh, rebuild | `webapp/app.py` (`/persons`) | Người vận hành |
| Tinh chỉnh tham số | Threshold/margin/det_thresh + histogram | `webapp/app.py` (`/tuning`) | Người vận hành |
| Điều khiển PTZ | Pan/tilt/zoom/focus | `webapp/app.py` (`/api/ptz`), `cam_controller/PTZ` | Người vận hành |
| Edge–control phân tán | Tách xử lý (Jetson) và UI (PC) | `webapp/edge_service.py`, `remote_data_access.py` | Người vận hành |
| Huấn luyện/đánh giá | Distillation, FSPF train/eval, benchmark | `AdaDistill/`, `feature-space-pose-frontalization/`, `AdaFace/` | Kỹ sư ML |

### 5.1. Module Pipeline nhận diện (chi tiết)

**Mục đích:** xử lý mỗi frame để phát hiện, lọc, nhận diện và ghi nhận sự kiện điểm danh.

**Luồng xử lý (theo `attendance_pipeline.py`):**
1. Tăng `frame_index`; chạy detector mỗi `detect_every_n_frames` frame (mặc định 2), frame giữa tái dùng bbox cũ.
2. Tạo `face_items` (cắt vùng mặt, lấy 5 landmark, det_score).
3. Gán track theo IoU bbox (`track_iou_threshold=0.35`).
4. Cập nhật pose mỗi `pose_every_n_frames` (mặc định 3), cache theo track.
5. **Pre-decision**: loại mặt quá nhỏ (`< min_rec_face_size=48`), loại pose quá khuất (`|yaw|>90` hoặc `pitch<-60` hoặc `pitch>45`, chỉ khi mặt ≥ `pose_min_face_size=96`), hoặc trả kết quả cache (`identity_cache_frames=8`).
6. **Batch embedding**: trích đặc trưng FSPF theo lô cho các mặt còn lại.
7. **Match**: cosine distance + margin top1/top2; nếu margin nhỏ trả `Unknown`.
8. **Log + Draw**: ghi CSV (có cooldown) và vẽ overlay.

**Dữ liệu liên quan:** `embeddings.npz/.json`, `attendance_events.csv`.

---

## 6. Phân tích database / schema

### 6.1. Mô hình lưu trữ

Hệ thống **không dùng RDBMS**; dữ liệu lưu dạng file (NumPy + JSON + CSV). `face_database.py` định nghĩa `SCHEMA_VERSION = 2`.

| "Bảng"/Entity | Lưu ở | Mục đích | Trường quan trọng |
| ------------- | ----- | -------- | ----------------- |
| Embedding vectors | `embeddings.npz` | Vector đặc trưng các mẫu đã đăng ký | `labels (T,)` person_id; `embeddings (T, 512)` float32 đã L2-normalize |
| Database metadata | `embeddings.json` | Mô tả DB và từng người | `schema_version, recognizer, model_version, created_at, embedding_dim, num_people, num_samples, persons{}` |
| Person samples | trong `persons[].samples[]` | Metadata mỗi ảnh mẫu | `image_path, quality_score, det_score, blur, face_size, yaw, pitch, roll` |
| Attendance events | `attendance_events.csv` | Log mỗi sự kiện nhận diện | `timestamp, camera_id, person_id, decision, distance, margin, yaw, pitch, roll, bbox, det_score, reject_reason, recognizer, snapshot_path` |
| Reference images | `data/reference_faces/<person_id>/` | Ảnh gốc đăng ký | Thư mục mỗi người chứa nhiều ảnh |

**Quan hệ:** một `person_id` có nhiều embedding (1–n) và nhiều ảnh mẫu (1–n); mỗi sự kiện điểm danh tham chiếu một `person_id` (hoặc `Unknown`).

**Giá trị `decision`** (quan sát trong CSV và `attendance_pipeline.py`): `recognized`, `unknown`, `pose_rejected`, `too_small`.

**Tương thích ngược:** `from_legacy_npy()` đọc DB `.npy` cũ dạng `{person_id: avg_embedding}`; `tools/migrate_database.py` migrate (theo `TASKS.md`: migrate 7 người OK).

### 6.2. ERD (Mermaid)

```mermaid
erDiagram
    PERSON ||--o{ EMBEDDING : has
    PERSON ||--o{ SAMPLE : has
    PERSON ||--o{ REFERENCE_IMAGE : has
    PERSON ||--o{ ATTENDANCE_EVENT : referenced_by
    PERSON {
        string person_id PK
        string name
        int num_samples
    }
    EMBEDDING {
        string label FK
        float vector_512
    }
    SAMPLE {
        string image_path
        float quality_score
        float det_score
        float blur
        int face_size
        float yaw
        float pitch
        float roll
    }
    ATTENDANCE_EVENT {
        datetime timestamp
        string camera_id
        string person_id FK
        string decision
        float distance
        float margin
        float yaw
        float pitch
        float roll
        string bbox
        float det_score
        string reject_reason
        string recognizer
        string snapshot_path
    }
```

### 6.3. Trạng thái dữ liệu hiện tại

- `embeddings_meta.json`: `recognizer=fspf_finetune`, `num_people=3`.
- `data/reference_faces/`: 7 thư mục người (Minh Duc, Ngoc, Ngoc Dat, Nhat Minh, Phong, Quan, Quoc Minh).
- `Cần xác minh`: lệch giữa `num_people=3` (DB) và 7 thư mục ảnh tham chiếu — DB có thể chưa rebuild đầy đủ sau khi thêm ảnh. Log CSV còn ghi `recognizer=adadistill_iresnet18` (dữ liệu sinh trước Phase 6).

---

## 7. Tài liệu API

Nguồn: `webapp/API.md` và `webapp/app.py`. Auth: header `Authorization: Bearer <API_TOKEN>` (bỏ qua khi `API_TOKEN` không set).

| Method | Endpoint | Chức năng | Auth | Request chính | Response chính |
| ------ | -------- | --------- | ---- | ------------- | -------------- |
| GET | `/` | Trang dashboard điểm danh | Không | — | HTML |
| GET | `/persons` | Trang quản lý người | Không | — | HTML |
| GET | `/tuning` | Trang tinh chỉnh + histogram | Không | — | HTML |
| GET | `/api/status` | Trạng thái pipeline | Tùy chọn | — | `{live, fps, recognizer, camera, event_counts}` |
| GET | `/api/events` | Danh sách sự kiện | Tùy chọn | `?limit&decision` | mảng event |
| GET | `/api/persons` | Danh sách người | Tùy chọn | — | mảng `{person_id, name, num_embeddings, num_images, avg_quality, registered}` |
| POST | `/api/persons/add` | Upload ảnh + tạo folder người | Tùy chọn | multipart `person_id, files` | `{person_id, saved[]}` / 400 |
| POST | `/api/rebuild` | Chạy `register_faces.py` build DB | Tùy chọn | `{recognizer}` | `{returncode, stdout, stderr}` / 400 |
| GET | `/api/config` | Đọc preset đã lưu | Tùy chọn | — | `{<camera_id>: {...}}` |
| POST | `/api/config` | Lưu preset (chưa apply live) | Tùy chọn | `{camera_id, threshold, match_margin, ...}` | `{saved, presets}` |
| POST | `/api/config/apply` | Hot-reload config vào pipeline | Tùy chọn | `{threshold, match_margin, det_thresh}` | `{applied}` / 503 |
| GET | `/api/distance_histogram` | Histogram distance theo decision | Tùy chọn | — | `{edges, series{}}` |
| POST | `/api/ptz` | Điều khiển PTZ | Tùy chọn | `{action, speed, duration}` | `{ok, action, host, ...}` / 400 / 503 |
| POST | `/api/pipeline/control` | start/stop/restart pipeline | Tùy chọn | `{action}` | `{action, ok}` (chỉ client mode) |
| GET | `/video_feed` | Stream MJPEG | Không | `?quality&scale` | `multipart/x-mixed-replace` |

**Ghi chú phân quyền/luồng:**
- Webapp chạy 2 chế độ: **all-in-one** (xử lý + UI cùng máy) và **client mode** (đặt `JETSON_HOST` → proxy mọi request sang Jetson qua `RemoteDataAccess`).
- `/api/config/apply` trả 503 khi pipeline chưa chạy; `/api/pipeline/control` không hỗ trợ ở all-in-one mode (trả 400).
- `/api/ptz` actions: `up, down, left, right, zoom_in, zoom_out, focus_near, focus_far, focus_auto, focus_manual`.

### 7.1. Sequence diagram — Nhận diện & hiển thị (Mermaid)

```mermaid
sequenceDiagram
    actor Op as Người vận hành
    participant FE as Dashboard (browser)
    participant BE as Flask app.py
    participant RN as LivePipelineRunner
    participant PL as AttendancePipeline
    participant DB as embeddings.npz
    Op->>FE: Mở /
    FE->>BE: GET /video_feed
    BE->>RN: mjpeg_frames()
    loop mỗi frame
        RN->>PL: process(frame)
        PL->>PL: detect→pose→pre-decision
        PL->>DB: match_with_details(embedding)
        DB-->>PL: person_id, distance, margin
        PL-->>RN: frame + results (đã vẽ)
    end
    RN-->>FE: MJPEG stream
    FE->>BE: GET /api/events (poll 3s)
    BE-->>FE: JSON events
```

---

## 8. Phân tích frontend và giao diện

Frontend là HTML/JS thuần nhúng trong `webapp/app.py`, gọi REST API bằng `fetch`.

| Màn hình | Đường dẫn | Người dùng | Chức năng |
| -------- | --------- | ---------- | --------- |
| Dashboard điểm danh | `/` | Vận hành | Live video (MJPEG), panel status (live/fps/model/camera), bảng sự kiện mới nhất, bộ lọc theo decision |
| Quản lý người | `/persons` | Vận hành | Danh sách người (meta DB + ảnh tham chiếu, chất lượng, trạng thái đăng ký), upload ảnh, nút rebuild |
| Tinh chỉnh | `/tuning` | Vận hành | Form threshold/margin/det_thresh, lưu preset theo camera, histogram distance theo decision (canvas) |

**Đặc điểm UI (suy luận từ mã + `TASKS.md`):**
- Khung live cố định bằng CSS grid + `aspect-ratio`; danh sách sự kiện ở sidebar cuộn riêng (UI-05).
- Nút điều khiển Pan/Tilt/Zoom/Focus gọi `/api/ptz`.
- Overlay vẽ nhãn có nền tối, màu theo trạng thái (recognized/unknown/pose_rejected/too_small), có dòng debug hiển thị `d` (distance) và `m` (margin).
- Không có validation phía client phức tạp; không có state management framework.

---

## 9. Các luồng xử lý chính

### 9.1. Luồng đăng ký khuôn mặt

```mermaid
flowchart LR
    A[Đặt ảnh vào reference_faces/person_id] --> B[register_faces.py --recognizer fspf_finetune]
    B --> C[Detect + landmark mỗi ảnh]
    C --> D[face_quality: face_size, det_score, blur, pose]
    D -->|đạt| E[Trích embedding FSPF 512D]
    D -->|loại| F[Bỏ ảnh + báo lý do]
    E --> G[FaceDatabase.add_sample]
    G --> H[Lưu embeddings.npz + .json + legacy .npy]
```

### 9.2. Luồng nhận diện thời gian thực
Xem mục 5.1 và sequence diagram 7.1.

### 9.3. Luồng điều khiển từ xa (Phase 5)
PC (`JETSON_HOST` set) → `RemoteDataAccess` → HTTP REST + Bearer token → Jetson `edge_service` → thao tác trên pipeline/DB thật; video MJPEG stream ngược về `<img>` trên PC.

### 9.4. Luồng huấn luyện (offline, ngoài runtime)
- **AdaDistill:** teacher `buffalo_l/w600k_r50.onnx` (frozen) chưng cất sang student iResNet18/34, MobileFaceNet trên MS1MV2; loss ArcFace, `s=64, m=0.60`, `adaptive_alpha=True`, embedding 512D.
- **FSPF:** pre-train + fine-tune ResNet50 IR + module frontalization (pose_input 2048→512), head ArcFace (`margin_arc=0.35, scale=32`), pose estimator HopeNet.

#### 9.4.1. Chi tiết Kiến trúc FSPF (Feature-Space Pose Frontalization)
Kiến trúc FSPF thực hiện chuẩn hóa tư thế (frontalization) trực tiếp trong không gian đặc trưng (feature space) thay vì tái tạo ảnh ở không gian điểm ảnh (pixel space). Hệ thống sử dụng ba thành phần chính:
1. **Backbone (ResNet50 IR):** Trích xuất vector đặc trưng danh tính thô $\mathbf{f}_{\text{input}} \in \mathbb{R}^{512}$ từ ảnh đầu vào.
2. **Pose Estimator (HopeNet):** Trích xuất pose embedding vector $\mathbf{p} \in \mathbb{R}^{2048}$ đại diện cho tư thế đầu (yaw, pitch, roll) từ ảnh đầu vào.
3. **Frontalization Module (FSPFM):** Nhận đặc trưng danh tính thô $\mathbf{f}_{\text{input}}$ và pose embedding $\mathbf{p}$ để sinh ra đặc trưng chuẩn hóa chính diện $\mathbf{f}_{\text{frontalized}} \in \mathbb{R}^{512}$.
   - Khối pose điều chế đặc trưng: gồm hai khối liên kết đầy đủ độc lập `PoseFCBlock1` và `PoseFCBlock2` để chiếu pose embedding từ 2048 chiều về 512 chiều:
     $$\mathbf{w}_1 = \text{PoseFCBlock1}(\mathbf{p}), \quad \mathbf{w}_2 = \text{PoseFCBlock2}(\mathbf{p})$$
   - Khối biến đổi phi tuyến đặc trưng danh tính: gồm hai khối mạng dư độc lập `ResidualFCBlock1` và `ResidualFCBlock2` để biến đổi $\mathbf{f}_{\text{input}}$ thành các đặc trưng trung gian phi tuyến:
     $$\mathbf{x}_1 = \text{ResidualFCBlock1}(\mathbf{f}_{\text{input}}), \quad \mathbf{x}_2 = \text{ResidualFCBlock2}(\mathbf{f}_{\text{input}})$$
   - Điều chế đặc trưng bằng tích Hadamard (element-wise multiplication $\odot$) và kết nối tắt (skip connection):
     $$\mathbf{f}_{\text{frontalized}} = \mathbf{w}_1 \odot \mathbf{x}_1 + \mathbf{w}_2 \odot \mathbf{x}_2 + \mathbf{f}_{\text{input}}$$

#### 9.4.2. Chiến lược Huấn luyện FSPF qua 2 giai đoạn (Two-Stage Training)
Quá trình huấn luyện mô hình FSPF được chia thành 2 giai đoạn để đảm bảo sự hội tụ và tính ổn định của đặc trưng trích xuất:
- **Giai đoạn 1 (Pre-training):**
  - **Mục tiêu:** Huấn luyện đồng thời cả mạng Backbone (ResNet50 IR) và Frontalization Module nhằm học được biểu diễn không gian đặc trưng ban đầu tốt.
  - **Dữ liệu huấn luyện:** Tập dữ liệu MS1MV3 kết hợp với tập giả lập tư thế MS1M-Pose-Sim.
  - **Cấu hình:** Số epoch = 18, kích thước lô (batch size) = 256. Tốc độ học ban đầu (initial learning rate) = 0.1, giảm đi 10 lần (LR $\times 0.1$) tại các epoch 10, 13 và 16.
  - **Hàm loss:** Sử dụng ArcFace Head ($m=0.35, s=32$) kết hợp với Cross-Entropy loss (hệ số trọng số 1.0) cho nhận diện danh tính.
- **Giai đoạn 2 (Fine-tuning):**
  - **Mục tiêu:** Tối ưu hóa chuyên biệt Frontalization Module để dịch chuyển đặc trưng của ảnh nghiêng về đặc trưng của ảnh chính diện tương ứng của cùng một người, giữ vững đặc trưng danh tính.
  - **Đóng băng:** Đóng băng toàn bộ trọng số của mạng Backbone (freeze) để tránh phá vỡ không gian đặc trưng danh tính cơ sở. Chỉ cập nhật trọng số của Frontalization Module.
  - **Dữ liệu huấn luyện:** Phân tập con biến thiên tư thế lớn (pose-invariant subsets) trích xuất từ MS1MV3 và simulated pose-invariant datasets.
  - **Cấu hình:** Số epoch = 24, kích thước lô (batch size) = 256. Tốc độ học ban đầu = 0.0001.
  - **Hàm loss:** Hàm loss phức hợp gồm Cross-Entropy Loss (hệ số 0.5) cùng với Adaptive MSE Loss (hệ số 2.0).

#### 9.4.3. Các hàm mất mát (Loss Functions) sử dụng trong FSPF
FSPF áp dụng các hàm mất mát thiết kế riêng để căn chỉnh đặc trưng:
1. **Cross-Entropy Loss (ArcFace Head):** Dùng để phân lớp danh tính, tối ưu khoảng cách góc giữa các class danh tính khác nhau với $m=0.35$ và $s=32$.
2. **AGPM MSE Loss (Attention-Guided Progressive Mapping MSE):** Đo lường khoảng cách bình phương trung bình giữa đặc trưng được chuẩn hóa $\mathbf{f}_{\text{frontalized}}$ và đặc trưng của ảnh chính diện mục tiêu $\mathbf{f}_{\text{target}}$ tương ứng của cùng một người, được gán trọng số lũy tiến theo độ lớn của đặc trưng đích:
     $$\mathcal{L}_{\text{AGPM}} = \frac{1}{N} \sum_{i=1}^N \|\mathbf{f}_{\text{frontalized}}^{(i)} - \mathbf{f}_{\text{target}}^{(i)}\|^2_2 \cdot \text{sigmoid}(\|\mathbf{f}_{\text{target}}^{(i)}\|)$$
3. **Adaptive MSE Loss (ADAMSELoss):** Sử dụng một lớp tuyến tính Attention (`attention_vector` có số chiều bằng feature dim 512) để tự động học trọng số cho từng chiều đặc trưng trong quá trình tính toán khoảng cách MSE, hướng mô hình tập trung vào việc căn chỉnh các chiều đặc trưng mang thông tin danh tính nhạy cảm nhất:
     $$\mathcal{L}_{\text{ADAMSE}} = \frac{1}{N} \sum_{i=1}^N \sum_{j=1}^{512} a_j \cdot \left( f_{\text{frontalized}, j}^{(i)} - f_{\text{target}, j}^{(i)} \right)^2$$
     Trong đó $a_j$ là trọng số attention học được từ lớp Linear và đưa qua hàm softmax/sigmoid để chuẩn hóa.

---

## 10. Kế hoạch kiểm thử

### 10.1. Kiểm thử tự động hiện có

Repository **có** bộ test tự động (pytest): 13 file, **51 hàm test** trong `fspf_ada/tests/`. Theo "Deployment log" trong `TASKS.md`, lần chạy gần nhất ghi nhận **51 passed** (backward compatible).

| File test | Đối tượng |
| --------- | --------- |
| `test_ann_index.py` | ANN index numpy, empty, k>N, 5000 vector |
| `test_attendance_logger.py` | Logger CSV + cooldown |
| `test_detect_skip.py` | Logic `_should_detect` |
| `test_face_database.py` | Schema DB `.npz/.json`, legacy |
| `test_face_quality.py` | Chấm chất lượng ảnh |
| `test_matcher_vectorized.py` | Matcher cosine vectorized |
| `test_overlay.py` | Vẽ overlay |
| `test_recognizer_batch.py` | Batch recognition + warmup |
| `test_recognizer_factory.py` | Factory chọn recognizer, reject preset sai |
| `test_runtime_config.py` | Resolve cấu hình CLI>env>json>default |
| `test_threaded_capture.py` | Drop-old frame, get/release |
| `test_tracker_matcher.py` | Tracking + match |
| `test_webapp.py` | API webapp (mock, không cần camera) |

**Lệnh chạy (xác minh từ `TASKS.md`):**
```bash
.venv/bin/python -m pytest fspf_ada/tests
```

### 10.2. Bảng test case đề xuất (mức hệ thống)

> Các test case dưới đây là kịch bản thủ công đề xuất. `Kết quả thực tế` để `TODO` vì cần phần cứng/camera thật (nhiều task `ML-*` đang `BLOCKED_HW`).

| Mã | Chức năng | Điều kiện đầu vào | Bước thực hiện | Kết quả mong đợi | Kết quả thực tế | Trạng thái |
| -- | --------- | ----------------- | -------------- | ---------------- | --------------- | ---------- |
| TC-01 | Đăng ký người | Ảnh hợp lệ trong thư mục person_id | Chạy `register_faces.py --recognizer fspf_finetune` | DB tạo embedding, báo ảnh dùng/loại | `TODO` | `TODO` |
| TC-02 | Nhận diện chính diện | Người đã đăng ký, mặt chính diện | Đứng trước camera | `decision=recognized`, đúng person_id | `TODO` | `TODO` |
| TC-03 | Lọc pose | Mặt nghiêng `|yaw|>90` | Quay mặt mạnh | `decision=pose_rejected` | `TODO` | `TODO` |
| TC-04 | Mặt quá nhỏ | Đối tượng rất xa (`<48px`) | Đứng xa | `decision=too_small` | `TODO` | `TODO` |
| TC-05 | Chống nhận nhầm | 2 người giống nhau | Cả hai vào khung | margin nhỏ → `Unknown` | `TODO` | `TODO` |
| TC-06 | Hot-reload config | Pipeline đang chạy | POST `/api/config/apply` | `{applied}`, ngưỡng đổi không restart | `TODO` | `TODO` |
| TC-07 | Phân tán edge–control | Jetson + PC cùng LAN | Đặt `JETSON_HOST`, mở PC :8080 | PC xem video + điều khiển Jetson | `TODO` | `TODO` |
| TC-08 | Auth API | `API_TOKEN` đã set | Request không token | Bị từ chối | `TODO` (SEC-01 chưa hoàn thiện) | `TODO` |

### 10.3. Tổng hợp benchmark & so sánh model (trích nguồn, không bịa)

> Tất cả số liệu là accuracy thập phân (0.9802 = 98.02%) trừ bảng MAE (độ, càng nhỏ càng tốt). Quy ước dấu Δ/Gap: **dương = tốt hơn baseline**. Mỗi bảng ghi rõ file nguồn để xác minh.

#### 10.3.1. Bảng tổng quan các model trong dự án

| Model | Vai trò | Kiến trúc | Vị trí dùng | Nguồn benchmark |
| ----- | ------- | --------- | ----------- | --------------- |
| buffalo_l / w600k_r50 | Teacher KD + baseline nhận diện | IR-50 (ONNX) | AdaDistill teacher; baseline so sánh | `benchmark_comparison.txt`, `benchmark.log` |
| FSPF `fine-tuning.pt` | **Recognizer chính (runtime)** | ResNet50 IR + frontalization + HopeNet | `fspf_ada` pipeline | `benchmark.log`, `pose_benchmark_comparison.txt` |
| Student iResNet18 | Student KD (nhẹ) | iResNet18 | Ứng viên edge (đã bỏ — yếu pose) | `benchmark_comparison.txt`, training.log |
| Student iResNet34 | Student KD (mạnh hơn) | iResNet34 | Ứng viên edge (tiềm năng) | training.log |
| Student MobileFaceNet | Student KD (siêu nhẹ) | MobileFaceNet | Thử nghiệm (chưa đạt) | training.log |
| WQuatNet | Ước lượng head pose | RepVGG + quaternion | `fspf_ada` pose filter | `WQuatNet/README.md` |

#### 10.3.2. AdaDistill — Teacher `buffalo_l` vs Student iResNet18 (epoch 120)

Nguồn: `AdaDistill/benchmark_comparison.txt`. Benchmark độc lập (không phải log train).

| Dataset | Teacher buffalo_l | Student iResNet18 | Gap | Loại biến thiên |
| ------- | ----------------- | ----------------- | --- | --------------- |
| lfw | 0.9980 | 0.9793 | −0.0187 | chính diện |
| cfp_ff | 0.9987 | 0.9746 | −0.0241 | chính diện |
| calfw | 0.9605 | 0.9157 | −0.0448 | tuổi |
| agedb_30 | 0.9803 | 0.8850 | −0.0953 | tuổi |
| **cplfw** | 0.9443 | 0.7642 | **−0.1802** | **tư thế** |
| **cfp_fp** | 0.9926 | 0.8036 | **−0.1890** | **tư thế/profile** |

**Nhận xét:** student giữ tốt tập chính diện (gap ≤ 0.024) nhưng **sụt rất mạnh ở tập biến thiên tư thế** (cfp_fp −0.189, cplfw −0.180). Đây là lý do dự án chuyển recognizer chính sang FSPF (Phase 6).

#### 10.3.3. So sánh các student KD (best per dataset, từ training.log)

Nguồn: `AdaDistill/benchmark_summary_all.txt` (tổng hợp `student/*/training.log`).

| Model (best) | Mốc | lfw | cfp_fp | agedb_30 | calfw | cplfw |
| ------------ | --- | --- | ------ | -------- | ----- | ----- |
| iResNet18 | epoch 120 | 0.98017 | 0.81986 | 0.89683 | 0.92250 | 0.77333 |
| **iResNet34** | epoch 40 | **0.99500** | **0.93157** | N/A | N/A | **0.89567** |
| MobileFaceNet | step −1 | 0.95400 | 0.67414 | 0.83450 | N/A | N/A |

**Nhận xét:** iResNet34 vượt trội — cfp_fp 0.932 (vs 0.820 của iResNet18) và cplfw 0.896 (vs 0.773), tức thu hẹp mạnh khoảng cách pose. MobileFaceNet chưa hội tụ tốt (cfp_fp 0.674). `Cần xác minh`: iResNet34 mới train tới epoch 40, chưa benchmark độc lập đầy đủ như iResNet18.

#### 10.3.4. FSPF vs InsightFace buffalo_l (benchmark verification chuẩn)

Nguồn: `feature-space-pose-frontalization/log/log_benchmark/benchmark.log`.

| Dataset | buffalo_l | FSPF fine-tuning.pt | Δ (FSPF − buffalo_l) |
| ------- | --------- | ------------------- | -------------------- |
| lfw | 0.9978 | 0.9978 | 0.0000 |
| cfp_fp | 0.9926 | 0.9877 | −0.0049 |
| calfw | 0.9607 | 0.9595 | −0.0012 |
| cplfw | 0.9438 | 0.9387 | −0.0052 |

**Nhận xét:** trên benchmark verification chuẩn, FSPF ≈ ngang buffalo_l (chênh ≤ 0.0052). FSPF **không** thắng ở đây — lợi thế thật của FSPF lộ ra ở benchmark pose theo góc cực trị (bảng 10.3.5).

#### 10.3.5. Pose benchmark theo góc — buffalo_l vs FSPF

Nguồn: `AdaDistill/pose_benchmark_comparison.txt`. 20 mốc góc × 6000 pair = 120.000 pair, tổng 91.348 IDs.

| Phân vùng góc | buffalo_l (avg) | FSPF (avg) | Δ |
| ------------- | --------------- | ---------- | --- |
| Toàn dải (20 góc) | 0.98390 | 0.99032 | **+0.00642** |
| Chính diện \|angle\|≤15° | 0.98930 | 0.99010 | +0.00080 |
| **Cực trị \|angle\|≥70°** | 0.97485 | 0.99170 | **+0.01685** |
| Min tại góc cực trị | 0.9577 (−90°) | 0.9885 (+90°) | **+0.0308** |

Chi tiết các mốc góc tiêu biểu:

| Angle | buffalo_l | FSPF | Δ |
| ----- | --------- | ---- | --- |
| −90° | 0.9577 | 0.9930 | **+0.0353** |
| −80° | 0.9780 | 0.9927 | +0.0147 |
| +80° | 0.9758 | 0.9900 | +0.0142 |
| +90° | 0.9653 | 0.9885 | **+0.0232** |
| ±15° (chính diện) | ~0.991 | ~0.992 | ~+0.001 |

**Nhận xét:** chính diện hai model ngang nhau, nhưng **góc cực trị (±70°…±90°) FSPF ổn định hơn rõ rệt** — buffalo_l tụt còn 0.9577 ở −90° trong khi FSPF giữ 0.9930. Khẳng định FSPF phù hợp camera góc cao/mặt nghiêng (đúng bài toán dự án).

#### 10.3.6. WQuatNet — head pose MAE (độ, nhỏ = tốt)

Nguồn: `fspf_ada/src/WQuatNet/README.md`. **In đậm = tốt nhất cột.**

CMU narrow-range (−90°<yaw<90°):

| Method | Yaw | Pitch | Roll | MAE |
| ------ | --- | ----- | ---- | --- |
| DirectMHP | 5.75 | 8.01 | 6.96 | 6.91 |
| 6DRepNet | 5.20 | 7.22 | 6.00 | 6.14 |
| 6DoF-HPE (ours) | 5.13 | 6.99 | 5.77 | 5.96 |
| **WQuatNet (ours)** | **4.67** | **6.77** | **5.42** | **5.62** |

So sánh đa dataset (chỉ cột MAE tổng):

| Method | CMU narrow | CMU full | AGORA narrow | AGORA full | AFLW2000 | BIWI |
| ------ | ---------- | -------- | ------------ | ---------- | -------- | ---- |
| 6DRepNet | 6.14 | 6.68 | 11.26 | 12.39 | 3.97 | 3.47 |
| 6DoF-HPE (ours) | 5.96 | **6.60** | 11.61 | 12.62 | 3.88 | 3.68 |
| **WQuatNet (ours)** | **5.62** | 6.70 | **10.08** | **11.74** | **3.75** | 3.58 |

So sánh trực tiếp giữa HopeNet (model dùng trong FSPF gốc) và WQuatNet:

| Dataset / Method | Yaw | Pitch | Roll | MAE |
| ---------------- | --- | ----- | ---- | --- |
| **AFLW2000** | | | | |
| HopeNet | 6.47 | 6.56 | 5.44 | 6.16 |
| **WQuatNet (ours)** | **3.39** | **4.62** | **3.23** | **3.75** |
| **BIWI** | | | | |
| HopeNet | 4.81 | 6.60 | 3.27 | 4.89 |
| **WQuatNet (ours)** | **3.91** | **4.20** | **2.64** | **3.58** |

**Nhận xét:** WQuatNet best MAE ở CMU narrow (5.62), AGORA narrow (10.08), AGORA full (11.74), AFLW2000 (3.75) — mạnh nhất ở dải góc rộng/profile (đúng nhu cầu lọc pose camera cao). Ở CMU full-range và BIWI hơi kém 6DoF-HPE/6DRepNet một chút.

#### 10.3.7. Kết luận tổng hợp benchmark

- **Recognizer chính = FSPF**: ngang buffalo_l ở chính diện, **vượt rõ ở pose cực trị** (+0.017 avg \|angle\|≥70°) → khớp bài toán camera góc cao.
- **Student KD nhẹ chưa đủ thay teacher cho pose**: iResNet18 gap −0.19 ở cfp_fp; iResNet34 khả quan hơn nhiều nhưng chưa benchmark đầy đủ.
- **Pose filter = WQuatNet**: MAE tốt nhất nhóm ở dải góc rộng, hỗ trợ loại frame quá khuất.

> `TODO: Bổ sung kết quả thực nghiệm trên camera thật` — toàn bộ benchmark accuracy/false-accept/false-reject/FPS trên camera triển khai thực tế chưa có (các task `ML-01/02/03-BENCH` đang `BLOCKED_HW`). Mọi số trên là benchmark dataset chuẩn (LFW/CFP/AgeDB/CALFW/CPLFW/CMU/AGORA/BIWI/AFLW2000), không phải camera thực địa.

---

## 11. Hạn chế và hướng phát triển

### 11.1. Hạn chế (suy luận từ source + `TASKS.md` + `workspace_project_report.txt`)
- **Chưa benchmark trên camera/dữ liệu thật**: chưa quyết định được recognizer mặc định và ngưỡng pose filter bằng số liệu thực tế (`ML-01`, `ML-02`).
- **Student nhẹ yếu với pose lớn**: iResNet18 gap lớn trên CFP-FP/CPLFW — lý do hệ thống chuyển sang FSPF làm recognizer chính (Phase 6).
- **Lệch trạng thái dữ liệu/tài liệu**: `embeddings_meta.json num_people=3` nhưng có 7 thư mục ảnh; log CSV và `.env.example` còn ghi `adadistill_iresnet18`; tài liệu cũ còn dùng tên `wquatnet_ada`.
- **Bảo mật**: chưa có xác thực người dùng cuối; token API chỉ tùy chọn (`SEC-01` `TODO`). `.env.example` từng chứa mẫu credential RTSP (đã chuyển sang env theo `REPO-03`).
- **Triển khai phân tán chưa đóng gói**: thiếu `DEPLOY.md`, systemd; `NET-06` (real-time push), `NET-07` (resilience) còn `TODO`.
- **Chưa tối ưu suy luận biên**: TensorRT/FP16 trên Jetson AGX chưa đo (`EDGE-01`, `PERF-03` `BLOCKED_HW`).
- **Quản lý artifact**: data/checkpoint/log lớn (AdaDistill ~114G), nhiều bản backup song song.

### 11.2. Hướng phát triển
- Thu thập bộ dữ liệu camera thật (nhiều khoảng cách/góc/ánh sáng) để benchmark và tinh chỉnh ngưỡng pose filter.
- Hoàn thiện huấn luyện student mạnh hơn (iResNet34) hoặc chuẩn hóa FSPF làm recognizer mặc định sau khi có số liệu.
- Đẩy sự kiện real-time bằng SSE/WebSocket; bổ sung khả năng phục hồi khi Jetson/camera offline.
- Bổ sung xác thực/phân quyền người dùng; bind host + token bắt buộc khi expose LAN.
- Xuất ONNX → TensorRT FP16 và đo FPS trên Jetson AGX; đóng gói systemd + `DEPLOY.md`.
- Tách hẳn data/weights khỏi cây mã nguồn; chuẩn hóa report machine-readable (CSV/JSON).

---

## 12. Dàn ý báo cáo đồ án tốt nghiệp (đề xuất)

```text
CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI
  1.1. Lý do chọn đề tài (suy giảm độ chính xác khi mặt nghiêng/camera góc cao)
  1.2. Mục tiêu nghiên cứu (tổng quát + cụ thể — mục 1.4)
  1.3. Đối tượng và phạm vi (mục 1.5, 1.6)
  1.4. Phương pháp thực hiện (distillation + pose frontalization + pipeline runtime)
  1.5. Bố cục báo cáo

CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ
  2.1. Bài toán nhận diện khuôn mặt và ảnh hưởng của tư thế
  2.2. Phát hiện khuôn mặt: SCRFD (InsightFace)
  2.3. Ước lượng head pose: WQuatNet (quaternion, RepVGG)
  2.4. Knowledge Distillation: AdaDistill (teacher–student, ArcFace)
  2.5. Feature-Space Pose Frontalization (FSPF) + HopeNet
  2.6. Công nghệ nền: PyTorch, ONNX Runtime, OpenCV/GStreamer, Flask

CHƯƠNG 3. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG
  3.1. Khảo sát hiện trạng (hạn chế recognizer thường với pose)
  3.2. Phân tích yêu cầu chức năng & phi chức năng (xem bảng FR/NFR bên dưới)
  3.3. Biểu đồ use case (mục 4–5)
  3.4. Kiến trúc hệ thống (pipeline + edge–control, mục 4)
  3.5. Thiết kế cơ sở dữ liệu (file-based, ERD mục 6)
  3.6. Thiết kế API (mục 7)
  3.7. Thiết kế giao diện (mục 8)

CHƯƠNG 4. CÀI ĐẶT VÀ TRIỂN KHAI
  4.1. Môi trường phát triển (Python, CUDA, Jetson AGX)
  4.2. Cấu trúc dự án (mục 3)
  4.3. Cài đặt các chức năng chính (đăng ký, pipeline, webapp, phân tán)
  4.4. Một số giao diện hệ thống (dashboard/persons/tuning)
  4.5. Hướng dẫn chạy (register_faces → main.py → webapp; chế độ Jetson+PC)

CHƯƠNG 5. KIỂM THỬ VÀ ĐÁNH GIÁ
  5.1. Kế hoạch & phạm vi (mục 10)
  5.2. Kiểm thử tự động (51 test pytest)
  5.3. Kết quả benchmark mô hình (mục 10.3) + TODO camera thật
  5.4. Đánh giá hệ thống

CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
  6.1. Kết quả đạt được
  6.2. Hạn chế (mục 11.1)
  6.3. Hướng phát triển (mục 11.2)
```

### 12.1. Bảng yêu cầu chức năng (đề xuất, bám source)

| Mã | Tên | Mô tả | Tác nhân | Ưu tiên |
| -- | --- | ----- | -------- | ------- |
| FR-01 | Đăng ký khuôn mặt | Thêm người + ảnh, build embedding có kiểm tra chất lượng | Vận hành | Cao |
| FR-02 | Nhận diện thời gian thực | Detect→pose→recognize→match từ camera | Hệ thống | Cao |
| FR-03 | Lọc theo pose & kích thước | Bỏ qua mặt quá nghiêng/quá nhỏ | Hệ thống | Cao |
| FR-04 | Ghi log điểm danh | Lưu sự kiện CSV có cooldown | Hệ thống | Cao |
| FR-05 | Web dashboard | Xem live + sự kiện + status | Vận hành | Cao |
| FR-06 | Quản lý người | Liệt kê/thêm người, rebuild DB | Vận hành | Trung bình |
| FR-07 | Tinh chỉnh ngưỡng | Threshold/margin + histogram | Vận hành | Trung bình |
| FR-08 | Điều khiển PTZ | Pan/tilt/zoom/focus | Vận hành | Trung bình |
| FR-09 | Triển khai phân tán | Jetson edge ↔ PC control | Vận hành | Trung bình |

### 12.2. Bảng yêu cầu phi chức năng (đề xuất)

| Mã | Nhóm | Mô tả |
| -- | ---- | ----- |
| NFR-01 | Hiệu năng | Tối ưu FPS: detect-skip, cache pose/identity, threaded capture, ANN index |
| NFR-02 | Bảo mật | Credential RTSP qua env; token API tùy chọn (cần hoàn thiện) |
| NFR-03 | Khả mở rộng | Module hóa rõ; FAISS khi số người tăng |
| NFR-04 | Bảo trì | Source/artifact tách bằng `.gitignore`; có test tự động |
| NFR-05 | Tương thích | Chạy all-in-one hoặc phân tán Jetson/PC; ONNX/TensorRT-ready |

---

## Phụ lục: Hướng dẫn chạy (xác minh từ README/PIPELINE.md/TASKS.md)

```bash
source .venv/bin/activate

# 1. Kiểm tra môi trường & weights
python fspf_ada/tools/check_environment.py

# 2. Đăng ký khuôn mặt (build database)
python fspf_ada/register_faces.py --recognizer fspf_finetune

# 3. Chạy CLI pipeline
python fspf_ada/main.py --recognizer fspf_finetune

# 4. Web dashboard all-in-one
.venv/bin/python fspf_ada/webapp/app.py --recognizer fspf_finetune   # http://localhost:8000

# 5. Phân tán: Jetson edge
python3 -m fspf_ada.webapp.edge_service --recognizer fspf_finetune    # trên Jetson :8000
JETSON_HOST=<jetson_ip> .venv/bin/python fspf_ada/webapp/app.py --port 8080   # trên PC

# Kiểm thử
.venv/bin/python -m pytest fspf_ada/tests
```
---

## Phụ lục B: Checklist trước khi nộp đồ án

Các điểm phải xử lý/điền thủ công (tài liệu này không tự suy ra được):

| # | Việc cần làm | Trạng thái hiện tại | Mục liên quan |
| - | ------------ | ------------------- | ------------- |
| 1 | Điền tên đề tài chính thức, sinh viên, GVHD | Thiếu (`Cần xác minh`) | 1.1 |
| 2 | Rebuild DB cho khớp số người | `num_people=3` nhưng có 7 thư mục ảnh | 6.3 |
| 3 | Đồng bộ tên recognizer trong dữ liệu cũ | CSV + `.env.example` còn ghi `adadistill_iresnet18` (đã chuyển `fspf_finetune` ở Phase 6) | 6.3, 11.1 |
| 4 | Đổi tên tham chiếu thư mục cũ | Tài liệu cũ còn dùng `wquatnet_ada` (đã rename `fspf_ada`) | 3 |
| 5 | Bổ sung benchmark camera thật | `BLOCKED_HW` (`ML-01/02/03-BENCH`) — hiện chỉ có benchmark dataset chuẩn | 10.3.7 |
| 6 | Xác minh phiên bản thư viện trên PC | Chỉ có log môi trường Jetson | 2 |

**Lưu ý đạo đức số liệu:** mọi con số benchmark trong tài liệu đều trích từ file nguồn trong repo (`benchmark_comparison.txt`, `benchmark.log`, `pose_benchmark_comparison.txt`, `WQuatNet/README.md`). Khi viết đồ án, dẫn lại đúng nguồn và **không** trình bày benchmark dataset chuẩn như thể là kết quả camera thực địa.