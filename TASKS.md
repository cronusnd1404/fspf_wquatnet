# TASKS - Face_Recognition Workspace

Nguồn: `workspace_project_report.txt`

Ngày tách task: 2026-06-16

## Quy ước

- `P0`: làm trước khi chạy lâu dài hoặc mở rộng dữ liệu.
- `P1`: làm khi hoàn thiện sản phẩm.
- `P2`: nâng cấp sau khi hệ thống ổn định.
- Trạng thái: `DONE`, `TODO`, `BLOCKED_HW`.

## Đã hoàn thành

### Phase 1 - Nền vận hành

- `DONE` `[P0][REPO-03]` Chuyển RTSP/PTZ credential khỏi code.
  - Thêm `.env.example`.
  - `wquatnet_ada/main.py`, `cam_controller/camera.py`, `record.py`, GUI/script PTZ đọc config từ env.
  - README không còn chứa URL/mật khẩu camera thật.
- `DONE` `[P0][RT-01]` Bỏ fallback embedding ngẫu nhiên trong production.
  - `FaceRecognizer(strict=True)` mặc định.
  - Thiếu weight hoặc lỗi load recognizer sẽ fail-fast.
  - Mock/random chỉ còn khi gọi explicit `strict=False`.
- `DONE` `[P0][PERF-01]` Đo latency từng stage.
  - Thêm `src/runtime_stats.py`.
  - CLI và `AttendanceOverlay` log p50/p95 cho detect, pose, recognize, match, event_log, draw.
  - Bật/tắt bằng `LATENCY_METRICS`.
- `DONE` `[P0][DB-02]` Ghi event log điểm danh tối thiểu.
  - Thêm `AttendanceLogger` ghi CSV `attendance_events.csv`.
  - Có cooldown chống spam theo camera/person/decision/reject_reason.
  - Log person_id, decision, distance, margin, pose, bbox, det_score, recognizer.
- `DONE` `[P0][QA-01]` Test matcher/database.
  - Thêm `wquatnet_ada/tests/test_tracker_matcher.py`.
  - Thêm `wquatnet_ada/tests/test_attendance_logger.py`.
  - `Matcher` hỗ trợ `meta_path` để test mismatch database.

### Phase 2 - Runtime core

- `DONE` `[P0][RT-02]` Gom core pipeline chung.
  - Thêm `wquatnet_ada/src/attendance_pipeline.py`.
  - `AttendancePipeline` xử lý detect, pose, recognize, match, event log, draw.
  - `main.py` không còn tự triển khai lại logic nhận diện.
  - `attendance_overlay.py` là wrapper mỏng cho GUI/PTZ.
- `DONE` `[P0][PERF-02]` Camera source + reconnect chung.
  - Thêm `wquatnet_ada/src/video_source.py`.
  - CLI dùng `VideoSource.from_env_or_args`.
  - PTZ GUI dùng `VideoSource`.
  - Hỗ trợ GStreamer RTSP H264/H265 và fallback OpenCV URL.
  - Có `RECONNECT_DELAY`, `RTSP_LATENCY_MS`, `RTSP_CODEC`, `DISABLE_GSTREAMER`.
- `DONE` `[P0][RT-03]` Tracking/cache identity đơn giản.
  - `AttendancePipeline` gán track theo IoU bbox.
  - Cache pose theo track.
  - Cache recognition theo `IDENTITY_CACHE_FRAMES`.
  - Debug overlay hiển thị `cached`.
  - Có `TRACK_IOU_THRESHOLD` và `MAX_TRACK_AGE`.

### Phase 3 - DB / config / quality / overlay / QA

- `DONE` `[P0][DB-01]` Database schema có metadata đầy đủ.
  - Thêm `src/face_database.py`.
  - Lưu `.npz` cho labels + embeddings.
  - Lưu `.json` cho recognizer, model_version, created_at, embedding_dim, num_people, persons[].samples[].
  - Giữ nhiều embedding/person.
  - `from_legacy_npy()` đọc database `.npy` cũ; `tools/migrate_database.py` migrate.
- `DONE` `[P1][DB-03]` Matcher vectorized + đa embedding.
  - `src/tracker_matcher.py` stack embedding thành matrix `(N, 512)`.
  - Cosine distance bằng matmul.
  - Gộp min theo người.
  - Margin tính giữa hai người khác nhau.
  - Ưu tiên `.npz`, vẫn đọc `.npy` cũ, cảnh báo recognizer mismatch.
- `DONE` `[P1][DB-04]` Đăng ký khuôn mặt có kiểm tra chất lượng.
  - `src/face_quality.py` chấm face_size, det_score, blur, pose.
  - `register_faces.py` loại ảnh kém, báo cáo ảnh dùng/ảnh loại + lý do.
  - Ghi schema mới `.npz/.json` và legacy `.npy/meta`.
- `DONE` `[P1][RT-04]` Batch recognition.
  - `FaceRecognizer.extract_features_batch()` forward nhiều mặt trong 1 lần GPU.
  - `AttendancePipeline.process()` tách quyết định nhanh và batch embedding.
- `DONE` `[P1][RT-05]` Cấu hình runtime một nguồn.
  - `src/runtime_config.py` resolve theo thứ tự CLI > env > `pipeline_config.json` > default.
  - Thống nhất `det_size=1280`.
  - Pipeline in config thực tế khi start.
- `DONE` `[P2][UI-04]` Overlay chuyên nghiệp hơn.
  - `src/overlay.py` vẽ nhãn có nền tối.
  - Clamp vị trí trong frame.
  - Màu trạng thái recognized/unknown/pose_rejected/too_small.
  - Debug overlay bật/tắt bằng toggle.
- `DONE` `[P1][QA-02]` Smoke test model loading.
  - Test recognizer batch bằng model giả.
  - Không cần weight thật.
- `DONE` `[P1][QA-03]` Script kiểm tra môi trường.
  - `tools/check_environment.py` check torch/CUDA, onnxruntime providers, insightface, GStreamer H264/H265, weight bắt buộc, RTSP tùy chọn.
  - Exit code rõ ràng.
- `DONE` `[P2][ML-05]` Benchmark machine-readable.
  - `tools/aggregate_benchmarks.py` parse benchmark `.txt`.
  - Xuất JSON + CSV cho verification, pose-by-angle, summary.
- `DONE` `[P0][REPO-01]` Tách source khỏi artifact.
  - Thêm `.gitignore` toàn workspace.
  - Thêm `wquatnet_ada/WEIGHTS_MANIFEST.md`.
- `DONE` `[P0][REPO-02]` Xác định source of truth cho AdaFace.
  - Thêm `wquatnet_ada/SOURCES.md`.
  - AdaFace root là source of truth.
  - `wquatnet_ada/src/AdaFace` là vendored, không sửa thủ công.

## Còn lại

### UI / Camera control

- `DONE` `[P0][UI-05]` Sửa dashboard live layout + thêm điều khiển camera.
  - `DONE` Cố định khung live camera bằng CSS grid + `aspect-ratio`; event list nằm sidebar scroll riêng.
  - `DONE` Thêm `/api/ptz` dùng `cam_controller/PTZ/mtrpc_client.py`, đọc `CAMERA_HOST` hoặc host từ `RTSP_URL`; py_compile pass.
  - `DONE` Thêm nút Pan/Tilt/Zoom/Focus trên trang vận hành.
  - `DONE` Test API PTZ invalid/missing config; `test_webapp.py` = 10 passed.
  - `DONE` Full test suite pass: `.venv/bin/python -m pytest wquatnet_ada/tests` = 47 passed.

### ML / Benchmark

- `BLOCKED_HW` `[P0][ML-01]` Chọn recognizer mặc định bằng benchmark camera thật.
  - Cần bộ test camera thật: cùng người, nhiều khoảng cách/góc/sáng/tư thế.
  - So sánh `adadistill_iresnet18`, `adadistill_mfn`, `adaface_ir50`, nếu có thì `adadistill_iresnet34`.
  - Đo accuracy, false accept, false reject, FPS.
  - Nghiệm thu: bảng quyết định model mặc định theo accuracy hoặc FPS.
- `BLOCKED_HW` `[P0][ML-02]` Đánh giá pose filter bằng dữ liệu thật.
  - Log pose + distance + decision.
  - Vẽ false reject/false accept theo yaw/pitch.
  - Tạo threshold theo camera/preset.
  - Nghiệm thu: pose filter giảm nhận diện sai mà không loại quá nhiều mặt đúng.
- `DONE` `[P1][ML-03]` Đưa FSPF vào pipeline chính.
  - Đã scaffold `src/fspf_recognizer.py` (FSPFRecognizer) cùng interface với FaceRecognizer:
    `extract_feature/extract_features_batch/warmup`, lazy-import FSPF core, py_compile OK.
  - `DONE` Kiểm tra file model: có `fine-tuning.pt` và `hopenet_robust_alpha1.pkl`.
  - `DONE` Xác nhận HopeNet class nằm tại `feature-space-pose-frontalization/core/model/hopenet.py`.
  - `DONE` Thêm preset/path `fspf_finetune` vào `src/paths.py`; py_compile + assert weight/hopenet path pass.
  - `DONE` Thêm `src/recognizer_factory.py`; `fspf_finetune` chọn `FSPFRecognizer`, preset sai raise `ValueError`; py_compile + factory check pass.
  - `DONE` Sửa `FSPFRecognizer` load HopeNet từ `core.model.hopenet` thật; py_compile pass.
  - `DONE` `AttendancePipeline` dùng `create_recognizer(...)`; `AttendanceConfig(recognizer="fspf_finetune")` compile/check pass.
  - `DONE` `main.py`, `register_faces.py`, `webapp/app.py` nhận `--recognizer fspf_finetune`; help/py_compile check pass.
  - `DONE` `/api/rebuild` validate recognizer, trả 400 nếu preset sai.
  - `DONE` Thêm `fspf_finetune` vào `pipeline_config.json`; JSON validate pass.
  - `DONE` Thêm tests code-only: `test_recognizer_factory.py`, `test_webapp.py` reject preset sai.
  - `DONE` Targeted tests pass: `test_recognizer_factory.py`, `test_webapp.py`, `test_runtime_config.py` = 16 passed.
  - `DONE` Full check pass: py_compile file sửa + `.venv/bin/python -m pytest wquatnet_ada/tests` = 45 passed.
  - `DONE` Smoke load model thật pass: `create_recognizer("fspf_finetune", strict=True)` tải FSPF + HopeNet trên CUDA.
  - `DONE` Forward smoke pass: dummy face -> FSPF embedding `(512,)`, norm `1.0`.
  - `DONE` README thêm lệnh build DB/chạy main/webapp với `fspf_finetune`.
  - Ghi chú vận hành: `register_faces.py --recognizer fspf_finetune` sẽ ghi DB hiện tại bằng FSPF embedding; không chạy tự động để tránh thay DB đang dùng `adadistill_iresnet18`.
- `BLOCKED_HW` `[P1][ML-03-BENCH]` Benchmark FSPF trên database/camera thật.
  - Build gallery bằng FSPF embedding khi quyết định chuyển DB sang FSPF.
  - So FPS/accuracy/false accept/false reject với `adadistill_iresnet18`.
  - Nghiệm thu: chọn được FSPF hay AdaDistill làm recognizer mặc định theo dữ liệu thật.
- `BLOCKED_HW` `[P1][ML-04]` Tiếp tục train/đánh giá iResNet34 hoặc student mạnh hơn.
  - Hoàn thiện checkpoint iResNet34 tốt nhất.
  - Thêm preset recognizer trong `src/paths.py` và `FaceRecognizer`.
  - Benchmark với database hiện tại.
  - Nghiệm thu: chạy được `--recognizer adadistill_iresnet34`.

### UI / UX vận hành

- `DONE` `[P0][UI-01]` Màn hình vận hành chính (web dashboard).
  - `webapp/app.py` Flask: trang `/` live video (`/video_feed` MJPEG), panel status (live/fps/model/camera), bảng event mới nhất, bộ lọc recognized/unknown/pose_rejected/too_small.
  - `webapp/runner.py` LivePipelineRunner: camera -> AttendancePipeline -> JPEG.
  - API: `/api/status`, `/api/events`.
  - Test `tests/test_webapp.py` (7 pass, không cần camera). Live video cần camera khi chạy thật.
- `DONE` `[P1][UI-02]` Màn hình quản lý người và ảnh đăng ký (web).
  - Trang `/persons`: list người (DB meta + ảnh reference), quality, trạng thái đăng ký.
  - `/api/persons`, `/api/persons/add` (upload ảnh tạo folder), `/api/rebuild` (chạy register_faces).
  - Nghiệm thu: thêm người + rebuild embeddings từ web, không thao tác filesystem thủ công.
- `DONE` `[P1][UI-03]` Màn hình tuning threshold + histogram (web).
  - Trang `/tuning`: form threshold/margin/det_thresh + lưu preset theo camera (`/api/config` GET/POST -> `ui_presets.json`).
  - Histogram distance theo decision từ event log (`/api/distance_histogram`, canvas).
  - Nghiệm thu: tuning bằng dữ liệu event log thật, không sửa code.

### Hiệu suất / Deployment

- `DONE` `[P1][PERF-05]` Tăng + ổn định FPS (detect-skip).
  - Vấn đề: detect SCRFD @det_size=1280 chạy MỖI frame là nghẽn chính (FPS 10-13).
  - `AttendancePipeline` detect mỗi N frame (`detect_every_n_frames`, default 2); frame giữa tái dùng bbox cũ. Pose/recog đã cache theo track nên frame skip gần như free.
  - CLI `--detect-every-n-frames`, env `DETECT_EVERY_N_FRAMES`, `pipeline_config.json runtime`.
  - Dùng kèm `--threaded-capture` (PERF-04) để tách đọc frame khỏi inference.
  - Test `tests/test_detect_skip.py` (logic _should_detect). Full suite = 51 passed.
  - Tuning thực tế: tăng N=2→3→4 nếu mặt ít chuyển động; giảm `--det-size 1280→960/640` nếu không cần mặt xa; kiểm `LATENCY_METRICS` xem stage nào còn nặng.
- `DONE` `[P1][PERF-03]` Tối ưu model inference (phần code-only).
  - `FaceRecognizer.warmup()` forward ảnh giả; pipeline gọi lúc init -> init CUDA kernel trước frame thật.
  - `tools/export_onnx.py` export recognizer student -> ONNX (dynamic batch) cho onnxruntime/TensorRT.
  - Test warmup (`tests/test_recognizer_batch.py`).
  - CÒN cần GPU thật để chốt: so sánh FPS/accuracy PyTorch vs ONNX vs TensorRT, FP16, det_size adaptive (insightface phải re-prepare). Mở khi có máy benchmark.
- `DONE` `[P1][PERF-04]` Tách thread camera khỏi inference.
  - Thêm `src/threaded_capture.py` (ThreadedVideoSource): thread đọc frame riêng, giữ frame mới nhất, DROP frame cũ.
  - `main.py --threaded-capture` (hoặc env `THREADED_CAPTURE=1`) bọc quanh VideoSource.
  - Test `tests/test_threaded_capture.py` (drop-old, passthrough get/is_opened, release).
  - Nghiệm thu: consumer luôn lấy frame mới nhất, latency live không dồn. OK.
  - Ghi chú: dùng thread (GIL nhả khi đọc I/O/decode). Process riêng cho inference chưa cần; thread đủ vì decode/inference đa phần ngoài GIL.
- `DONE` `[P1][DB-03-ANN]` Thêm ANN/vector index khi số người tăng.
  - Thêm `src/ann_index.py` (AnnIndex): brute-force numpy mặc định, FAISS IndexFlatIP khi `USE_FAISS=1` + faiss có sẵn.
  - `Matcher` dùng AnnIndex top-k (k>=64), gộp min theo người, margin top1/top2 giữa hai người.
  - `Matcher.backend` báo numpy/faiss.
  - Test `tests/test_ann_index.py` (numpy backend, empty, k>N, 5000 vector).
  - Nghiệm thu: top-k nhanh, có top1/top2 để tính margin. OK.

## Ưu tiên làm tiếp

Còn lại đều cần PHẦN CỨNG/DỮ LIỆU thật (không làm được bằng code thuần):

1. `[ML-01]` `BLOCKED_HW` Benchmark recognizer trên camera thật.
2. `[ML-02]` `BLOCKED_HW` Tuning pose filter từ event log thật (dùng `/tuning` + histogram đã có).
3. `[ML-04]` `BLOCKED_HW` Train tiếp iResNet34.
4. `[ML-03-BENCH]` `BLOCKED_HW` Benchmark FSPF trên camera thật; wire code đã xong.
5. `[PERF-03]` So FPS/accuracy ONNX/TensorRT trên GPU (export script đã có).

## Kiểm tra đã ghi trong report

- `.venv/bin/python -m pytest wquatnet_ada/tests`: 41 passed (26 cũ + 15 mới: ann_index, threaded_capture, warmup, webapp).
- `python -m py_compile` cho mọi file mới/sửa: pass.
- `tools/migrate_database.py` trên database thật: migrate 7 người OK.
- `tools/aggregate_benchmarks.py` trên benchmark thật: 6 verification + 20 pose rows OK.

## Phase 4 (2026-06-16) — DB-03-ANN, PERF-03/04, UI-01/02/03, ML-03

- File mới: `src/ann_index.py`, `src/threaded_capture.py`, `src/fspf_recognizer.py`,
  `webapp/{app,runner,data_access}.py`, `tools/export_onnx.py`.
- Test mới: `tests/test_ann_index.py`, `test_threaded_capture.py`, `test_webapp.py`, warmup trong `test_recognizer_batch.py`.
- Đã cài `flask` vào `.venv`; thêm vào `requirements.txt`.
- Chạy dashboard: `python3 -m wquatnet_ada.webapp.app` (cần camera) hoặc `... --no-live`.

## Phase 5 (2026-06-16) — Tách Jetson AGX (edge) + PC (control)

### Mục tiêu

Pipeline model chạy + xử lý trên **Jetson AGX** (edge node). Webapp chạy + điều khiển
trên **PC** qua mạng LAN. Tách runtime hiện đang dính chung 1 process thành 2 node.

### Kiến trúc đích

```
Jetson AGX (edge)                          PC (control plane)
─────────────────                          ──────────────────
camera/RTSP ─► AttendancePipeline          webapp Flask (UI-01/02/03)
              (detect/pose/recog/match)      ├─ proxy/đọc API Jetson
              ├─ event log CSV                ├─ điều khiển config/rebuild
              ├─ embeddings DB (.npz/.json)   └─ xem live video
              └─ HTTP edge service ◄──LAN──── HTTP client
```

- **Jetson**: sở hữu camera, model, embeddings DB, reference images, event log. Chạy headless service.
- **PC**: chỉ UI + điều khiển. Không có camera, không load model. Mọi data lấy từ Jetson qua API.

### Vấn đề hiện tại cần sửa khi tách

- `app.py` truyền `LivePipelineRunner` bằng object ref trong process → không qua được mạng.
- `data_access` đọc file local (CSV/npz/reference dir) → trên PC không có các file này.
- `/api/config` chỉ ghi `ui_presets.json`, **chưa apply live** vào pipeline đang chạy.
- `/api/rebuild` chạy `register_faces.py` subprocess local → phải chạy trên Jetson (nơi có DB + GPU).
- `/video_feed` MJPEG full-frame JPEG → tốn băng thông LAN, cần đo/tối ưu.

### Tasks

- `DONE` `[P0][NET-01]` Định nghĩa API contract edge ↔ control.
  - Liệt kê endpoint: `/video_feed`, `/api/status`, `/api/events`, `/api/persons`,
    `/api/persons/add`, `/api/rebuild`, `/api/config` (GET/POST), `/api/distance_histogram`,
    `/api/config/apply` (NEW), `/api/pipeline/control` (NEW), `/api/ptz`.
  - Chốt: tất cả chạy trên Jetson, PC proxy qua `RemoteDataAccess`.
  - Nghiệm thu: `webapp/API.md` mô tả contract + ví dụ request/response.

- `DONE` `[P0][NET-02]` Edge service trên Jetson (headless).
  - Tạo `webapp/edge_service.py` Flask headless, tái dùng logic từ `app.py`.
  - Expose: video, status, events, config-apply, rebuild, ptz, pipeline control.
  - Thêm `/api/config/apply` hot-reload config vào pipeline không restart.
  - Thêm `/api/pipeline/control` (start/stop/restart).
  - Auth bằng `API_TOKEN` env (Bearer token), bỏ qua khi không set.
  - CLI: `python3 -m wquatnet_ada.webapp.edge_service --recognizer adadistill_iresnet18`.
  - Sửa `runner.py`: thêm `update_config()`, `get_status()`, `jpeg_quality`, `scale_factor`.

- `DONE` `[P0][NET-03]` Transport video qua LAN.
  - Thêm `MJPEG_QUALITY` (default 80) + `MJPEG_SCALE` (default 1.0) params trong `runner.py`.
  - `cv2.imencode` với quality param; `cv2.resize` scale trước encode.
  - Nghiệm thu: cần test thực tế trên LAN để đo băng thông.

- `DONE` `[P0][NET-04]` PC webapp thành client của Jetson.
  - Tạo `webapp/remote_data_access.py` (`RemoteDataAccess`): HTTP client gọi Jetson cho tất cả data.
  - Sửa `app.py`: đọc `JETSON_HOST` env/CLI. Nếu set → client mode (dùng `RemoteDataAccess`).
  - Giữ chế độ all-in-one (Phase 4) khi không set `JETSON_HOST`.
  - Video: `<img>` trỏ thẳng `http://<jetson>/video_feed`.
  - Nghiệm thu: cần test thực tế với 2 máy.

- `DONE` `[P0][NET-05]` Điều khiển từ xa (control plane).
  - `/api/config/apply` POST → apply live vào pipeline Jetson (hot-reload threshold/margin/det_thresh không restart).
  - `/api/pipeline/control` start/stop/restart pipeline từ xa.
  - `runner.py` `update_config()` sửa config + matcher live.
  - `/api/rebuild` trigger `register_faces.py` trên Jetson.
  - Nghiệm thu: cần test thực tế từ PC.

- `TODO` `[P1][NET-06]` Đẩy event real-time về PC.
  - Hiện PC poll `/api/events` 3s. Thêm SSE/WebSocket push event mới từ Jetson.
  - Nghiệm thu: event hiện gần tức thời trên PC, không cần poll.

- `TODO` `[P1][NET-07]` Khả năng phục hồi + xử lý Jetson offline.
  - PC hiển thị rõ khi mất kết nối Jetson (không treo UI).
  - Jetson tự reconnect camera (đã có `RECONNECT_DELAY`); thêm retry phía PC client.
  - Nghiệm thu: rút mạng/camera, cả 2 phía báo trạng thái rõ, tự phục hồi khi kết nối lại.

- `TODO` `[P1][SEC-01]` Auth cho API qua mạng.
  - API giờ expose trên LAN → thêm token/API-key (env), bind host hợp lý.
  - Nghiệm thu: request không token bị từ chối; token đọc từ env, không hardcode.

- `TODO` `[P1][DEPLOY-01]` Setup + deploy 2 node.
  - Jetson: `systemd` service auto-start edge service, env (`.env` JETSON), JetPack/torch/onnxruntime/TensorRT đúng phiên bản ARM64.
  - PC: env `JETSON_HOST`, chạy webapp client.
  - Tài liệu `DEPLOY.md`: setup từng máy, sơ đồ mạng, port, firewall.
  - Nghiệm thu: reboot Jetson → service tự chạy; PC chỉ cần đặt `JETSON_HOST` là dùng được.

- `TODO` `[P1][EDGE-01]` Tối ưu inference cho Jetson AGX.
  - Mở `[PERF-03]`: export ONNX → TensorRT FP16 trên AGX, so FPS PyTorch vs TRT (dùng `tools/export_onnx.py`).
  - `nvpmodel` / `jetson_clocks` cho power mode tối đa; ghi FPS theo power mode.
  - Nghiệm thu: bảng FPS/accuracy trên AGX, chọn backend mặc định cho edge.

### Thứ tự đề xuất

1. ~~`NET-01` chốt contract.~~ DONE
2. ~~`NET-02` + `NET-04` tách process, PC nói chuyện được với Jetson.~~ DONE
3. ~~`NET-05` điều khiển từ xa.~~ DONE
4. ~~`NET-03` tối ưu video.~~ DONE
5. `SEC-01` auth, `DEPLOY-01` đóng gói. TODO.
6. `NET-06`/`NET-07` real-time + resilience. `EDGE-01` tối ưu khi đo trên AGX thật.

### Deployment log (2026-06-16)

- File đã chuyển sang Jetson AGX (`edabk@192.168.0.107:/home/edabk/NgocDat/`):
  - `wquatnet_ada/` (2.8GB gồm weights, src, webapp, data, config)
  - `AdaDistill/` (chỉ weights: `backbone_epoch_120.pth` 92MB + `MFN_AdaArcDistill_backbone.pth` 4.8MB)
  - `cam_controller/` (PTZ control)
  - `.env`, `.env.example`
- Jetson env: Python 3.10, torch 2.3 (CUDA), insightface 0.7.3, onnxruntime 1.23 (TensorRT+CUDA), flask 3.0, cv2 4.5.
- `py_compile` edge_service/runner/app trên Jetson: OK.
- Edge service test (`--no-live`): API `/api/status` trả JSON qua LAN OK.
- File mới Phase 5: `webapp/edge_service.py`, `webapp/remote_data_access.py`, `webapp/API.md`.
- File sửa Phase 5: `webapp/runner.py`, `webapp/app.py`.
- Test suite: 51 passed (backward compatible).

## Phase 6 (2026-06-17) — Chuyển pipeline sang FSPF

### Mục tiêu

Chuyển recognizer sang FSPF (Feature-Space Pose Frontalization) làm pipeline duy nhất.
Giữ WQuatNet cho head pose estimation (pose filtering).
Thư mục đã rename `wquatnet_ada` → `fspf_ada`, phase này sửa nội dung tương ứng.

### Quyết định

- **Recognizer**: `fspf_finetune` là duy nhất (loại bỏ adadistill_iresnet18/mfn/adaface_ir50 options).
- **Pose estimator**: **Giữ WQuatNet** cho head pose estimation + pose filtering.
- **Database**: Rebuild bắt buộc (`register_faces.py --recognizer fspf_finetune`).

### Tasks

- `DONE` `[P0][FSPF-01]` Rename tất cả `wquatnet_ada` → `fspf_ada` trong code/config/docs.
  - `main.py`: description, event-log-path.
  - `src/attendance_pipeline.py`: comments, default event_log_path.
  - `src/paths.py`: docstring.
  - `pipeline_config.json`: detector root, database paths.
  - `PIPELINE.md`, `SOURCES.md`, `WEIGHTS_MANIFEST.md`, `requirements.txt`.
  - `tools/*.py`: docstring paths.
  - `webapp/app.py`, `webapp/edge_service.py`: module paths in docstrings.
  - Giữ nguyên `WQUATNET_WEIGHT_PATH`, `src/WQuatNet/`, `pose_estimator.py` (vẫn dùng).

- `DONE` `[P0][FSPF-02]` Đổi recognizer → `fspf_finetune` only.
  - `src/paths.py`: `RECOGNIZER_CHOICES` chỉ còn `fspf_finetune`, loại bỏ preset adadistill/adaface.
  - `src/recognizer_factory.py`: default → `fspf_finetune`, chỉ trả `FSPFRecognizer`.
  - `src/runtime_config.py`: default → `fspf_finetune`.
  - `src/attendance_pipeline.py`: default → `fspf_finetune`.
  - `main.py`: default `--recognizer` → `fspf_finetune`, bỏ `--recognizer` choices (chỉ 1 option).
  - `register_faces.py`: default → `fspf_finetune`.
  - `webapp/app.py`, `webapp/edge_service.py`, `webapp/runner.py`: default → `fspf_finetune`.

- `DONE` `[P0][FSPF-03]` Cập nhật config & docs.
  - `pipeline_config.json`: recognizers chỉ fspf_finetune, giữ pose_estimator WQuatNet.
  - `PIPELINE.md`: rewrite — SCRFD detect + WQuatNet pose + FSPF recognize.
  - `WEIGHTS_MANIFEST.md`: thêm FSPF weights, giữ WQuatNet weights.
  - `README.md`: cập nhật pipeline table, commands, architecture.

- `DONE` `[P0][FSPF-04]` Verify.
  - `py_compile` tất cả file sửa.
  - `pytest fspf_ada/tests` pass.
  - `grep -rn "wquatnet_ada" fspf_ada/ --include="*.py"` = 0 kết quả (trừ WQuatNet source).
  - Smoke test: `create_recognizer("fspf_finetune")` load OK.

### Thứ tự thực hiện

1. `FSPF-01` rename refs (không break logic, giữ WQuatNet pose).
2. `FSPF-02` đổi recognizer mặc định + loại bỏ options cũ.
3. `FSPF-03` cập nhật docs/config.
4. `FSPF-04` verify toàn bộ.
