# TỔNG HỢP MÃ NGUỒN UML VÀ TÊN HÌNH ẢNH ĐỒ ÁN TỐT NGHIỆP (TƯƠNG THÍCH ASTAH UML)

Tài liệu tổng hợp toàn bộ mã nguồn PlantUML cùng tên tệp hình ảnh tương ứng, tối ưu để nhập (Import) trực tiếp vào phần mềm **Astah UML** qua plugin PlantUML mà không lỗi cú pháp.

> **Đồng bộ với đồ án LaTeX** (`fspf_ada/SEEE_DATN_BuiNgocDat`): mỗi sơ đồ ghi rõ chương/mục và nhãn `\label` nên đặt trong báo cáo. Use Case tổng quát đã được khớp đúng với actor/use case trong ảnh `use_case_tong_quat.png` đang dùng làm Hình 2.1. Các thông số (ngưỡng, chu kỳ, cổng) trích từ `pipeline_config.json` và `attendance_pipeline.py`.

---

## 1. Danh sách sơ đồ và tên tệp hình ảnh

| STT | Loại sơ đồ | Tên sơ đồ | Tên tệp (`Hinhve/`) | Vị trí trong báo cáo (label) |
| :-- | :-- | :-- | :-- | :-- |
| 1 | **Use Case** | Use Case tổng quát | `use_case_tong_quat.png` | Ch2 — `fig:usecase-tongquat` (ĐÃ CÓ) |
| 2 | **Use Case** | Phân rã ``Quản lý điểm danh`` | `use_case_diem_danh.png` | Ch2 — phân rã điểm danh (MỚI) |
| 3 | **Use Case** | Phân rã ``Quản lý người đăng ký`` | `use_case_quan_ly_nguoi.png` | Ch2 — phân rã đăng ký (MỚI) |
| 4 | **Component** | Sơ đồ khối thành phần | `so_do_khoi_he_thong.png` | Ch4 — `tab:architecture-mapping` |
| 5 | **Package** | Sơ đồ gói phân tầng | `so_do_goi_phan_tang.png` | Ch4 — thiết kế tổng quan (MỚI) |
| 6 | **Class (thiết kế)** | Lớp runtime của pipeline | `so_do_lop_runtime.png` | Ch4 — thiết kế lớp (MỚI) |
| 7 | **Class (ERD)** | Lược đồ dữ liệu | `so_do_erd_database.png` | Ch4 — `tab:database-schema` |
| 8 | **Activity** | Luồng đăng ký khuôn mặt | `luong_dang_ky_khuon_mat.png` | Ch4 — cài đặt đăng ký |
| 9 | **Activity** | Luồng nhận diện pose-aware | `luong_nhan_dien_realtime.png` | Ch4/Ch5 — pipeline thời gian thực (MỚI) |
| 10 | **Sequence** | Nhận diện & điểm danh | `so_do_tuan_tu_nhan_dien.png` | Ch4 — luồng MJPEG |
| 11 | **Deployment** | Triển khai phân tán Edge–Control | `so_do_trien_khai_phan_tan.png` | Ch4/Ch5 — Jetson–PC |

**Đánh giá tính phù hợp của sơ đồ:**
- Sơ đồ 1 (Use Case): Khớp đúng ảnh thật đang dùng (actor Sinh viên / Cán bộ quản lý / Camera; 5 use case).
- Sơ đồ 4, 5, 6, 7, 8, 9, 10, 11: Đã được cập nhật để đồng bộ 100% với cấu trúc class thực tế (`FaceDetector`, `PoseEstimator`, `Matcher`, `ThreadedVideoSource`), logic lọc pose trong `Pre-decision Filter`, lược đồ dữ liệu `FaceDatabase` và cơ chế proxy điều khiển PTZ.

---

## 2. Hướng dẫn nhập (Import) vào Astah UML

1. Cài plugin PlantUML cho Astah: tải file `.jar` của plugin và kéo thả trực tiếp vào cửa sổ Astah.
2. Mở tab **PlantUML View** ở góc dưới bên phải.
3. Sao chép mã nguồn PlantUML ở mục 3 và dán vào cửa sổ nhập liệu.
4. Nhấn **[△toAstah]** để sinh sơ đồ và tạo các đối tượng mô hình.

---

## 3. Mã nguồn PlantUML chi tiết (Tối ưu cho Astah)

### 3.1. Use Case tổng quát (`use_case_tong_quat.png`)

> Khớp đúng ảnh đang dùng làm Hình 2.1: hai actor (Cán bộ quản lý, Thiết bị Camera) và năm use case.

```plantuml
@startuml
left to right direction
actor "Cán bộ quản lý" as CB
actor "Thiết bị Camera" as CAM

rectangle "Hệ thống điểm danh bằng nhận diện khuôn mặt" {
  usecase "Đăng ký khuôn mặt" as UC1
  usecase "Điểm danh tự động" as UC2
  usecase "Xem kết quả điểm danh" as UC3
  usecase "Quản lý database" as UC4
  usecase "Cấu hình threshold/pose" as UC5
}

CB --> UC1
CAM --> UC2
CB --> UC3
CB --> UC4
CB --> UC5
@enduml
```

---

### 3.2. Use Case phân rã ``Quản lý điểm danh`` (`use_case_diem_danh.png`)

> Ch2 — phân rã use case điểm danh thành các chức năng giám sát thời gian thực.

```plantuml
@startuml
left to right direction
actor "Cán bộ quản lý" as CB
actor "Camera" as CAM
actor "Hệ thống" as SYS

rectangle "Quản lý điểm danh" {
  usecase "Xem video trực tiếp" as U1
  usecase "Nhận diện khuôn mặt" as U2
  usecase "Lọc tư thế & kích thước" as U3
  usecase "Ghi log sự kiện" as U4
  usecase "Lọc sự kiện theo decision" as U5
  usecase "Xem trạng thái pipeline" as U6
}

CAM --> U2
SYS --> U2
U2 ..> U3 : <<include>>
U2 ..> U4 : <<include>>
CB --> U1
CB --> U5
CB --> U6
@enduml
```

---

### 3.3. Use Case phân rã ``Quản lý người đăng ký`` (`use_case_quan_ly_nguoi.png`)

> Ch2 — phân rã use case chuẩn bị dữ liệu cho nhận diện.

```plantuml
@startuml
left to right direction
actor "Cán bộ quản lý" as CB
actor "Hệ thống" as SYS

rectangle "Quản lý người đăng ký" {
  usecase "Thêm person_id" as P1
  usecase "Upload ảnh tham chiếu" as P2
  usecase "Kiểm tra chất lượng ảnh" as P3
  usecase "Rebuild embedding database" as P4
  usecase "Xem danh sách người đã đăng ký" as P5
}

CB --> P1
CB --> P2
CB --> P4
CB --> P5
P4 ..> P3 : <<include>>
SYS --> P3
@enduml
```

---

### 3.4. Component Diagram (`so_do_khoi_he_thong.png`)

```plantuml
@startuml
package "Jetson Edge Node (:8000)" {
    component "Camera/RTSP Input" as Cam
    component "ThreadedVideoSource" as Capture
    component "LivePipelineRunner" as Runner
    component "AttendancePipeline" as Pipeline
    component "FaceDetector" as Detector
    component "PoseEstimator" as Pose
    component "Pre-decision Filter" as QualityFilter
    component "FSPFRecognizer" as Recognizer
    component "Matcher" as Matcher
    component "edge_service.py" as EdgeService
    component "PTZ Controller (scripts)" as PTZ
    database "embeddings.npz/.json" as DB
    artifact "attendance_events.csv" as csvLog
}

package "PC Control Node (:8080)" {
    component "app.py" as PCApp
    component "RemoteDataAccess" as RDA
    component "Web Dashboard UI" as UI
}

Cam --> Capture
Capture --> Runner
Runner --> Pipeline
Pipeline --> Detector
Pipeline --> Pose
Pipeline --> QualityFilter
Pipeline --> Recognizer
Pipeline --> Matcher
Matcher --> DB
Pipeline --> csvLog
Runner --> EdgeService

PCApp --> UI
PCApp --> RDA
RDA --> EdgeService : HTTP REST
EdgeService --> RDA : MJPEG Stream
RDA --> EdgeService : PTZ Commands
EdgeService --> PTZ : Execute
@enduml
```

---

### 3.5. Package Diagram — phân tầng (`so_do_goi_phan_tang.png`)

> Ch4 — ánh xạ tầng kiến trúc với module (khớp `tab:architecture-mapping`).

```plantuml
@startuml
package "Web/API" {
  [app.py]
  [edge_service.py]
  [remote_data_access.py]
  [runner.py]
}
package "AI Pipeline" {
  [attendance_pipeline.py]
  [tracker_matcher.py]
}
package "Model Wrappers" {
  [detector.py]
  [pose_estimator.py]
  [fspf_recognizer.py]
  [recognizer_factory.py]
}
package "Data" {
  [face_database.py]
  [logger.py]
}
package "Input" {
  [video_source.py]
  [threaded_capture.py]
}

[app.py] --> [runner.py]
[edge_service.py] --> [runner.py]
[app.py] ..> [remote_data_access.py]
[runner.py] --> [attendance_pipeline.py]
[runner.py] --> [video_source.py]
[runner.py] --> [threaded_capture.py]
[attendance_pipeline.py] --> [detector.py]
[attendance_pipeline.py] --> [pose_estimator.py]
[attendance_pipeline.py] --> [recognizer_factory.py]
[recognizer_factory.py] --> [fspf_recognizer.py]
[attendance_pipeline.py] --> [tracker_matcher.py]
[attendance_pipeline.py] --> [face_database.py]
[attendance_pipeline.py] --> [logger.py]
[video_source.py] --> [threaded_capture.py]
@enduml
```

---

### 3.6. Class Diagram — thiết kế lớp runtime (`so_do_lop_runtime.png`)

> Ch4 — thiết kế lớp; khác với ERD ở mục 3.7 (đây là lớp xử lý, không phải dữ liệu).

```plantuml
@startuml
class LivePipelineRunner {
  + config : AttendanceConfig
  + pipeline : AttendancePipeline
  + source : ThreadedVideoSource
  + start(camera_index, rtsp_url) : bool
  + stop()
  + get_jpeg_frame() : bytes
  + update_config(new_config)
  + get_status() : dict
}

class AttendancePipeline {
  + config : AttendanceConfig
  + detector : FaceDetector
  + pose_estimator : PoseEstimator
  + recognizer : FSPFRecognizer
  + matcher : Matcher
  + event_logger : AttendanceLogger
  + stats : RuntimeStats
  + process(frame, draw) : (frame, results)
  - _pre_decision(item) : dict | None
  - _finalize_match(item, embedding) : dict
}

class ThreadedVideoSource {
  + source : VideoSource
  + drop_old : bool
  + open() : bool
  + read() : (bool, frame)
  + release()
}

class VideoSource {
  + camera_index : int
  + rtsp_url : str
  + open() : bool
  + read() : (bool, frame)
  + release()
}

class FaceDetector {
  + detect(img) : list
}

class PoseEstimator {
  + estimate(face_img) : (yaw, pitch, roll)
  + estimate_batch(face_imgs) : list
}

class FSPFRecognizer {
  + preset : str = "fspf_finetune"
  + extract_feature(face_img, landmarks_5) : ndarray
  + extract_features_batch(inputs) : ndarray
  + warmup(n) : bool
}

class Matcher {
  + threshold : float
  + min_margin : float
  + load_database(db_path, expected_recognizer, meta_path)
  + match(target_embedding) : (person_id, distance)
  + match_with_details(target_embedding) : dict
}

class FaceDatabase {
  + recognizer : str
  + add_sample(person_id, embedding, sample_meta)
  + num_people() : int
  + num_samples() : int
  + save(npz_path)
  + load(npz_path) : FaceDatabase
}

class AttendanceLogger {
  + log_event(event_details) : bool
}

LivePipelineRunner --> AttendancePipeline
LivePipelineRunner --> ThreadedVideoSource
ThreadedVideoSource --> VideoSource
AttendancePipeline --> FaceDetector
AttendancePipeline --> PoseEstimator
AttendancePipeline --> FSPFRecognizer
AttendancePipeline --> Matcher
AttendancePipeline --> FaceDatabase
AttendancePipeline --> AttendanceLogger
Matcher --> FaceDatabase
@enduml
```

---

### 3.7. Class Diagram — ERD dữ liệu (`so_do_erd_database.png`)

```plantuml
@startuml
class PERSON {
  + person_id : String {PK}
  + name : String
  + num_samples : Integer
}

class EMBEDDING {
  + label : String {FK}
  + vector_512 : Float[512]
}

class SAMPLE {
  + image_path : String {PK}
  + label : String {FK}
  + variant : String
  + quality_score : Float
  + det_score : Float
  + blur : Float
  + face_size : Integer
}

class ATTENDANCE_EVENT {
  + timestamp : DateTime {PK}
  + camera_id : String
  + person_id : String {FK}
  + decision : String
  + distance : Float
  + margin : Float
  + yaw : Float
  + pitch : Float
  + roll : Float
  + bbox : String
  + det_score : Float
  + reject_reason : String
  + recognizer : String
  + snapshot_path : String
}

PERSON "1" -- "0..*" EMBEDDING : has >
PERSON "1" -- "0..*" SAMPLE : has >
PERSON "1" -- "0..*" ATTENDANCE_EVENT : referenced by >
@enduml
```

---

### 3.8. Activity Diagram — đăng ký khuôn mặt (`luong_dang_ky_khuon_mat.png`)

```plantuml
@startuml
start
:Đặt ảnh vào reference_faces/<person_id>;
:Chạy register_faces.py --recognizer fspf_finetune;
repeat
  :Đọc một ảnh tham chiếu;
  if (Phát hiện đúng 1 mặt?) then (Có)
    :Tính face_size, det_score, blur;
    if (Đạt ngưỡng chất lượng?) then (Có)
      :Trích embedding FSPF 512D;
      :FaceDatabase.add_sample();
    else (Không)
      :Bỏ ảnh + ghi lý do loại;
    endif
  else (Không / nhiều mặt)
    :Bỏ ảnh + ghi lý do loại;
  endif
repeat while (Còn ảnh?) is (Còn)
->Hết;
:Lưu embeddings.npz + .json + legacy .npy;
stop
@enduml
```

---

### 3.9. Activity Diagram — nhận diện thời gian thực pose-aware (`luong_nhan_dien_realtime.png`)

> Ch4/Ch5 — minh họa logic pre-decision (đóng góp chính). Khớp `attendance_pipeline.py`.

```plantuml
@startuml
start
:Nhận frame, tăng frame_index;
if (frame_index % detect_every_n_frames == 0?) then (Có)
  :FaceDetector detect + landmark;
else (Không)
  :Tái dùng bbox cũ;
endif
:Gán track theo IoU (>=0.35);
if (Đến chu kỳ pose?) then (Có)
  :PoseEstimator ước lượng yaw/pitch/roll;
else (Không)
  :Dùng pose cache theo track;
endif

if (face_size < 48?) then (Có)
  :decision = too_small;
elseif (face_size >= 96 và not disable_pose_filter và (|yaw|>90 hoặc pitch<-60 hoặc pitch>45)?) then (Có)
  :decision = pose_rejected;
elseif (Có identity cache còn hạn?) then (Có)
  :Trả kết quả cache;
else (Không)
  :Trích embedding FSPF (batch);
  :Cosine match + margin top1/top2;
  if (Khoảng cách đạt ngưỡng và margin đủ lớn?) then (Có)
    :decision = recognized;
  else (Không)
    :decision = unknown;
  endif
endif

:Ghi CSV (có cooldown);
:Vẽ overlay lên frame;
stop
@enduml
```

---

### 3.10. Sequence Diagram — nhận diện & điểm danh (`so_do_tuan_tu_nhan_dien.png`)

```plantuml
@startuml
actor "Cán bộ quản lý" as Op
participant "Dashboard (Browser)" as FE
participant "Flask app.py" as BE
participant "LivePipelineRunner" as RN
participant "ThreadedVideoSource" as TH
participant "AttendancePipeline" as PL
participant "embeddings.npz/json" as DB
participant "attendance_events.csv" as CSV

Op -> FE : Truy cập Dashboard (/)
FE -> BE : GET /video_feed
BE -> RN : get_jpeg_frame()
loop Mỗi khung hình (Background Thread)
    RN -> TH : read()
    TH --> RN : frame
    RN -> PL : process(frame)
    PL -> PL : detect()
    PL -> PL : pose_estimate()
    PL -> PL : _pre_decision()
    alt Không bị lọc
        PL -> DB : match_with_details()
        DB --> PL : person_id, distance, margin
        alt Nhận diện thành công
            PL -> CSV : Ghi sự kiện (cooldown)
        end
    end
    PL -> PL : Vẽ overlay
    PL --> RN : Trả frame (JPEG encoded)
end
RN --> FE : Live MJPEG Stream

loop Mỗi 3 giây
    FE -> BE : GET /api/events
    BE --> FE : JSON events
end
@enduml
```

---

### 3.11. Deployment Diagram — Edge–Control (`so_do_trien_khai_phan_tan.png`)

```plantuml
@startuml
node "Jetson AGX Node (Edge AI) :8000" {
    artifact "edge_service.py" as ES
    component "LivePipelineRunner" as LPR
    component "AttendancePipeline" as AP
    component "PTZ Controller (scripts)" as PTZ
    database "DB + reference_faces + CSV" as LS
    component "Camera/RTSP" as CAM
}

node "PC Node (Control & UI) :8080" {
    component "app.py (JETSON_HOST set)" as App
    component "RemoteDataAccess" as RDA
    component "Web UI" as UI
}

CAM --> LPR
LPR --> AP
ES -- LPR
AP -- LS
App --> UI
App --> RDA
RDA --> ES : HTTP REST + Bearer token
ES --> App : MJPEG /video_feed
RDA --> ES : Proxy PTZ (HTTP REST)
ES --> PTZ : Execute local scripts
@enduml
```
