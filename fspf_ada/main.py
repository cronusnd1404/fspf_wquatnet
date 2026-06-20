"""Main pipeline: camera -> shared attendance pipeline -> display/record."""

import argparse
import os
import time

import cv2
from src.attendance_pipeline import AttendanceConfig, AttendancePipeline
from src.camera_config import default_rtsp_url
from src.paths import RECOGNIZER_CHOICES
from src.paths import OUTPUT_RECORD_PATH
from src.video_source import VideoSource


def parse_args():
    parser = argparse.ArgumentParser(description="WQuatNet + FSPF attendance pipeline")
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument(
        "--rtsp-url",
        default=None,
        help="RTSP URL. Prefer RTSP_URL env or CAMERA_* env vars; no secret default is embedded.",
    )
    parser.add_argument("--camera-id", default=os.environ.get("CAMERA_ID", "default"))
    parser.add_argument("--det-size", type=int, default=int(os.environ.get("DET_SIZE", "1280")))
    parser.add_argument("--det-thresh", type=float, default=float(os.environ.get("DET_THRESH", "0.35")))
    parser.add_argument(
        "--recognizer",
        default=os.environ.get("RECOGNIZER_PRESET", "fspf_finetune"),
        choices=RECOGNIZER_CHOICES,
    )
    parser.add_argument("--threshold", type=float, default=float(os.environ.get("MATCH_THRESHOLD", "0.70")))
    parser.add_argument("--match-margin", type=float, default=float(os.environ.get("MATCH_MARGIN", "0.08")))
    parser.add_argument("--detect-every-n-frames", type=int, default=int(os.environ.get("DETECT_EVERY_N_FRAMES", "2")),
                        help="Detect mỗi N frame; frame giữa tái dùng bbox cũ. Tăng để FPS cao hơn.")
    parser.add_argument("--pose-every-n-frames", type=int, default=int(os.environ.get("POSE_EVERY_N_FRAMES", "3")))
    parser.add_argument("--pose-min-face-size", type=int, default=int(os.environ.get("POSE_MIN_FACE_SIZE", "96")))
    parser.add_argument("--min-rec-face-size", type=int, default=int(os.environ.get("MIN_REC_FACE_SIZE", "48")))
    parser.add_argument("--identity-cache-frames", type=int, default=int(os.environ.get("IDENTITY_CACHE_FRAMES", "8")))
    parser.add_argument("--track-iou-threshold", type=float, default=float(os.environ.get("TRACK_IOU_THRESHOLD", "0.35")))
    parser.add_argument("--max-track-age", type=int, default=int(os.environ.get("MAX_TRACK_AGE", "20")))
    parser.add_argument("--record-path", default=str(OUTPUT_RECORD_PATH))
    parser.add_argument("--event-log-path", default=os.environ.get("ATTENDANCE_EVENT_LOG", "fspf_ada/data/attendance_events.csv"))
    parser.add_argument("--event-log-cooldown", type=float, default=float(os.environ.get("ATTENDANCE_LOG_COOLDOWN", "10")))
    parser.add_argument("--disable-event-log", action="store_true", default=os.environ.get("DISABLE_ATTENDANCE_LOG") == "1")
    parser.add_argument("--latency-metrics", action="store_true", default=os.environ.get("LATENCY_METRICS", "1") != "0")
    parser.add_argument("--disable-pose-filter", action="store_true", default=os.environ.get("DISABLE_POSE_FILTER") == "1")
    parser.add_argument("--debug-overlay", action="store_true", default=os.environ.get("DEBUG_OVERLAY", "1") != "0")
    parser.add_argument("--reconnect-delay", type=float, default=float(os.environ.get("RECONNECT_DELAY", "1.0")))
    parser.add_argument("--threaded-capture", action="store_true", default=os.environ.get("THREADED_CAPTURE") == "1",
                        help="Đọc frame ở thread riêng, drop frame cũ khi inference chậm.")
    return parser.parse_args()


def _config_from_args(args):
    return AttendanceConfig(
        det_size=args.det_size,
        det_thresh=args.det_thresh,
        recognizer=args.recognizer,
        threshold=args.threshold,
        match_margin=args.match_margin,
        detect_every_n_frames=args.detect_every_n_frames,
        pose_every_n_frames=args.pose_every_n_frames,
        pose_min_face_size=args.pose_min_face_size,
        min_rec_face_size=args.min_rec_face_size,
        disable_pose_filter=args.disable_pose_filter,
        debug_overlay=args.debug_overlay,
        camera_id=args.camera_id,
        event_log_path=args.event_log_path,
        event_log_cooldown=args.event_log_cooldown,
        event_log_enabled=not args.disable_event_log,
        latency_metrics=args.latency_metrics,
        identity_cache_frames=args.identity_cache_frames,
        track_iou_threshold=args.track_iou_threshold,
        max_track_age=args.max_track_age,
    )


def main():
    args = parse_args()
    print("Đang tải các models lên GPU...")
    pipeline = AttendancePipeline(_config_from_args(args))

    source = VideoSource.from_env_or_args(
        camera_index=args.camera_index,
        rtsp_url=args.rtsp_url,
        reconnect_delay=args.reconnect_delay,
    )
    if args.threaded_capture:
        from src.threaded_capture import ThreadedVideoSource

        source = ThreadedVideoSource(source)
        print("Threaded capture: bật (drop frame cũ).")
    if not source.open():
        print("Không mở được camera. Hãy kiểm tra thiết bị hoặc dùng URL RTSP.")
        return
    print(f"Hệ thống điểm danh đã sẵn sàng! Source={source.source_label}")

    is_recording = False
    video_writer = None
    fps = int(source.get(cv2.CAP_PROP_FPS)) or 25

    display_enabled = bool(os.environ.get("DISPLAY"))
    fps_display = 0.0
    fps_frame_count = 0
    fps_last_time = time.perf_counter()

    try:
        while True:
            with pipeline.stats.stage("capture"):
                ret, frame = source.read()
            if not ret:
                continue

            frame, _ = pipeline.process(frame, draw=True)

            fps_frame_count += 1
            now = time.perf_counter()
            elapsed = now - fps_last_time
            if elapsed >= 0.5:
                fps_display = fps_frame_count / elapsed
                fps_frame_count = 0
                fps_last_time = now

            cv2.putText(
                frame,
                "Press 'Q' to Quit | 'R' to Record",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps_display:.1f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            if is_recording:
                if video_writer is None:
                    frame_height, frame_width = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(
                        args.record_path, fourcc, fps, (frame_width, frame_height)
                    )
                    print(f"Đã bắt đầu ghi hình vào file '{args.record_path}'")
                video_writer.write(frame)
                cv2.circle(frame, (frame_width - 70, 25), 8, (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    "REC",
                    (frame_width - 55, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            if display_enabled:
                cv2.imshow("He Thong Diem Danh", frame)

            key = cv2.waitKey(1) & 0xFF if display_enabled else None
            if key == ord("q"):
                break
            if key == ord("r"):
                is_recording = not is_recording
                if not is_recording and video_writer is not None:
                    video_writer.release()
                    video_writer = None
                    print(f"Đã dừng và lưu file ghi hình '{args.record_path}'")
    except KeyboardInterrupt:
        print("\nĐã nhận Ctrl-C, đang giải phóng camera...")
    finally:
        source.release()
        if video_writer is not None:
            video_writer.release()
        if display_enabled:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
