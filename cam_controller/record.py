#!/usr/bin/env python3
import cv2
import threading
import time
import signal
import sys
import os
from pathlib import Path
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
WQUATNET_DIR = REPO_DIR / "wquatnet_ada"
if str(WQUATNET_DIR) not in sys.path:
    sys.path.insert(0, str(WQUATNET_DIR))

from src.camera_config import camera_list_from_env

# Cờ để dừng thread
running = True

# Dictionary chứa các frame mới nhất để hiển thị ở luồng chính
latest_frames = {}

def signal_handler(sig, frame):
    global running
    print("\n[INFO] Đang dừng quay video và tắt giao diện... (Ctrl+C)")
    running = False

signal.signal(signal.SIGINT, signal_handler)

def record_camera(camera_name, rtsp_url, output_filename, target_width=1920, target_height=1080):
    global running, latest_frames
    print(f"[INFO] Bắt đầu kết nối {camera_name} tại {rtsp_url}")
    
    # GStreamer pipeline for H265 decoding using NVIDIA GPU (nvh265dec)
    gst_pipeline = (
        f"rtspsrc location={rtsp_url} latency=100 ! "
        "rtph265depay ! "
        "h265parse ! "
        "nvh265dec ! "
        "videoconvert ! "
        "videoscale ! "
        f"video/x-raw,width={target_width},height={target_height},format=BGR ! "
        "appsink drop=true sync=false"
    )
    
    print(f"[{camera_name}] GStreamer pipeline: {gst_pipeline}")
    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
    
    if not cap.isOpened():
        print(f"[ERROR] Không thể kết nối tới {camera_name}")
        return

    # Lấy thông số frame rate thực tế (hoặc set mặc định)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps != fps: # Check for 0 or NaN
        fps = 25.0
        
    print(f"[INFO] {camera_name} kết nối thành công. FPS: {fps}")

    # Khởi tạo VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_filename, fourcc, fps, (target_width, target_height))

    frame_count = 0
    start_time = time.time()

    while running:
        ret, frame = cap.read()
        if not ret:
            print(f"[WARNING] {camera_name}: Mất kết nối hoặc không nhận được frame, thử lại...")
            time.sleep(1)
            # Thử mở lại kết nối nếu cần thiết
            cap.release()
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            continue

        # Ghi frame (frame đã được resize qua GStreamer)
        out.write(frame)
        
        # Cập nhật frame mới nhất để hiển thị (resize nhỏ lại để hiển thị không bị tràn màn hình)
        display_frame = cv2.resize(frame, (960, 540))
        latest_frames[camera_name] = display_frame
        
        frame_count += 1
        if frame_count % 100 == 0:
            elapsed = time.time() - start_time
            print(f"[{camera_name}] Đã ghi {frame_count} frames ({elapsed:.1f}s)")

    # Giải phóng resource
    cap.release()
    out.release()
    print(f"[INFO] Đã lưu {output_filename} cho {camera_name}.")

def main():
    global running, latest_frames
    
    # Thư mục lưu video
    output_dir = Path(__file__).parent.parent / "data/recordings"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    cameras = []
    for idx, cam in enumerate(camera_list_from_env(), start=1):
        cameras.append(
            {
                "name": cam["name"],
                "url": cam["url"],
                "output": str(output_dir / f"cam{idx}_{timestamp}.mp4"),
            }
        )
    if not cameras:
        print("[ERROR] Chưa cấu hình camera. Hãy set RTSP_URL hoặc CAMERA_RTSP_URLS.")
        return
    
    threads = []
    
    print("==================================================")
    print("Chương trình quay video từ 2 Camera (1920x1080) với GPU Decode")
    print(f"Thư mục lưu: {output_dir}")
    print("Nhấn 'q' trên cửa sổ video hoặc Ctrl+C ở terminal để dừng")
    print("==================================================")
    
    # Khởi chạy các thread
    for cam in cameras:
        latest_frames[cam["name"]] = np.zeros((540, 960, 3), dtype=np.uint8) # Frame rỗng mặc định
        t = threading.Thread(
            target=record_camera, 
            args=(cam["name"], cam["url"], cam["output"])
        )
        t.start()
        threads.append(t)
        
    # Vòng lặp chính để hiển thị UI
    while running:
        frames = []
        for cam in cameras:
            name = cam["name"]
            if name in latest_frames and latest_frames[name] is not None:
                # Đưa tên camera lên frame
                frame = latest_frames[name].copy()
                cv2.putText(frame, name, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                frames.append(frame)
        
        if frames:
            # Ghép 2 camera lại cạnh nhau
            if len(frames) == 2:
                combined = np.hstack((frames[0], frames[1]))
            else:
                combined = frames[0]
            
            cv2.imshow("Multi-Camera Recording", combined)
            
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27: # 'q' hoặc ESC
            print("\n[INFO] Nhấn phím 'q' - Đang dừng chương trình...")
            running = False
            break

    # Đóng tất cả cửa sổ
    cv2.destroyAllWindows()
    
    # Chờ các thread hoàn thành
    for t in threads:
        t.join()
        
    print("[INFO] Chương trình kết thúc hoàn toàn.")

if __name__ == "__main__":
    main()
