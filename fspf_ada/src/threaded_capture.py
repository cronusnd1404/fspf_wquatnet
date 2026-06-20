"""Producer/consumer capture: đọc frame ở thread riêng, luôn giữ frame mới nhất.

Khi inference chậm hơn camera, thread đọc vẫn chạy và DROP frame cũ -> consumer luôn
lấy frame mới nhất, latency live không dồn vô hạn. Bọc quanh bất kỳ source nào có
giao diện `open()/read()/release()/get()/is_opened()` (vd `VideoSource`).
"""

from __future__ import annotations

import threading


class ThreadedVideoSource:
    def __init__(self, source, *, drop_old: bool = True):
        self.source = source
        self.drop_old = drop_old
        self._lock = threading.Lock()
        self._latest = None          # (ret, frame) mới nhất
        self._frame_id = 0           # tăng mỗi frame mới
        self._last_consumed_id = -1
        self._stop = threading.Event()
        self._thread = None
        self.source_label = getattr(source, "source_label", "threaded")

    # ----------------------------------------------------------------- control
    def open(self) -> bool:
        if not self.source.open():
            return False
        self.source_label = getattr(self.source, "source_label", "threaded")
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    def _reader(self):
        while not self._stop.is_set():
            ret, frame = self.source.read()
            with self._lock:
                self._latest = (ret, frame)
                self._frame_id += 1
            if not ret:
                # source.read() đã tự reconnect; tránh busy-loop khi hỏng hẳn.
                if self._stop.wait(0.05):
                    break

    def read(self):
        """Trả frame mới nhất. Nếu drop_old, bỏ qua frame đã tiêu thụ rồi."""
        with self._lock:
            latest = self._latest
            frame_id = self._frame_id
        if latest is None:
            return False, None
        if self.drop_old and frame_id == self._last_consumed_id:
            # Chưa có frame mới kể từ lần đọc trước.
            return latest
        self._last_consumed_id = frame_id
        return latest

    def get(self, prop):
        return self.source.get(prop)

    def is_opened(self) -> bool:
        return self.source.is_opened()

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.source.release()
