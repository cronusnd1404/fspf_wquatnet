"""Unit tests for ThreadedVideoSource."""

import time
from unittest import mock
from src.threaded_capture import ThreadedVideoSource


class DummySource:
    def __init__(self):
        self.opened = False
        self.released = False
        self.source_label = "dummy"

    def open(self):
        self.opened = True
        return True

    def read(self):
        # Return a dummy frame
        return True, "frame"

    def get(self, prop):
        return 42

    def is_opened(self):
        return self.opened and not self.released

    def release(self):
        self.released = True


def test_threaded_video_source():
    source = DummySource()
    threaded = ThreadedVideoSource(source)

    # Open threaded source
    assert threaded.open() is True
    assert threaded.is_opened() is True

    # Allow thread to read a frame
    time.sleep(0.1)

    # Read frame
    ret, frame = threaded.read()
    assert ret is True
    assert frame == "frame"

    # Check prop get
    assert threaded.get(0) == 42

    # Release
    threaded.release()
    assert threaded.is_opened() is False
