"""Unit tests for overlay functions."""

import numpy as np
from src.overlay import color_for, draw_face


def test_color_for():
    assert color_for("too_small") == (120, 120, 120)
    assert color_for("pose_rejected") == (0, 165, 255)
    assert color_for("Unknown") == (0, 0, 255)
    assert color_for("some_student_id") == (0, 200, 0)  # Accepted student
    assert color_for(None) == (0, 255, 0)


def test_draw_face():
    # Make a dummy black image
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    bbox = [50, 50, 150, 150]
    result = {
        "person_id": "student_123",
        "accepted": True,
        "distance": 0.35,
        "margin": 0.15,
        "reject_reason": "",
    }
    pose = (5.0, -10.0, 2.0)

    # Calling draw_face should run without raising exceptions
    draw_face(
        frame=frame,
        bbox=bbox,
        result=result,
        pose=pose,
        debug=True,
        det_score=0.95,
    )
    # Check that frame is no longer completely empty
    assert np.any(frame > 0)
