"""Aesthetic overlay helper for drawing detections and quality metadata."""

import cv2

COLORS = {
    "too_small": (120, 120, 120),  # Grey
    "pose_rejected": (0, 165, 255),  # Orange
    "Unknown": (0, 0, 255),  # Red
    "distance": (0, 0, 255),  # Red
    "margin": (0, 128, 255),  # Orange-red
    "accepted": (0, 200, 0),  # Green
    "default": (0, 255, 0),  # Green
}


def color_for(key):
    """Get color for specific decision or state."""
    if key in COLORS:
        return COLORS[key]
    if key and key != "Unknown":
        return COLORS["accepted"]
    return COLORS["default"]


def draw_face(frame, bbox, result, pose=None, debug=True, det_score=0.0):
    """Draw bounding box, label, and pose information on the frame."""
    x1, y1, x2, y2 = map(int, bbox[:4])

    person_id = result.get("person_id", "Unknown")
    accepted = result.get("accepted", False)
    dist = result.get("distance", float("inf"))
    margin = result.get("margin", 0.0)
    reject_reason = result.get("reject_reason", "")

    # Pick color
    if not accepted:
        color = color_for(
            reject_reason if reject_reason in COLORS else "Unknown"
        )
    else:
        color = color_for(person_id)

    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Prepare labels
    if accepted:
        label = f"{person_id} (d={dist:.2f}, m={margin:.2f})"
    else:
        label = f"Unknown (d={dist:.2f}, m={margin:.2f})"

    # Draw label background
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y_label_top = max(y1, label_size[1] + 10)
    cv2.rectangle(
        frame,
        (x1, y_label_top - label_size[1] - 5),
        (x1 + label_size[0], y_label_top),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1, y_label_top - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # Debug pose and detection score
    if debug:
        debug_lines = []
        if det_score > 0.0:
            debug_lines.append(f"det: {det_score:.2f}")
        if pose is not None:
            yaw, pitch, roll = pose
            debug_lines.append(f"Y:{yaw:.0f} P:{pitch:.0f} R:{roll:.0f}")

        y_offset = y2 + 15
        for line in debug_lines:
            cv2.putText(
                frame,
                line,
                (x1, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            y_offset += 15
