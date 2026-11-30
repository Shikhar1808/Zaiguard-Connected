"""
postproc/annotate.py

Lightweight frame annotation shared by evidence snapshots and dashboard
thumbnails (the OpenCV preview window draws its own richer HUD).
"""

from __future__ import annotations

import cv2
import numpy as np

from core.packets import TrackPacket

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_COLORS = {"person": (50, 205, 50), "dog": (0, 165, 255)}
_ALERT = (30, 30, 220)


def annotate(packet: TrackPacket, restricted: bool = False, label: str = "") -> np.ndarray:
    """Copy of the frame with track boxes, ids and a small header."""
    frame = packet.frame.copy()
    for t in packet.tracks:
        color = _ALERT if (restricted and t.class_label == "person") else _COLORS.get(t.class_label, (200, 200, 200))
        x1, y1, x2, y2 = t.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"#{t.track_id} {t.class_label} {t.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, _FONT, 0.45, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, max(th, y1 - 4)), _FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if label:
        cv2.putText(frame, label, (8, 20), _FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (8, 20), _FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
