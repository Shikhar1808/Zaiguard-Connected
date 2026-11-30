"""
classifiers/violence_features.py

Verbatim port of features.py from https://github.com/aasthac26/violence-detection
(the 10-dim per-frame features the violence GRU was trained on). Do not "improve"
this file: any change shifts the inputs away from what the model learned.

Converts raw YOLO-pose keypoints (per person, per frame) into the same
10-dimensional interaction/motion feature vector used during training.

Feature vector (in order):
    0. num_people            — how many people currently tracked
    1. close_pair_count      — how many person-pairs are within PROXIMITY_THRESH
    2. min_dist               — closest pair distance (normalised by height)
    3. mean_torso_v           — average torso (whole-body) velocity
    4. mean_limb_v            — average limb (wrist/elbow) velocity
    5. max_limb_v             — largest limb velocity across all people
    6. max_limb_torso_gap     — biggest "limbs moving faster than torso" signal
                                 (a punch/push signature)
    7. max_closing_vel        — fastest any pair is closing distance
    8. mean_closing_vel       — average closing velocity across close pairs
    9. max_asymmetry          — biggest gap between two people's motion
                                 (attacker moving a lot, victim relatively still)

"""

from __future__ import annotations

import numpy as np

# ── COCO-17 keypoint indices ────────────────────────────────────────────────
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

PROXIMITY_THRESH = 2.0   # multiples of person height — prunes bystanders
CONF_THRESH = 0.3        # ignore low-confidence keypoints

NUM_FEATURES = 10


def _get_valid_point(kp: np.ndarray, idx: int):
    if kp[idx, 2] > CONF_THRESH:
        return kp[idx, :2]
    return None


def _get_centroid(kp: np.ndarray):
    valid = kp[kp[:, 2] > CONF_THRESH]
    if len(valid) == 0:
        return None
    return valid[:, :2].mean(axis=0)


def _get_height(kp: np.ndarray):
    valid = kp[kp[:, 2] > CONF_THRESH]
    if len(valid) < 2:
        return None
    y = valid[:, 1]
    return max(y.max() - y.min(), 1e-3)


def _get_torso_center(kp: np.ndarray):
    pts = [p for idx in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
           if (p := _get_valid_point(kp, idx)) is not None]
    return np.mean(pts, axis=0) if pts else None


def _get_limb_center(kp: np.ndarray):
    pts = [p for idx in (L_ELBOW, R_ELBOW, L_WRIST, R_WRIST)
           if (p := _get_valid_point(kp, idx)) is not None]
    return np.mean(pts, axis=0) if pts else None


def _extract_person_state(kp: np.ndarray) -> dict:
    return {
        "centroid": _get_centroid(kp),
        "height": _get_height(kp),
        "torso": _get_torso_center(kp),
        "limb": _get_limb_center(kp),
    }


def extract_frame_features(frame_dict: dict[int, np.ndarray], prev_states: dict[int, dict]):
    """
    Given this frame's {track_id: keypoints[17,3]} and the previous frame's
    per-person state, return (10-dim feature vector, this frame's state).
    Feed the returned state back in as prev_states on the next call.
    """
    curr_states = {pid: _extract_person_state(kp) for pid, kp in frame_dict.items()}

    valid_ids = [pid for pid, s in curr_states.items()
                 if s["centroid"] is not None and s["height"] is not None]
    num_people = len(valid_ids)

    limb_velocities, torso_velocities, limb_torso_gap = [], [], []

    for pid in valid_ids:
        curr = curr_states[pid]
        h = curr["height"]
        prev = prev_states.get(pid)
        if prev is None or prev.get("centroid") is None:
            continue

        torso_v = 0.0
        if curr["torso"] is not None and prev.get("torso") is not None:
            torso_v = np.linalg.norm(curr["torso"] - prev["torso"]) / h
            torso_velocities.append(torso_v)

        limb_v = 0.0
        if curr["limb"] is not None and prev.get("limb") is not None:
            limb_v = np.linalg.norm(curr["limb"] - prev["limb"]) / h
            limb_velocities.append(limb_v)

        if curr["limb"] is not None and prev.get("limb") is not None \
                and curr["torso"] is not None and prev.get("torso") is not None:
            limb_torso_gap.append(max(0.0, limb_v - torso_v))

    mean_limb_v = float(np.mean(limb_velocities)) if limb_velocities else 0.0
    max_limb_v = float(np.max(limb_velocities)) if limb_velocities else 0.0
    mean_torso_v = float(np.mean(torso_velocities)) if torso_velocities else 0.0
    max_limb_torso_gap = float(np.max(limb_torso_gap)) if limb_torso_gap else 0.0

    centroids = {pid: curr_states[pid]["centroid"] for pid in valid_ids}
    heights = {pid: curr_states[pid]["height"] for pid in valid_ids}

    close_pair_count = 0
    min_dist = PROXIMITY_THRESH
    closing_velocities, asymmetry_scores = [], []

    for i in range(len(valid_ids)):
        for j in range(i + 1, len(valid_ids)):
            id_i, id_j = valid_ids[i], valid_ids[j]
            avg_h = (heights[id_i] + heights[id_j]) / 2
            dist = float(np.linalg.norm(centroids[id_i] - centroids[id_j]) / avg_h)

            if dist >= PROXIMITY_THRESH:
                continue

            close_pair_count += 1
            min_dist = min(min_dist, dist)

            prev_i, prev_j = prev_states.get(id_i), prev_states.get(id_j)
            if prev_i and prev_j and prev_i.get("centroid") is not None and prev_j.get("centroid") is not None:
                prev_dist = float(np.linalg.norm(prev_i["centroid"] - prev_j["centroid"]) / avg_h)
                closing_velocities.append(prev_dist - dist)

            v_i = v_j = None
            if prev_i and prev_i.get("centroid") is not None:
                v_i = float(np.linalg.norm(centroids[id_i] - prev_i["centroid"]) / heights[id_i])
            if prev_j and prev_j.get("centroid") is not None:
                v_j = float(np.linalg.norm(centroids[id_j] - prev_j["centroid"]) / heights[id_j])
            if v_i is not None and v_j is not None:
                asymmetry_scores.append(abs(v_i - v_j))

    max_closing_vel = float(np.max(closing_velocities)) if closing_velocities else 0.0
    mean_closing_vel = float(np.mean(closing_velocities)) if closing_velocities else 0.0
    max_asymmetry = float(np.max(asymmetry_scores)) if asymmetry_scores else 0.0

    feature_vec = np.array([
        num_people, close_pair_count, min_dist,
        mean_torso_v, mean_limb_v, max_limb_v, max_limb_torso_gap,
        max_closing_vel, mean_closing_vel, max_asymmetry,
    ], dtype=np.float32)

    return feature_vec, curr_states