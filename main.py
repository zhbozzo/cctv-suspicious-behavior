from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from alerting import AlertDispatcher
from clip_buffer import ClipBuffer
from geometry import (
    average_motion,
    bbox_centroid,
    bbox_iou,
    bbox_to_polyline_distance,
    crossing_direction,
    load_polygon,
    point_side_of_line,
    point_to_segment_distance,
    sign,
    point_in_polygon,
    to_point,
)


PERSON_CLASS = "person"
VEHICLE_CLASSES = {"car", "truck"}


@dataclass
class TrackState:
    class_name: str
    zone_points: Deque[Tuple[float, float]]
    zone_enter_time: Optional[float] = None
    loiter_alerted: bool = False
    vehicle_alerted: bool = False
    last_centroid: Optional[Tuple[float, float]] = None
    last_cross_time: float = -1e9
    last_seen_frame: int = 0
    crouch_start_time: Optional[float] = None
    last_crouch_alert_time: float = -1e9
    last_look_alert_time: float = -1e9
    last_aggressive_alert_time: float = -1e9
    head_turn_history: Deque[Tuple[float, float]] = field(default_factory=deque)
    wrist_speed_history: Deque[Tuple[float, float]] = field(default_factory=deque)
    last_left_wrist: Optional[Tuple[float, float]] = None
    last_right_wrist: Optional[Tuple[float, float]] = None
    last_pose_time: Optional[float] = None
    last_bbox: Optional[Tuple[float, float, float, float]] = None
    last_score: float = 0.0
    person_uid: Optional[int] = None
    clothing_tag: str = ""
    appearance_signature: Optional[np.ndarray] = None
    fence_near_start_time: Optional[float] = None
    last_fence_proximity_alert_time: float = -1e9
    last_fence_impact_alert_time: float = -1e9
    fence_impact_hits: Deque[float] = field(default_factory=deque)
    last_property_cross_time: float = -1e9
    last_fence_line_cross_time: float = -1e9
    seen_count: int = 0
    property_inside_state: Optional[bool] = None
    property_inward_fired: bool = False


@dataclass
class PoseDetection:
    box: Tuple[float, float, float, float]
    score: float
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray


@dataclass
class GateOpenState:
    baseline_float: Optional[np.ndarray] = None
    baseline_frames_seen: int = 0
    open_start_time: Optional[float] = None
    alerted: bool = False
    last_alert_time: float = -1e9
    last_diff: float = 0.0
    is_open: bool = False


@dataclass
class FenceMotionState:
    baseline_float: Optional[np.ndarray] = None
    active_start_time: Optional[float] = None
    last_alert_time: float = -1e9
    last_motion_ratio: float = 0.0
    last_motion_area: float = 0.0
    prev_global_mean: Optional[float] = None


class EventStore:
    def __init__(self, events_dir: Path) -> None:
        self.events_dir = events_dir
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.events_dir / "events.csv"
        self.fieldnames = [
            "event_id",
            "timestamp",
            "event_type",
            "track_id",
            "class_name",
            "score",
            "source",
            "human_summary",
            "snapshot_path",
            "clip_path",
            "details",
        ]
        self._ensure_csv_header()

    def _ensure_csv_header(self) -> None:
        if self.csv_path.exists():
            return
        with self.csv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=self.fieldnames)
            writer.writeheader()

    def write_event(self, event: Dict[str, Any]) -> None:
        json_path = self.events_dir / f"{event['event_id']}.json"
        with json_path.open("w", encoding="utf-8") as fp:
            json.dump(event, fp, ensure_ascii=False, indent=2)

        row = {k: event.get(k, "") for k in self.fieldnames}
        row["details"] = json.dumps(event.get("details", {}), ensure_ascii=False)
        with self.csv_path.open("a", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=self.fieldnames)
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MVP CCTV intrusion/suspicious behavior detection"
    )
    parser.add_argument("--source", required=True, help="Video source, ex: video.mp4")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to YAML config file"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show live preview with overlays (press q to quit).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Process at most N frames (0 = all frames). Useful for quick tests.",
    )
    parser.add_argument(
        "--display-fps",
        type=float,
        default=0.0,
        help="Preview FPS for --show (0 = source FPS).",
    )
    parser.add_argument(
        "--disable-pose",
        action="store_true",
        help="Disable pose rules regardless of config (useful for faster realtime preview).",
    )
    parser.add_argument(
        "--realtime-lock",
        action="store_true",
        help=(
            "Enable realtime lock for local files (can skip frames to keep wall-clock speed). "
            "Disabled by default."
        ),
    )
    parser.add_argument(
        "--no-realtime-lock",
        action="store_true",
        help="Force-disable realtime lock for local files.",
    )
    return parser.parse_args()


def resolve_config_path(config_arg: str) -> Path:
    raw = Path(config_arg).expanduser()
    if raw.is_absolute():
        return raw

    cwd_candidate = (Path.cwd() / raw).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    script_candidate = (Path(__file__).resolve().parent / raw).resolve()
    return script_candidate


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_camera_profile(
    config: Dict[str, Any], source: str
) -> Tuple[Dict[str, Any], Optional[str]]:
    profiles = config.get("camera_profiles", [])
    if not isinstance(profiles, list) or not profiles:
        return config, None

    source_l = str(source).lower()
    source_name_l = Path(source).name.lower()
    merged_cfg = copy.deepcopy(config)

    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        tokens_raw = profile.get("source_contains", [])
        if isinstance(tokens_raw, str):
            tokens = [tokens_raw]
        elif isinstance(tokens_raw, list):
            tokens = [str(v) for v in tokens_raw]
        else:
            tokens = []
        tokens = [t.lower() for t in tokens if t]
        if not tokens:
            continue
        if not any(t in source_l or t in source_name_l for t in tokens):
            continue

        overrides = profile.get("overrides", {})
        if not isinstance(overrides, dict):
            continue
        merged_cfg = deep_merge_dicts(merged_cfg, overrides)
        return merged_cfg, str(profile.get("name", "unnamed"))

    return merged_cfg, None


def crossing_direction_with_margin(
    prev_point: Tuple[float, float],
    current_point: Tuple[float, float],
    line_p1: Tuple[float, float],
    line_p2: Tuple[float, float],
    inside_reference_point: Tuple[float, float],
    min_cross_distance_px: float = 0.0,
) -> Optional[str]:
    direction = crossing_direction(
        prev_point=prev_point,
        current_point=current_point,
        line_p1=line_p1,
        line_p2=line_p2,
        inside_reference_point=inside_reference_point,
    )
    if direction is None:
        return None
    if min_cross_distance_px <= 0.0:
        return direction

    prev_d = point_to_segment_distance(prev_point, line_p1, line_p2)
    curr_d = point_to_segment_distance(current_point, line_p1, line_p2)
    if prev_d < min_cross_distance_px or curr_d < min_cross_distance_px:
        return None
    return direction


def parse_hhmm(value: str) -> dt_time:
    return datetime.strptime(value, "%H:%M").time()


def is_alert_time(now_dt: datetime, night_cfg: Dict[str, Any]) -> bool:
    if not night_cfg.get("enabled", True):
        return True

    start = parse_hhmm(night_cfg["start"])
    end = parse_hhmm(night_cfg["end"])
    now_time = now_dt.time()

    if start <= end:
        return start <= now_time <= end
    return now_time >= start or now_time <= end


def resolve_path_from_base(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def ensure_output_dirs(path_cfg: Dict[str, str], base_dir: Path) -> Dict[str, Path]:
    events_dir = resolve_path_from_base(path_cfg["events_dir"], base_dir)
    clips_dir = resolve_path_from_base(path_cfg["clips_dir"], base_dir)
    snapshots_dir = resolve_path_from_base(path_cfg["snapshots_dir"], base_dir)

    events_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    return {
        "events": events_dir,
        "clips": clips_dir,
        "snapshots": snapshots_dir,
    }


def candidate_video_files(directory: Path, limit: int = 8) -> List[Path]:
    if not directory.exists() or not directory.is_dir():
        return []

    exts = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def ensure_tracker_dependencies(tracker_name: str) -> None:
    lower = tracker_name.lower()
    needs_lap = "bytetrack" in lower or "botsort" in lower
    if not needs_lap:
        return
    if importlib.util.find_spec("lap") is not None:
        return
    if importlib.util.find_spec("lapx") is not None:
        return

    raise RuntimeError(
        "Falta dependencia de tracking ('lap'). Instala con: "
        "python3 -m pip install lapx"
    )


def build_track_kwargs(
    model_cfg: Dict[str, Any],
    tracker_name: str,
    target_class_ids: List[int],
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "persist": True,
        "tracker": tracker_name,
        "conf": float(model_cfg.get("conf", 0.35)),
        "iou": float(model_cfg.get("iou", 0.45)),
        "classes": target_class_ids,
        "verbose": False,
    }
    for key in ("imgsz", "max_det", "vid_stride", "device", "half", "agnostic_nms"):
        if key in model_cfg and model_cfg[key] not in (None, ""):
            kwargs[key] = model_cfg[key]
    return kwargs


def build_pose_predict_kwargs(pose_cfg: Dict[str, Any]) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "conf": float(pose_cfg.get("conf", 0.25)),
        "iou": float(pose_cfg.get("iou", 0.45)),
        "classes": [0],  # person
        "verbose": False,
    }
    for key in ("imgsz", "max_det", "vid_stride", "device", "half", "agnostic_nms"):
        if key in pose_cfg and pose_cfg[key] not in (None, ""):
            kwargs[key] = pose_cfg[key]
    return kwargs


def build_weapon_predict_kwargs(weapon_cfg: Dict[str, Any]) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "conf": float(weapon_cfg.get("conf", 0.25)),
        "iou": float(weapon_cfg.get("iou", 0.45)),
        "verbose": False,
    }
    for key in ("imgsz", "max_det", "vid_stride", "device", "half", "agnostic_nms"):
        if key in weapon_cfg and weapon_cfg[key] not in (None, ""):
            kwargs[key] = weapon_cfg[key]
    return kwargs


def extract_pose_detections(pose_result: Any) -> List[PoseDetection]:
    boxes = pose_result.boxes
    keypoints = pose_result.keypoints
    if boxes is None or keypoints is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    kpt_xy = keypoints.xy.cpu().numpy()

    # Some Ultralytics versions may not expose keypoint confidences.
    if getattr(keypoints, "conf", None) is None:
        kpt_conf = np.ones((kpt_xy.shape[0], kpt_xy.shape[1]), dtype=np.float32)
    else:
        kpt_conf = keypoints.conf.cpu().numpy()

    detections: List[PoseDetection] = []
    for i in range(len(xyxy)):
        detections.append(
            PoseDetection(
                box=tuple(float(v) for v in xyxy[i]),
                score=float(confs[i]),
                keypoints_xy=kpt_xy[i],
                keypoints_conf=kpt_conf[i],
            )
        )
    return detections


def match_pose_to_track_ids(
    xyxy_list: List[List[float]],
    track_ids: List[int],
    class_ids: List[int],
    model: YOLO,
    pose_detections: List[PoseDetection],
    min_iou: float,
) -> Dict[int, PoseDetection]:
    if not pose_detections:
        return {}

    assigned: Dict[int, PoseDetection] = {}
    used_pose_indices: set[int] = set()

    for box, track_id, cls_id in zip(xyxy_list, track_ids, class_ids):
        class_name = class_name_from_id(model, int(cls_id))
        if class_name != PERSON_CLASS:
            continue

        det_box = tuple(float(v) for v in box)
        best_idx = -1
        best_iou = min_iou
        for pose_idx, pose_det in enumerate(pose_detections):
            if pose_idx in used_pose_indices:
                continue
            iou = bbox_iou(det_box, pose_det.box)
            if iou > best_iou:
                best_iou = iou
                best_idx = pose_idx

        if best_idx >= 0:
            used_pose_indices.add(best_idx)
            assigned[int(track_id)] = pose_detections[best_idx]

    return assigned


def _get_kpt(
    pose_det: PoseDetection,
    idx: int,
    min_conf: float,
) -> Optional[Tuple[float, float]]:
    if idx >= len(pose_det.keypoints_xy):
        return None
    if float(pose_det.keypoints_conf[idx]) < min_conf:
        return None
    x, y = pose_det.keypoints_xy[idx]
    if x <= 0 and y <= 0:
        return None
    return float(x), float(y)


def _midpoint(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
) -> Tuple[float, float]:
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def compute_crouch_ratio(
    pose_det: PoseDetection,
    kpt_min_conf: float,
) -> Optional[float]:
    left_shoulder = _get_kpt(pose_det, 5, kpt_min_conf)
    right_shoulder = _get_kpt(pose_det, 6, kpt_min_conf)
    left_hip = _get_kpt(pose_det, 11, kpt_min_conf)
    right_hip = _get_kpt(pose_det, 12, kpt_min_conf)
    left_knee = _get_kpt(pose_det, 13, kpt_min_conf)
    right_knee = _get_kpt(pose_det, 14, kpt_min_conf)

    if not all([left_shoulder, right_shoulder, left_hip, right_hip, left_knee, right_knee]):
        return None

    shoulder_mid = _midpoint(left_shoulder, right_shoulder)
    hip_mid = _midpoint(left_hip, right_hip)
    knee_mid = _midpoint(left_knee, right_knee)

    torso = max(1.0, hip_mid[1] - shoulder_mid[1])
    thigh = max(0.0, knee_mid[1] - hip_mid[1])
    return thigh / torso


def compute_head_turn(
    pose_det: PoseDetection,
    kpt_min_conf: float,
) -> Optional[float]:
    nose = _get_kpt(pose_det, 0, kpt_min_conf)
    left_shoulder = _get_kpt(pose_det, 5, kpt_min_conf)
    right_shoulder = _get_kpt(pose_det, 6, kpt_min_conf)
    if not all([nose, left_shoulder, right_shoulder]):
        return None

    shoulder_mid = _midpoint(left_shoulder, right_shoulder)
    shoulder_width = abs(right_shoulder[0] - left_shoulder[0])
    if shoulder_width < 1.0:
        return None
    return (nose[0] - shoulder_mid[0]) / shoulder_width


def count_sign_changes(values: List[float], min_abs_turn: float) -> int:
    filtered = [v for v in values if abs(v) >= min_abs_turn]
    if len(filtered) < 2:
        return 0

    changes = 0
    prev_sign = 1 if filtered[0] > 0 else -1
    for value in filtered[1:]:
        sign = 1 if value > 0 else -1
        if sign != prev_sign:
            changes += 1
            prev_sign = sign
    return changes


def apply_gamma(frame: np.ndarray, gamma: float) -> np.ndarray:
    gamma = max(0.05, float(gamma))
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(frame, table)


def apply_preprocessing(frame: np.ndarray, preproc_cfg: Dict[str, Any]) -> np.ndarray:
    if not preproc_cfg.get("enabled", False):
        return frame

    out = frame.copy()
    low_light_cfg = preproc_cfg.get("low_light", {})
    if low_light_cfg.get("enabled", False):
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clip_limit = float(low_light_cfg.get("clahe_clip", 2.0))
        tile_size = int(low_light_cfg.get("clahe_tile", 8))
        tile_size = max(2, tile_size)
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(tile_size, tile_size),
        )
        l_eq = clahe.apply(l_channel)
        out = cv2.cvtColor(
            cv2.merge([l_eq, a_channel, b_channel]),
            cv2.COLOR_LAB2BGR,
        )
        gamma = float(low_light_cfg.get("gamma", 1.4))
        out = apply_gamma(out, gamma)

    denoise_cfg = preproc_cfg.get("denoise", {})
    if denoise_cfg.get("enabled", False):
        diameter = int(denoise_cfg.get("diameter", 5))
        sigma_color = float(denoise_cfg.get("sigma_color", 40))
        sigma_space = float(denoise_cfg.get("sigma_space", 40))
        out = cv2.bilateralFilter(out, diameter, sigma_color, sigma_space)

    return out


def update_gate_open_state(
    frame: np.ndarray,
    elapsed_seconds: float,
    cfg: Dict[str, Any],
    state: GateOpenState,
) -> Tuple[bool, float]:
    roi = cfg["roi"]
    x1, y1, x2, y2 = [int(v) for v in roi]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return False, 0.0

    roi_frame = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
    blur_kernel = int(cfg.get("blur_kernel", 5))
    if blur_kernel >= 3 and blur_kernel % 2 == 1:
        gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)

    if state.baseline_float is None:
        state.baseline_float = gray.astype(np.float32)
        state.baseline_frames_seen = 1
        return False, 0.0

    baseline_frames = int(cfg.get("baseline_frames", 30))
    if state.baseline_frames_seen < baseline_frames:
        cv2.accumulateWeighted(gray, state.baseline_float, 1.0 / max(1, baseline_frames))
        state.baseline_frames_seen += 1
        return False, 0.0

    baseline_uint8 = cv2.convertScaleAbs(state.baseline_float)
    diff_value = float(cv2.absdiff(gray, baseline_uint8).mean())
    state.last_diff = diff_value

    diff_threshold = float(cfg.get("diff_threshold", 25.0))
    open_now = diff_value >= diff_threshold
    state.is_open = open_now

    if open_now:
        if state.open_start_time is None:
            state.open_start_time = elapsed_seconds
            state.alerted = False
    else:
        state.open_start_time = None
        state.alerted = False
        alpha = float(cfg.get("baseline_update_alpha", 0.02))
        if alpha > 0:
            cv2.accumulateWeighted(gray, state.baseline_float, alpha)

    open_duration = 0.0
    if state.open_start_time is not None:
        open_duration = elapsed_seconds - state.open_start_time
    return open_now, open_duration

def build_name_to_id(model: YOLO) -> Dict[str, int]:
    names = model.names
    if isinstance(names, dict):
        return {str(name): int(cls_id) for cls_id, name in names.items()}
    return {str(name): int(cls_id) for cls_id, name in enumerate(names)}


def class_name_from_id(model: YOLO, cls_id: int) -> str:
    names = model.names
    if isinstance(names, dict):
        return str(names[int(cls_id)])
    return str(names[int(cls_id)])


def resolve_target_class_ids(model: YOLO, target_names: List[str]) -> List[int]:
    name_to_id = build_name_to_id(model)
    ids: List[int] = []
    missing: List[str] = []
    for name in target_names:
        if name in name_to_id:
            ids.append(name_to_id[name])
        else:
            missing.append(name)
    if missing:
        print(f"[WARN] Clases no encontradas en el modelo: {missing}")
    return ids


def draw_scene(
    frame: Any,
    gate_polygon: List[Tuple[float, float]],
    line_cfg: Dict[str, Any],
    fence_segments: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    extra_lines: Optional[
        List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[int, int, int], int]]
    ] = None,
) -> None:
    poly = np.array([[int(x), int(y)] for x, y in gate_polygon], dtype=np.int32)
    cv2.polylines(frame, [poly], True, (0, 255, 255), 2)

    p1 = tuple(int(v) for v in line_cfg["p1"])
    p2 = tuple(int(v) for v in line_cfg["p2"])
    cv2.line(frame, p1, p2, (0, 0, 255), 2)

    if fence_segments:
        for seg_p1, seg_p2 in fence_segments:
            fp1 = (int(seg_p1[0]), int(seg_p1[1]))
            fp2 = (int(seg_p2[0]), int(seg_p2[1]))
            cv2.line(frame, fp1, fp2, (0, 165, 255), 2)

    if extra_lines:
        for p1_raw, p2_raw, color, thickness in extra_lines:
            p1_extra = (int(p1_raw[0]), int(p1_raw[1]))
            p2_extra = (int(p2_raw[0]), int(p2_raw[1]))
            cv2.line(frame, p1_extra, p2_extra, color, max(1, int(thickness)))


def draw_detection(
    frame: Any,
    xyxy: List[float],
    track_id: int,
    class_name: str,
    score: float,
    inside_gate: bool,
) -> None:
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    color = (0, 200, 0) if inside_gate else (255, 180, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{class_name} #{track_id} {score:.2f}"
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_tracking_hold(
    frame: Any,
    xyxy: Tuple[float, float, float, float],
    track_id: int,
    class_name: str,
    score: float,
    missing_frames: int,
) -> None:
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    color = (150, 150, 150)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    label = f"{class_name} #{track_id} {score:.2f} hold:{missing_frames}"
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def passes_shape_filter(
    class_name: str,
    xyxy: List[float],
    frame_shape: Tuple[int, int],
    filter_cfg: Dict[str, Any],
) -> bool:
    if not filter_cfg.get("enabled", False):
        return True

    default_cfg = filter_cfg.get("default", {})
    class_cfg = filter_cfg.get(class_name, {})

    def _threshold(key: str, fallback: float) -> float:
        if key in class_cfg:
            return float(class_cfg[key])
        if key in default_cfg:
            return float(default_cfg[key])
        return fallback

    x1, y1, x2, y2 = [float(v) for v in xyxy]
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    area = width * height
    aspect_ratio = width / max(1e-6, height)

    if width < _threshold("min_width", 0.0):
        return False
    if height < _threshold("min_height", 0.0):
        return False
    if area < _threshold("min_area", 0.0):
        return False

    max_area = _threshold("max_area", 0.0)
    if max_area > 0.0 and area > max_area:
        return False

    min_aspect = _threshold("min_aspect_ratio", 0.0)
    if min_aspect > 0.0 and aspect_ratio < min_aspect:
        return False

    max_aspect = _threshold("max_aspect_ratio", 0.0)
    if max_aspect > 0.0 and aspect_ratio > max_aspect:
        return False

    reject_border = bool(class_cfg.get("reject_if_touches_frame_border", False))
    if reject_border:
        margin = int(class_cfg.get("border_margin_px", 2))
        frame_h, frame_w = frame_shape
        if (
            x1 <= margin
            or y1 <= margin
            or x2 >= frame_w - margin
            or y2 >= frame_h - margin
        ):
            return False

    return True


def _clip_bbox_to_frame(
    xyxy: List[float],
    frame_shape: Tuple[int, int],
) -> Optional[Tuple[int, int, int, int]]:
    frame_h, frame_w = frame_shape
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(0, min(frame_w, x2))
    y2 = max(0, min(frame_h, y2))
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def extract_person_signature(
    frame: np.ndarray,
    xyxy: List[float],
) -> Optional[np.ndarray]:
    clipped = _clip_bbox_to_frame(xyxy, (frame.shape[0], frame.shape[1]))
    if clipped is None:
        return None
    x1, y1, x2, y2 = clipped
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    h = crop.shape[0]
    split = max(1, int(round(h * 0.45)))
    upper = crop[:split, :]
    lower = crop[split:, :]
    if lower.size == 0:
        lower = crop

    def _hist_signature(img: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        return vec

    signature = np.concatenate([_hist_signature(upper), _hist_signature(lower)])
    norm = float(np.linalg.norm(signature))
    if norm <= 1e-6:
        return None
    return (signature / norm).astype(np.float32)


def signature_similarity(sig_a: Optional[np.ndarray], sig_b: Optional[np.ndarray]) -> float:
    if sig_a is None or sig_b is None:
        return -1.0
    denom = float(np.linalg.norm(sig_a) * np.linalg.norm(sig_b))
    if denom <= 1e-9:
        return -1.0
    return float(np.dot(sig_a, sig_b) / denom)


def _color_name_from_bgr(avg_bgr: np.ndarray) -> str:
    b, g, r = [float(v) for v in avg_bgr]
    px = np.uint8([[[b, g, r]]])
    hsv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = float(hsv[0]), float(hsv[1]), float(hsv[2])

    if v < 45:
        return "negro"
    if s < 30:
        if v > 185:
            return "blanco"
        return "gris"
    if h < 8 or h >= 172:
        return "rojo"
    if h < 20:
        return "naranja"
    if h < 34:
        return "amarillo"
    if h < 78:
        return "verde"
    if h < 100:
        return "cian"
    if h < 132:
        return "azul"
    if h < 172:
        return "morado"
    return "otro"


def describe_person_clothing(
    frame: np.ndarray,
    xyxy: List[float],
) -> str:
    clipped = _clip_bbox_to_frame(xyxy, (frame.shape[0], frame.shape[1]))
    if clipped is None:
        return ""
    x1, y1, x2, y2 = clipped
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return ""

    h = crop.shape[0]
    split = max(1, int(round(h * 0.45)))
    upper = crop[:split, :]
    lower = crop[split:, :]
    if lower.size == 0:
        lower = crop

    top_color = _color_name_from_bgr(upper.reshape(-1, 3).mean(axis=0))
    bottom_color = _color_name_from_bgr(lower.reshape(-1, 3).mean(axis=0))
    return f"{top_color}/{bottom_color}"


def format_hhmmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def draw_timeline(
    frame: np.ndarray,
    frame_index: int,
    total_frames: int,
    fps: float,
    paused: bool,
) -> Optional[Tuple[int, int, int, int]]:
    if total_frames <= 0:
        return None

    h, w = frame.shape[:2]
    margin = 12
    bar_height = 10
    y2 = h - margin
    y1 = y2 - bar_height
    x1 = margin
    x2 = w - margin

    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 70), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)

    ratio = min(1.0, max(0.0, frame_index / max(1, total_frames - 1)))
    fill_x = int(round(x1 + ratio * (x2 - x1)))
    cv2.rectangle(frame, (x1, y1), (fill_x, y2), (40, 180, 255), -1)

    current_time_s = frame_index / max(1e-6, fps)
    total_time_s = total_frames / max(1e-6, fps)
    status = "PAUSA" if paused else "PLAY"
    text = f"{status}  {format_hhmmss(current_time_s)} / {format_hhmmss(total_time_s)}"
    cv2.putText(
        frame,
        text,
        (x1, max(18, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    return (x1, y1, x2, y2)


def draw_fast_button(
    frame: np.ndarray,
    fast_mode: bool,
) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    bw = 118
    bh = 30
    margin = 12
    x2 = w - margin
    x1 = x2 - bw
    y1 = margin
    y2 = y1 + bh

    bg = (0, 140, 255) if fast_mode else (80, 80, 80)
    border = (220, 220, 220)
    text = "FAST ON" if fast_mode else "FAST OFF"

    cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1)
    cv2.putText(
        frame,
        text,
        (x1 + 12, y1 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return (x1, y1, x2, y2)


def draw_pause_button(
    frame: np.ndarray,
    paused: bool,
    anchor_rect: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    bw = 118
    bh = 30
    margin = 12
    if anchor_rect is None:
        x2 = w - margin
        y1 = margin + 36
    else:
        _, _, ax2, ay2 = anchor_rect
        x2 = ax2
        y1 = ay2 + 8
    x1 = x2 - bw
    y2 = y1 + bh

    bg = (70, 120, 70) if paused else (70, 70, 70)
    border = (220, 220, 220)
    text = "PAUSED" if paused else "PAUSE"

    cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1)
    cv2.putText(
        frame,
        text,
        (x1 + 10, y1 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return (x1, y1, x2, y2)


def subject_label_es(subject_label: str) -> str:
    mapping = {
        "person": "persona",
        "dog": "perro",
        "bicycle": "bicicleta",
        "motorcycle": "moto",
        "car": "auto",
        "truck": "camion",
        "person_with_bicycle": "persona con bicicleta",
        "gate": "puerta",
        "weapon": "arma",
        "gun": "arma",
        "pistol": "pistola",
        "rifle": "rifle",
        "knife": "cuchillo",
    }
    return mapping.get(subject_label, subject_label)


def build_human_summary(
    event_type: str,
    class_name: str,
    details: Dict[str, Any],
) -> str:
    if event_type == "line_crossing":
        direction = str(details.get("direction", "inward")).lower()
        subject = subject_label_es(str(details.get("subject_label", class_name)))
        if direction == "inward":
            return f"entrando {subject}"
        if direction == "outward":
            return f"saliendo {subject}"
        return f"cruzando linea {subject}"

    if event_type == "loitering":
        return f"merodeo detectado ({subject_label_es(class_name)})"

    if event_type == "vehicle_stopped":
        return f"vehiculo detenido ({subject_label_es(class_name)})"

    if event_type == "gate_open_too_long":
        return "puerta abierta demasiado tiempo"

    if event_type == "fence_proximity":
        subject = subject_label_es(class_name)
        if class_name in {"car", "truck", "motorcycle"}:
            return f"vehiculo muy cerca de la reja ({subject})"
        return f"{subject} muy cerca de la reja"

    if event_type == "fence_impact":
        return f"posible choque contra reja ({subject_label_es(class_name)})"

    if event_type == "fence_motion_activity":
        return "movimiento fuerte en reja (posible escalamiento)"

    if event_type == "property_line_crossing":
        direction = str(details.get("direction", "inward")).lower()
        subject = subject_label_es(str(details.get("subject_label", class_name)))
        if direction == "inward":
            return f"entrando a propiedad {subject}"
        if direction == "outward":
            return f"saliendo de propiedad {subject}"
        return f"cruzando linea de propiedad {subject}"

    if event_type == "fence_line_crossing":
        direction = str(details.get("direction", "inward")).lower()
        subject = subject_label_es(str(details.get("subject_label", class_name)))
        if direction == "inward":
            return f"cruce de reja hacia adentro ({subject})"
        if direction == "outward":
            return f"cruce de reja hacia afuera ({subject})"
        return f"cruce de reja ({subject})"

    if event_type == "posture_crouching":
        return "persona agachada (postura sospechosa)"

    if event_type == "posture_looking_around":
        return "persona mirando a los lados (postura sospechosa)"

    if event_type == "posture_aggressive_gesture":
        return "gesto agresivo posible (mano/brazo rapido)"

    if event_type == "weapon_detected":
        return f"arma detectada ({subject_label_es(class_name)})"

    return event_type


def trigger_event(
    event_type: str,
    track_id: int,
    class_name: str,
    score: float,
    frame: Any,
    source: str,
    details: Dict[str, Any],
    output_dirs: Dict[str, Path],
    clip_buffer: ClipBuffer,
    event_store: EventStore,
    alerter: AlertDispatcher,
    counters: Dict[str, int],
) -> None:
    now = datetime.now()
    event_id = f"{now.strftime('%Y%m%d_%H%M%S_%f')}_{event_type}_t{track_id}"

    snapshot_path = output_dirs["snapshots"] / f"{event_id}.jpg"
    clip_path = output_dirs["clips"] / f"{event_id}.mp4"
    cv2.imwrite(str(snapshot_path), frame)

    event = {
        "event_id": event_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "event_type": event_type,
        "track_id": int(track_id),
        "class_name": class_name,
        "score": float(score),
        "source": source,
        "human_summary": build_human_summary(event_type, class_name, details),
        "snapshot_path": str(snapshot_path),
        "clip_path": str(clip_path),
        "details": details,
    }

    clip_buffer.start_event(event_id, clip_path)
    event_store.write_event(event)

    alert_errors = alerter.send_event(event)
    counters[event_type] += 1
    total_events = sum(counters.values())

    print(
        f"[{now.strftime('%H:%M:%S')}] EVENT={event_type} "
        f"human='{event['human_summary']}' "
        f"track_id={track_id} class={class_name} score={score:.2f} "
        f"totals={dict(counters)} total={total_events}"
    )
    for err in alert_errors:
        print(f"[WARN] Error enviando alerta ({event_type}): {err}")


def main() -> None:
    args = parse_args()
    config_path = resolve_config_path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(
            f"No se encontro config.yaml. Intente --config con ruta absoluta. "
            f"Buscado en: {config_path}"
        )
    config = load_config(config_path)
    config_dir = config_path.parent

    source_value = str(args.source)
    if "://" not in source_value:
        source_path = Path(source_value).expanduser()
        if not source_path.is_absolute():
            source_path = (Path.cwd() / source_path).resolve()
        if not source_path.exists():
            suggestions = candidate_video_files(source_path.parent)
            hint = ""
            if suggestions:
                hint_lines = [f"  - {p}" for p in suggestions]
                hint = "\nVideos encontrados en esa carpeta:\n" + "\n".join(hint_lines)
            raise FileNotFoundError(
                f"No existe el archivo de video: {source_path}{hint}"
            )
        args.source = str(source_path)

    if str(args.source).lower().startswith("rtsp://"):
        print("[INFO] RTSP esta en modo experimental/TODO en este MVP.")

    config, active_camera_profile = apply_camera_profile(config, str(args.source))
    if active_camera_profile:
        print(f"[INFO] Perfil de camara aplicado: {active_camera_profile}")

    output_dirs = ensure_output_dirs(config["paths"], config_dir)
    event_store = EventStore(output_dirs["events"])
    alerter = AlertDispatcher(config.get("alerting", {}))

    gate_polygon = load_polygon(config["zones"]["gate_zone"])
    line_cfg = config["lines"]["entry_line"]
    line_p1 = to_point(line_cfg["p1"])
    line_p2 = to_point(line_cfg["p2"])
    inside_point = to_point(line_cfg["inside_point"])

    capture = cv2.VideoCapture(args.source)
    if not capture.isOpened():
        raise RuntimeError(f"No se pudo abrir source: {args.source}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 1.0:
        fps = float(config["video"].get("fps_fallback", 25))
        print(f"[WARN] FPS no disponible, usando fallback={fps}")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    pre_seconds = float(config["video"]["pre_event_seconds"])
    post_seconds = float(config["video"]["post_event_seconds"])
    clip_buffer = ClipBuffer(pre_seconds=pre_seconds, post_seconds=post_seconds, fps=fps)

    model_cfg = config["model"]

    def resolve_model_asset(asset_value: str) -> str:
        asset = str(asset_value)
        candidate = resolve_path_from_base(asset, config_dir)
        if candidate.exists():
            return str(candidate)
        return asset

    tracker_name_raw = str(model_cfg.get("tracker", "bytetrack.yaml"))
    tracker_candidate = resolve_path_from_base(tracker_name_raw, config_dir)
    tracker_name = str(tracker_candidate) if tracker_candidate.exists() else tracker_name_raw
    ensure_tracker_dependencies(tracker_name)

    model = YOLO(resolve_model_asset(model_cfg["weights"]))
    target_class_ids = resolve_target_class_ids(
        model, model_cfg.get("target_classes", [PERSON_CLASS, "car", "truck", "motorcycle"])
    )
    if not target_class_ids:
        raise RuntimeError("No se pudieron resolver clases objetivo en el modelo YOLO.")
    base_track_conf = float(model_cfg.get("conf", 0.35))
    class_conf_overrides_raw = model_cfg.get("class_conf_overrides", {})
    class_conf_overrides = {
        str(k): float(v) for k, v in class_conf_overrides_raw.items()
    }
    shape_filters_cfg = model_cfg.get("shape_filters", {"enabled": False})
    min_class_conf = (
        min(class_conf_overrides.values()) if class_conf_overrides else base_track_conf
    )
    effective_track_conf = max(0.001, min(base_track_conf, min_class_conf))

    track_kwargs = build_track_kwargs(
        model_cfg=model_cfg,
        tracker_name=tracker_name,
        target_class_ids=target_class_ids,
    )
    # If any per-class threshold is lower than model.conf, lower detector conf so
    # those classes are not discarded before class-level filtering.
    track_kwargs["conf"] = effective_track_conf
    if effective_track_conf < base_track_conf:
        print(
            f"[INFO] Ajuste conf detector: {base_track_conf:.3f} -> {effective_track_conf:.3f} "
            "(por class_conf_overrides)"
        )

    rules_cfg = config["rules"]
    loiter_cfg = rules_cfg["loitering"]
    vehicle_cfg = rules_cfg["vehicle_stopped"]
    line_cross_cfg = rules_cfg["line_crossing"]
    night_cfg = rules_cfg["night_hours"]
    gate_open_cfg = rules_cfg.get("gate_open_too_long", {})
    fence_cfg = rules_cfg.get("fence_perimeter", {})
    fence_motion_cfg = rules_cfg.get("fence_motion", {})
    posture_cfg = rules_cfg.get("posture", {})

    fence_enabled = bool(fence_cfg.get("enabled", False))
    fence_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    if fence_enabled:
        if "segments" in fence_cfg:
            raw_segments = fence_cfg.get("segments", [])
            for seg in raw_segments:
                if len(seg) != 2:
                    raise ValueError("rules.fence_perimeter.segments debe contener [[x1,y1],[x2,y2]].")
                fence_segments.append((to_point(seg[0]), to_point(seg[1])))
        elif "polyline" in fence_cfg:
            polyline = [to_point(p) for p in fence_cfg.get("polyline", [])]
            for p1, p2 in zip(polyline, polyline[1:]):
                fence_segments.append((p1, p2))
        else:
            raise ValueError(
                "rules.fence_perimeter requiere `segments` o `polyline` cuando enabled=true."
            )

    fence_classes = {str(v) for v in fence_cfg.get("classes", [PERSON_CLASS, "car", "truck"])}
    fence_distance_px = float(fence_cfg.get("distance_px", 22.0))
    fence_distance_by_class = {
        str(k): float(v) for k, v in fence_cfg.get("distance_px_by_class", {}).items()
    }
    fence_min_seconds = float(fence_cfg.get("min_seconds", 0.5))
    fence_cooldown_seconds = float(fence_cfg.get("cooldown_seconds", 10.0))

    fence_impact_cfg = fence_cfg.get("impact", {})
    fence_impact_enabled = bool(fence_impact_cfg.get("enabled", True))
    fence_impact_classes = {
        str(v) for v in fence_impact_cfg.get("classes", ["car", "truck", "motorcycle"])
    }
    fence_impact_distance_px = float(fence_impact_cfg.get("distance_px", 12.0))
    fence_impact_min_speed_px_s = float(fence_impact_cfg.get("min_speed_px_s", 190.0))
    fence_impact_min_hits = max(1, int(fence_impact_cfg.get("min_hits", 2)))
    fence_impact_window_seconds = float(fence_impact_cfg.get("window_seconds", 0.9))
    fence_impact_cooldown_seconds = float(fence_impact_cfg.get("cooldown_seconds", 12.0))
    fence_motion_enabled = bool(fence_motion_cfg.get("enabled", False))
    fence_motion_roi = [int(v) for v in fence_motion_cfg.get("roi", [0, 0, 0, 0])]
    fence_motion_diff_threshold = float(fence_motion_cfg.get("diff_threshold", 20.0))
    fence_motion_min_area = float(fence_motion_cfg.get("min_area_px", 300.0))
    fence_motion_min_ratio = float(fence_motion_cfg.get("min_ratio", 0.01))
    fence_motion_min_seconds = float(fence_motion_cfg.get("min_seconds", 0.35))
    fence_motion_cooldown = float(fence_motion_cfg.get("cooldown_seconds", 8.0))
    fence_motion_baseline_alpha = float(fence_motion_cfg.get("baseline_alpha", 0.02))
    fence_motion_kernel = max(1, int(fence_motion_cfg.get("morph_kernel", 3)))
    fence_motion_min_blob_width = float(fence_motion_cfg.get("min_blob_width_px", 8.0))
    fence_motion_min_blob_height = float(fence_motion_cfg.get("min_blob_height_px", 26.0))
    fence_motion_max_blob_width = float(fence_motion_cfg.get("max_blob_width_px", 0.0))
    fence_motion_max_blob_area = float(fence_motion_cfg.get("max_blob_area_px", 0.0))
    fence_motion_global_luma_guard = float(
        fence_motion_cfg.get("global_luma_change_guard", 16.0)
    )
    fence_motion_show_debug = bool(fence_motion_cfg.get("show_debug", True))
    identity_cfg = config.get("identity", {})
    identity_enabled = bool(identity_cfg.get("enabled", True))
    identity_min_conf = float(identity_cfg.get("min_conf", 0.1))
    identity_match_threshold = float(identity_cfg.get("match_threshold", 0.86))
    identity_max_gap_seconds = float(identity_cfg.get("max_gap_seconds", 90.0))
    identity_ema_alpha = float(identity_cfg.get("ema_alpha", 0.25))
    identity_show_clothing = bool(identity_cfg.get("show_clothing", True))
    line_cross_classes = set(line_cross_cfg.get("classes", [PERSON_CLASS]))
    line_cross_direction = str(line_cross_cfg.get("direction", "inward")).lower()
    pair_person_bicycle = bool(line_cross_cfg.get("pair_person_bicycle", True))
    pair_window_seconds = float(line_cross_cfg.get("pair_window_seconds", 2.5))
    pair_max_distance_px = float(line_cross_cfg.get("pair_max_distance_px", 95.0))
    if line_cross_direction not in {"inward", "outward", "both"}:
        raise ValueError(
            "rules.line_crossing.direction debe ser 'inward', 'outward' o 'both'."
        )

    property_line_cfg = rules_cfg.get("property_line_crossing", {})
    property_line_enabled = bool(property_line_cfg.get("enabled", False))
    property_line_p1: Optional[Tuple[float, float]] = None
    property_line_p2: Optional[Tuple[float, float]] = None
    property_line_inside: Optional[Tuple[float, float]] = None
    property_line_classes = set(
        property_line_cfg.get("classes", ["car", "truck", "motorcycle"])
    )
    property_line_direction = str(property_line_cfg.get("direction", "inward")).lower()
    property_line_cooldown = float(property_line_cfg.get("cooldown_seconds", 4.0))
    property_line_min_cross_distance = float(
        property_line_cfg.get("min_cross_distance_px", 8.0)
    )
    property_line_use_zone_transition = bool(
        property_line_cfg.get("use_zone_transition_fallback", True)
    )
    property_line_use_bbox_edge = bool(property_line_cfg.get("use_bbox_edge_trigger", True))
    property_line_edge = str(property_line_cfg.get("edge", "right")).lower()
    property_line_edge_margin_px = float(property_line_cfg.get("edge_margin_px", 6.0))
    property_line_global_cooldown = float(
        property_line_cfg.get("global_cooldown_seconds", 12.0)
    )
    property_line_min_seen_frames = max(
        1, int(property_line_cfg.get("min_track_seen_frames", 3))
    )
    property_line_one_shot = bool(property_line_cfg.get("one_shot_per_track", True))
    if property_line_enabled:
        line_data = property_line_cfg.get("line", property_line_cfg)
        property_line_p1 = to_point(line_data["p1"])
        property_line_p2 = to_point(line_data["p2"])
        property_line_inside = to_point(line_data["inside_point"])
        if property_line_direction not in {"inward", "outward", "both"}:
            raise ValueError(
                "rules.property_line_crossing.direction debe ser 'inward', 'outward' o 'both'."
            )

    fence_line_cfg = rules_cfg.get("fence_line_crossing", {})
    fence_line_enabled = bool(fence_line_cfg.get("enabled", False))
    fence_line_p1: Optional[Tuple[float, float]] = None
    fence_line_p2: Optional[Tuple[float, float]] = None
    fence_line_inside: Optional[Tuple[float, float]] = None
    fence_line_classes = set(fence_line_cfg.get("classes", [PERSON_CLASS]))
    fence_line_direction = str(fence_line_cfg.get("direction", "inward")).lower()
    fence_line_cooldown = float(fence_line_cfg.get("cooldown_seconds", 4.0))
    fence_line_require_near = bool(fence_line_cfg.get("require_near_fence", True))
    fence_line_min_cross_distance = float(fence_line_cfg.get("min_cross_distance_px", 6.0))
    fence_line_appearance_as_crossing = bool(
        fence_line_cfg.get("appearance_as_crossing", True)
    )
    fence_line_appearance_max_seen_frames = max(
        1, int(fence_line_cfg.get("appearance_max_seen_frames", 2))
    )
    if fence_line_enabled:
        line_data = fence_line_cfg.get("line", fence_line_cfg)
        fence_line_p1 = to_point(line_data["p1"])
        fence_line_p2 = to_point(line_data["p2"])
        fence_line_inside = to_point(line_data["inside_point"])
        if fence_line_direction not in {"inward", "outward", "both"}:
            raise ValueError(
                "rules.fence_line_crossing.direction debe ser 'inward', 'outward' o 'both'."
            )

    pose_cfg = config.get("pose", {"enabled": False})
    pose_enabled = bool(pose_cfg.get("enabled", False)) and not args.disable_pose
    pose_model: Optional[YOLO] = None
    pose_predict_kwargs: Dict[str, Any] = {}
    pose_frame_stride = max(1, int(pose_cfg.get("run_every_n_frames", 2)))
    pose_match_min_iou = float(pose_cfg.get("match_min_iou", 0.1))
    pose_kpt_min_conf = float(pose_cfg.get("kpt_min_conf", 0.3))
    if pose_enabled:
        pose_model = YOLO(resolve_model_asset(pose_cfg.get("weights", "yolov8n-pose.pt")))
        pose_predict_kwargs = build_pose_predict_kwargs(pose_cfg)

    preproc_cfg = config.get("preproc", {"enabled": False})

    weapon_cfg = config.get("weapons", {"enabled": False})
    weapon_enabled = bool(weapon_cfg.get("enabled", False))
    weapon_model: Optional[YOLO] = None
    weapon_predict_kwargs: Dict[str, Any] = {}
    weapon_frame_stride = max(1, int(weapon_cfg.get("run_every_n_frames", 2)))
    weapon_cooldown_seconds = float(weapon_cfg.get("cooldown_seconds", 12.0))
    weapon_zone_only = bool(weapon_cfg.get("zone_only", True))
    weapon_class_names_cfg = {str(v).lower() for v in weapon_cfg.get("class_names", [])}
    if weapon_enabled:
        weapon_model = YOLO(resolve_model_asset(weapon_cfg.get("weights", "yolo26m.pt")))
        weapon_predict_kwargs = build_weapon_predict_kwargs(weapon_cfg)

    ui_cfg = config.get("ui", {})
    normal_cfg = ui_cfg.get("normal_mode", {})
    fast_cfg = ui_cfg.get("fast_mode", {})
    realtime_cfg = ui_cfg.get("realtime_lock", {})
    normal_detector_stride = max(1, int(normal_cfg.get("detector_stride", 1)))
    fast_detector_stride = max(1, int(fast_cfg.get("detector_stride", 2)))
    fast_disable_pose = bool(fast_cfg.get("disable_pose", True))
    fast_speed_multiplier = max(1.0, float(fast_cfg.get("speed_multiplier", 3.0)))
    realtime_default_enabled = bool(realtime_cfg.get("enabled", False))
    realtime_max_skip_frames = max(0, int(realtime_cfg.get("max_skip_frames", 6)))
    realtime_skip_tolerance_frames = max(
        0, int(realtime_cfg.get("skip_tolerance_frames", 2))
    )

    vehicle_seconds = float(vehicle_cfg["seconds"])
    vehicle_motion_threshold = float(vehicle_cfg["motion_threshold_px_per_frame"])
    vehicle_min_samples = int(vehicle_cfg.get("min_motion_samples", 15))
    vehicle_history_seconds = float(vehicle_cfg.get("history_seconds", 8))
    motion_history_maxlen = max(vehicle_min_samples, int(round(vehicle_history_seconds * fps)))
    posture_enabled = bool(posture_cfg.get("enabled", False))
    posture_classes = set(posture_cfg.get("classes", [PERSON_CLASS]))
    posture_in_zone_only = bool(posture_cfg.get("in_zone_only", True))
    crouch_cfg = posture_cfg.get("crouch", {})
    crouch_enabled = bool(crouch_cfg.get("enabled", True))
    crouch_ratio_threshold = float(crouch_cfg.get("crouch_ratio_threshold", 0.85))
    crouch_min_seconds = float(crouch_cfg.get("min_seconds", 2.0))
    crouch_cooldown = float(crouch_cfg.get("cooldown_seconds", 12.0))
    look_cfg = posture_cfg.get("looking_around", {})
    look_enabled = bool(look_cfg.get("enabled", True))
    look_window_seconds = float(look_cfg.get("window_seconds", 3.0))
    look_min_sign_changes = int(look_cfg.get("min_sign_changes", 2))
    look_min_abs_turn = float(look_cfg.get("min_abs_turn", 0.22))
    look_cooldown = float(look_cfg.get("cooldown_seconds", 12.0))
    aggr_cfg = posture_cfg.get("aggressive_gesture", {})
    aggr_enabled = bool(aggr_cfg.get("enabled", False))
    aggr_window_seconds = float(aggr_cfg.get("window_seconds", 2.0))
    aggr_min_wrist_speed = float(aggr_cfg.get("min_wrist_speed_px_s", 220.0))
    aggr_max_body_speed = float(aggr_cfg.get("max_body_speed_px_s", 140.0))
    aggr_min_hits = int(aggr_cfg.get("min_hits_in_window", 2))
    aggr_cooldown = float(aggr_cfg.get("cooldown_seconds", 12.0))
    head_turn_history_maxlen = max(10, int(round(look_window_seconds * fps)))
    wrist_history_maxlen = max(10, int(round(aggr_window_seconds * fps)))

    max_missing_frames = int(round(float(config["tracking"]["max_missing_seconds"]) * fps))
    draw_lost_for_frames = int(
        config["tracking"].get("draw_lost_for_frames", max(2, int(round(0.5 * fps))))
    )
    display_fps = float(args.display_fps) if args.display_fps > 0 else fps
    display_delay_ms = max(1, int(round(1000.0 / max(1.0, display_fps))))
    is_seekable_source = "://" not in str(args.source).lower() and total_frames > 0
    realtime_lock_requested = bool(args.realtime_lock or realtime_default_enabled)
    realtime_lock = bool(
        args.show
        and is_seekable_source
        and realtime_lock_requested
        and not args.no_realtime_lock
    )
    scene_extra_lines: List[
        Tuple[Tuple[float, float], Tuple[float, float], Tuple[int, int, int], int]
    ] = []
    if property_line_enabled and property_line_p1 and property_line_p2:
        scene_extra_lines.append((property_line_p1, property_line_p2, (255, 0, 255), 2))
    if fence_line_enabled and fence_line_p1 and fence_line_p2:
        scene_extra_lines.append((fence_line_p1, fence_line_p2, (0, 255, 0), 2))
    window_name = "CCTV MVP"
    seek_ui: Dict[str, Any] = {
        "bar_rect": None,
        "fast_button_rect": None,
        "pause_button_rect": None,
        "seek_pending_frame": None,
        "fast_toggle_pending": False,
        "pause_toggle_pending": False,
        "dragging": False,
    }

    def _frame_from_x(x: int) -> Optional[int]:
        rect = seek_ui.get("bar_rect")
        if rect is None or total_frames <= 0:
            return None
        x1, _, x2, _ = rect
        if x2 <= x1:
            return None
        x = max(x1, min(x2, int(x)))
        ratio = (x - x1) / float(x2 - x1)
        return int(round(ratio * max(0, total_frames - 1)))

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        timeline_rect = seek_ui.get("bar_rect")
        fast_btn_rect = seek_ui.get("fast_button_rect")
        pause_btn_rect = seek_ui.get("pause_button_rect")

        if event == cv2.EVENT_LBUTTONDOWN and fast_btn_rect is not None:
            bx1, by1, bx2, by2 = fast_btn_rect
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                seek_ui["fast_toggle_pending"] = True
                return

        if event == cv2.EVENT_LBUTTONDOWN and pause_btn_rect is not None:
            px1, py1, px2, py2 = pause_btn_rect
            if px1 <= x <= px2 and py1 <= y <= py2:
                seek_ui["pause_toggle_pending"] = True
                return

        if timeline_rect is None:
            return

        x1, y1, x2, y2 = timeline_rect
        in_bar = x1 <= x <= x2 and y1 <= y <= y2

        if event == cv2.EVENT_LBUTTONDOWN and in_bar:
            seek_ui["dragging"] = True
            frame_target = _frame_from_x(x)
            if frame_target is not None:
                seek_ui["seek_pending_frame"] = frame_target
        elif event == cv2.EVENT_MOUSEMOVE and seek_ui.get("dragging", False):
            frame_target = _frame_from_x(x)
            if frame_target is not None:
                seek_ui["seek_pending_frame"] = frame_target
        elif event == cv2.EVENT_LBUTTONUP and seek_ui.get("dragging", False):
            seek_ui["dragging"] = False
            frame_target = _frame_from_x(x)
            if frame_target is not None:
                seek_ui["seek_pending_frame"] = frame_target

    print(
        f"[INFO] Iniciando pipeline | source={args.source} | fps={fps:.2f} | "
        f"pre={pre_seconds}s post={post_seconds}s | night_hours={night_cfg.get('enabled', True)}"
    )
    if pose_enabled:
        print(
            f"[INFO] Pose activo | weights={pose_cfg.get('weights', 'yolov8n-pose.pt')} "
            f"| frame_stride={pose_frame_stride}"
        )
    elif posture_enabled:
        print("[WARN] rules.posture esta activo pero pose.enabled=false; postura deshabilitada.")
    if gate_open_cfg.get("enabled", False):
        print(f"[INFO] Gate-open activo | roi={gate_open_cfg.get('roi')}")
    if fence_enabled:
        print(
            f"[INFO] Fence-perimeter activo | segmentos={len(fence_segments)} "
            f"| dist_px={fence_distance_px} | impact={'on' if fence_impact_enabled else 'off'}"
        )
    if fence_motion_enabled:
        print(
            f"[INFO] Fence-motion activo | roi={fence_motion_roi} "
            f"| min_area={fence_motion_min_area:.0f} | min_seconds={fence_motion_min_seconds:.2f}"
        )
    if property_line_enabled and property_line_p1 and property_line_p2:
        print(
            f"[INFO] Property-line activo | p1={tuple(int(v) for v in property_line_p1)} "
            f"p2={tuple(int(v) for v in property_line_p2)} | dir={property_line_direction} "
            f"| classes={sorted(property_line_classes)} | min_cross_dist={property_line_min_cross_distance:.1f}px "
            f"| global_cd={property_line_global_cooldown:.1f}s"
        )
    if fence_line_enabled and fence_line_p1 and fence_line_p2:
        print(
            f"[INFO] Fence-line activo | p1={tuple(int(v) for v in fence_line_p1)} "
            f"p2={tuple(int(v) for v in fence_line_p2)} | dir={fence_line_direction} "
            f"| require_near={fence_line_require_near} | min_cross_dist={fence_line_min_cross_distance:.1f}px"
        )
    if identity_enabled:
        print(
            f"[INFO] Identity activo | match>={identity_match_threshold:.2f} "
            f"| gap={identity_max_gap_seconds:.0f}s"
        )
    if weapon_enabled:
        print(
            f"[INFO] Weapons activo | weights={weapon_cfg.get('weights')} "
            f"| frame_stride={weapon_frame_stride} | zone_only={weapon_zone_only}"
        )
    if args.show:
        print(
            "[INFO] Controles: espacio/p=pausa/reanuda (o click PAUSE) | "
            "n=siguiente frame (en pausa) | b=frame anterior (en pausa) | "
            "f=camara rapida on/off (o click FAST) "
            "| r=realtime-lock on/off | q=salir"
        )
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if is_seekable_source:
            cv2.setMouseCallback(window_name, _on_mouse)
            print("[INFO] Timeline activa: arrastra la barra inferior para saltar.")
    if args.show and is_seekable_source:
        if realtime_lock:
            print(
                "[INFO] Realtime-lock ACTIVO "
                "(mantiene velocidad visual normal saltando frames si el modelo va lento)."
            )
        else:
            print(
                "[INFO] Realtime-lock INACTIVO "
                "(no salta frames; la velocidad queda limitada por el procesamiento)."
            )
        print(
            f"[INFO] Stride normal={normal_detector_stride} "
            f"| stride fast_base={fast_detector_stride} "
            f"| realtime max_skip_frames={realtime_max_skip_frames} "
            f"| realtime tolerance={realtime_skip_tolerance_frames}"
        )

    track_states: Dict[int, TrackState] = {}
    person_gallery: Dict[int, Dict[str, Any]] = {}
    track_to_person_uid: Dict[int, int] = {}
    next_person_uid = 1
    event_counters: Dict[str, int] = defaultdict(int)
    recent_crossings: Deque[Dict[str, Any]] = deque(maxlen=400)
    last_property_line_event_time = -1e9
    frame_index = 0
    paused = False
    fast_mode = False
    gate_state = GateOpenState()
    fence_motion_state = FenceMotionState()
    weapon_last_alert_time = -1e9
    force_tracker_reset = False
    preview_history: Deque[np.ndarray] = deque(maxlen=max(120, int(round(fps * 20))))
    preview_index = -1
    realtime_anchor_wall = time.perf_counter()
    realtime_anchor_video_s = 0.0

    def _toggle_fast_mode() -> None:
        nonlocal fast_mode
        fast_mode = not fast_mode
        print(
            "[INFO] Camara rapida "
            + ("ACTIVADA" if fast_mode else "DESACTIVADA")
            + f" (x{fast_speed_multiplier:.1f}, stride_base={fast_detector_stride}, "
            + f"pose={'off' if fast_disable_pose else 'on'})"
        )
        if args.show and paused and preview_history:
            idx = max(0, min(preview_index, len(preview_history) - 1))
            frame_show = preview_history[idx].copy()
            seek_ui["bar_rect"] = draw_timeline(
                frame_show,
                frame_index,
                total_frames,
                fps,
                paused=paused,
            )
            seek_ui["fast_button_rect"] = draw_fast_button(
                frame_show,
                fast_mode=fast_mode,
            )
            seek_ui["pause_button_rect"] = draw_pause_button(
                frame_show,
                paused=paused,
                anchor_rect=seek_ui["fast_button_rect"],
            )
            cv2.imshow(window_name, frame_show)

    def _reset_tracking_context() -> None:
        nonlocal gate_state, fence_motion_state, weapon_last_alert_time, force_tracker_reset, preview_index, next_person_uid, last_property_line_event_time
        track_states.clear()
        person_gallery.clear()
        track_to_person_uid.clear()
        next_person_uid = 1
        recent_crossings.clear()
        gate_state = GateOpenState()
        fence_motion_state = FenceMotionState()
        weapon_last_alert_time = -1e9
        last_property_line_event_time = -1e9
        force_tracker_reset = True
        preview_history.clear()
        preview_index = -1

    def _reset_realtime_anchor() -> None:
        nonlocal realtime_anchor_wall, realtime_anchor_video_s
        realtime_anchor_wall = time.perf_counter()
        realtime_anchor_video_s = frame_index / max(1e-6, fps)

    try:
        while True:
            frame_loop_started_at = time.perf_counter()
            if realtime_lock and not paused and is_seekable_source:
                speed_factor = fast_speed_multiplier if fast_mode else 1.0
                target_video_s = realtime_anchor_video_s + (
                    time.perf_counter() - realtime_anchor_wall
                ) * speed_factor
                target_frame = int(target_video_s * fps)
                lag_frames = target_frame - frame_index - realtime_skip_tolerance_frames
                if lag_frames > 0 and realtime_max_skip_frames > 0:
                    frames_to_skip = min(
                        lag_frames,
                        realtime_max_skip_frames,
                    )
                    skipped = 0
                    while skipped < frames_to_skip:
                        if not capture.grab():
                            break
                        skipped += 1
                    if skipped > 0:
                        frame_index += skipped

            seek_target = seek_ui.get("seek_pending_frame")
            if is_seekable_source and seek_target is not None:
                seek_target = int(max(0, min(total_frames - 1, int(seek_target))))
                capture.set(cv2.CAP_PROP_POS_FRAMES, seek_target)
                frame_index = seek_target
                seek_ui["seek_pending_frame"] = None
                _reset_tracking_context()
                _reset_realtime_anchor()

            ok, frame = capture.read()
            if not ok:
                break

            frame_index += 1
            if args.max_frames > 0 and frame_index > args.max_frames:
                print(f"[INFO] max_frames={args.max_frames} alcanzado, deteniendo.")
                break

            elapsed_seconds = frame_index / fps
            now_dt = datetime.now()
            can_alert_now = is_alert_time(now_dt, night_cfg)

            completed_clips = clip_buffer.add_frame(frame)
            for clip_path in completed_clips:
                print(f"[INFO] Clip listo: {clip_path}")

            annotated = frame.copy()
            draw_scene(
                annotated,
                gate_polygon,
                line_cfg,
                fence_segments=fence_segments,
                extra_lines=scene_extra_lines,
            )
            inference_frame = apply_preprocessing(frame, preproc_cfg)
            if preproc_cfg.get("enabled", False):
                cv2.putText(
                    annotated,
                    "LL BOOST",
                    (10, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 220, 0),
                    2,
                    cv2.LINE_AA,
                )

            if gate_open_cfg.get("enabled", False):
                gate_open_now, gate_open_duration = update_gate_open_state(
                    frame=frame,
                    elapsed_seconds=elapsed_seconds,
                    cfg=gate_open_cfg,
                    state=gate_state,
                )

                x1, y1, x2, y2 = [int(v) for v in gate_open_cfg["roi"]]
                gate_color = (0, 0, 255) if gate_open_now else (255, 180, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), gate_color, 2)
                cv2.putText(
                    annotated,
                    f"gate_diff={gate_state.last_diff:.1f}",
                    (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    gate_color,
                    2,
                    cv2.LINE_AA,
                )

                gate_min_seconds = float(gate_open_cfg.get("min_open_seconds", 2.0))
                gate_cooldown = float(gate_open_cfg.get("cooldown_seconds", 20.0))
                cooldown_ok = elapsed_seconds - gate_state.last_alert_time >= gate_cooldown
                if (
                    gate_open_now
                    and gate_open_duration >= gate_min_seconds
                    and not gate_state.alerted
                    and cooldown_ok
                    and can_alert_now
                ):
                    trigger_event(
                        event_type="gate_open_too_long",
                        track_id=-1,
                        class_name="gate",
                        score=min(1.0, gate_state.last_diff / max(1.0, gate_open_cfg.get("diff_threshold", 25.0))),
                        frame=annotated,
                        source=args.source,
                        details={
                            "roi": gate_open_cfg["roi"],
                            "open_seconds": round(gate_open_duration, 2),
                            "threshold_seconds": gate_min_seconds,
                            "diff_value": round(gate_state.last_diff, 3),
                            "diff_threshold": float(gate_open_cfg.get("diff_threshold", 25.0)),
                        },
                        output_dirs=output_dirs,
                        clip_buffer=clip_buffer,
                        event_store=event_store,
                        alerter=alerter,
                        counters=event_counters,
                    )
                    gate_state.alerted = True
                    gate_state.last_alert_time = elapsed_seconds

            if fence_motion_enabled:
                mx1, my1, mx2, my2 = fence_motion_roi
                mx1 = max(0, min(frame.shape[1] - 1, int(mx1)))
                my1 = max(0, min(frame.shape[0] - 1, int(my1)))
                mx2 = max(mx1 + 1, min(frame.shape[1], int(mx2)))
                my2 = max(my1 + 1, min(frame.shape[0], int(my2)))
                motion_active = False
                motion_ratio = 0.0
                motion_area = 0.0
                motion_bbox_local: Optional[Tuple[int, int, int, int]] = None
                luma_jump = False

                motion_roi = inference_frame[my1:my2, mx1:mx2]
                motion_gray = cv2.cvtColor(motion_roi, cv2.COLOR_BGR2GRAY)
                motion_gray = cv2.GaussianBlur(motion_gray, (5, 5), 0)

                frame_global_mean = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
                if fence_motion_state.prev_global_mean is not None:
                    luma_jump = (
                        abs(frame_global_mean - fence_motion_state.prev_global_mean)
                        >= fence_motion_global_luma_guard
                    )
                fence_motion_state.prev_global_mean = frame_global_mean

                if fence_motion_state.baseline_float is None:
                    fence_motion_state.baseline_float = motion_gray.astype(np.float32)
                else:
                    baseline_u8 = cv2.convertScaleAbs(fence_motion_state.baseline_float)
                    diff = cv2.absdiff(motion_gray, baseline_u8)
                    _, mask = cv2.threshold(
                        diff,
                        int(round(fence_motion_diff_threshold)),
                        255,
                        cv2.THRESH_BINARY,
                    )
                    kernel = np.ones(
                        (fence_motion_kernel, fence_motion_kernel),
                        dtype=np.uint8,
                    )
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

                    motion_pixels = float(cv2.countNonZero(mask))
                    motion_ratio = motion_pixels / max(1.0, float(mask.shape[0] * mask.shape[1]))

                    contours, _ = cv2.findContours(
                        mask,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    for contour in contours:
                        area = float(cv2.contourArea(contour))
                        x, y, w, h = cv2.boundingRect(contour)
                        if w < fence_motion_min_blob_width or h < fence_motion_min_blob_height:
                            continue
                        if fence_motion_max_blob_width > 0.0 and w > fence_motion_max_blob_width:
                            continue
                        if fence_motion_max_blob_area > 0.0 and area > fence_motion_max_blob_area:
                            continue
                        if area <= motion_area:
                            continue
                        motion_area = area
                        motion_bbox_local = (x, y, x + w, y + h)

                    motion_active = (
                        not luma_jump
                        and motion_ratio >= fence_motion_min_ratio
                        and motion_area >= fence_motion_min_area
                    )
                    fence_motion_state.last_motion_ratio = motion_ratio
                    fence_motion_state.last_motion_area = motion_area

                    if motion_active:
                        if fence_motion_state.active_start_time is None:
                            fence_motion_state.active_start_time = elapsed_seconds
                        active_seconds = elapsed_seconds - fence_motion_state.active_start_time
                        if (
                            active_seconds >= fence_motion_min_seconds
                            and elapsed_seconds - fence_motion_state.last_alert_time
                            >= fence_motion_cooldown
                            and can_alert_now
                        ):
                            blob_bbox_abs = None
                            if motion_bbox_local is not None:
                                bx1, by1, bx2, by2 = motion_bbox_local
                                blob_bbox_abs = [mx1 + bx1, my1 + by1, mx1 + bx2, my1 + by2]
                            trigger_event(
                                event_type="fence_motion_activity",
                                track_id=-1,
                                class_name=PERSON_CLASS,
                                score=min(1.0, motion_area / max(1.0, fence_motion_min_area * 2.5)),
                                frame=annotated,
                                source=args.source,
                                details={
                                    "roi": [mx1, my1, mx2, my2],
                                    "motion_ratio": round(float(motion_ratio), 4),
                                    "motion_area_px": round(float(motion_area), 1),
                                    "min_area_px": float(fence_motion_min_area),
                                    "active_seconds": round(float(active_seconds), 2),
                                    "blob_bbox": blob_bbox_abs,
                                    "global_luma_jump": bool(luma_jump),
                                },
                                output_dirs=output_dirs,
                                clip_buffer=clip_buffer,
                                event_store=event_store,
                                alerter=alerter,
                                counters=event_counters,
                            )
                            fence_motion_state.last_alert_time = elapsed_seconds
                    else:
                        fence_motion_state.active_start_time = None

                    update_alpha = (
                        fence_motion_baseline_alpha * 0.25
                        if motion_active
                        else fence_motion_baseline_alpha
                    )
                    cv2.accumulateWeighted(
                        motion_gray,
                        fence_motion_state.baseline_float,
                        max(0.0, min(1.0, update_alpha)),
                    )

                if args.show and fence_motion_show_debug:
                    motion_color = (0, 0, 255) if motion_active else (120, 180, 255)
                    cv2.rectangle(annotated, (mx1, my1), (mx2, my2), motion_color, 2)
                    cv2.putText(
                        annotated,
                        f"fence_motion area={fence_motion_state.last_motion_area:.0f} ratio={fence_motion_state.last_motion_ratio:.3f}",
                        (mx1, max(16, my1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        motion_color,
                        1,
                        cv2.LINE_AA,
                    )
                    if motion_bbox_local is not None:
                        bx1, by1, bx2, by2 = motion_bbox_local
                        cv2.rectangle(
                            annotated,
                            (mx1 + bx1, my1 + by1),
                            (mx1 + bx2, my1 + by2),
                            motion_color,
                            1,
                        )

            active_detector_stride = (
                normal_detector_stride
                if not fast_mode
                else max(
                    normal_detector_stride,
                    int(round(fast_detector_stride * fast_speed_multiplier)),
                )
            )
            run_detector_this_frame = frame_index % active_detector_stride == 0

            if weapon_enabled and weapon_model is not None and run_detector_this_frame:
                if frame_index % weapon_frame_stride == 0:
                    weapon_result = weapon_model.predict(inference_frame, **weapon_predict_kwargs)[0]
                    weapon_boxes = weapon_result.boxes
                    best_weapon_event: Optional[Dict[str, Any]] = None
                    if weapon_boxes is not None and len(weapon_boxes) > 0:
                        weapon_xyxy = weapon_boxes.xyxy.cpu().tolist()
                        weapon_cls_ids = weapon_boxes.cls.int().cpu().tolist()
                        weapon_scores = weapon_boxes.conf.cpu().tolist()
                        for w_box, w_cls_id, w_score in zip(
                            weapon_xyxy, weapon_cls_ids, weapon_scores
                        ):
                            w_class = class_name_from_id(weapon_model, int(w_cls_id))
                            if weapon_class_names_cfg and w_class.lower() not in weapon_class_names_cfg:
                                continue
                            w_centroid = bbox_centroid(w_box)
                            inside_gate_weapon = point_in_polygon(w_centroid, gate_polygon)
                            if weapon_zone_only and not inside_gate_weapon:
                                continue

                            x1, y1, x2, y2 = [int(v) for v in w_box]
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(
                                annotated,
                                f"weapon:{w_class} {float(w_score):.2f}",
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (0, 0, 255),
                                2,
                                cv2.LINE_AA,
                            )

                            candidate = {
                                "class_name": w_class,
                                "score": float(w_score),
                                "centroid": w_centroid,
                                "box": [round(float(v), 2) for v in w_box],
                            }
                            if (
                                best_weapon_event is None
                                or candidate["score"] > best_weapon_event["score"]
                            ):
                                best_weapon_event = candidate

                    if (
                        best_weapon_event is not None
                        and can_alert_now
                        and elapsed_seconds - weapon_last_alert_time >= weapon_cooldown_seconds
                    ):
                        trigger_event(
                            event_type="weapon_detected",
                            track_id=-1,
                            class_name=best_weapon_event["class_name"],
                            score=float(best_weapon_event["score"]),
                            frame=annotated,
                            source=args.source,
                            details={
                                "centroid": best_weapon_event["centroid"],
                                "box": best_weapon_event["box"],
                                "zone_only": weapon_zone_only,
                            },
                            output_dirs=output_dirs,
                            clip_buffer=clip_buffer,
                            event_store=event_store,
                            alerter=alerter,
                            counters=event_counters,
                        )
                        weapon_last_alert_time = elapsed_seconds

            boxes = None
            seen_track_ids: set[int] = set()
            if run_detector_this_frame:
                track_run_kwargs = dict(track_kwargs)
                track_run_kwargs["persist"] = not force_tracker_reset
                results = model.track(inference_frame, **track_run_kwargs)
                force_tracker_reset = False
                result = results[0]
                boxes = result.boxes
            if boxes is not None and boxes.id is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().tolist()
                track_ids = boxes.id.int().cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                pose_by_track_id: Dict[int, PoseDetection] = {}
                if (
                    pose_enabled
                    and pose_model is not None
                    and not (fast_mode and fast_disable_pose)
                    and frame_index % pose_frame_stride == 0
                ):
                    pose_result = pose_model.predict(inference_frame, **pose_predict_kwargs)[0]
                    pose_detections = extract_pose_detections(pose_result)
                    pose_by_track_id = match_pose_to_track_ids(
                        xyxy_list=xyxy_list,
                        track_ids=track_ids,
                        class_ids=class_ids,
                        model=model,
                        pose_detections=pose_detections,
                        min_iou=pose_match_min_iou,
                    )

                for xyxy, track_id, cls_id, score in zip(
                    xyxy_list, track_ids, class_ids, scores
                ):
                    track_id = int(track_id)
                    class_name = class_name_from_id(model, int(cls_id))
                    score = float(score)
                    min_class_conf = class_conf_overrides.get(class_name, base_track_conf)
                    if score < min_class_conf:
                        continue
                    if not passes_shape_filter(
                        class_name=class_name,
                        xyxy=xyxy,
                        frame_shape=(frame.shape[0], frame.shape[1]),
                        filter_cfg=shape_filters_cfg,
                    ):
                        continue

                    bbox_tuple = tuple(float(v) for v in xyxy)
                    centroid = bbox_centroid(xyxy)
                    inside_gate = point_in_polygon(centroid, gate_polygon)

                    state = track_states.get(track_id)
                    prev_centroid: Optional[Tuple[float, float]] = None
                    prev_seen_frame = frame_index
                    prev_bbox: Optional[Tuple[float, float, float, float]] = None
                    if state is None:
                        state = TrackState(
                            class_name=class_name,
                            zone_points=deque(maxlen=motion_history_maxlen),
                            head_turn_history=deque(maxlen=head_turn_history_maxlen),
                            wrist_speed_history=deque(maxlen=wrist_history_maxlen),
                            last_seen_frame=frame_index,
                        )
                        track_states[track_id] = state
                    else:
                        prev_centroid = state.last_centroid
                        prev_seen_frame = state.last_seen_frame
                        prev_bbox = state.last_bbox
                        state.class_name = class_name
                        state.last_seen_frame = frame_index
                    state.seen_count += 1

                    speed_px_s = 0.0
                    if (
                        prev_centroid is not None
                        and frame_index > prev_seen_frame
                    ):
                        dt = (frame_index - prev_seen_frame) / max(1e-6, fps)
                        if dt > 0:
                            speed_px_s = float(
                                np.hypot(
                                    centroid[0] - prev_centroid[0],
                                    centroid[1] - prev_centroid[1],
                                )
                                / dt
                            )

                    seen_track_ids.add(track_id)
                    if inside_gate:
                        if state.zone_enter_time is None:
                            state.zone_enter_time = elapsed_seconds
                            state.zone_points.clear()
                        state.zone_points.append(centroid)
                    else:
                        state.zone_enter_time = None
                        state.zone_points.clear()
                        state.loiter_alerted = False
                        state.vehicle_alerted = False

                    identity_details: Dict[str, Any] = {}
                    person_identity_text = ""
                    if class_name == PERSON_CLASS and identity_enabled:
                        appearance_sig: Optional[np.ndarray] = None
                        clothing_tag = state.clothing_tag
                        if score >= identity_min_conf:
                            appearance_sig = extract_person_signature(frame, xyxy)
                            new_clothing_tag = describe_person_clothing(frame, xyxy)
                            if new_clothing_tag:
                                clothing_tag = new_clothing_tag

                        person_uid = track_to_person_uid.get(track_id, state.person_uid)
                        if person_uid is None:
                            best_uid: Optional[int] = None
                            best_sim = -1.0
                            if appearance_sig is not None:
                                for uid, info in person_gallery.items():
                                    last_seen = float(info.get("last_seen", -1e9))
                                    if elapsed_seconds - last_seen > identity_max_gap_seconds:
                                        continue
                                    sim = signature_similarity(
                                        appearance_sig,
                                        info.get("signature"),
                                    )
                                    if sim > best_sim:
                                        best_sim = sim
                                        best_uid = int(uid)
                            if best_uid is not None and best_sim >= identity_match_threshold:
                                person_uid = best_uid
                            else:
                                person_uid = int(next_person_uid)
                                next_person_uid += 1

                        state.person_uid = int(person_uid)
                        track_to_person_uid[track_id] = int(person_uid)
                        state.clothing_tag = clothing_tag
                        state.appearance_signature = appearance_sig

                        identity_info = person_gallery.get(int(person_uid))
                        if identity_info is None:
                            identity_info = {
                                "signature": appearance_sig,
                                "last_seen": elapsed_seconds,
                                "clothing_tag": clothing_tag,
                            }
                            person_gallery[int(person_uid)] = identity_info
                        else:
                            if appearance_sig is not None:
                                prev_sig = identity_info.get("signature")
                                if prev_sig is None:
                                    merged = appearance_sig
                                else:
                                    merged = (
                                        (1.0 - identity_ema_alpha) * prev_sig
                                        + identity_ema_alpha * appearance_sig
                                    )
                                    norm = float(np.linalg.norm(merged))
                                    if norm > 1e-6:
                                        merged = merged / norm
                                identity_info["signature"] = merged
                            identity_info["last_seen"] = elapsed_seconds
                            if clothing_tag:
                                identity_info["clothing_tag"] = clothing_tag

                        identity_details["person_uid"] = int(person_uid)
                        if clothing_tag:
                            identity_details["clothing_tag"] = clothing_tag

                        person_identity_text = f"P{int(person_uid)}"
                        if identity_show_clothing and clothing_tag:
                            person_identity_text += f" {clothing_tag}"
                    elif class_name != PERSON_CLASS and track_id in track_to_person_uid:
                        del track_to_person_uid[track_id]

                    draw_detection(
                        annotated,
                        xyxy,
                        track_id=track_id,
                        class_name=class_name,
                        score=score,
                        inside_gate=inside_gate,
                    )
                    if person_identity_text and args.show:
                        x1, y1, _, _ = [int(v) for v in xyxy]
                        cv2.putText(
                            annotated,
                            person_identity_text,
                            (x1, max(48, y1 - 34)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 230, 160),
                            2,
                            cv2.LINE_AA,
                        )

                    fence_distance_current: Optional[float] = None
                    near_fence = False
                    if fence_enabled and fence_segments and class_name in fence_classes:
                        fence_distance_current = bbox_to_polyline_distance(
                            bbox_tuple,
                            fence_segments,
                        )
                        fence_threshold = fence_distance_by_class.get(
                            class_name,
                            fence_distance_px,
                        )
                        near_fence = fence_distance_current <= fence_threshold

                        if near_fence:
                            if state.fence_near_start_time is None:
                                state.fence_near_start_time = elapsed_seconds
                            near_duration = elapsed_seconds - state.fence_near_start_time

                            if can_alert_now and (
                                near_duration >= fence_min_seconds
                                and elapsed_seconds - state.last_fence_proximity_alert_time
                                >= fence_cooldown_seconds
                            ):
                                trigger_event(
                                    event_type="fence_proximity",
                                    track_id=track_id,
                                    class_name=class_name,
                                    score=score,
                                    frame=annotated,
                                    source=args.source,
                                    details={
                                        "distance_px": round(float(fence_distance_current), 2),
                                        "threshold_px": float(fence_threshold),
                                        "near_seconds": round(float(near_duration), 2),
                                        "speed_px_s": round(float(speed_px_s), 2),
                                        **identity_details,
                                    },
                                    output_dirs=output_dirs,
                                    clip_buffer=clip_buffer,
                                    event_store=event_store,
                                    alerter=alerter,
                                    counters=event_counters,
                                )
                                state.last_fence_proximity_alert_time = elapsed_seconds
                        else:
                            state.fence_near_start_time = None

                        if near_fence and args.show:
                            x1, y1, _, _ = [int(v) for v in xyxy]
                            cv2.putText(
                                annotated,
                                f"fence:{float(fence_distance_current):.1f}px",
                                (x1, max(35, y1 - 24)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (0, 165, 255),
                                2,
                                cv2.LINE_AA,
                            )

                        if fence_impact_enabled and class_name in fence_impact_classes:
                            is_impact_like = (
                                near_fence
                                and fence_distance_current is not None
                                and fence_distance_current <= fence_impact_distance_px
                                and speed_px_s >= fence_impact_min_speed_px_s
                            )
                            if is_impact_like:
                                state.fence_impact_hits.append(elapsed_seconds)

                            while (
                                state.fence_impact_hits
                                and elapsed_seconds - state.fence_impact_hits[0]
                                > fence_impact_window_seconds
                            ):
                                state.fence_impact_hits.popleft()

                            if (
                                can_alert_now
                                and len(state.fence_impact_hits) >= fence_impact_min_hits
                                and elapsed_seconds - state.last_fence_impact_alert_time
                                >= fence_impact_cooldown_seconds
                            ):
                                trigger_event(
                                    event_type="fence_impact",
                                    track_id=track_id,
                                    class_name=class_name,
                                    score=score,
                                    frame=annotated,
                                    source=args.source,
                                    details={
                                        "distance_px": round(float(fence_distance_current or 0.0), 2),
                                        "impact_distance_px": float(fence_impact_distance_px),
                                        "speed_px_s": round(float(speed_px_s), 2),
                                        "min_speed_px_s": float(fence_impact_min_speed_px_s),
                                        "hits_in_window": int(len(state.fence_impact_hits)),
                                        "window_seconds": float(fence_impact_window_seconds),
                                        **identity_details,
                                    },
                                    output_dirs=output_dirs,
                                    clip_buffer=clip_buffer,
                                    event_store=event_store,
                                    alerter=alerter,
                                    counters=event_counters,
                                )
                                state.last_fence_impact_alert_time = elapsed_seconds
                                state.fence_impact_hits.clear()
                    else:
                        state.fence_near_start_time = None
                        state.fence_impact_hits.clear()

                    if (
                        line_cross_cfg.get("enabled", True)
                        and class_name in line_cross_classes
                        and state.last_centroid is not None
                    ):
                        direction = crossing_direction(
                            prev_point=state.last_centroid,
                            current_point=centroid,
                            line_p1=line_p1,
                            line_p2=line_p2,
                            inside_reference_point=inside_point,
                        )
                        direction_allowed = (
                            direction is not None
                            and (
                                line_cross_direction == "both"
                                or line_cross_direction == direction
                            )
                        )
                        if (
                            direction_allowed
                            and elapsed_seconds - state.last_cross_time
                            >= float(line_cross_cfg.get("cooldown_seconds", 5))
                        ):
                            subject_label = class_name
                            paired_track_id: Optional[int] = None
                            pair_distance_px: Optional[float] = None
                            if pair_person_bicycle and direction is not None:
                                for prev_cross in reversed(recent_crossings):
                                    delta_t = elapsed_seconds - float(prev_cross["time"])
                                    if delta_t > pair_window_seconds:
                                        break
                                    if prev_cross["direction"] != direction:
                                        continue
                                    classes = {str(prev_cross["class_name"]), class_name}
                                    if classes != {PERSON_CLASS, "bicycle"}:
                                        continue
                                    prev_centroid = prev_cross["centroid"]
                                    dist = float(
                                        np.hypot(
                                            centroid[0] - prev_centroid[0],
                                            centroid[1] - prev_centroid[1],
                                        )
                                    )
                                    if dist <= pair_max_distance_px:
                                        subject_label = "person_with_bicycle"
                                        paired_track_id = int(prev_cross["track_id"])
                                        pair_distance_px = round(dist, 2)
                                        break

                            if can_alert_now:
                                trigger_event(
                                    event_type="line_crossing",
                                    track_id=track_id,
                                    class_name=class_name,
                                    score=score,
                                    frame=annotated,
                                    source=args.source,
                                    details={
                                        "line": "entry_line",
                                        "direction": direction,
                                        "centroid": centroid,
                                        "subject_label": subject_label,
                                        "paired_track_id": paired_track_id,
                                        "pair_distance_px": pair_distance_px,
                                        **identity_details,
                                    },
                                    output_dirs=output_dirs,
                                    clip_buffer=clip_buffer,
                                    event_store=event_store,
                                    alerter=alerter,
                                    counters=event_counters,
                                )
                            state.last_cross_time = elapsed_seconds
                            recent_crossings.append(
                                {
                                    "time": elapsed_seconds,
                                    "track_id": track_id,
                                    "class_name": class_name,
                                    "direction": direction,
                                    "centroid": centroid,
                                }
                            )

                    if (
                        property_line_enabled
                        and property_line_p1 is not None
                        and property_line_p2 is not None
                        and property_line_inside is not None
                        and class_name in property_line_classes
                        and state.last_centroid is not None
                    ):
                        probe_pairs: List[
                            Tuple[str, Tuple[float, float], Tuple[float, float]]
                        ] = [("centroid", state.last_centroid, centroid)]
                        if prev_bbox is not None:
                            px1, py1, px2, py2 = prev_bbox
                            cx1, cy1, cx2, cy2 = bbox_tuple
                            probe_pairs.extend(
                                [
                                    ("right_mid", (px2, (py1 + py2) / 2.0), (cx2, (cy1 + cy2) / 2.0)),
                                    ("left_mid", (px1, (py1 + py2) / 2.0), (cx1, (cy1 + cy2) / 2.0)),
                                    (
                                        "bottom_center",
                                        ((px1 + px2) / 2.0, py2),
                                        ((cx1 + cx2) / 2.0, cy2),
                                    ),
                                ]
                            )

                        property_direction: Optional[str] = None
                        property_probe = "centroid"
                        current_inside_property: Optional[bool] = None
                        if property_line_edge == "left":
                            curr_probe_point = (bbox_tuple[0], (bbox_tuple[1] + bbox_tuple[3]) / 2.0)
                        elif property_line_edge == "center":
                            curr_probe_point = (
                                (bbox_tuple[0] + bbox_tuple[2]) / 2.0,
                                (bbox_tuple[1] + bbox_tuple[3]) / 2.0,
                            )
                        else:
                            curr_probe_point = (bbox_tuple[2], (bbox_tuple[1] + bbox_tuple[3]) / 2.0)
                        curr_side_for_state = point_side_of_line(
                            curr_probe_point,
                            property_line_p1,
                            property_line_p2,
                        )
                        inside_side_for_state = point_side_of_line(
                            property_line_inside,
                            property_line_p1,
                            property_line_p2,
                        )
                        if (
                            sign(curr_side_for_state) != 0
                            and sign(inside_side_for_state) != 0
                            and abs(curr_side_for_state) > property_line_edge_margin_px
                        ):
                            current_inside_property = (
                                sign(curr_side_for_state) == sign(inside_side_for_state)
                            )

                        for probe_name, prev_probe, curr_probe in probe_pairs:
                            candidate_direction = crossing_direction_with_margin(
                                prev_point=prev_probe,
                                current_point=curr_probe,
                                line_p1=property_line_p1,
                                line_p2=property_line_p2,
                                inside_reference_point=property_line_inside,
                                min_cross_distance_px=property_line_min_cross_distance,
                            )
                            if candidate_direction is None:
                                continue
                            property_direction = candidate_direction
                            property_probe = probe_name
                            break

                        if (
                            property_direction is None
                            and property_line_use_zone_transition
                            and prev_centroid is not None
                        ):
                            prev_inside_gate = point_in_polygon(prev_centroid, gate_polygon)
                            if prev_inside_gate != inside_gate:
                                property_direction = "inward" if inside_gate else "outward"
                                property_probe = "zone_transition"

                        if (
                            property_direction is None
                            and property_line_use_bbox_edge
                            and prev_bbox is not None
                        ):
                            px1, py1, px2, py2 = prev_bbox
                            cx1, cy1, cx2, cy2 = bbox_tuple
                            if property_line_edge == "left":
                                prev_edge_point = (px1, (py1 + py2) / 2.0)
                                curr_edge_point = (cx1, (cy1 + cy2) / 2.0)
                            elif property_line_edge == "center":
                                prev_edge_point = ((px1 + px2) / 2.0, (py1 + py2) / 2.0)
                                curr_edge_point = ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0)
                            else:
                                prev_edge_point = (px2, (py1 + py2) / 2.0)
                                curr_edge_point = (cx2, (cy1 + cy2) / 2.0)
                            prev_side = point_side_of_line(
                                prev_edge_point,
                                property_line_p1,
                                property_line_p2,
                            )
                            curr_side = point_side_of_line(
                                curr_edge_point,
                                property_line_p1,
                                property_line_p2,
                            )
                            inside_side = point_side_of_line(
                                property_line_inside,
                                property_line_p1,
                                property_line_p2,
                            )
                            prev_sign = sign(prev_side)
                            curr_sign = sign(curr_side)
                            inside_sign = sign(inside_side)
                            crossed = (
                                prev_sign != 0
                                and curr_sign != 0
                                and prev_sign != curr_sign
                            )
                            approached_inside = (
                                prev_sign != 0
                                and curr_sign != 0
                                and curr_sign == inside_sign
                                and abs(curr_side) <= property_line_edge_margin_px
                                and abs(curr_side) < abs(prev_side)
                            )
                            if crossed or approached_inside:
                                property_direction = (
                                    "inward" if curr_sign == inside_sign else "outward"
                                )
                                property_probe = "bbox_edge"

                        property_allowed = (
                            property_direction is not None
                            and (
                                property_line_direction == "both"
                                or property_line_direction == property_direction
                            )
                        )
                        if (
                            property_allowed
                            and property_direction == "inward"
                            and state.property_inside_state is True
                        ):
                            property_allowed = False
                        if (
                            property_allowed
                            and property_line_one_shot
                            and property_direction == "inward"
                            and state.property_inward_fired
                        ):
                            property_allowed = False
                        if (
                            property_allowed
                            and property_direction == "outward"
                            and state.property_inside_state is False
                        ):
                            property_allowed = False
                        if (
                            property_allowed
                            and elapsed_seconds - state.last_property_cross_time
                            >= property_line_cooldown
                            and elapsed_seconds - last_property_line_event_time
                            >= property_line_global_cooldown
                            and state.seen_count >= property_line_min_seen_frames
                        ):
                            if can_alert_now:
                                trigger_event(
                                    event_type="property_line_crossing",
                                    track_id=track_id,
                                    class_name=class_name,
                                    score=score,
                                    frame=annotated,
                                    source=args.source,
                                    details={
                                        "line": "property_line",
                                        "direction": property_direction,
                                        "centroid": centroid,
                                        "subject_label": class_name,
                                        "cross_probe": property_probe,
                                        **identity_details,
                                    },
                                    output_dirs=output_dirs,
                                    clip_buffer=clip_buffer,
                                    event_store=event_store,
                                    alerter=alerter,
                                    counters=event_counters,
                                )
                            state.last_property_cross_time = elapsed_seconds
                            state.property_inside_state = property_direction == "inward"
                            if property_direction == "inward":
                                state.property_inward_fired = True
                            elif property_direction == "outward":
                                state.property_inward_fired = False
                            last_property_line_event_time = elapsed_seconds
                        elif current_inside_property is not None:
                            state.property_inside_state = current_inside_property

                    if (
                        fence_line_enabled
                        and fence_line_p1 is not None
                        and fence_line_p2 is not None
                        and fence_line_inside is not None
                        and class_name in fence_line_classes
                        and state.last_centroid is not None
                        and (
                            near_fence
                            or not fence_line_require_near
                            or fence_line_appearance_as_crossing
                        )
                    ):
                        probe_pairs: List[
                            Tuple[str, Tuple[float, float], Tuple[float, float]]
                        ] = [("centroid", state.last_centroid, centroid)]
                        if prev_bbox is not None:
                            px1, py1, px2, py2 = prev_bbox
                            cx1, cy1, cx2, cy2 = bbox_tuple
                            probe_pairs.extend(
                                [
                                    ("right_mid", (px2, (py1 + py2) / 2.0), (cx2, (cy1 + cy2) / 2.0)),
                                    ("left_mid", (px1, (py1 + py2) / 2.0), (cx1, (cy1 + cy2) / 2.0)),
                                ]
                            )

                        fence_direction: Optional[str] = None
                        fence_probe = "centroid"
                        for probe_name, prev_probe, curr_probe in probe_pairs:
                            candidate_direction = crossing_direction_with_margin(
                                prev_point=prev_probe,
                                current_point=curr_probe,
                                line_p1=fence_line_p1,
                                line_p2=fence_line_p2,
                                inside_reference_point=fence_line_inside,
                                min_cross_distance_px=fence_line_min_cross_distance,
                            )
                            if candidate_direction is None:
                                continue
                            fence_direction = candidate_direction
                            fence_probe = probe_name
                            break

                        inferred_from_appearance = False
                        if (
                            fence_direction is None
                            and fence_line_appearance_as_crossing
                            and state.seen_count <= fence_line_appearance_max_seen_frames
                        ):
                            inside_side = sign(
                                point_side_of_line(centroid, fence_line_p1, fence_line_p2)
                            )
                            target_inside = sign(
                                point_side_of_line(
                                    fence_line_inside,
                                    fence_line_p1,
                                    fence_line_p2,
                                )
                            )
                            dist_to_fence_line = point_to_segment_distance(
                                centroid,
                                fence_line_p1,
                                fence_line_p2,
                            )
                            if (
                                inside_side != 0
                                and target_inside != 0
                                and inside_side == target_inside
                                and dist_to_fence_line <= max(
                                    fence_distance_by_class.get(class_name, fence_distance_px),
                                    fence_line_min_cross_distance * 2.0,
                                )
                            ):
                                fence_direction = "inward"
                                fence_probe = "appearance"
                                inferred_from_appearance = True

                        fence_allowed = (
                            fence_direction is not None
                            and (
                                fence_line_direction == "both"
                                or fence_line_direction == fence_direction
                            )
                        )
                        if (
                            fence_allowed
                            and elapsed_seconds - state.last_fence_line_cross_time
                            >= fence_line_cooldown
                        ):
                            if can_alert_now:
                                trigger_event(
                                    event_type="fence_line_crossing",
                                    track_id=track_id,
                                    class_name=class_name,
                                    score=score,
                                    frame=annotated,
                                    source=args.source,
                                    details={
                                        "line": "fence_line",
                                        "direction": fence_direction,
                                        "centroid": centroid,
                                        "subject_label": class_name,
                                        "require_near_fence": fence_line_require_near,
                                        "cross_probe": fence_probe,
                                        "inferred_from_appearance": inferred_from_appearance,
                                        **identity_details,
                                    },
                                    output_dirs=output_dirs,
                                    clip_buffer=clip_buffer,
                                    event_store=event_store,
                                    alerter=alerter,
                                    counters=event_counters,
                                )
                            state.last_fence_line_cross_time = elapsed_seconds

                    if (
                        posture_enabled
                        and pose_enabled
                        and class_name in posture_classes
                    ):
                        if posture_in_zone_only and not inside_gate:
                            state.crouch_start_time = None
                            state.head_turn_history.clear()
                        else:
                            pose_det = pose_by_track_id.get(track_id)
                            if pose_det is not None:
                                if crouch_enabled:
                                    crouch_ratio = compute_crouch_ratio(
                                        pose_det=pose_det,
                                        kpt_min_conf=pose_kpt_min_conf,
                                    )
                                    if (
                                        crouch_ratio is not None
                                        and crouch_ratio <= crouch_ratio_threshold
                                    ):
                                        if state.crouch_start_time is None:
                                            state.crouch_start_time = elapsed_seconds
                                        crouch_duration = elapsed_seconds - state.crouch_start_time
                                        if (
                                            crouch_duration >= crouch_min_seconds
                                            and elapsed_seconds - state.last_crouch_alert_time
                                            >= crouch_cooldown
                                            and can_alert_now
                                        ):
                                            trigger_event(
                                                event_type="posture_crouching",
                                                track_id=track_id,
                                                class_name=class_name,
                                                score=score,
                                                frame=annotated,
                                                source=args.source,
                                                details={
                                                    "crouch_ratio": round(crouch_ratio, 3),
                                                    "crouch_threshold": crouch_ratio_threshold,
                                                    "duration_seconds": round(crouch_duration, 2),
                                                    "min_seconds": crouch_min_seconds,
                                                },
                                                output_dirs=output_dirs,
                                                clip_buffer=clip_buffer,
                                                event_store=event_store,
                                                alerter=alerter,
                                                counters=event_counters,
                                            )
                                            state.last_crouch_alert_time = elapsed_seconds
                                    else:
                                        state.crouch_start_time = None

                                if look_enabled:
                                    head_turn = compute_head_turn(
                                        pose_det=pose_det,
                                        kpt_min_conf=pose_kpt_min_conf,
                                    )
                                    if head_turn is not None:
                                        state.head_turn_history.append((elapsed_seconds, head_turn))
                                        while (
                                            state.head_turn_history
                                            and elapsed_seconds - state.head_turn_history[0][0]
                                            > look_window_seconds
                                        ):
                                            state.head_turn_history.popleft()

                                        turns = [value for _, value in state.head_turn_history]
                                        sign_changes = count_sign_changes(
                                            values=turns,
                                            min_abs_turn=look_min_abs_turn,
                                        )
                                        if (
                                            sign_changes >= look_min_sign_changes
                                            and elapsed_seconds - state.last_look_alert_time
                                            >= look_cooldown
                                            and can_alert_now
                                        ):
                                            trigger_event(
                                                event_type="posture_looking_around",
                                                track_id=track_id,
                                                class_name=class_name,
                                                score=score,
                                                frame=annotated,
                                                source=args.source,
                                                details={
                                                    "sign_changes": int(sign_changes),
                                                    "window_seconds": look_window_seconds,
                                                    "min_sign_changes": look_min_sign_changes,
                                                    "head_turn_value": round(head_turn, 3),
                                                    "min_abs_turn": look_min_abs_turn,
                                                },
                                                output_dirs=output_dirs,
                                                clip_buffer=clip_buffer,
                                                event_store=event_store,
                                                alerter=alerter,
                                                counters=event_counters,
                                            )
                                            state.last_look_alert_time = elapsed_seconds

                                if aggr_enabled:
                                    left_wrist = _get_kpt(pose_det, 9, pose_kpt_min_conf)
                                    right_wrist = _get_kpt(pose_det, 10, pose_kpt_min_conf)
                                    dt_pose = None
                                    if state.last_pose_time is not None:
                                        dt_pose = max(1e-3, elapsed_seconds - state.last_pose_time)
                                        if dt_pose > 1.2:
                                            dt_pose = None

                                    wrist_speeds: List[float] = []
                                    if (
                                        dt_pose is not None
                                        and left_wrist is not None
                                        and state.last_left_wrist is not None
                                    ):
                                        wrist_speeds.append(
                                            float(
                                                np.hypot(
                                                    left_wrist[0] - state.last_left_wrist[0],
                                                    left_wrist[1] - state.last_left_wrist[1],
                                                )
                                                / dt_pose
                                            )
                                        )
                                    if (
                                        dt_pose is not None
                                        and right_wrist is not None
                                        and state.last_right_wrist is not None
                                    ):
                                        wrist_speeds.append(
                                            float(
                                                np.hypot(
                                                    right_wrist[0] - state.last_right_wrist[0],
                                                    right_wrist[1] - state.last_right_wrist[1],
                                                )
                                                / dt_pose
                                            )
                                        )

                                    if wrist_speeds:
                                        max_wrist_speed = max(wrist_speeds)
                                        state.wrist_speed_history.append(
                                            (elapsed_seconds, max_wrist_speed)
                                        )
                                        while (
                                            state.wrist_speed_history
                                            and elapsed_seconds - state.wrist_speed_history[0][0]
                                            > aggr_window_seconds
                                        ):
                                            state.wrist_speed_history.popleft()

                                        body_speed = 0.0
                                        if dt_pose is not None and state.last_centroid is not None:
                                            body_speed = float(
                                                np.hypot(
                                                    centroid[0] - state.last_centroid[0],
                                                    centroid[1] - state.last_centroid[1],
                                                )
                                                / dt_pose
                                            )

                                        hits = sum(
                                            1
                                            for _, speed_value in state.wrist_speed_history
                                            if speed_value >= aggr_min_wrist_speed
                                        )
                                        if (
                                            hits >= aggr_min_hits
                                            and body_speed <= aggr_max_body_speed
                                            and elapsed_seconds - state.last_aggressive_alert_time
                                            >= aggr_cooldown
                                            and can_alert_now
                                        ):
                                            trigger_event(
                                                event_type="posture_aggressive_gesture",
                                                track_id=track_id,
                                                class_name=class_name,
                                                score=score,
                                                frame=annotated,
                                                source=args.source,
                                                details={
                                                    "hits_in_window": int(hits),
                                                    "window_seconds": aggr_window_seconds,
                                                    "max_wrist_speed_px_s": round(max_wrist_speed, 2),
                                                    "min_wrist_speed_px_s": aggr_min_wrist_speed,
                                                    "body_speed_px_s": round(body_speed, 2),
                                                    "max_body_speed_px_s": aggr_max_body_speed,
                                                },
                                                output_dirs=output_dirs,
                                                clip_buffer=clip_buffer,
                                                event_store=event_store,
                                                alerter=alerter,
                                                counters=event_counters,
                                            )
                                            state.last_aggressive_alert_time = elapsed_seconds
                                            state.wrist_speed_history.clear()

                                    state.last_left_wrist = left_wrist
                                    state.last_right_wrist = right_wrist
                                    state.last_pose_time = elapsed_seconds

                    if (
                        loiter_cfg.get("enabled", True)
                        and class_name == PERSON_CLASS
                        and inside_gate
                        and state.zone_enter_time is not None
                    ):
                        dwell_seconds = elapsed_seconds - state.zone_enter_time
                        if (
                            dwell_seconds >= float(loiter_cfg["seconds"])
                            and not state.loiter_alerted
                            and can_alert_now
                        ):
                            trigger_event(
                                event_type="loitering",
                                track_id=track_id,
                                class_name=class_name,
                                score=score,
                                frame=annotated,
                                source=args.source,
                                details={
                                    "zone": "gate_zone",
                                    "dwell_seconds": round(dwell_seconds, 2),
                                    "threshold_seconds": float(loiter_cfg["seconds"]),
                                    **identity_details,
                                },
                                output_dirs=output_dirs,
                                clip_buffer=clip_buffer,
                                event_store=event_store,
                                alerter=alerter,
                                counters=event_counters,
                            )
                            state.loiter_alerted = True

                    if (
                        vehicle_cfg.get("enabled", True)
                        and class_name in VEHICLE_CLASSES
                        and inside_gate
                        and state.zone_enter_time is not None
                    ):
                        dwell_seconds = elapsed_seconds - state.zone_enter_time
                        avg_motion = average_motion(list(state.zone_points))
                        if (
                            dwell_seconds >= vehicle_seconds
                            and len(state.zone_points) >= vehicle_min_samples
                            and avg_motion <= vehicle_motion_threshold
                            and not state.vehicle_alerted
                            and can_alert_now
                        ):
                            trigger_event(
                                event_type="vehicle_stopped",
                                track_id=track_id,
                                class_name=class_name,
                                score=score,
                                frame=annotated,
                                source=args.source,
                                details={
                                    "zone": "gate_zone",
                                    "dwell_seconds": round(dwell_seconds, 2),
                                    "threshold_seconds": vehicle_seconds,
                                    "avg_motion_px_per_frame": round(avg_motion, 3),
                                    "motion_threshold_px_per_frame": vehicle_motion_threshold,
                                    **identity_details,
                                },
                                output_dirs=output_dirs,
                                clip_buffer=clip_buffer,
                                event_store=event_store,
                                alerter=alerter,
                                counters=event_counters,
                            )
                            state.vehicle_alerted = True

                    state.last_centroid = centroid
                    state.last_bbox = tuple(float(v) for v in xyxy)
                    state.last_score = score

            for tid, st in track_states.items():
                if tid in seen_track_ids:
                    continue
                missing_frames = frame_index - st.last_seen_frame
                if (
                    0 < missing_frames <= draw_lost_for_frames
                    and st.last_bbox is not None
                    and st.class_name in {"person", "dog", "bicycle"}
                ):
                    draw_tracking_hold(
                        annotated,
                        st.last_bbox,
                        track_id=tid,
                        class_name=st.class_name,
                        score=st.last_score,
                        missing_frames=missing_frames,
                    )

            stale_ids = [
                tid
                for tid, st in track_states.items()
                if frame_index - st.last_seen_frame > max_missing_frames
            ]
            for tid in stale_ids:
                stale_state = track_states[tid]
                if stale_state.person_uid is not None:
                    info = person_gallery.get(int(stale_state.person_uid))
                    if info is not None:
                        info["last_seen"] = elapsed_seconds
                if tid in track_to_person_uid:
                    del track_to_person_uid[tid]
                del track_states[tid]

            if args.show:
                seek_ui["bar_rect"] = draw_timeline(
                    annotated,
                    frame_index,
                    total_frames,
                    fps,
                    paused=paused,
                )
                seek_ui["fast_button_rect"] = draw_fast_button(annotated, fast_mode=fast_mode)
                seek_ui["pause_button_rect"] = draw_pause_button(
                    annotated,
                    paused=paused,
                    anchor_rect=seek_ui["fast_button_rect"],
                )
                preview_history.append(annotated.copy())
                preview_index = len(preview_history) - 1
                cv2.imshow(window_name, preview_history[preview_index])
                stop_requested = False
                seek_requested = False
                while True:
                    if paused:
                        wait_ms = 30
                    elif realtime_lock and is_seekable_source:
                        # Realtime-lock already controls pace with frame skipping.
                        wait_ms = 1
                    else:
                        target_delay_ms = (
                            display_delay_ms
                            if not fast_mode
                            else max(1.0, display_delay_ms / fast_speed_multiplier)
                        )
                        processing_ms = (time.perf_counter() - frame_loop_started_at) * 1000.0
                        wait_ms = max(1, int(round(target_delay_ms - processing_ms)))
                    key = cv2.waitKey(wait_ms) & 0xFF

                    if key == 255 and not paused:
                        break

                    if key == ord("q"):
                        print("[INFO] Corte manual con tecla q.")
                        stop_requested = True
                        break

                    if is_seekable_source and seek_ui.get("seek_pending_frame") is not None:
                        seek_requested = True
                        break

                    if seek_ui.get("fast_toggle_pending", False):
                        seek_ui["fast_toggle_pending"] = False
                        _toggle_fast_mode()
                        _reset_realtime_anchor()
                        continue

                    if seek_ui.get("pause_toggle_pending", False):
                        seek_ui["pause_toggle_pending"] = False
                        paused = not paused
                        if not paused:
                            _reset_realtime_anchor()
                            preview_index = len(preview_history) - 1
                            cv2.imshow(window_name, preview_history[preview_index])
                            break
                        continue

                    if key in (ord(" "), ord("p"), ord("P")):
                        paused = not paused
                        if not paused:
                            _reset_realtime_anchor()
                            preview_index = len(preview_history) - 1
                            cv2.imshow(window_name, preview_history[preview_index])
                            break
                        continue

                    if key in (ord("f"), ord("F")):
                        _toggle_fast_mode()
                        _reset_realtime_anchor()
                        continue

                    if key in (ord("r"), ord("R")) and is_seekable_source:
                        realtime_lock = not realtime_lock
                        print(
                            "[INFO] Realtime-lock "
                            + ("ACTIVO" if realtime_lock else "INACTIVO")
                        )
                        _reset_realtime_anchor()
                        continue

                    if key == ord("n") and paused:
                        if preview_index < len(preview_history) - 1:
                            preview_index += 1
                            cv2.imshow(window_name, preview_history[preview_index])
                            continue
                        break

                    if key == ord("b") and paused:
                        if preview_index > 0:
                            preview_index -= 1
                            cv2.imshow(window_name, preview_history[preview_index])
                        continue

                    if not paused:
                        break

                if stop_requested:
                    break
                if seek_requested:
                    continue

    finally:
        capture.release()
        if args.show:
            cv2.destroyAllWindows()

    remaining = clip_buffer.finalize_pending()
    for clip_path in remaining:
        print(f"[INFO] Clip finalizado al cerrar stream: {clip_path}")

    print(
        f"[DONE] frames={frame_index} | total_events={sum(event_counters.values())} "
        f"| counters={dict(event_counters)}"
    )


if __name__ == "__main__":
    main()
