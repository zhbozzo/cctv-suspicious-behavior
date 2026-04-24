from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]
EPSILON = 1e-6


def to_point(value: Sequence[float]) -> Point:
    if len(value) != 2:
        raise ValueError(f"Expected [x, y], got: {value}")
    return float(value[0]), float(value[1])


def load_polygon(zone_config: dict) -> List[Point]:
    if "polygon" in zone_config:
        polygon = [to_point(p) for p in zone_config["polygon"]]
        if len(polygon) < 3:
            raise ValueError("Polygon needs at least 3 points.")
        return polygon

    if "rect" in zone_config:
        rect = zone_config["rect"]
        if len(rect) != 4:
            raise ValueError("Rect must be [x1, y1, x2, y2].")
        x1, y1, x2, y2 = [float(v) for v in rect]
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    raise ValueError("Zone must define either `polygon` or `rect`.")


def _point_on_segment(point: Point, a: Point, b: Point) -> bool:
    px, py = point
    ax, ay = a
    bx, by = b

    cross = (py - ay) * (bx - ax) - (px - ax) * (by - ay)
    if abs(cross) > EPSILON:
        return False

    dot = (px - ax) * (px - bx) + (py - ay) * (py - by)
    return dot <= EPSILON


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    x, y = point
    inside = False
    n = len(polygon)

    for i in range(n):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % n]
        x1, y1 = p1
        x2, y2 = p2

        if _point_on_segment(point, p1, p2):
            return True

        intersects = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / ((y2 - y1) + EPSILON) + x1
        )
        if intersects:
            inside = not inside

    return inside


def point_side_of_line(point: Point, line_p1: Point, line_p2: Point) -> float:
    x, y = point
    x1, y1 = line_p1
    x2, y2 = line_p2
    return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)


def sign(value: float, eps: float = EPSILON) -> int:
    if value > eps:
        return 1
    if value < -eps:
        return -1
    return 0


def is_crossing_towards_inside(
    prev_point: Point,
    current_point: Point,
    line_p1: Point,
    line_p2: Point,
    inside_reference_point: Point,
) -> bool:
    inside_side = sign(point_side_of_line(inside_reference_point, line_p1, line_p2))
    if inside_side == 0:
        raise ValueError("inside_reference_point cannot be on the line.")

    prev_side = sign(point_side_of_line(prev_point, line_p1, line_p2))
    curr_side = sign(point_side_of_line(current_point, line_p1, line_p2))

    if prev_side == 0 or curr_side == 0:
        return False
    if prev_side == curr_side:
        return False
    return curr_side == inside_side


def crossing_direction(
    prev_point: Point,
    current_point: Point,
    line_p1: Point,
    line_p2: Point,
    inside_reference_point: Point,
) -> str | None:
    inside_side = sign(point_side_of_line(inside_reference_point, line_p1, line_p2))
    if inside_side == 0:
        raise ValueError("inside_reference_point cannot be on the line.")

    prev_side = sign(point_side_of_line(prev_point, line_p1, line_p2))
    curr_side = sign(point_side_of_line(current_point, line_p1, line_p2))

    if prev_side == 0 or curr_side == 0 or prev_side == curr_side:
        return None
    if curr_side == inside_side:
        return "inward"
    return "outward"


def bbox_centroid(xyxy: Iterable[float]) -> Point:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def average_motion(points: Sequence[Point]) -> float:
    if len(points) < 2:
        return float("inf")

    total = 0.0
    for p1, p2 in zip(points, points[1:]):
        total += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    return total / (len(points) - 1)


def bbox_iou(box_a: Box, box_b: Box) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def point_to_segment_distance(point: Point, a: Point, b: Point) -> float:
    px, py = point
    ax, ay = a
    bx, by = b
    abx = bx - ax
    aby = by - ay
    denom = (abx * abx) + (aby * aby)
    if denom <= EPSILON:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = max(0.0, min(1.0, t))
    cx = ax + t * abx
    cy = ay + t * aby
    return math.hypot(px - cx, py - cy)


def _orientation(a: Point, b: Point, c: Point) -> int:
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return sign(cross)


def segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> bool:
    o1 = _orientation(a1, a2, b1)
    o2 = _orientation(a1, a2, b2)
    o3 = _orientation(b1, b2, a1)
    o4 = _orientation(b1, b2, a2)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and _point_on_segment(b1, a1, a2):
        return True
    if o2 == 0 and _point_on_segment(b2, a1, a2):
        return True
    if o3 == 0 and _point_on_segment(a1, b1, b2):
        return True
    if o4 == 0 and _point_on_segment(a2, b1, b2):
        return True
    return False


def segment_to_segment_distance(a1: Point, a2: Point, b1: Point, b2: Point) -> float:
    if segments_intersect(a1, a2, b1, b2):
        return 0.0
    return min(
        point_to_segment_distance(a1, b1, b2),
        point_to_segment_distance(a2, b1, b2),
        point_to_segment_distance(b1, a1, a2),
        point_to_segment_distance(b2, a1, a2),
    )


def bbox_edges(box: Box) -> List[Tuple[Point, Point]]:
    x1, y1, x2, y2 = box
    return [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]


def bbox_to_segment_distance(box: Box, seg_p1: Point, seg_p2: Point) -> float:
    return min(
        segment_to_segment_distance(edge_p1, edge_p2, seg_p1, seg_p2)
        for edge_p1, edge_p2 in bbox_edges(box)
    )


def bbox_to_polyline_distance(
    box: Box,
    segments: Sequence[Tuple[Point, Point]],
) -> float:
    if not segments:
        return float("inf")
    return min(
        bbox_to_segment_distance(box, seg_p1, seg_p2)
        for seg_p1, seg_p2 in segments
    )
