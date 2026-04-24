from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List

import cv2
import numpy as np


@dataclass
class PendingClip:
    output_path: Path
    frames: List[np.ndarray] = field(default_factory=list)
    remaining_post_frames: int = 0


class ClipBuffer:
    def __init__(
        self,
        pre_seconds: float,
        post_seconds: float,
        fps: float,
        codec: str = "mp4v",
    ) -> None:
        self.fps = max(1.0, float(fps))
        self.pre_frames = max(1, int(round(float(pre_seconds) * self.fps)))
        self.post_frames = max(0, int(round(float(post_seconds) * self.fps)))
        self.codec = codec

        self._rolling_buffer: Deque[np.ndarray] = deque(maxlen=self.pre_frames)
        self._pending: Dict[str, PendingClip] = {}

    def add_frame(self, frame: np.ndarray) -> List[Path]:
        frame_copy = frame.copy()
        self._rolling_buffer.append(frame_copy)

        completed: List[Path] = []
        for event_id, pending in list(self._pending.items()):
            if pending.remaining_post_frames > 0:
                pending.frames.append(frame_copy.copy())
                pending.remaining_post_frames -= 1

            if pending.remaining_post_frames <= 0:
                self._write_clip(pending.output_path, pending.frames)
                completed.append(pending.output_path)
                del self._pending[event_id]

        return completed

    def start_event(self, event_id: str, output_path: str | Path) -> None:
        if event_id in self._pending:
            return

        clip = PendingClip(
            output_path=Path(output_path),
            frames=[f.copy() for f in self._rolling_buffer],
            remaining_post_frames=self.post_frames,
        )

        if clip.remaining_post_frames <= 0:
            self._write_clip(clip.output_path, clip.frames)
            return

        self._pending[event_id] = clip

    def finalize_pending(self) -> List[Path]:
        completed: List[Path] = []
        for event_id, pending in list(self._pending.items()):
            self._write_clip(pending.output_path, pending.frames)
            completed.append(pending.output_path)
            del self._pending[event_id]
        return completed

    def _write_clip(self, output_path: Path, frames: List[np.ndarray]) -> None:
        if not frames:
            return

        output_path.parent.mkdir(parents=True, exist_ok=True)
        height, width = frames[0].shape[:2]

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*self.codec),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {output_path}")

        try:
            for frame in frames:
                if frame.shape[0] != height or frame.shape[1] != width:
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
        finally:
            writer.release()
