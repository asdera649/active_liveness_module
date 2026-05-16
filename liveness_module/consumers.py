"""
Django Channels WebSocket consumer for active liveness detection.

Message protocol (client - server):
    { "type": "frame",  "frame": "<base64 JPEG data URL>" }
    { "type": "reset" }
    { "type": "ping"  }

Message protocol (server - client):
    {
        "type":           "state",
        "state":          0|1|2|3,
        "instruction":    "box1"|"box2"|"done",
        "stable_progress": 0..100,
        "face_detected":  true|false,
        "boxes": {
            "box1": [x, y, w, h],
            "box2": [x, y, w, h]
        },
        "frame_size": { "w": int, "h": int },
        "liveness_result": null | {
            "live":         bool,
            "reason":       str,
            "similarity":   float|null,
            ...
        }
    }
    { "type": "error", "message": str }
    { "type": "pong" }
"""

import base64
import json
import logging
import time

import cv2
import numpy as np
from asgiref.sync import sync_to_async
from channels.generic.websocket import AsyncWebsocketConsumer

from .face_detector import FaceDetector
from .liveness_checker import LivenessChecker

logger = logging.getLogger(__name__)

# Shared singleton detector (loaded once per worker process)
_detector = None

def _get_detector():
    global _detector
    if _detector is None:
        _detector = FaceDetector()
    return _detector


class LivenessConsumer(AsyncWebsocketConsumer):

    async def connect(self):
        await self.accept()
        self.checker     = LivenessChecker()
        self.detector    = _get_detector()
        self.frame_count = 0
        self._last_frame = 0.0
        logger.info(f"Liveness WS connected  channel={self.channel_name}  "
                    f"detector={self.detector.backend}")
        # Tell client we're ready
        await self._send({
            "type":        "ready",
            "backend":     self.detector.backend,
            "state":       LivenessChecker.STATE_WAIT_BOX1,
            "instruction": "box1",
        })

    async def disconnect(self, close_code):
        logger.info(f"Liveness WS disconnected  code={close_code}")

    async def receive(self, text_data=None, bytes_data=None):
        if not text_data:
            return
        try:
            data = json.loads(text_data)
        except json.JSONDecodeError:
            await self._send_error("invalid JSON")
            return

        msg_type = data.get("type")

        if msg_type == "frame":
            await self._handle_frame(data)
        elif msg_type == "reset":
            self.checker.reset()
            self.frame_count = 0
            await self._send({
                "type":        "state",
                "state":       LivenessChecker.STATE_WAIT_BOX1,
                "instruction": "box1",
                "stable_progress": 0,
            })
        elif msg_type == "ping":
            await self._send({"type": "pong"})

    async def _handle_frame(self, data):
        # Rate-limit to ≈15 fps maximum to avoid overloading the worker
        now = time.monotonic()
        if now - self._last_frame < 0.065:
            return
        self._last_frame = now

        raw_b64 = data.get("frame", "")
        if not raw_b64:
            return

        # Offload CPU work to the thread pool
        frame = await sync_to_async(self._decode_frame)(raw_b64)
        if frame is None:
            await self._send_error("frame decode failed")
            return

        self.frame_count += 1

        # Face detection
        boxes      = await sync_to_async(self.detector.detect)(frame)
        face_bbox  = self.detector.get_largest_face(boxes)

        # Liveness state machine
        result = await sync_to_async(self.checker.process_frame)(frame, face_bbox)

        # Build response
        h, w        = frame.shape[:2]
        box1, box2  = self.checker.get_target_boxes(w, h)

        response = {
            "type":           "state",
            "state":          result["state"],
            "instruction":    result["instruction"],
            "stable_progress": result["stable_progress"],
            "face_detected":  face_bbox is not None,
            "frame_size":     {"w": w, "h": h},
            "boxes": {
                "box1": box1,
                "box2": box2,
            },
            "liveness_result": result.get("result"),
        }

        await self._send(response)

    @staticmethod
    def _decode_frame(b64_string: str):
        """Decode base64 data-URL or plain base64 to BGR numpy array."""
        try:
            if "," in b64_string:
                b64_string = b64_string.split(",", 1)[1]
            raw   = base64.b64decode(b64_string)
            arr   = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame
        except Exception as exc:
            logger.warning(f"Frame decode error: {exc}")
            return None

    async def _send(self, payload: dict):
        try:
            await self.send(text_data=json.dumps(payload, default=float))
        except Exception as exc:
            logger.error(f"WS send error: {exc}")

    async def _send_error(self, message: str):
        await self._send({"type": "error", "message": message})
