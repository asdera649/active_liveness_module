"""
Face detector with multiple backends.

Priority order:
  1. MTCNN            – best accuracy, already in the main project
  2. Caffe RetinaFace – if paths are configured in Django settings
  3. OpenCV Haar      – universal fallback

All backends return the same format: list of [x1, y1, x2, y2].
The class is a singleton so the model is loaded only once per process.
"""

import logging
import threading

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FaceDetector:
    _instance = None
    _cls_lock  = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._cls_lock:
                if cls._instance is None:
                    obj = super().__new__(cls)
                    obj._ready = False
                    cls._instance = obj
        return cls._instance

    def __init__(self):
        if self._ready:
            return
        with self._cls_lock:
            if self._ready:
                return
            self._detect_lock = threading.Lock()
            self._backend     = None
            self._detector    = None
            self._init_detector()
            self._ready = True

    # Init

    def _init_detector(self):
        if self._try_mtcnn():
            return
        if self._try_caffe_retina():
            return
        self._try_haar()

    def _try_mtcnn(self):
        try:
            from mtcnn import MTCNN
            self._detector = MTCNN()
            self._backend  = "mtcnn"
            logger.info("FaceDetector: using MTCNN")
            return True
        except Exception as e:
            logger.warning(f"MTCNN not available: {e}")
            return False

    def _try_caffe_retina(self):
        """
        Uses the Caffe RetinaFace (deploy.prototxt + .caffemodel).
        Paths come from Django settings:
            LIVENESS_RETINA_PROTOTXT  = '/path/to/deploy.prototxt'
            LIVENESS_RETINA_MODEL     = '/path/to/Widerface-RetinaFace.caffemodel'
        """
        try:
            from django.conf import settings
            proto = getattr(settings, "LIVENESS_RETINA_PROTOTXT", None)
            model = getattr(settings, "LIVENESS_RETINA_MODEL", None)
            if not proto or not model:
                return False

            import os
            if not os.path.exists(proto) or not os.path.exists(model):
                logger.warning("Caffe RetinaFace: model files not found")
                return False

            net = cv2.dnn.readNetFromCaffe(proto, model)
            self._detector = net
            self._backend  = "caffe_retina"
            logger.info("FaceDetector: using Caffe RetinaFace")
            return True
        except Exception as e:
            logger.warning(f"Caffe RetinaFace not available: {e}")
            return False

    def _try_haar(self):
        try:
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self._detector = cascade
            self._backend  = "haar"
            logger.info("FaceDetector: using OpenCV Haar Cascade (fallback)")
        except Exception as e:
            logger.error(f"Haar fallback failed: {e}")
            self._backend = "none"

    # Public API

    def detect(self, frame: np.ndarray) -> list:
        """
        Returns list of [x1, y1, x2, y2] bounding boxes (int).
        Thread-safe.
        """
        if self._backend == "none" or frame is None:
            return []
        with self._detect_lock:
            try:
                if self._backend == "mtcnn":
                    return self._detect_mtcnn(frame)
                elif self._backend == "caffe_retina":
                    return self._detect_caffe(frame)
                else:
                    return self._detect_haar(frame)
            except Exception as e:
                logger.error(f"Detection error [{self._backend}]: {e}")
                return []

    def get_largest_face(self, boxes: list):
        """Return the [x1,y1,x2,y2] box with largest area, or None."""
        if not boxes:
            return None
        return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

    @property
    def backend(self):
        return self._backend

    # Backend implementations

    def _detect_mtcnn(self, frame):
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.detect_faces(rgb)
        boxes   = []
        for r in results:
            if r["confidence"] < 0.90:
                continue
            x, y, w, h = r["box"]
            x = max(0, x)
            y = max(0, y)
            boxes.append([x, y, x + w, y + h])
        return boxes

    def _detect_caffe(self, frame):
        """
        Widerface-RetinaFace caffe model inference via cv2.dnn.
        Input size 300×300, pixel mean (104, 117, 123).
        """
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, scalefactor=1.0, size=(300, 300),
            mean=(104, 117, 123), swapRB=False, crop=False
        )
        self._detector.setInput(blob)
        detections = self._detector.forward()  # shape (1,1,N,7)

        boxes = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < 0.5:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w, x2); y2 = min(h, y2)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
        return boxes

    def _detect_haar(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )
        if len(faces) == 0:
            return []
        return [[x, y, x + w, y + h] for x, y, w, h in faces]
