"""
Active liveness detection based on ORB feature comparison between
two captures at different distances.

Algorithm logic:
  Real face  - moving closer creates genuine 3D perspective shift
              - ORB descriptors differ significantly - LOW similarity
  Spoofed face (photo/screen) - flat surface, scaling only
              - ORB descriptors nearly identical - HIGH similarity

Flow:
  State 0: User positions face in Box1 (smaller  - face further away)
  State 1: User positions face in Box2 (larger   - face closer)
  State 2: Compute ORB similarity - verdict
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class LivenessChecker:
    # States
    STATE_WAIT_BOX1  = 0   # waiting for face to stabilise in box1
    STATE_WAIT_BOX2  = 1   # waiting for face to stabilise in box2
    STATE_PROCESSING = 2   # computing result (transient)
    STATE_DONE       = 3   # final result ready

    # Tunable parameters
    SIMILARITY_THRESHOLD = 0.40  # below - real face, above - spoof
    KEYPOINT_MIN         = 200   # minimum keypoints required in frame2
    STABILITY_FRAMES     = 18    # frames face must be stable before capture
    IOU_ENTER_THRESHOLD  = 0.65  # min IoU to start stability counter
    IOU_LEAVE_THRESHOLD  = 0.50  # below this - reset counter

    # Box sizes relative to frame (width_ratio, height_ratio)
    BOX1_SIZE = (0.28, 0.46)   # face further away - smaller
    BOX2_SIZE = (0.42, 0.68)   # face closer       - larger

    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=4000)
        self.bf  = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset()

    # Public API

    def reset(self):
        self.state        = self.STATE_WAIT_BOX1
        self.stable_count = 0
        self.des1         = None
        self.kp1          = None
        self.result       = None
        logger.info("LivenessChecker reset to STATE_WAIT_BOX1")

    def get_target_boxes(self, frame_w: int, frame_h: int):
        """
        Returns absolute pixel boxes [x, y, w, h] centred in the frame.
        """
        def make_box(size):
            bw = int(frame_w * size[0])
            bh = int(frame_h * size[1])
            bx = (frame_w - bw) // 2
            by = (frame_h - bh) // 2
            return [bx, by, bw, bh]

        return make_box(self.BOX1_SIZE), make_box(self.BOX2_SIZE)

    def process_frame(self, frame: np.ndarray, face_bbox):
        """
        Process one video frame.

        Args:
            frame     : BGR numpy array
            face_bbox : [x1, y1, x2, y2] of the largest detected face, or None

        Returns:
            dict:
                state           - current state int
                instruction     - 'box1' | 'box2' | 'done'
                stable_progress - 0‥100 %
                result          - None or dict with 'live' key (when done)
        """
        h, w = frame.shape[:2]
        box1, box2 = self.get_target_boxes(w, h)

        out = {
            "state":           self.state,
            "instruction":     None,
            "stable_progress": 0,
            "result":          None,
        }

        if self.state == self.STATE_DONE:
            out["instruction"] = "done" # type: ignore
            out["result"]      = self.result
            return out

        active_box = box1 if self.state == self.STATE_WAIT_BOX1 else box2
        out["instruction"] = "box1" if self.state == self.STATE_WAIT_BOX1 else "box2" # type: ignore

        # Stability tracking
        if face_bbox is not None:
            iou = self._iou(face_bbox, active_box)
            if iou >= self.IOU_ENTER_THRESHOLD:
                self.stable_count += 1
            elif iou < self.IOU_LEAVE_THRESHOLD:
                self.stable_count = max(0, self.stable_count - 3)
        else:
            self.stable_count = max(0, self.stable_count - 2)

        self.stable_count = min(self.stable_count, self.STABILITY_FRAMES)
        progress = int(self.stable_count / self.STABILITY_FRAMES * 100)
        out["stable_progress"] = progress

        # Trigger capture when stable
        if self.stable_count >= self.STABILITY_FRAMES:
            self.stable_count = 0

            if self.state == self.STATE_WAIT_BOX1:
                self._capture_box1(frame, box1, box2)
                self.state = self.STATE_WAIT_BOX2
                out["instruction"] = "box2" # type: ignore

            elif self.state == self.STATE_WAIT_BOX2:
                verdict = self._capture_box2_and_decide(frame, box2)
                self.result = verdict
                self.state  = self.STATE_DONE
                out["result"]      = self.result # type: ignore
                out["instruction"] = "done" # type: ignore

        out["state"] = self.state
        return out

    # Private helpers

    def _capture_box1(self, frame, box1, box2):
        """Crop face at Box1, resize to Box2 size, extract ORB features."""
        x, y, bw, bh = box1
        cropped  = frame[y : y + bh, x : x + bw]
        gray     = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        equ      = cv2.equalizeHist(gray)

        # Resize to Box2 dimensions so both ORB sets live in the same scale space.
        # This removes the trivial scale difference and leaves only perspective info.
        target_w, target_h = box2[2], box2[3]
        equ_resized = cv2.resize(equ, (target_w, target_h),
                                 interpolation=cv2.INTER_AREA)

        self.kp1, self.des1 = self.orb.detectAndCompute(equ_resized, None)
        kcount = len(self.kp1) if self.kp1 else 0
        logger.info(f"[BOX1 captured] keypoints={kcount}")

    def _capture_box2_and_decide(self, frame, box2):
        """Crop face at Box2, extract ORB features, compare with Box1."""
        x, y, bw, bh = box2
        cropped = frame[y : y + bh, x : x + bw]
        gray    = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        equ     = cv2.equalizeHist(gray)

        kp2, des2 = self.orb.detectAndCompute(equ, None)
        kcount    = len(kp2) if kp2 else 0
        logger.info(f"[BOX2 captured] keypoints={kcount}")

        return self._compute_result(des2, kcount)

    def _compute_result(self, des2, kcount2):
        if self.des1 is None or des2 is None or len(self.des1) < 10 or len(des2) < 10:
            logger.warning("Insufficient descriptors for comparison")
            return {"live": False, "reason": "insufficient_features",
                    "similarity": None, "keypoints2": kcount2}

        # Too few keypoints in close-up frame - probably a blurry printed photo
        if kcount2 < self.KEYPOINT_MIN:
            logger.info(f"Spoof: low keypoints ({kcount2} < {self.KEYPOINT_MIN})")
            return {"live": False, "reason": "low_keypoints",
                    "similarity": None, "keypoints2": kcount2}

        # kNN match with Lowe's ratio test
        try:
            matches = self.bf.knnMatch(self.des1, trainDescriptors=des2, k=2)
        except cv2.error as exc:
            logger.error(f"BFMatcher error: {exc}")
            return {"live": False, "reason": "matching_error",
                    "similarity": None, "keypoints2": kcount2}

        if not matches:
            return {"live": False, "reason": "no_matches",
                    "similarity": None, "keypoints2": kcount2}

        good   = [m for m, n in matches if m.distance < 0.75 * n.distance]
        similarity = len(good) / len(matches)

        logger.info(
            f"good={len(good)}/{len(matches)}, "
            f"similarity={similarity:.4f}, "
            f"threshold={self.SIMILARITY_THRESHOLD}"
        )

        is_live = similarity < self.SIMILARITY_THRESHOLD
        logger.info(f"Verdict: {'LIVE' if is_live else 'SPOOF'}")

        return {
            "live":         is_live,
            "reason":       "ok",
            "similarity":   round(float(similarity), 4),
            "good_matches": len(good),
            "total_matches": len(matches),
            "keypoints2":   kcount2,
        }

    @staticmethod
    def _iou(face_box, target_box):
        """
        face_box   : [x1, y1, x2, y2]
        target_box : [x, y, w, h]
        """
        fx1, fy1, fx2, fy2 = face_box
        tx, ty, tw, th = target_box
        tx2, ty2 = tx + tw, ty + th

        ix1 = max(fx1, tx);  iy1 = max(fy1, ty)
        ix2 = min(fx2, tx2); iy2 = min(fy2, ty2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter       = (ix2 - ix1) * (iy2 - iy1)
        face_area   = (fx2 - fx1) * (fy2 - fy1)
        target_area = tw * th
        union       = face_area + target_area - inter

        return float(inter) / (union + 1e-6)
