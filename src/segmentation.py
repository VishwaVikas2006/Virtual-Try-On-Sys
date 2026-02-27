"""
Human Parsing / Segmentation Module

Provides semantic body-part segmentation for CP-VTON+ preprocessing.
Uses MediaPipe Selfie Segmentation + pose-based body-part parsing
to generate VITON-compatible human parsing maps.

Parsing labels (matching VITON/LIP convention):
    0  - Background
    1  - Hair
    2  - Face / Head skin
    3  - Upper clothes  (region to be replaced)
    4  - Arms / Hands
    5  - Lower body (pants, skirt, legs)
    6  - Shoes / Feet
    9  - Torso skin (neck, décolletage)
    14 - Left arm
    15 - Right arm
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Tuple, Dict
from .pose_detection import PoseDetector, Landmark
from .utils.logger import logger


# ──────────────────────────────────────────────────────────────────
# Parsing label constants (LIP-compatible subset)
# ──────────────────────────────────────────────────────────────────
LABEL_BG         = 0
LABEL_HAIR       = 1
LABEL_FACE       = 2
LABEL_UPPER      = 3   # upper-clothes – masked for try-on
LABEL_ARM_LEFT   = 14
LABEL_ARM_RIGHT  = 15
LABEL_LOWER_BODY = 5
LABEL_SHOES      = 6
LABEL_TORSO_SKIN = 9

# Labels that are masked out in the agnostic representation
AGNOSTIC_MASK_LABELS = {LABEL_UPPER, LABEL_ARM_LEFT, LABEL_ARM_RIGHT}


class HumanParser:
    """
    Produces a per-pixel semantic parsing map from a person image
    using MediaPipe Selfie Segmentation + pose-landmark-based analysis.

    This is *not* a full LIP network, but it produces a parsing map
    that is close enough for CP-VTON+ to work well.
    """

    def __init__(self):
        # MediaPipe Selfie Segmentation (model 1 = landscape/close-up)
        self.selfie_seg = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=1
        )
        logger.info("HumanParser initialized (MediaPipe Selfie Segmentation)")

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def parse(
        self,
        image: np.ndarray,
        pose_detector: PoseDetector,
    ) -> np.ndarray:
        """
        Generate a semantic parsing map for the given image.

        Args:
            image:         BGR uint8 image
            pose_detector: PoseDetector that already called .detect() on *image*

        Returns:
            parsing_map: (H, W) uint8 array with label per pixel
        """
        h, w = image.shape[:2]

        # 1. Person vs background mask  (float32, 0-1)
        person_mask = self._get_person_mask(image)

        # 2. Build parsing map starting from background
        parsing = np.full((h, w), LABEL_BG, dtype=np.uint8)

        if not pose_detector.is_pose_detected():
            # No pose → treat entire person mask as upper clothes
            parsing[person_mask > 0.5] = LABEL_UPPER
            return parsing

        # 3. Face / head region
        face_mask = self._make_face_mask(pose_detector, h, w)

        # 4. Hair region (person mask above face, not skin)
        hair_mask = self._make_hair_mask(image, person_mask, face_mask,
                                         pose_detector, h, w)

        # 5. Arm regions
        left_arm_mask  = self._make_arm_mask(pose_detector, h, w, side="left")
        right_arm_mask = self._make_arm_mask(pose_detector, h, w, side="right")

        # 6. Lower body region (below hips)
        lower_mask = self._make_lower_body_mask(pose_detector, h, w)

        # 7. Skin detection (calibrated from face pixels)
        skin_mask = self._detect_skin(image, face_mask)

        # ── Assemble labels (order matters: later overwrites earlier) ──
        # Start: everything inside person mask = upper clothes
        person_binary = (person_mask > 0.5).astype(np.uint8)
        parsing[person_binary > 0] = LABEL_UPPER

        # Lower body
        parsing[(person_binary > 0) & (lower_mask > 0)] = LABEL_LOWER_BODY

        # Arms
        parsing[(person_binary > 0) & (left_arm_mask > 0)]  = LABEL_ARM_LEFT
        parsing[(person_binary > 0) & (right_arm_mask > 0)] = LABEL_ARM_RIGHT

        # Torso skin (skin inside upper body that is NOT arms, NOT face)
        upper_skin = (skin_mask > 0) & (person_binary > 0) & (lower_mask == 0)
        upper_skin = upper_skin & (face_mask == 0) & (hair_mask == 0)
        # Only label as torso-skin in the neck/chest area, not whole torso
        neck_mask = self._make_neck_mask(pose_detector, h, w)
        parsing[upper_skin & (neck_mask > 0)] = LABEL_TORSO_SKIN

        # Face
        parsing[face_mask > 0] = LABEL_FACE

        # Hair
        parsing[hair_mask > 0] = LABEL_HAIR

        return parsing

    def get_person_mask(self, image: np.ndarray) -> np.ndarray:
        """Return binary person mask (H, W) float32 in [0, 1]."""
        return self._get_person_mask(image)

    def create_agnostic(
        self,
        image: np.ndarray,
        parsing: np.ndarray,
        target_h: int,
        target_w: int,
    ) -> np.ndarray:
        """
        Create cloth-agnostic person representation for CP-VTON+.

        Masks out upper-clothes and arm labels with gray (128),
        preserves face, hair, lower body, and background.

        Returns:
            (target_h, target_w, 3) float32 in [-1, 1]
        """
        # Resize to VITON resolution
        img = cv2.resize(image, (target_w, target_h)).astype(np.float32)
        mask = cv2.resize(parsing, (target_w, target_h),
                          interpolation=cv2.INTER_NEAREST)

        # Mask out upper-clothes and arms with neutral gray
        for label in AGNOSTIC_MASK_LABELS:
            img[mask == label] = 128.0

        # Normalize to [-1, 1]
        agnostic = (img / 127.5) - 1.0
        return agnostic

    def create_body_shape(
        self,
        image: np.ndarray,
        target_h: int,
        target_w: int,
    ) -> np.ndarray:
        """
        Create accurate body-shape binary mask from segmentation.

        Returns:
            (target_h, target_w) float32 mask in [0, 1]
        """
        person_mask = self._get_person_mask(image)

        # Resize to target
        mask = cv2.resize(person_mask, (target_w, target_h))

        # light smoothing
        mask = cv2.GaussianBlur(mask, (5, 5), 2)

        return mask.astype(np.float32)

    # ──────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────

    def _get_person_mask(self, image: np.ndarray) -> np.ndarray:
        """Run MediaPipe Selfie Segmentation → float32 mask [0,1]."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.selfie_seg.process(rgb)
        if results.segmentation_mask is not None:
            mask = results.segmentation_mask  # float32 [0, 1]
            return mask
        return np.zeros(image.shape[:2], dtype=np.float32)

    # ── Face ──────────────────────────────────────────────────────

    def _make_face_mask(
        self, pd: PoseDetector, h: int, w: int
    ) -> np.ndarray:
        """
        Elliptical mask around the face using eye/ear/nose/mouth landmarks.
        """
        mask = np.zeros((h, w), dtype=np.uint8)

        face_indices = [
            PoseDetector.NOSE,
            PoseDetector.LEFT_EYE_INNER, PoseDetector.LEFT_EYE,
            PoseDetector.LEFT_EYE_OUTER,
            PoseDetector.RIGHT_EYE_INNER, PoseDetector.RIGHT_EYE,
            PoseDetector.RIGHT_EYE_OUTER,
            PoseDetector.LEFT_EAR, PoseDetector.RIGHT_EAR,
            PoseDetector.MOUTH_LEFT, PoseDetector.MOUTH_RIGHT,
        ]
        pts = []
        for idx in face_indices:
            lm = pd.get_landmark(idx)
            if lm and lm.visibility > 0.3:
                pts.append([int(lm.x * w), int(lm.y * h)])

        if len(pts) < 4:
            return mask

        pts_arr = np.array(pts)
        cx, cy = pts_arr.mean(axis=0).astype(int)

        # Radius: distance from centre to the farthest face point + padding
        dists = np.sqrt(((pts_arr - [cx, cy]) ** 2).sum(axis=1))
        radius = int(dists.max() * 1.35)  # 35 % padding

        # Slightly taller ellipse
        cv2.ellipse(mask, (cx, cy), (radius, int(radius * 1.3)),
                    0, 0, 360, 255, -1)
        return mask

    # ── Hair ──────────────────────────────────────────────────────

    def _make_hair_mask(
        self,
        image: np.ndarray,
        person_mask: np.ndarray,
        face_mask: np.ndarray,
        pd: PoseDetector,
        h: int, w: int,
    ) -> np.ndarray:
        """
        Hair = person mask above the nose, minus the face, 
        minus detected skin colour.
        """
        mask = np.zeros((h, w), dtype=np.uint8)

        nose = pd.get_landmark(PoseDetector.NOSE)
        if nose is None or nose.visibility < 0.3:
            return mask

        # Everything in person mask above the shoulders with some margin
        left_sh  = pd.get_landmark(PoseDetector.LEFT_SHOULDER)
        right_sh = pd.get_landmark(PoseDetector.RIGHT_SHOULDER)
        if left_sh and right_sh:
            cutoff_y = int(min(left_sh.y, right_sh.y) * h)
        else:
            cutoff_y = int(nose.y * h)

        person_binary = (person_mask > 0.5).astype(np.uint8) * 255
        head_region = np.zeros((h, w), dtype=np.uint8)
        head_region[:cutoff_y, :] = 255

        # Hair = person ∩ above-shoulders ∩ NOT face
        hair = cv2.bitwise_and(person_binary, head_region)
        hair = cv2.bitwise_and(hair, cv2.bitwise_not(face_mask))

        # Remove skin-coloured pixels from hair mask
        skin = self._detect_skin(image, face_mask)
        hair = cv2.bitwise_and(hair, cv2.bitwise_not(skin))

        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, kernel, iterations=1)
        hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, kernel, iterations=1)

        return hair

    # ── Arms ──────────────────────────────────────────────────────

    def _make_arm_mask(
        self,
        pd: PoseDetector,
        h: int, w: int,
        side: str = "left",
    ) -> np.ndarray:
        """
        Arm mask: thick polyline shoulder → elbow → wrist.
        For the agnostic image, we mask the *upper arm* (shoulder→elbow)
        and preserve the forearm partly (matching VITON convention).
        """
        mask = np.zeros((h, w), dtype=np.uint8)

        if side == "left":
            sh_idx, el_idx, wr_idx = (
                PoseDetector.LEFT_SHOULDER,
                PoseDetector.LEFT_ELBOW,
                PoseDetector.LEFT_WRIST,
            )
        else:
            sh_idx, el_idx, wr_idx = (
                PoseDetector.RIGHT_SHOULDER,
                PoseDetector.RIGHT_ELBOW,
                PoseDetector.RIGHT_WRIST,
            )

        sh = pd.get_landmark(sh_idx)
        el = pd.get_landmark(el_idx)
        wr = pd.get_landmark(wr_idx)

        # Need at least shoulder + one more
        if not sh or sh.visibility < 0.3:
            return mask

        pts = [(int(sh.x * w), int(sh.y * h))]

        if el and el.visibility > 0.3:
            pts.append((int(el.x * w), int(el.y * h)))
        if wr and wr.visibility > 0.3:
            pts.append((int(wr.x * w), int(wr.y * h)))

        if len(pts) < 2:
            return mask

        # Arm thickness proportional to shoulder width
        left_sh_lm  = pd.get_landmark(PoseDetector.LEFT_SHOULDER)
        right_sh_lm = pd.get_landmark(PoseDetector.RIGHT_SHOULDER)
        if left_sh_lm and right_sh_lm:
            sh_width = abs(left_sh_lm.x - right_sh_lm.x) * w
            thickness = max(int(sh_width * 0.22), 15)
        else:
            thickness = 30

        pts_arr = np.array(pts, dtype=np.int32)
        cv2.polylines(mask, [pts_arr], False, 255, thickness)

        # Dilate slightly
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    # ── Lower body ────────────────────────────────────────────────

    def _make_lower_body_mask(
        self, pd: PoseDetector, h: int, w: int
    ) -> np.ndarray:
        """Everything below the hip line is lower body."""
        mask = np.zeros((h, w), dtype=np.uint8)

        left_hip  = pd.get_landmark(PoseDetector.LEFT_HIP)
        right_hip = pd.get_landmark(PoseDetector.RIGHT_HIP)

        if left_hip and right_hip:
            hip_y = int(max(left_hip.y, right_hip.y) * h)
        elif left_hip:
            hip_y = int(left_hip.y * h)
        elif right_hip:
            hip_y = int(right_hip.y * h)
        else:
            return mask

        # A small margin above the hips so the bottom of the shirt
        # isn't labelled as lower body
        margin = int(h * 0.03)
        cutoff = min(hip_y + margin, h)
        mask[cutoff:, :] = 255
        return mask

    # ── Neck / décolletage ────────────────────────────────────────

    def _make_neck_mask(
        self, pd: PoseDetector, h: int, w: int
    ) -> np.ndarray:
        """Small region between face bottom and shoulder top."""
        mask = np.zeros((h, w), dtype=np.uint8)

        nose = pd.get_landmark(PoseDetector.NOSE)
        left_sh  = pd.get_landmark(PoseDetector.LEFT_SHOULDER)
        right_sh = pd.get_landmark(PoseDetector.RIGHT_SHOULDER)

        if not (nose and left_sh and right_sh):
            return mask

        top_y = int(nose.y * h)
        bot_y = int(max(left_sh.y, right_sh.y) * h)

        left_x  = int(min(left_sh.x, right_sh.x) * w)
        right_x = int(max(left_sh.x, right_sh.x) * w)

        cx = (left_x + right_x) // 2
        neck_half_w = (right_x - left_x) // 3  # narrow strip

        mask[top_y:bot_y, cx - neck_half_w:cx + neck_half_w] = 255
        return mask

    # ── Skin colour detection ─────────────────────────────────────

    def _detect_skin(
        self, image: np.ndarray, face_mask: np.ndarray
    ) -> np.ndarray:
        """
        Detect skin pixels using a colour model calibrated from face region.
        Falls back to generic HSV range if face is too small.
        """
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

        # Try to calibrate from face pixels
        face_pixels = face_mask > 0
        n_face = np.count_nonzero(face_pixels)

        if n_face > 200:
            # Sample face colour distribution
            face_hsv = hsv[face_pixels]
            face_ycrcb = ycrcb[face_pixels]

            # Use YCrCb which is more robust for skin
            cr_mean = np.mean(face_ycrcb[:, 1])
            cb_mean = np.mean(face_ycrcb[:, 2])
            cr_std  = np.std(face_ycrcb[:, 1])
            cb_std  = np.std(face_ycrcb[:, 2])

            # Extended range around the calibrated face colour
            cr_lo = max(0, cr_mean - 2.5 * cr_std)
            cr_hi = min(255, cr_mean + 2.5 * cr_std)
            cb_lo = max(0, cb_mean - 2.5 * cb_std)
            cb_hi = min(255, cb_mean + 2.5 * cb_std)

            skin = cv2.inRange(
                ycrcb,
                np.array([0, cr_lo, cb_lo], dtype=np.uint8),
                np.array([255, cr_hi, cb_hi], dtype=np.uint8),
            )
        else:
            # Generic skin range (HSV)
            skin = cv2.inRange(
                hsv,
                np.array([0, 30, 60], dtype=np.uint8),
                np.array([25, 170, 255], dtype=np.uint8),
            )

        # Clean
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=1)

        return skin

    # ──────────────────────────────────────────────────────────────
    # Cleanup
    # ──────────────────────────────────────────────────────────────

    def close(self):
        """Release MediaPipe resources."""
        if self.selfie_seg:
            self.selfie_seg.close()
            self.selfie_seg = None
