"""
Size Recommendation Module
Recommends garment sizes based on body measurements from pose detection.

Uses user-provided height to calibrate pixel-to-cm conversion,
then matches body dimensions against garment size charts.
"""

import numpy as np
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field
from .body_measurements import BodyMetrics
from .garment_manager import Garment
from .pose_detection import PoseDetector
from .utils.logger import logger


@dataclass
class SizeRecommendation:
    """Result of a size recommendation"""
    recommended_size: str
    fit_score: float  # 0.0 (poor) to 1.0 (perfect)
    fit_label: str  # "Perfect Fit", "Good Fit", "Tight", "Loose"
    all_scores: Dict[str, float]  # score for each available size
    body_cm: Dict[str, float]  # estimated body measurements in cm
    details: Dict[str, str]  # per-measurement fit notes

    def __str__(self) -> str:
        lines = [
            f"Recommended Size: {self.recommended_size} ({self.fit_label})",
            f"Fit Score: {self.fit_score:.0%}",
        ]
        if self.details:
            for key, note in self.details.items():
                lines.append(f"  {key}: {note}")
        return "\n".join(lines)


class SizeRecommender:
    """
    Recommends garment sizes by converting pixel-based body measurements
    to real-world centimeters using a height calibration factor.

    Workflow:
        1. User provides their height in cm
        2. System detects full body height in pixels from pose landmarks
        3. Computes px_to_cm ratio
        4. Converts shoulder, torso, hip measurements to cm
        5. Matches against garment size chart → recommends best size
    """

    def __init__(self):
        self.px_to_cm: Optional[float] = None
        self.user_height_cm: Optional[float] = None
        self._calibrated = False
        # Buffer recent calibration values for stability
        self._calibration_buffer: List[float] = []
        self._buffer_size = 15
        logger.info("SizeRecommender initialized")

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def set_user_height(self, height_cm: float):
        """
        Set the user's real-world height in centimeters.
        Call this once; calibration will happen automatically
        when pose landmarks are available.
        """
        if height_cm < 100 or height_cm > 250:
            logger.warning(f"Unusual height value: {height_cm} cm")
        self.user_height_cm = height_cm
        self._calibration_buffer.clear()
        self._calibrated = False
        logger.info(f"User height set to {height_cm} cm")

    def calibrate(
        self,
        pose_detector: PoseDetector,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """
        Compute pixel-to-cm conversion factor from current pose.

        Uses the vertical distance from the midpoint of the eyes/ears
        down to the midpoint of the ankles as a proxy for full body height.
        Falls back to shoulder→ankle if head landmarks aren't visible.

        Returns True when calibration is stable (enough buffered samples).
        """
        if self.user_height_cm is None:
            return False

        if not pose_detector.is_pose_detected():
            return False

        # Attempt to measure body height in pixels
        body_px = self._measure_body_height_px(pose_detector, frame_width, frame_height)
        if body_px is None or body_px < 50:
            return False

        ratio = self.user_height_cm / body_px
        self._calibration_buffer.append(ratio)

        # Keep buffer trimmed
        if len(self._calibration_buffer) > self._buffer_size:
            self._calibration_buffer = self._calibration_buffer[-self._buffer_size:]

        # Need at least 5 samples for a stable calibration
        if len(self._calibration_buffer) >= 5:
            # Use median for robustness against outlier frames
            self.px_to_cm = float(np.median(self._calibration_buffer))
            self._calibrated = True

        return self._calibrated

    def _measure_body_height_px(
        self,
        pose_detector: PoseDetector,
        frame_width: int,
        frame_height: int,
    ) -> Optional[float]:
        """
        Measure the user's height in pixels from the topmost visible
        head landmark to the midpoint of the ankles.
        """
        # Top of body: try nose → ear midpoint → shoulder midpoint
        top_y = None
        for idx in [PoseDetector.NOSE]:
            lm = pose_detector.get_landmark(idx)
            if lm and lm.visibility > 0.5:
                _, top_y = lm.to_pixel(frame_width, frame_height)
                break

        if top_y is None:
            # Fallback: midpoint of ears
            left_ear = pose_detector.get_landmark(PoseDetector.LEFT_EAR)
            right_ear = pose_detector.get_landmark(PoseDetector.RIGHT_EAR)
            if left_ear and right_ear and left_ear.visibility > 0.4 and right_ear.visibility > 0.4:
                _, ly = left_ear.to_pixel(frame_width, frame_height)
                _, ry = right_ear.to_pixel(frame_width, frame_height)
                top_y = (ly + ry) / 2

        if top_y is None:
            return None

        # Bottom of body: midpoint of ankles
        left_ankle = pose_detector.get_landmark(PoseDetector.LEFT_ANKLE)
        right_ankle = pose_detector.get_landmark(PoseDetector.RIGHT_ANKLE)

        bottom_y = None
        if left_ankle and right_ankle and left_ankle.visibility > 0.3 and right_ankle.visibility > 0.3:
            _, la_y = left_ankle.to_pixel(frame_width, frame_height)
            _, ra_y = right_ankle.to_pixel(frame_width, frame_height)
            bottom_y = (la_y + ra_y) / 2
        elif left_ankle and left_ankle.visibility > 0.3:
            _, bottom_y = left_ankle.to_pixel(frame_width, frame_height)
        elif right_ankle and right_ankle.visibility > 0.3:
            _, bottom_y = right_ankle.to_pixel(frame_width, frame_height)

        if bottom_y is None:
            # If ankles not visible, try using heel or foot_index landmarks
            # defined at indices 29-32 in MediaPipe
            for idx in [29, 30, 31, 32]:
                lm = pose_detector.get_landmark(idx)
                if lm and lm.visibility > 0.3:
                    _, bottom_y = lm.to_pixel(frame_width, frame_height)
                    break

        if bottom_y is None:
            return None

        height_px = abs(bottom_y - top_y)
        # Add ~8% for top-of-head above nose landmark
        height_px *= 1.08
        return height_px

    # ------------------------------------------------------------------
    # Pixel → cm conversion
    # ------------------------------------------------------------------

    def pixels_to_cm(self, pixel_distance: float) -> Optional[float]:
        """Convert a pixel distance to centimeters."""
        if self.px_to_cm is None:
            return None
        return pixel_distance * self.px_to_cm

    def get_body_cm(self, metrics: BodyMetrics) -> Optional[Dict[str, float]]:
        """
        Convert all pixel-based body metrics to centimeters.

        Returns dict with keys: shoulder_width, torso_height, hip_width,
        arm_length (average of both arms).
        """
        if not self._calibrated:
            return None

        arm_lengths = [l for l in [metrics.left_arm_length, metrics.right_arm_length] if l > 0]
        avg_arm = sum(arm_lengths) / len(arm_lengths) if arm_lengths else 0.0

        return {
            "shoulder_width": self.pixels_to_cm(metrics.shoulder_width),
            "torso_height": self.pixels_to_cm(metrics.torso_height),
            "hip_width": self.pixels_to_cm(metrics.hip_width),
            "arm_length": self.pixels_to_cm(avg_arm),
        }

    # ------------------------------------------------------------------
    # Size recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        metrics: BodyMetrics,
        garment: Garment,
    ) -> Optional[SizeRecommendation]:
        """
        Recommend the best garment size for the detected body.

        Args:
            metrics: Current body measurements (pixels)
            garment: Garment with size chart

        Returns:
            SizeRecommendation or None if not calibrated / no sizes available
        """
        body_cm = self.get_body_cm(metrics)
        if body_cm is None:
            return None

        sizes = garment.sizes
        if not sizes:
            logger.warning(f"Garment '{garment.name}' has no size data")
            return None

        all_scores: Dict[str, float] = {}
        all_details: Dict[str, Dict[str, str]] = {}

        for size_label, size_data in sizes.items():
            score, details = self._score_fit(body_cm, size_data)
            all_scores[size_label] = score
            all_details[size_label] = details

        # Best size = highest score
        best_size = max(all_scores, key=all_scores.get)
        best_score = all_scores[best_size]
        fit_label = self._fit_label(best_score, body_cm, sizes[best_size])

        return SizeRecommendation(
            recommended_size=best_size,
            fit_score=best_score,
            fit_label=fit_label,
            all_scores=all_scores,
            body_cm=body_cm,
            details=all_details[best_size],
        )

    def _score_fit(
        self,
        body_cm: Dict[str, float],
        size_data: Dict[str, float],
    ) -> Tuple[float, Dict[str, str]]:
        """
        Score how well a garment size fits the body.

        Compares shoulder_width and length (torso_height).
        Ideal garment is slightly larger than body for comfort.
        Returns (score 0-1, detail notes dict).
        """
        scores: List[float] = []
        details: Dict[str, str] = {}

        # --- Shoulder width ---
        if "shoulder_width" in size_data and body_cm["shoulder_width"]:
            body_val = body_cm["shoulder_width"]
            garment_val = size_data["shoulder_width"]
            # Ideal: garment 2-6 cm wider than body for comfortable fit
            diff = garment_val - body_val
            if diff < -2:
                s = max(0, 1.0 + diff / 10)  # too tight
                details["Shoulders"] = f"Tight ({diff:+.1f} cm)"
            elif diff > 10:
                s = max(0, 1.0 - (diff - 6) / 15)  # too loose
                details["Shoulders"] = f"Loose ({diff:+.1f} cm)"
            else:
                # Sweet spot: 0 to 8 cm larger
                s = 1.0 - abs(diff - 3) / 12
                s = min(1.0, max(0.3, s))
                details["Shoulders"] = f"Good ({diff:+.1f} cm)"
            scores.append(s * 1.5)  # shoulder fit is most important (weight 1.5)

        # --- Chest width (approximate from shoulder) ---
        if "chest_width" in size_data and body_cm["shoulder_width"]:
            # Approximate chest from shoulder: chest ≈ shoulder * 1.15
            est_chest = body_cm["shoulder_width"] * 1.15
            garment_val = size_data["chest_width"]
            diff = garment_val - est_chest
            if diff < -2:
                s = max(0, 1.0 + diff / 10)
                details["Chest"] = f"Tight ({diff:+.1f} cm)"
            elif diff > 12:
                s = max(0, 1.0 - (diff - 6) / 15)
                details["Chest"] = f"Loose ({diff:+.1f} cm)"
            else:
                s = 1.0 - abs(diff - 4) / 14
                s = min(1.0, max(0.3, s))
                details["Chest"] = f"Good ({diff:+.1f} cm)"
            scores.append(s)

        # --- Length (torso height → garment length) ---
        if "length" in size_data and body_cm["torso_height"]:
            body_torso = body_cm["torso_height"]
            garment_len = size_data["length"]
            # Garment length should be close to or slightly longer than torso
            diff = garment_len - body_torso
            if diff < -3:
                s = max(0, 1.0 + diff / 12)
                details["Length"] = f"Short ({diff:+.1f} cm)"
            elif diff > 15:
                s = max(0, 1.0 - (diff - 8) / 20)
                details["Length"] = f"Long ({diff:+.1f} cm)"
            else:
                s = 1.0 - abs(diff - 4) / 16
                s = min(1.0, max(0.3, s))
                details["Length"] = f"Good ({diff:+.1f} cm)"
            scores.append(s * 1.2)  # length is second most important

        # --- Sleeve length ---
        if "sleeve_length" in size_data and body_cm.get("arm_length") and body_cm["arm_length"] > 0:
            # Sleeve length for t-shirts is roughly 30-35% of total arm length
            expected_sleeve = body_cm["arm_length"] * 0.33
            garment_sleeve = size_data["sleeve_length"]
            diff = garment_sleeve - expected_sleeve
            s = 1.0 - abs(diff) / 10
            s = min(1.0, max(0.2, s))
            details["Sleeves"] = f"{'Good' if abs(diff) < 3 else 'OK'} ({diff:+.1f} cm)"
            scores.append(s * 0.5)  # sleeves are less critical

        if not scores:
            return 0.5, {"Note": "No size data to compare"}

        # Weighted average
        total_score = sum(scores) / sum([1.5, 1.0, 1.2, 0.5][:len(scores)])
        total_score = min(1.0, max(0.0, total_score))
        return total_score, details

    def _fit_label(
        self,
        score: float,
        body_cm: Dict[str, float],
        size_data: Dict[str, float],
    ) -> str:
        """Generate a human-readable fit label."""
        if score >= 0.85:
            return "Perfect Fit"
        elif score >= 0.70:
            # Determine if slightly tight or loose
            if "shoulder_width" in size_data and body_cm["shoulder_width"]:
                diff = size_data["shoulder_width"] - body_cm["shoulder_width"]
                if diff < 1:
                    return "Slightly Tight"
                elif diff > 8:
                    return "Slightly Loose"
            return "Good Fit"
        elif score >= 0.50:
            if "shoulder_width" in size_data and body_cm["shoulder_width"]:
                diff = size_data["shoulder_width"] - body_cm["shoulder_width"]
                if diff < 0:
                    return "Tight"
                else:
                    return "Loose"
            return "Acceptable"
        else:
            return "Poor Fit"

    # ------------------------------------------------------------------
    # Utility: stable recommendation over time
    # ------------------------------------------------------------------

    _recent_recommendations: List[str] = []

    def get_stable_recommendation(
        self,
        metrics: BodyMetrics,
        garment: Garment,
        stability_window: int = 10,
    ) -> Optional[SizeRecommendation]:
        """
        Returns a recommendation only when the same size has been
        suggested for `stability_window` consecutive frames,
        preventing flickering between sizes.
        """
        rec = self.recommend(metrics, garment)
        if rec is None:
            self._recent_recommendations.clear()
            return None

        self._recent_recommendations.append(rec.recommended_size)
        if len(self._recent_recommendations) > stability_window:
            self._recent_recommendations = self._recent_recommendations[-stability_window:]

        # Check if all recent recommendations agree
        if (
            len(self._recent_recommendations) >= stability_window
            and len(set(self._recent_recommendations)) == 1
        ):
            return rec

        # If majority agrees, still return (with lower confidence feel)
        if len(self._recent_recommendations) >= stability_window:
            from collections import Counter
            counts = Counter(self._recent_recommendations)
            most_common, count = counts.most_common(1)[0]
            if count >= stability_window * 0.7:
                # Override recommended size with the majority vote
                if most_common != rec.recommended_size and most_common in rec.all_scores:
                    rec = SizeRecommendation(
                        recommended_size=most_common,
                        fit_score=rec.all_scores[most_common],
                        fit_label=rec.fit_label,
                        all_scores=rec.all_scores,
                        body_cm=rec.body_cm,
                        details=rec.details,
                    )
                return rec

        return None
