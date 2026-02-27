"""
Body Measurements Module
Extracts body measurements from pose landmarks
"""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from .utils.logger import logger
from .pose_detection import PoseDetector, Landmark


@dataclass
class BodyMetrics:
    """Stores body measurement data"""
    shoulder_width: float  # pixels
    torso_height: float    # pixels
    hip_width: float       # pixels
    left_arm_length: float # pixels
    right_arm_length: float # pixels
    
    # Relative measurements (ratios)
    shoulder_to_hip_ratio: float
    shoulder_to_torso_ratio: float
    
    # Confidence score
    confidence: float
    
    def __str__(self) -> str:
        return (
            f"Body Metrics:\n"
            f"  Shoulder Width: {self.shoulder_width:.1f}px\n"
            f"  Torso Height: {self.torso_height:.1f}px\n"
            f"  Hip Width: {self.hip_width:.1f}px\n"
            f"  Shoulder/Hip Ratio: {self.shoulder_to_hip_ratio:.2f}\n"
            f"  Confidence: {self.confidence:.1%}"
        )


class BodyMeasurements:
    """
    Calculates body measurements from pose landmarks
    """
    
    def __init__(self, smoothing_factor: float = 0.7):
        """
        Initialize body measurements calculator
        
        Args:
            smoothing_factor: Smoothing for measurements (0-1)
        """
        self.smoothing_factor = smoothing_factor
        self.previous_metrics: Optional[BodyMetrics] = None
        
        logger.info("BodyMeasurements initialized")
    
    def calculate(
        self,
        pose_detector: PoseDetector,
        frame_width: int,
        frame_height: int
    ) -> Optional[BodyMetrics]:
        """
        Calculate body measurements from detected pose
        
        Args:
            pose_detector: PoseDetector with detected pose
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            
        Returns:
            BodyMetrics object or None if pose not detected
        """
        if not pose_detector.is_pose_detected():
            return None
        
        # Get key landmarks
        left_shoulder = pose_detector.get_landmark(PoseDetector.LEFT_SHOULDER)
        right_shoulder = pose_detector.get_landmark(PoseDetector.RIGHT_SHOULDER)
        left_hip = pose_detector.get_landmark(PoseDetector.LEFT_HIP)
        right_hip = pose_detector.get_landmark(PoseDetector.RIGHT_HIP)
        left_elbow = pose_detector.get_landmark(PoseDetector.LEFT_ELBOW)
        right_elbow = pose_detector.get_landmark(PoseDetector.RIGHT_ELBOW)
        left_wrist = pose_detector.get_landmark(PoseDetector.LEFT_WRIST)
        right_wrist = pose_detector.get_landmark(PoseDetector.RIGHT_WRIST)
        
        # Check if all required landmarks are visible
        required_landmarks = [
            left_shoulder, right_shoulder, left_hip, right_hip
        ]
        
        if not all(lm and lm.visibility > 0.5 for lm in required_landmarks):
            logger.debug("Insufficient landmark visibility for measurements")
            return None
        
        # Calculate measurements
        shoulder_width = self._calculate_distance(
            left_shoulder, right_shoulder, frame_width, frame_height
        )
        
        hip_width = self._calculate_distance(
            left_hip, right_hip, frame_width, frame_height
        )
        
        torso_height = self._calculate_average_distance(
            [(left_shoulder, left_hip), (right_shoulder, right_hip)],
            frame_width, frame_height
        )
        
        left_arm_length = 0.0
        if left_elbow and left_wrist:
            upper_arm = self._calculate_distance(
                left_shoulder, left_elbow, frame_width, frame_height
            )
            forearm = self._calculate_distance(
                left_elbow, left_wrist, frame_width, frame_height
            )
            left_arm_length = upper_arm + forearm
        
        right_arm_length = 0.0
        if right_elbow and right_wrist:
            upper_arm = self._calculate_distance(
                right_shoulder, right_elbow, frame_width, frame_height
            )
            forearm = self._calculate_distance(
                right_elbow, right_wrist, frame_width, frame_height
            )
            right_arm_length = upper_arm + forearm
        
        # Calculate ratios
        shoulder_to_hip_ratio = shoulder_width / hip_width if hip_width > 0 else 1.0
        shoulder_to_torso_ratio = shoulder_width / torso_height if torso_height > 0 else 1.0
        
        # Calculate confidence based on landmark visibility
        confidences = [lm.visibility for lm in required_landmarks if lm]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        # Create metrics object
        current_metrics = BodyMetrics(
            shoulder_width=shoulder_width,
            torso_height=torso_height,
            hip_width=hip_width,
            left_arm_length=left_arm_length,
            right_arm_length=right_arm_length,
            shoulder_to_hip_ratio=shoulder_to_hip_ratio,
            shoulder_to_torso_ratio=shoulder_to_torso_ratio,
            confidence=avg_confidence
        )
        
        # Apply smoothing
        if self.previous_metrics is not None:
            current_metrics = self._smooth_metrics(current_metrics, self.previous_metrics)
        
        self.previous_metrics = current_metrics
        return current_metrics
    
    def _calculate_distance(
        self,
        point1: Landmark,
        point2: Landmark,
        frame_width: int,
        frame_height: int
    ) -> float:
        """
        Calculate Euclidean distance between two landmarks
        
        Args:
            point1: First landmark
            point2: Second landmark
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            Distance in pixels
        """
        x1, y1 = point1.to_pixel(frame_width, frame_height)
        x2, y2 = point2.to_pixel(frame_width, frame_height)
        
        distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        return float(distance)
    
    def _calculate_average_distance(
        self,
        point_pairs: list,
        frame_width: int,
        frame_height: int
    ) -> float:
        """Calculate average distance across multiple point pairs"""
        distances = []
        for point1, point2 in point_pairs:
            if point1 and point2:
                dist = self._calculate_distance(point1, point2, frame_width, frame_height)
                distances.append(dist)
        
        return sum(distances) / len(distances) if distances else 0.0
    
    def _smooth_metrics(
        self,
        current: BodyMetrics,
        previous: BodyMetrics
    ) -> BodyMetrics:
        """
        Apply temporal smoothing to measurements
        
        Args:
            current: Current frame metrics
            previous: Previous frame metrics
            
        Returns:
            Smoothed metrics
        """
        alpha = self.smoothing_factor
        
        return BodyMetrics(
            shoulder_width=alpha * previous.shoulder_width + (1 - alpha) * current.shoulder_width,
            torso_height=alpha * previous.torso_height + (1 - alpha) * current.torso_height,
            hip_width=alpha * previous.hip_width + (1 - alpha) * current.hip_width,
            left_arm_length=alpha * previous.left_arm_length + (1 - alpha) * current.left_arm_length,
            right_arm_length=alpha * previous.right_arm_length + (1 - alpha) * current.right_arm_length,
            shoulder_to_hip_ratio=alpha * previous.shoulder_to_hip_ratio + (1 - alpha) * current.shoulder_to_hip_ratio,
            shoulder_to_torso_ratio=alpha * previous.shoulder_to_torso_ratio + (1 - alpha) * current.shoulder_to_torso_ratio,
            confidence=current.confidence
        )
    
    def draw_measurements(
        self,
        frame: np.ndarray,
        metrics: BodyMetrics,
        position: Tuple[int, int] = (10, 100)
    ) -> np.ndarray:
        """
        Draw measurements on frame
        
        Args:
            frame: Image frame
            metrics: Body metrics to display
            position: Starting position for text
            
        Returns:
            Frame with measurements drawn
        """
        x, y = position
        line_height = 25
        
        measurements = [
            f"Shoulder: {metrics.shoulder_width:.0f}px",
            f"Torso: {metrics.torso_height:.0f}px",
            f"Hip: {metrics.hip_width:.0f}px",
            f"S/H Ratio: {metrics.shoulder_to_hip_ratio:.2f}",
            f"Confidence: {metrics.confidence:.0%}"
        ]
        
        for i, text in enumerate(measurements):
            y_pos = y + i * line_height
            cv2.putText(
                frame,
                text,
                (x, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
                cv2.LINE_AA
            )
        
        return frame


def test_body_measurements():
    """Test body measurements with webcam"""
    import cv2
    from src.webcam_manager import WebcamManager, FPSCounter
    from src.pose_detection import PoseDetector
    
    print("=" * 50)
    print("Body Measurements Test")
    print("=" * 50)
    print("\nPress 'q' to quit")
    
    # Initialize components
    cam = WebcamManager(camera_id=0)
    pose_detector = PoseDetector(min_detection_confidence=0.5)
    body_measurements = BodyMeasurements(smoothing_factor=0.7)
    fps_counter = FPSCounter()
    
    if not cam.start():
        print("❌ Failed to start camera!")
        return
    
    print("✅ All components initialized")
    print("\nCalculating measurements...")
    
    try:
        while True:
            # Read frame
            success, frame = cam.read_frame()
            if not success:
                break
            
            # Detect pose
            pose_detected = pose_detector.detect(frame)
            
            # Draw landmarks
            if pose_detected:
                frame = pose_detector.draw_landmarks(frame)
                
                # Calculate measurements
                frame_h, frame_w = frame.shape[:2]
                metrics = body_measurements.calculate(pose_detector, frame_w, frame_h)
                
                if metrics:
                    # Draw measurements
                    frame = body_measurements.draw_measurements(frame, metrics)
                    
                    cv2.putText(
                        frame,
                        "Measurements Active",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )
            else:
                cv2.putText(
                    frame,
                    "Stand in view for measurements",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2
                )
            
            # Update and draw FPS
            fps_counter.update()
            frame = fps_counter.draw_fps(frame)
            
            # Display
            cv2.imshow("Body Measurements Test - Press 'q' to quit", frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        cam.release()
        pose_detector.release()
        cv2.destroyAllWindows()
    
    print("\n✅ Body measurements test complete!")


if __name__ == "__main__":
    test_body_measurements()
