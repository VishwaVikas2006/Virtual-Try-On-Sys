"""
Pose Detection Module
Handles human pose estimation using MediaPipe
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from pathlib import Path
from .utils.logger import logger
from .utils.error_handler import PoseDetectionError, safe_execute


@dataclass
class Landmark:
    """Represents a single body landmark"""
    x: float  # Normalized x coordinate (0-1)
    y: float  # Normalized y coordinate (0-1)
    z: float  # Depth (relative to hips)
    visibility: float  # Confidence score (0-1)
    
    def to_pixel(self, width: int, height: int) -> Tuple[int, int]:
        """Convert normalized coordinates to pixel coordinates"""
        return int(self.x * width), int(self.y * height)


class PoseDetector:
    """
    Detects human pose using MediaPipe Pose
    """
    
    # MediaPipe Pose landmark indices
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32
    
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: str = None
    ):
        """
        Initialize pose detector
        
        Args:
            static_image_mode: Whether to treat each image independently
            model_complexity: Model complexity (0=lite, 1=full, 2=heavy)
            smooth_landmarks: Whether to smooth landmarks across frames
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            model_path: Path to model file. Auto-detected if None.
        """
        self.static_image_mode = static_image_mode
        self.model_complexity = model_complexity
        self.smooth_landmarks = smooth_landmarks
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        # Find model file
        if model_path is None:
            model_path = self._find_model_file()
        
        # Create PoseLandmarker options
        # Read model as buffer to avoid MediaPipe path issues on Windows
        with open(model_path, 'rb') as f:
            model_data = f.read()
        base_options = python.BaseOptions(model_asset_buffer=model_data)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO if not static_image_mode else vision.RunningMode.IMAGE,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Initialize PoseLandmarker
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        
        self.landmarks: Optional[List[Landmark]] = None
        self.pose_detected = False
        self.frame_timestamp_ms = 0
        
        logger.info(f"PoseDetector initialized (complexity: {model_complexity})")
    
    @staticmethod
    def _find_model_file() -> str:
        """Find the pose landmarker model file"""
        # Search common locations
        search_paths = [
            Path("models/pose_landmarker_lite.task"),
            Path("models/pose_landmarker_full.task"),
            Path("models/pose_landmarker_heavy.task"),
            Path(__file__).parent.parent / "models" / "pose_landmarker_lite.task",
            Path(__file__).parent.parent / "models" / "pose_landmarker_full.task",
        ]
        
        for path in search_paths:
            if path.exists():
                resolved = str(path.resolve())
                logger.info(f"Using model: {resolved}")
                return resolved
        
        raise FileNotFoundError(
            "Pose landmarker model not found. Download it with:\n"
            "  Invoke-WebRequest -Uri "
            "\"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task\" "
            "-OutFile \"models/pose_landmarker_lite.task\""
        )
    
    def detect(self, frame: np.ndarray) -> bool:
        """
        Detect pose in frame
        
        Args:
            frame: BGR image frame
            
        Returns:
            True if pose detected, False otherwise
        """
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # Increment timestamp for video mode
            self.frame_timestamp_ms += 33  # Approximately 30 FPS
            
            # Detect pose landmarks
            if self.static_image_mode:
                results = self.landmarker.detect(mp_image)
            else:
                results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
            
            # Extract landmarks
            if results.pose_landmarks and len(results.pose_landmarks) > 0:
                self.landmarks = []
                # Get first pose (index 0)
                for lm in results.pose_landmarks[0]:
                    self.landmarks.append(Landmark(
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=lm.visibility if hasattr(lm, 'visibility') else 1.0
                    ))
                self.pose_detected = True
                return True
            else:
                self.landmarks = None
                self.pose_detected = False
                return False
                
        except Exception as e:
            logger.error(f"Pose detection error: {str(e)}")
            self.landmarks = None
            self.pose_detected = False
            return False
    
    def get_landmark(self, index: int) -> Optional[Landmark]:
        """
        Get specific landmark by index
        
        Args:
            index: Landmark index (use class constants)
            
        Returns:
            Landmark object or None if not available
        """
        if self.landmarks and 0 <= index < len(self.landmarks):
            return self.landmarks[index]
        return None
    
    def get_landmarks_dict(self) -> Dict[str, Landmark]:
        """
        Get all landmarks as dictionary
        
        Returns:
            Dictionary mapping landmark names to Landmark objects
        """
        if not self.landmarks:
            return {}
        
        landmark_names = {
            self.NOSE: "nose",
            self.LEFT_SHOULDER: "left_shoulder",
            self.RIGHT_SHOULDER: "right_shoulder",
            self.LEFT_ELBOW: "left_elbow",
            self.RIGHT_ELBOW: "right_elbow",
            self.LEFT_WRIST: "left_wrist",
            self.RIGHT_WRIST: "right_wrist",
            self.LEFT_HIP: "left_hip",
            self.RIGHT_HIP: "right_hip",
            self.LEFT_KNEE: "left_knee",
            self.RIGHT_KNEE: "right_knee",
            self.LEFT_ANKLE: "left_ankle",
            self.RIGHT_ANKLE: "right_ankle",
        }
        
        return {
            name: self.landmarks[idx]
            for idx, name in landmark_names.items()
            if idx < len(self.landmarks)
        }
    
    def draw_landmarks(
        self,
        frame: np.ndarray,
        draw_connections: bool = True,
        draw_points: bool = True
    ) -> np.ndarray:
        """
        Draw pose landmarks on frame
        
        Args:
            frame: BGR image frame
            draw_connections: Whether to draw skeleton connections
            draw_points: Whether to draw landmark points
            
        Returns:
            Frame with drawn landmarks
        """
        if not self.pose_detected or self.landmarks is None:
            return frame
        
        h, w = frame.shape[:2]
        
        # Draw landmarks manually
        if draw_points:
            for i, lm in enumerate(self.landmarks):
                if lm.visibility > 0.5:  # Only draw visible landmarks
                    x, y = lm.to_pixel(w, h)
                    
                    # Color based on landmark type
                    if i in [self.LEFT_SHOULDER, self.RIGHT_SHOULDER]:
                        color = (0, 255, 0)  # Green for shoulders
                        radius = 6
                    elif i in [self.LEFT_HIP, self.RIGHT_HIP]:
                        color = (255, 0, 0)  # Blue for hips
                        radius = 6
                    else:
                        color = (0, 0, 255)  # Red for other points
                        radius = 4
                    
                    cv2.circle(frame, (x, y), radius, color, -1)
                    cv2.circle(frame, (x, y), radius + 2, (255, 255, 255), 1)
        
        # Draw connections
        if draw_connections:
            connections = [
                # Torso
                (self.LEFT_SHOULDER, self.RIGHT_SHOULDER),
                (self.LEFT_SHOULDER, self.LEFT_HIP),
                (self.RIGHT_SHOULDER, self.RIGHT_HIP),
                (self.LEFT_HIP, self.RIGHT_HIP),
                # Arms
                (self.LEFT_SHOULDER, self.LEFT_ELBOW),
                (self.LEFT_ELBOW, self.LEFT_WRIST),
                (self.RIGHT_SHOULDER, self.RIGHT_ELBOW),
                (self.RIGHT_ELBOW, self.RIGHT_WRIST),
                # Legs
                (self.LEFT_HIP, self.LEFT_KNEE),
                (self.LEFT_KNEE, self.LEFT_ANKLE),
                (self.RIGHT_HIP, self.RIGHT_KNEE),
                (self.RIGHT_KNEE, self.RIGHT_ANKLE),
            ]
            
            for start_idx, end_idx in connections:
                start_lm = self.get_landmark(start_idx)
                end_lm = self.get_landmark(end_idx)
                
                if start_lm and end_lm:
                    if start_lm.visibility > 0.5 and end_lm.visibility > 0.5:
                        start_pos = start_lm.to_pixel(w, h)
                        end_pos = end_lm.to_pixel(w, h)
                        cv2.line(frame, start_pos, end_pos, (255, 255, 255), 2)
        
        return frame
    
    def is_pose_detected(self) -> bool:
        """Check if pose is currently detected"""
        return self.pose_detected
    
    def release(self):
        """Release MediaPipe resources"""
        if hasattr(self, 'landmarker') and self.landmarker:
            self.landmarker.close()
            logger.info("PoseDetector resources released")
    
    def __del__(self):
        """Destructor"""
        try:
            self.release()
        except:
            pass  # Silently ignore errors during cleanup


def test_pose_detection():
    """Test pose detection with webcam"""
    print("=" * 50)
    print("Pose Detection Test")
    print("=" * 50)
    print("\nPress 'q' to quit")
    
    # Import here to avoid circular dependency
    from src.webcam_manager import WebcamManager, FPSCounter
    
    # Initialize webcam and pose detector
    cam = WebcamManager(camera_id=0)
    pose_detector = PoseDetector(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5
    )
    fps_counter = FPSCounter()
    
    if not cam.start():
        print("❌ Failed to start camera!")
        return
    
    print("✅ Camera started")
    print("✅ Pose detector initialized")
    print("\nDetecting pose...")
    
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
                
                # Show status
                cv2.putText(
                    frame,
                    "Pose Detected!",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
            else:
                cv2.putText(
                    frame,
                    "No Pose Detected",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
            
            # Update and draw FPS
            fps_counter.update()
            frame = fps_counter.draw_fps(frame)
            
            # Display
            cv2.imshow("Pose Detection Test - Press 'q' to quit", frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        cam.release()
        pose_detector.release()
        cv2.destroyAllWindows()
    
    print("\n✅ Pose detection test complete!")


if __name__ == "__main__":
    test_pose_detection()
