"""
Webcam Manager Module
Handles webcam capture and video stream processing
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from .utils.logger import logger
from .utils.error_handler import CameraError, safe_execute


class WebcamManager:
    """
    Manages webcam capture and video stream operations
    """
    
    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True
    ):
        """
        Initialize webcam manager
        
        Args:
            camera_id: Camera device ID (0 for default camera)
            width: Frame width in pixels
            height: Frame height in pixels
            fps: Target frames per second
            mirror: Whether to flip frame horizontally
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_opened = False
        self.frame_count = 0
        
        logger.info(f"WebcamManager initialized (Camera: {camera_id}, {width}x{height} @ {fps}fps)")
    
    def start(self) -> bool:
        """
        Start webcam capture
        
        Returns:
            True if camera opened successfully, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            
            if not self.cap.isOpened():
                raise CameraError(f"Cannot open camera {self.camera_id}")
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            # Verify actual settings
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            
            self.is_opened = True
            logger.info(f"Camera started: {actual_width}x{actual_height} @ {actual_fps}fps")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to start camera: {str(e)}")
            self.is_opened = False
            return False
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a single frame from webcam
        
        Returns:
            Tuple of (success, frame)
            - success: True if frame read successfully
            - frame: BGR image as numpy array, or None if failed
        """
        if not self.is_opened or self.cap is None:
            return False, None
        
        success, frame = self.cap.read()
        
        if not success:
            logger.warning("Failed to read frame from camera")
            return False, None
        
        # Mirror frame if enabled
        if self.mirror:
            frame = cv2.flip(frame, 1)
        
        self.frame_count += 1
        return True, frame
    
    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.is_opened = False
            logger.info("Camera released")
    
    def get_frame_size(self) -> Tuple[int, int]:
        """
        Get current frame dimensions
        
        Returns:
            Tuple of (width, height)
        """
        if self.cap is not None and self.is_opened:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return width, height
        return self.width, self.height
    
    def get_fps(self) -> int:
        """Get current FPS setting"""
        if self.cap is not None and self.is_opened:
            return int(self.cap.get(cv2.CAP_PROP_FPS))
        return self.fps
    
    def is_available(self) -> bool:
        """Check if camera is available and working"""
        return self.is_opened and self.cap is not None and self.cap.isOpened()
    
    @staticmethod
    def list_available_cameras(max_test: int = 5) -> list:
        """
        List available camera devices
        
        Args:
            max_test: Maximum number of camera IDs to test
            
        Returns:
            List of available camera IDs
        """
        available = []
        for i in range(max_test):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(i)
                cap.release()
        
        logger.info(f"Available cameras: {available}")
        return available
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.release()
    
    def __del__(self):
        """Destructor to ensure camera is released"""
        self.release()


class FPSCounter:
    """
    Utility class to calculate and display FPS
    """
    
    def __init__(self, smoothing: float = 0.9):
        """
        Initialize FPS counter
        
        Args:
            smoothing: Smoothing factor for FPS calculation (0-1)
        """
        self.smoothing = smoothing
        self.fps = 0.0
        self.prev_time = cv2.getTickCount()
    
    def update(self) -> float:
        """
        Update FPS calculation
        
        Returns:
            Current FPS value
        """
        current_time = cv2.getTickCount()
        time_diff = (current_time - self.prev_time) / cv2.getTickFrequency()
        
        if time_diff > 0:
            current_fps = 1.0 / time_diff
            # Smooth FPS using exponential moving average
            self.fps = self.smoothing * self.fps + (1 - self.smoothing) * current_fps
        
        self.prev_time = current_time
        return self.fps
    
    def get_fps(self) -> float:
        """Get current FPS value"""
        return self.fps
    
    def draw_fps(self, frame: np.ndarray, position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """
        Draw FPS on frame
        
        Args:
            frame: Image frame
            position: Text position (x, y)
            
        Returns:
            Frame with FPS text
        """
        fps_text = f"FPS: {self.fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        return frame


def test_webcam():
    """Test webcam functionality"""
    print("=" * 50)
    print("Webcam Manager Test")
    print("=" * 50)
    
    # List available cameras
    print("\nSearching for cameras...")
    cameras = WebcamManager.list_available_cameras()
    print(f"Found {len(cameras)} camera(s): {cameras}")
    
    if not cameras:
        print("\n❌ No cameras found!")
        return
    
    # Test first available camera
    print(f"\nTesting camera {cameras[0]}...")
    print("Press 'q' to quit")
    
    with WebcamManager(camera_id=cameras[0]) as cam:
        if not cam.is_available():
            print("❌ Failed to open camera!")
            return
        
        fps_counter = FPSCounter()
        
        while True:
            success, frame = cam.read_frame()
            
            if not success:
                print("❌ Failed to read frame")
                break
            
            # Update FPS
            fps_counter.update()
            frame = fps_counter.draw_fps(frame)
            
            # Display frame
            cv2.imshow("Webcam Test - Press 'q' to quit", frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()
    print("\n✅ Webcam test complete!")


if __name__ == "__main__":
    test_webcam()
