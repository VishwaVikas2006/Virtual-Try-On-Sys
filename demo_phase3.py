"""
Phase 3 Demo: Virtual Try-On with Garment Overlay
Real-time garment overlay on webcam feed using pose detection
"""

import cv2
import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.webcam_manager import WebcamManager, FPSCounter
from src.pose_detection import PoseDetector
from src.body_measurements import BodyMeasurements
from src.garment_manager import GarmentManager, create_sample_garment_image
from src.garment_overlay import GarmentOverlay
from src.size_recommender import SizeRecommender
from src.cpvton_adapter import CPVTONAdapter, CPVTONConfig
from src.utils.logger import logger


class VirtualTryOnApp:
    """
    Virtual Try-On Application - Phase 3
    Combines pose detection with garment overlay
    """
    
    def __init__(self, camera_id: int = 0):
        """Initialize application"""
        print("\n" + "=" * 60)
        print("  🎽 AI VIRTUAL TRY-ON SYSTEM - Phase 3")
        print("=" * 60)
        
        # Initialize components
        print("\n📷 Initializing camera...")
        self.webcam = WebcamManager(camera_id=camera_id, width=1280, height=720)
        self.webcam.start()
        self.fps_counter = FPSCounter()
        
        print("🧍 Initializing pose detector...")
        self.pose_detector = PoseDetector(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        print("📏 Initializing body measurements...")
        self.measurements = BodyMeasurements()
        
        print("👕 Loading garments...")
        self.garment_manager = GarmentManager()
        
        # Create sample garment if no garments exist
        if not self.garment_manager.has_garments():
            print("  ℹ  No garments found. Creating sample...")
            sample_path = "data/garments/white-shirt.png"
            Path(sample_path).parent.mkdir(parents=True, exist_ok=True)
            create_sample_garment_image(sample_path)
            # Reload garments
            self.garment_manager = GarmentManager()
        
        print("🎨 Initializing overlay engine...")
        self.overlay_engine = GarmentOverlay()
        
        print("📐 Initializing size recommender...")
        self.size_recommender = SizeRecommender()
        self._current_recommendation = None
        
        print("Initializing CP-VTON+ adapter...")
        cpvton_config = CPVTONConfig()
        if Path(cpvton_config.model_dir).exists():
            cpvton_config.use_fallback = False  # Enable neural network mode if models exist
        self.cpvton_adapter = CPVTONAdapter(config=cpvton_config)
        self._cpvton_result = None
        
        # State variables
        self.show_landmarks = True
        self.show_measurements = True
        self.show_size_recommendation = True
        self.overlay_enabled = True
        self.debug_mode = True
        self.running = False
        
        print("\n✅ All components initialized!")
        self._prompt_height()
        self._print_controls()
    
    def _prompt_height(self):
        """Prompt user for height to calibrate size recommendations"""
        print("\n" + "-" * 60)
        print("  SIZE RECOMMENDATION SETUP")
        print("-" * 60)
        print("  Enter your height in cm for accurate size recommendations.")
        print("  (You can also press H during the app to re-enter height)")
        try:
            height_input = input("  Your height in cm (e.g. 175): ").strip()
            if height_input:
                height_cm = float(height_input)
                self.size_recommender.set_user_height(height_cm)
                print(f"  ✅ Height set to {height_cm} cm")
                print("  Stand fully visible in camera for calibration...")
            else:
                print("  ⚠️  Skipped. Press H anytime to set height.")
        except ValueError:
            print("  ⚠️  Invalid input. Press H anytime to set height.")
        print("-" * 60)
    
    def _print_controls(self):
        """Print keyboard controls"""
        print("\n" + "=" * 60)
        print("KEYBOARD CONTROLS:")
        print("=" * 60)
        print("  Q / ESC    : Quit application")
        print("  L          : Toggle landmarks visualization")
        print("  M          : Toggle measurements display")
        print("  R          : Toggle size recommendation display")
        print("  H          : Set/change height for size calibration")
        print("  C          : Capture frame & process with CP-VTON+")
        print("  O          : Toggle garment overlay")
        print("  D          : Toggle debug mode")
        print("  S          : Take screenshot")
        print("  N          : Next garment")
        print("  P          : Previous garment")
        print("  + / =      : Increase overlay opacity")
        print("  - / _      : Decrease overlay opacity")
        print("=" * 60)
    
    def run(self):
        """Main application loop"""
        self.running = True
        frame_count = 0
        
        print("\n▶  Starting virtual try-on...\n")
        
        try:
            while self.running:
                # Capture frame
                ret, frame = self.webcam.read_frame()
                if not ret:
                    logger.error("Failed to capture frame")
                    break
                
                # Update FPS
                self.fps_counter.update()
                
                frame_count += 1
                
                # Detect pose
                pose_detected = self.pose_detector.detect(frame)
                
                if pose_detected:
                    # Extract landmarks
                    landmarks_dict = self.pose_detector.get_landmarks_dict()
                    
                    # Overlay garment if enabled
                    if self.overlay_enabled and self.garment_manager.has_garments():
                        current_garment = self.garment_manager.get_current_garment()
                        if current_garment:
                            frame = self.overlay_engine.overlay_garment(
                                frame,
                                current_garment,
                                landmarks_dict,
                                scale_factor=1.15
                            )
                    
                    # Draw landmarks (after overlay)
                    if self.show_landmarks:
                        frame = self.pose_detector.draw_landmarks(frame)
                    
                    h, w = frame.shape[:2]
                    
                    # Calculate measurements
                    metrics = self.measurements.calculate(self.pose_detector, w, h)
                    
                    if self.show_measurements and metrics:
                        self._draw_measurements(frame, metrics)
                    
                    # Size recommendation: calibrate + recommend
                    if metrics and self.size_recommender.user_height_cm is not None:
                        # Keep calibrating (refines over time)
                        self.size_recommender.calibrate(
                            self.pose_detector, w, h
                        )
                        
                        if self.size_recommender.is_calibrated and self.garment_manager.has_garments():
                            garment = self.garment_manager.get_current_garment()
                            if garment:
                                rec = self.size_recommender.get_stable_recommendation(
                                    metrics, garment
                                )
                                if rec:
                                    self._current_recommendation = rec
                    
                    # Draw size recommendation
                    if self.show_size_recommendation and self._current_recommendation:
                        self._draw_size_recommendation(frame, self._current_recommendation)
                
                else:
                    # No pose detected
                    cv2.putText(frame, "No person detected - Stand in front of camera",
                              (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Draw info overlay
                self._draw_info_overlay(frame, frame_count)
                
                # Display frame
                cv2.imshow('Virtual Try-On', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                self._handle_keypress(key, frame)
                
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
        
        finally:
            self.cleanup()
    
    def _draw_measurements(self, frame, metrics):
        """Draw body measurements on frame"""
        y_offset = 120
        line_height = 30
        
        measurements_text = [
            f"Shoulder: {metrics.shoulder_width:.1f} cm",
            f"Torso: {metrics.torso_height:.1f} cm",
            f"Hip: {metrics.hip_width:.1f} cm",
            f"Confidence: {metrics.confidence:.2f}"
        ]
        
        for i, text in enumerate(measurements_text):
            y = y_offset + i * line_height
            cv2.putText(frame, text, (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, text, (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    
    def _draw_size_recommendation(self, frame, rec):
        """Draw size recommendation on frame"""
        h, w = frame.shape[:2]
        
        # Background panel (bottom-right)
        panel_w, panel_h = 280, 160
        x0 = w - panel_w - 10
        y0 = h - panel_h - 10
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 200, 200), 2)
        
        # Title
        cv2.putText(frame, "SIZE RECOMMENDATION", (x0 + 10, y0 + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        
        # Recommended size (large)
        size_color = (0, 255, 0) if rec.fit_score >= 0.7 else (0, 200, 255) if rec.fit_score >= 0.5 else (0, 0, 255)
        cv2.putText(frame, rec.recommended_size, (x0 + 10, y0 + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, size_color, 3)
        
        # Fit label + score
        cv2.putText(frame, f"{rec.fit_label} ({rec.fit_score:.0%})", (x0 + 80, y0 + 58),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Fit details
        y_offset = y0 + 85
        for key, note in list(rec.details.items())[:4]:
            text = f"{key}: {note}"
            color = (0, 255, 0) if "Good" in note else (0, 200, 255) if "OK" in note else (0, 100, 255)
            cv2.putText(frame, text, (x0 + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
            y_offset += 20
        
        # Calibration status
        if self.size_recommender.is_calibrated:
            cal_text = f"Cal: {self.size_recommender.px_to_cm:.3f} cm/px"
            cv2.putText(frame, cal_text, (x0 + 10, y0 + panel_h - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    
    def _draw_info_overlay(self, frame, frame_count):
        """Draw information overlay"""
        h, w = frame.shape[:2]
        
        # FPS
        fps = self.fps_counter.get_fps()
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Current garment
        if self.garment_manager.has_garments():
            garment = self.garment_manager.get_current_garment()
            garment_text = f"Garment: {garment.name}"
            garment_count = f"({self.garment_manager.current_garment_id}/{self.garment_manager.get_garment_count()})"
        else:
            garment_text = "No garments loaded"
            garment_count = ""
        
        cv2.putText(frame, garment_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, garment_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
        
        if garment_count:
            cv2.putText(frame, garment_count, (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Overlay status
        overlay_text = f"Overlay: {'ON' if self.overlay_enabled else 'OFF'}"
        overlay_color = (0, 255, 0) if self.overlay_enabled else (0, 0, 255)
        cv2.putText(frame, overlay_text, (w - 200, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, overlay_color, 2)
        
        # Alpha
        alpha_text = f"Alpha: {self.overlay_engine.alpha:.2f}"
        cv2.putText(frame, alpha_text, (w - 200, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Debug mode indicator
        if self.debug_mode:
            cv2.putText(frame, "DEBUG", (w - 100, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Calibration status
        if self.size_recommender.user_height_cm:
            cal_status = "Cal: OK" if self.size_recommender.is_calibrated else "Cal: Stand fully visible..."
            cal_color = (0, 255, 0) if self.size_recommender.is_calibrated else (0, 165, 255)
            cv2.putText(frame, cal_status, (w - 250, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, cal_color, 1)
        
        # CP-VTON+ status
        if self.cpvton_adapter.is_available:
            if self.cpvton_adapter.config.use_fallback:
                cpvton_status = "CPVTON: NN Ready (Fallback)"
                cpvton_color = (0, 200, 255)
            else:
                cpvton_status = "CPVTON: Neural Network"
                cpvton_color = (0, 255, 0)
        else:
            cpvton_status = "CPVTON: Fallback"
            cpvton_color = (200, 200, 200)
        cv2.putText(frame, cpvton_status, (w - 280, 145),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, cpvton_color, 1)
    
    def _handle_keypress(self, key, frame):
        """Handle keyboard input"""
        if key == ord('q') or key == 27:  # Q or ESC
            print("\n👋 Exiting...")
            self.running = False
        
        elif key == ord('l'):
            self.show_landmarks = not self.show_landmarks
            print(f"Landmarks: {'ON' if self.show_landmarks else 'OFF'}")
        
        elif key == ord('m'):
            self.show_measurements = not self.show_measurements
            print(f"Measurements: {'ON' if self.show_measurements else 'OFF'}")
        
        elif key == ord('o'):
            self.overlay_enabled = not self.overlay_enabled
            self.overlay_engine.set_overlay_enabled(self.overlay_enabled)
            print(f"Overlay: {'ON' if self.overlay_enabled else 'OFF'}")
        
        elif key == ord('d'):
            self.debug_mode = not self.debug_mode
            self.overlay_engine.set_debug_mode(self.debug_mode)
            print(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
        
        elif key == ord('s'):
            self._save_screenshot(frame)
        
        elif key == ord('n'):
            self.garment_manager.next_garment()
            if self.garment_manager.has_garments():
                garment = self.garment_manager.get_current_garment()
                print(f"Next garment: {garment.name}")
        
        elif key == ord('p'):
            self.garment_manager.previous_garment()
            if self.garment_manager.has_garments():
                garment = self.garment_manager.get_current_garment()
                print(f"Previous garment: {garment.name}")
        
        elif key in [ord('+'), ord('=')]:
            new_alpha = min(1.0, self.overlay_engine.alpha + 0.1)
            self.overlay_engine.set_alpha(new_alpha)
            print(f"Alpha: {new_alpha:.2f}")
        
        elif key in [ord('-'), ord('_')]:
            new_alpha = max(0.0, self.overlay_engine.alpha - 0.1)
            self.overlay_engine.set_alpha(new_alpha)
            print(f"Alpha: {new_alpha:.2f}")
        
        elif key == ord('r'):
            self.show_size_recommendation = not self.show_size_recommendation
            print(f"Size recommendation: {'ON' if self.show_size_recommendation else 'OFF'}")
        
        elif key == ord('h'):
            # Re-enter height (prints prompt to console)
            try:
                height_input = input("Enter your height in cm: ").strip()
                if height_input:
                    height_cm = float(height_input)
                    self.size_recommender.set_user_height(height_cm)
                    self._current_recommendation = None
                    print(f"Height set to {height_cm} cm. Recalibrating...")
            except ValueError:
                print("Invalid height input.")
        
        elif key == ord('c'):
            # Capture frame and process with CP-VTON+
            if self.pose_detector.is_pose_detected() and self.garment_manager.has_garments():
                garment = self.garment_manager.get_current_garment()
                mode = "Neural Network" if (self.cpvton_adapter.is_available and not self.cpvton_adapter.config.use_fallback) else "Fallback"
                print(f"\nCapturing frame for CP-VTON+ ({mode} mode)...")
                self._process_cpvton(frame, garment)
            else:
                print("Need pose detection and garment loaded for CP-VTON+")
        
        elif key == ord('f'):
            # Toggle fallback/neural network mode
            if self.cpvton_adapter.is_available:
                self.cpvton_adapter.config.use_fallback = not self.cpvton_adapter.config.use_fallback
                mode = "Fallback" if self.cpvton_adapter.config.use_fallback else "Neural Network"
                print(f"CP-VTON+ mode: {mode}")
            else:
                print("Neural network models not loaded - fallback only")
    
    def _save_screenshot(self, frame):
        """Save current frame as screenshot"""
        from datetime import datetime
        
        screenshots_dir = Path("screenshots")
        screenshots_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = screenshots_dir / f"tryon_{timestamp}.jpg"
        
        cv2.imwrite(str(filename), frame)
        print(f"📸 Screenshot saved: {filename}")
    
    def _process_cpvton(self, frame, garment):
        """Process current frame with CP-VTON+ for high-quality try-on"""
        from datetime import datetime
        
        try:
            print("  Processing with CP-VTON+ (this may take a moment)...")
            
            # Process through CP-VTON+
            result, metadata = self.cpvton_adapter.process(
                frame.copy(),
                garment,
                self.pose_detector
            )
            
            self._cpvton_result = result
            
            # Save result
            output_dir = Path("cpvton_outputs")
            output_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = output_dir / f"cpvton_{timestamp}.jpg"
            
            cv2.imwrite(str(output_path), result)
            
            method = metadata.get("method", "unknown")
            print(f"  ✅ CP-VTON+ complete (method: {method})")
            print(f"  💾 Saved: {output_path}")
            
            # Display result in new window
            cv2.imshow('CP-VTON+ Result - Press any key to close', result)
            
        except Exception as e:
            print(f"  ❌ CP-VTON+ processing failed: {e}")
            import traceback
            traceback.print_exc()
    
    def cleanup(self):
        """Clean up resources"""
        print("\n🧹 Cleaning up...")
        self.webcam.release()
        cv2.destroyAllWindows()
        print("✅ Cleanup complete")


def main():
    """Main entry point"""
    # Check for available cameras
    print("\nLooking for cameras...")
    cameras = WebcamManager.list_available_cameras()
    
    if not cameras:
        print("❌ No cameras found!")
        return
    
    print(f"✅ Found {len(cameras)} camera(s)")
    
    # Use first available camera
    camera_id = cameras[0]
    print(f"Using camera {camera_id}\n")
    
    # Create and run application
    app = VirtualTryOnApp(camera_id=camera_id)
    app.run()


if __name__ == "__main__":
    main()
