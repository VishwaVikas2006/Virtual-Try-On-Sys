"""
Garment Overlay Module
Uses perspective warp to map garment directly onto body landmarks
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict
from .garment_manager import Garment
from .utils.logger import logger


class GarmentOverlay:
    """
    Overlays garment images onto video frames using perspective warping.
    Maps garment corners directly to body landmark positions for natural tracking.
    """
    
    def __init__(self):
        self.overlay_enabled = True
        self.alpha = 1.0
        self.debug_mode = False
        # Smoothing: store previous positions to reduce jitter
        self._prev_pts = None
        self._smooth_factor = 0.4  # 0 = no smoothing, 1 = max smoothing
        logger.info("GarmentOverlay initialized")
    
    def overlay_garment(self,
                       frame: np.ndarray,
                       garment: Garment,
                       landmarks: Dict,
                       scale_factor: float = 1.2) -> np.ndarray:
        """
        Overlay garment on frame using perspective warp.
        
        Strategy:
        1. Get 4 body landmarks (left/right shoulder, left/right hip)
        2. Expand them outward by scale_factor for a natural fit
        3. Warp the garment image to fill that quadrilateral
        4. Alpha-composite onto the frame
        """
        if not self.overlay_enabled:
            return frame
        
        try:
            # Get required landmarks
            left_shoulder = landmarks.get('left_shoulder')
            right_shoulder = landmarks.get('right_shoulder')
            left_hip = landmarks.get('left_hip')
            right_hip = landmarks.get('right_hip')
            left_elbow = landmarks.get('left_elbow')
            right_elbow = landmarks.get('right_elbow')
            
            if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
                return frame
            
            # Skip if shoulders not visible enough
            if (left_shoulder.visibility < 0.3 or right_shoulder.visibility < 0.3):
                return frame
            
            h, w = frame.shape[:2]
            
            # Body landmark pixel positions
            ls = np.array([left_shoulder.x * w, left_shoulder.y * h], dtype=np.float32)
            rs = np.array([right_shoulder.x * w, right_shoulder.y * h], dtype=np.float32)
            lh = np.array([left_hip.x * w, left_hip.y * h], dtype=np.float32)
            rh = np.array([right_hip.x * w, right_hip.y * h], dtype=np.float32)
            
            # Elbow positions for adaptive sleeve width
            le = None
            re = None
            if left_elbow and left_elbow.visibility > 0.3:
                le = np.array([left_elbow.x * w, left_elbow.y * h], dtype=np.float32)
            if right_elbow and right_elbow.visibility > 0.3:
                re = np.array([right_elbow.x * w, right_elbow.y * h], dtype=np.float32)
            
            # Sanity check
            shoulder_width = np.linalg.norm(ls - rs)
            if shoulder_width < 30:
                return frame
            
            # Expand the body quadrilateral outward for natural garment coverage
            shoulder_mid = (ls + rs) / 2
            hip_mid = (lh + rh) / 2
            
            # Direction vectors
            shoulder_vec = rs - ls  # left-to-right
            torso_vec = hip_mid - shoulder_mid  # top-to-bottom
            torso_len = np.linalg.norm(torso_vec)
            
            if torso_len < 20:
                return frame
            
            # Adaptive horizontal expansion based on elbow positions
            # T-shirt sleeves typically reach mid-upper-arm (halfway to elbow)
            if le is not None and re is not None:
                # Use elbows to calculate how far sleeves should extend
                # Sleeve covers ~60% of the distance from shoulder to elbow
                left_sleeve_pt = ls + (le - ls) * 0.55
                right_sleeve_pt = rs + (re - rs) * 0.55
                
                # Calculate expansion needed to reach sleeve points
                # Project sleeve extension onto shoulder direction
                shoulder_dir = shoulder_vec / np.linalg.norm(shoulder_vec)
                left_ext = np.dot(ls - left_sleeve_pt, shoulder_dir) / np.linalg.norm(shoulder_vec)
                right_ext = np.dot(right_sleeve_pt - rs, shoulder_dir) / np.linalg.norm(shoulder_vec)
                
                expand_h = max(left_ext, right_ext, 0.30)
            else:
                # Fallback: generous fixed expansion for sleeve coverage
                expand_h = 0.40
            
            # Vertical top: neckline rises above shoulder landmarks
            expand_v_top = 0.35
            # Vertical bottom: t-shirt extends slightly below hip landmarks
            expand_v_bot = 0.12
            
            # Compute expanded destination points
            dst_tl = ls - shoulder_vec * expand_h - torso_vec * expand_v_top  # top-left
            dst_tr = rs + shoulder_vec * expand_h - torso_vec * expand_v_top  # top-right
            dst_bl = lh - shoulder_vec * expand_h + torso_vec * expand_v_bot  # bottom-left
            dst_br = rh + shoulder_vec * expand_h + torso_vec * expand_v_bot  # bottom-right
            
            dst_pts = np.array([dst_tl, dst_tr, dst_bl, dst_br], dtype=np.float32)
            
            # Smooth positions to reduce jitter
            if self._prev_pts is not None:
                dst_pts = self._prev_pts * self._smooth_factor + dst_pts * (1 - self._smooth_factor)
            self._prev_pts = dst_pts.copy()
            
            # Source points: corners of the garment image
            gh, gw = garment.image.shape[:2]
            src_pts = np.array([
                [0, 0],        # top-left
                [gw, 0],       # top-right  
                [0, gh],       # bottom-left
                [gw, gh]       # bottom-right
            ], dtype=np.float32)
            
            # Compute perspective transform
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            
            # Warp garment to frame size
            warped = cv2.warpPerspective(
                garment.image, M, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0)
            )
            
            # Alpha-composite warped garment onto frame
            result = self._composite_rgba_on_bgr(frame, warped, self.alpha)
            
            # Debug visualization
            if self.debug_mode:
                pts = dst_pts.astype(int)
                cv2.line(result, tuple(pts[0]), tuple(pts[1]), (0, 255, 0), 2)  # top
                cv2.line(result, tuple(pts[2]), tuple(pts[3]), (0, 255, 255), 2)  # bottom
                cv2.line(result, tuple(pts[0]), tuple(pts[2]), (255, 0, 255), 2)  # left
                cv2.line(result, tuple(pts[1]), tuple(pts[3]), (255, 0, 255), 2)  # right
                for pt in pts:
                    cv2.circle(result, tuple(pt), 6, (0, 255, 0), -1)
            
            return result
        
        except Exception as e:
            logger.error(f"Error overlaying garment: {str(e)}")
            import traceback
            traceback.print_exc()
            return frame
    
    def _composite_rgba_on_bgr(self, 
                                bg: np.ndarray, 
                                fg_rgba: np.ndarray,
                                opacity: float = 1.0) -> np.ndarray:
        """
        Composite a full-frame RGBA foreground onto a BGR background.
        Only blends pixels where alpha > 0.
        """
        result = bg.copy()
        
        # Get alpha mask
        alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0 * opacity
        mask = alpha > 0.01
        
        if not np.any(mask):
            return result
        
        # The garment image is RGBA (from PIL). OpenCV frame is BGR.
        # Convert RGBA foreground to BGR for blending
        fg_bgr = cv2.cvtColor(fg_rgba, cv2.COLOR_RGBA2BGR)
        
        # Blend only where mask is True
        alpha_3 = np.stack([alpha] * 3, axis=2)
        
        blended = (fg_bgr * alpha_3 + bg * (1.0 - alpha_3)).astype(np.uint8)
        
        # Apply blended pixels where alpha > 0
        result[mask] = blended[mask]
        
        return result

    def _draw_debug_info(self,
                        frame: np.ndarray,
                        left_shoulder: Tuple[int, int],
                        right_shoulder: Tuple[int, int],
                        left_hip: Tuple[int, int],
                        right_hip: Tuple[int, int],
                        garment_name: str):
        """Draw debug visualization"""
        cv2.line(frame, left_shoulder, right_shoulder, (0, 255, 0), 2)
        cv2.line(frame, left_hip, right_hip, (0, 255, 255), 2)
        cv2.line(frame, left_shoulder, left_hip, (255, 0, 255), 2)
        cv2.line(frame, right_shoulder, right_hip, (255, 0, 255), 2)
        for point in [left_shoulder, right_shoulder, left_hip, right_hip]:
            cv2.circle(frame, point, 5, (0, 0, 255), -1)
    
    def set_overlay_enabled(self, enabled: bool):
        """Enable or disable overlay"""
        self.overlay_enabled = enabled
        logger.info(f"Overlay {'enabled' if enabled else 'disabled'}")
    
    def set_alpha(self, alpha: float):
        """Set overlay opacity (0.0 to 1.0)"""
        self.alpha = np.clip(alpha, 0.0, 1.0)
        logger.info(f"Overlay alpha set to {self.alpha:.2f}")
    
    def set_debug_mode(self, enabled: bool):
        """Enable or disable debug visualization"""
        self.debug_mode = enabled
        logger.info(f"Debug mode {'enabled' if enabled else 'disabled'}")
    
    def toggle_overlay(self):
        """Toggle overlay on/off"""
        self.overlay_enabled = not self.overlay_enabled
        return self.overlay_enabled
