"""
CP-VTON+ (Characteristic-Preserved Virtual Try-On Plus) Integration Module

Full neural network pipeline for realistic virtual garment try-on.

Pipeline:
    1. Preprocessing: Create agnostic person, pose heatmap, body shape mask
    2. GMM: Geometric matching - warp cloth to body shape via TPS
    3. TOM: Try-on synthesis - generate realistic composite image
    4. Post-processing: Resize, blend, enhance

Architecture (from pre-trained checkpoints):
    GMM: extractionA(22ch) + extractionB(1ch) + correlation + regression -> TPS
    TOM: UNet(26ch -> 4ch) with composition mask
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Tuple, Dict
from dataclasses import dataclass

from .garment_manager import Garment
from .pose_detection import PoseDetector
from .networks import GMM, UnetGenerator
from .segmentation import HumanParser
from .utils.logger import logger


@dataclass
class CPVTONConfig:
    """Configuration for CP-VTON+ model"""
    model_dir: Path = Path("models/CP-VTON+/checkpoints")
    
    # Model paths
    gmm_checkpoint: str = "GMM/gmm_final.pth"
    tom_checkpoint: str = "TOM/tom_final.pth"
    
    # Image dimensions (must match training)
    input_height: int = 256
    input_width: int = 192
    
    # GMM settings
    grid_size: int = 5  # TPS control grid (5x5 = 25 points)
    
    # Person representation channels
    # GMM input A: 3 (agnostic RGB) + 18 (pose heatmap) + 1 (body shape) = 22
    gmm_input_A: int = 22
    gmm_input_B: int = 1  # cloth mask
    
    # TOM input: 3 (agnostic) + 3 (warped cloth) + 1 (cloth mask) + 18 (pose) + 1 (shape) = 26
    tom_input: int = 26
    tom_output: int = 4  # 3 RGB + 1 composition mask
    
    # Pose heatmap settings
    num_keypoints: int = 18
    heatmap_sigma: float = 6.0
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Processing
    use_fallback: bool = True  # Fallback if models unavailable


class CPVTONAdapter:
    """
    Full CP-VTON+ virtual try-on pipeline.
    
    Two modes:
    1. Neural network mode: GMM cloth warping + TOM try-on synthesis
    2. Fallback mode: Enhanced perspective warp (when models unavailable)
    """
    
    def __init__(self, config: Optional[CPVTONConfig] = None):
        self.config = config or CPVTONConfig()
        self.device = torch.device(self.config.device)
        
        # Neural network models
        self.gmm_model: Optional[GMM] = None
        self.tom_model: Optional[UnetGenerator] = None
        
        # Human parser for segmentation-based preprocessing
        self.human_parser: Optional[HumanParser] = None
        
        self._models_loaded = False
        
        logger.info(f"CPVTONAdapter initialized (device: {self.device})")
        self._load_models()
        self._init_segmentation()
    
    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------
    
    def _load_models(self):
        """Load GMM and TOM neural network weights."""
        model_dir = self.config.model_dir
        
        if not model_dir.exists():
            logger.warning(f"CP-VTON+ model directory not found: {model_dir}")
            logger.info("Using fallback mode (enhanced perspective warp)")
            return
        
        gmm_path = model_dir / self.config.gmm_checkpoint
        tom_path = model_dir / self.config.tom_checkpoint
        
        missing = []
        if not gmm_path.exists():
            missing.append(f"GMM: {gmm_path}")
        if not tom_path.exists():
            missing.append(f"TOM: {tom_path}")
        
        if missing:
            for m in missing:
                logger.warning(f"Missing: {m}")
            logger.info("Using fallback mode")
            return
        
        try:
            logger.info("Loading CP-VTON+ neural networks...")
            
            # Initialize architectures
            self.gmm_model = GMM(
                input_nc_A=self.config.gmm_input_A,
                input_nc_B=self.config.gmm_input_B,
                out_h=self.config.input_height,
                out_w=self.config.input_width,
                grid_size=self.config.grid_size,
            )
            self.tom_model = UnetGenerator(
                input_nc=self.config.tom_input,
                output_nc=self.config.tom_output,
            )
            
            # Load pre-trained weights
            gmm_weights = torch.load(str(gmm_path), map_location=self.device)
            tom_weights = torch.load(str(tom_path), map_location=self.device)
            
            # strict=False for GMM because TPS buffers are computed at init
            gmm_result = self.gmm_model.load_state_dict(gmm_weights, strict=False)
            tom_result = self.tom_model.load_state_dict(tom_weights, strict=True)
            
            # Verify only TPS buffers are missing
            unexpected_missing = [
                k for k in gmm_result.missing_keys
                if not k.startswith("tps.")
            ]
            if unexpected_missing:
                logger.warning(f"GMM unexpected missing keys: {unexpected_missing}")
            if gmm_result.unexpected_keys:
                logger.warning(f"GMM unexpected keys: {gmm_result.unexpected_keys}")
            
            # Move to device and set eval mode
            self.gmm_model = self.gmm_model.to(self.device).eval()
            self.tom_model = self.tom_model.to(self.device).eval()
            
            self._models_loaded = True
            
            gmm_params = sum(p.numel() for p in self.gmm_model.parameters())
            tom_params = sum(p.numel() for p in self.tom_model.parameters())
            logger.info(f"  [OK] GMM loaded ({gmm_params:,} params)")
            logger.info(f"  [OK] TOM loaded ({tom_params:,} params)")
            logger.info("CP-VTON+ neural network mode active!")
            
        except Exception as e:
            logger.error(f"Failed to load CP-VTON+ models: {e}")
            import traceback
            traceback.print_exc()
            logger.info("Falling back to enhanced perspective warp")
            self.gmm_model = None
            self.tom_model = None
            self._models_loaded = False
    
    def _init_segmentation(self):
        """Initialize human segmentation parser."""
        try:
            self.human_parser = HumanParser()
            logger.info("HumanParser segmentation ready")
        except Exception as e:
            logger.warning(f"Could not initialize HumanParser: {e}")
            self.human_parser = None

    @property
    def is_available(self) -> bool:
        """Check if neural network models are loaded"""
        return self._models_loaded
    
    # ------------------------------------------------------------------
    # MediaPipe -> CP-VTON+ Pose Mapping
    # ------------------------------------------------------------------
    
    # CP-VTON+ uses 18 OpenPose-style keypoints
    # Map from MediaPipe landmark indices to CP-VTON keypoint indices
    POSE_MAPPING = {
        0: 0,    # Nose -> Nose
        # 1: Neck (computed as midpoint of shoulders)
        12: 2,   # Right Shoulder
        14: 3,   # Right Elbow
        16: 4,   # Right Wrist
        11: 5,   # Left Shoulder
        13: 6,   # Left Elbow
        15: 7,   # Left Wrist
        24: 8,   # Right Hip
        26: 9,   # Right Knee
        28: 10,  # Right Ankle
        23: 11,  # Left Hip
        25: 12,  # Left Knee
        27: 13,  # Left Ankle
        5: 14,   # Right Eye
        2: 15,   # Left Eye
        8: 16,   # Right Ear
        7: 17,   # Left Ear
    }
    
    # ------------------------------------------------------------------
    # Preprocessing: Create Model Inputs
    # ------------------------------------------------------------------
    
    def _create_pose_heatmap(
        self,
        pose_detector: PoseDetector,
        h: int, w: int
    ) -> np.ndarray:
        """
        Create 18-channel pose heatmap from MediaPipe landmarks.
        
        Each channel has a Gaussian at the corresponding keypoint location.
        
        Args:
            pose_detector: Detector with current pose data
            h, w: Output heatmap dimensions
            
        Returns:
            (h, w, 18) float32 heatmap
        """
        heatmap = np.zeros((h, w, self.config.num_keypoints), dtype=np.float32)
        sigma = self.config.heatmap_sigma
        
        if not pose_detector.is_pose_detected():
            return heatmap
        
        # Generate coordinate grids for Gaussian computation
        y_grid, x_grid = np.ogrid[:h, :w]
        
        for mp_idx, cp_idx in self.POSE_MAPPING.items():
            landmark = pose_detector.get_landmark(mp_idx)
            if landmark and landmark.visibility > 0.3:
                cx = int(landmark.x * w)
                cy = int(landmark.y * h)
                
                # 2D Gaussian
                gaussian = np.exp(
                    -((x_grid - cx) ** 2 + (y_grid - cy) ** 2)
                    / (2 * sigma ** 2)
                )
                heatmap[:, :, cp_idx] = np.maximum(
                    heatmap[:, :, cp_idx], gaussian
                )
        
        # Neck keypoint (index 1): midpoint of shoulders
        left_sh = pose_detector.get_landmark(PoseDetector.LEFT_SHOULDER)
        right_sh = pose_detector.get_landmark(PoseDetector.RIGHT_SHOULDER)
        if (left_sh and right_sh and
                left_sh.visibility > 0.3 and right_sh.visibility > 0.3):
            neck_x = int((left_sh.x + right_sh.x) / 2 * w)
            neck_y = int((left_sh.y + right_sh.y) / 2 * h)
            gaussian = np.exp(
                -((x_grid - neck_x) ** 2 + (y_grid - neck_y) ** 2)
                / (2 * sigma ** 2)
            )
            heatmap[:, :, 1] = np.maximum(heatmap[:, :, 1], gaussian)
        
        return heatmap
    
    def _create_body_shape_mask(
        self,
        pose_detector: PoseDetector,
        h: int, w: int,
        person_image: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Create binary body shape mask.

        Uses MediaPipe Selfie Segmentation (via HumanParser) when
        available; falls back to convex-hull of pose landmarks.

        Returns:
            (h, w) float32 mask in [0, 1]
        """
        # ── Segmentation-based (preferred) ──────────────────────
        if self.human_parser is not None and person_image is not None:
            return self.human_parser.create_body_shape(
                person_image, h, w
            )

        # ── Fallback: convex hull of landmarks ──────────────────
        mask = np.zeros((h, w), dtype=np.float32)

        if not pose_detector.is_pose_detected():
            return mask

        body_points = []
        body_indices = [
            PoseDetector.NOSE,
            PoseDetector.LEFT_SHOULDER, PoseDetector.RIGHT_SHOULDER,
            PoseDetector.LEFT_ELBOW, PoseDetector.RIGHT_ELBOW,
            PoseDetector.LEFT_WRIST, PoseDetector.RIGHT_WRIST,
            PoseDetector.LEFT_HIP, PoseDetector.RIGHT_HIP,
            PoseDetector.LEFT_KNEE, PoseDetector.RIGHT_KNEE,
            PoseDetector.LEFT_ANKLE, PoseDetector.RIGHT_ANKLE,
        ]

        for idx in body_indices:
            lm = pose_detector.get_landmark(idx)
            if lm and lm.visibility > 0.3:
                px = int(lm.x * w)
                py = int(lm.y * h)
                body_points.append([px, py])

        if len(body_points) < 4:
            return mask

        points = np.array(body_points)
        hull = cv2.convexHull(points)
        cv2.fillConvexPoly(mask, hull, 1.0)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (15, 15), 5)

        return mask
    
    def _create_agnostic_image(
        self,
        person_image: np.ndarray,
        pose_detector: PoseDetector,
        h: int, w: int
    ) -> np.ndarray:
        """
        Create cloth-agnostic person image.

        Uses semantic segmentation (HumanParser) when available to
        accurately mask the upper-clothing + upper-arm regions while
        preserving face, hair, forearms, and lower body.

        Falls back to the pose-quad heuristic if segmentation is
        unavailable.

        Returns:
            (h, w, 3) float32 agnostic image normalized to [-1, 1]
        """
        # ── Segmentation-based (preferred) ──────────────────────
        if self.human_parser is not None and pose_detector.is_pose_detected():
            parsing = self.human_parser.parse(person_image, pose_detector)
            agnostic = self.human_parser.create_agnostic(
                person_image, parsing, h, w
            )
            return agnostic

        # ── Fallback: pose-quad heuristic ───────────────────────
        person_resized = cv2.resize(person_image, (w, h))
        agnostic = person_resized.copy().astype(np.float32)

        if not pose_detector.is_pose_detected():
            return (agnostic / 127.5) - 1.0

        left_sh  = pose_detector.get_landmark(PoseDetector.LEFT_SHOULDER)
        right_sh = pose_detector.get_landmark(PoseDetector.RIGHT_SHOULDER)
        left_hip = pose_detector.get_landmark(PoseDetector.LEFT_HIP)
        right_hip = pose_detector.get_landmark(PoseDetector.RIGHT_HIP)

        if not all([left_sh, right_sh, left_hip, right_hip]):
            return (agnostic / 127.5) - 1.0

        shoulder_width = abs(left_sh.x - right_sh.x) * w
        expand = shoulder_width * 0.15

        pts = np.array([
            [int(right_sh.x * w - expand), int(right_sh.y * h - expand * 0.5)],
            [int(left_sh.x  * w + expand), int(left_sh.y  * h - expand * 0.5)],
            [int(left_hip.x * w + expand * 0.5), int(left_hip.y  * h + expand * 0.3)],
            [int(right_hip.x * w - expand * 0.5), int(right_hip.y * h + expand * 0.3)],
        ], dtype=np.int32)

        torso_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(torso_mask, [pts], 255)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        torso_mask = cv2.dilate(torso_mask, kernel, iterations=1)

        for (sh_idx, elb_idx) in [
            (PoseDetector.LEFT_SHOULDER, PoseDetector.LEFT_ELBOW),
            (PoseDetector.RIGHT_SHOULDER, PoseDetector.RIGHT_ELBOW)
        ]:
            sh  = pose_detector.get_landmark(sh_idx)
            elb = pose_detector.get_landmark(elb_idx)
            if sh and elb and sh.visibility > 0.3 and elb.visibility > 0.3:
                sh_pt  = (int(sh.x * w),  int(sh.y * h))
                elb_pt = (int(elb.x * w), int(elb.y * h))
                cv2.line(torso_mask, sh_pt, elb_pt, 255, thickness=int(expand))

        agnostic[torso_mask > 0] = 128.0
        agnostic = (agnostic / 127.5) - 1.0
        return agnostic
    
    def _prepare_cloth_input(
        self, garment: Garment, h: int, w: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare cloth image and mask for model input.
        
        Returns:
            cloth: (h, w, 3) float32 normalized to [-1, 1]
            cloth_mask: (h, w, 1) float32 binary mask [0, 1]
        """
        # Get garment image (BGRA)
        garment_img = garment.image
        
        # Extract RGB and alpha
        if garment_img.shape[2] == 4:
            rgb = garment_img[:, :, :3]
            alpha = garment_img[:, :, 3]
        else:
            rgb = garment_img
            alpha = np.ones(garment_img.shape[:2], dtype=np.uint8) * 255
        
        # Resize to model dimensions
        cloth = cv2.resize(rgb, (w, h)).astype(np.float32)
        cloth_mask = cv2.resize(alpha, (w, h)).astype(np.float32)
        
        # Normalize cloth to [-1, 1]
        cloth = (cloth / 127.5) - 1.0
        
        # Binary mask [0, 1]
        cloth_mask = (cloth_mask / 255.0)
        cloth_mask = (cloth_mask > 0.5).astype(np.float32)
        cloth_mask = cloth_mask[:, :, np.newaxis]  # (h, w, 1)
        
        return cloth, cloth_mask
    
    # ------------------------------------------------------------------
    # Tensor Conversion
    # ------------------------------------------------------------------
    
    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert HWC numpy array to BCHW tensor on device."""
        if img.ndim == 2:
            img = img[:, :, np.newaxis]
        # HWC -> CHW -> BCHW
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0)
        return tensor.to(self.device)
    
    def _to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert BCHW tensor to HWC numpy array."""
        return tensor.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
    
    # ------------------------------------------------------------------
    # Main Processing Pipeline
    # ------------------------------------------------------------------
    
    def process(
        self,
        person_image: np.ndarray,
        garment: Garment,
        pose_detector: PoseDetector,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Generate virtual try-on result.
        
        Uses neural network pipeline if models loaded, otherwise fallback.
        
        Args:
            person_image: BGR uint8 person image
            garment: Garment to try on
            pose_detector: Detector with current pose
            
        Returns:
            (result_image, metadata_dict)
        """
        if self._models_loaded and not self.config.use_fallback:
            try:
                result = self._cpvton_process(person_image, garment, pose_detector)
                return result, {
                    "method": "cpvton_neural_network",
                    "device": str(self.device),
                    "models": "GMM+TOM",
                }
            except Exception as e:
                logger.error(f"CP-VTON+ neural network failed: {e}")
                import traceback
                traceback.print_exc()
                logger.info("Falling back to perspective warp")
        
        return self._fallback_process(person_image, garment, pose_detector)
    
    def _cpvton_process(
        self,
        person_image: np.ndarray,
        garment: Garment,
        pose_detector: PoseDetector,
    ) -> np.ndarray:
        """
        Full CP-VTON+ neural network pipeline.
        
        Steps:
            1. Create person representation (agnostic + pose + shape)
            2. Prepare cloth input
            3. GMM: Warp cloth via TPS
            4. TOM: Synthesize try-on result
            5. Post-process and resize
        """
        h, w = self.config.input_height, self.config.input_width
        orig_h, orig_w = person_image.shape[:2]
        
        # ---- Step 1: Create person representation ----
        # Agnostic image: person with clothing area masked
        agnostic = self._create_agnostic_image(person_image, pose_detector, h, w)
        
        # Pose heatmap: 18-channel Gaussian heatmap
        pose_heatmap = self._create_pose_heatmap(pose_detector, h, w)
        
        # Body shape mask (pass original image for segmentation)
        body_shape = self._create_body_shape_mask(
            pose_detector, h, w, person_image=person_image
        )
        
        # ---- Step 2: Prepare cloth ----
        cloth, cloth_mask = self._prepare_cloth_input(garment, h, w)
        
        # ---- Step 3: GMM - Geometric Matching ----
        # GMM input A: (22ch) = agnostic(3) + pose(18) + shape(1)
        gmm_inputA = np.concatenate([
            agnostic,                           # (h, w, 3)
            pose_heatmap,                       # (h, w, 18)
            body_shape[:, :, np.newaxis],       # (h, w, 1)
        ], axis=2)  # -> (h, w, 22)
        
        # GMM input B: cloth mask (1ch)
        gmm_inputB = cloth_mask  # (h, w, 1)
        
        # Convert to tensors
        inputA_t = self._to_tensor(gmm_inputA)
        inputB_t = self._to_tensor(gmm_inputB)
        cloth_t = self._to_tensor(cloth)
        cloth_mask_t = self._to_tensor(cloth_mask)
        
        with torch.no_grad():
            # Run GMM
            theta, grid = self.gmm_model(inputA_t, inputB_t)
            
            # Warp cloth using predicted TPS grid
            warped_cloth = F.grid_sample(
                cloth_t, grid, mode='bilinear',
                padding_mode='border', align_corners=True
            )
            warped_mask = F.grid_sample(
                cloth_mask_t, grid, mode='bilinear',
                padding_mode='zeros', align_corners=True
            )
        
        # ---- Step 4: TOM - Try-On Synthesis ----
        # TOM input: (26ch) = agnostic(3) + warped_cloth(3) + warped_mask(1) + pose(18) + shape(1)
        agnostic_t = self._to_tensor(agnostic)
        pose_t = self._to_tensor(pose_heatmap)
        shape_t = self._to_tensor(body_shape[:, :, np.newaxis])
        
        tom_input = torch.cat([
            agnostic_t,     # (1, 3, h, w)
            warped_cloth,   # (1, 3, h, w)
            warped_mask,    # (1, 1, h, w)
            pose_t,         # (1, 18, h, w)
            shape_t,        # (1, 1, h, w)
        ], dim=1)  # -> (1, 26, h, w)
        
        with torch.no_grad():
            tom_output = self.tom_model(tom_input)
            
            # Split output: 3 RGB + 1 composition mask
            rendered = tom_output[:, :3, :, :]       # Rendered person (3ch)
            comp_mask = tom_output[:, 3:4, :, :]     # Composition mask (1ch)
            
            # Apply tanh to rendered RGB, sigmoid to mask
            rendered = torch.tanh(rendered)
            comp_mask = torch.sigmoid(comp_mask)
            
            # Composite: result = mask * warped_cloth + (1 - mask) * rendered
            result = comp_mask * warped_cloth + (1.0 - comp_mask) * rendered
        
        # ---- Step 5: Post-process ----
        # Convert back to numpy BGR uint8
        result_np = self._to_numpy(result)  # (h, w, 3) float in [-1, 1]
        result_np = ((result_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        
        # Resize to original resolution
        result_np = cv2.resize(result_np, (orig_w, orig_h))
        
        # Blend with original - preserve non-clothing areas
        result_np = self._blend_with_original(
            person_image, result_np, pose_detector
        )
        
        return result_np
    
    def _blend_with_original(
        self,
        original: np.ndarray,
        result: np.ndarray,
        pose_detector: PoseDetector
    ) -> np.ndarray:
        """
        Blend CP-VTON+ result with original image.
        
        Preserves background and non-clothing areas from original,
        applies the try-on result only in the body region.
        """
        h, w = original.shape[:2]
        
        # Create body region mask (using segmentation if available)
        body_mask = self._create_body_shape_mask(
            pose_detector, h, w, person_image=original
        )
        
        # Smooth mask for natural blending
        body_mask = cv2.GaussianBlur(body_mask, (31, 31), 10)
        body_mask = body_mask[:, :, np.newaxis]  # (h, w, 1)
        
        # Blend: body region from result, background from original
        blended = (body_mask * result.astype(np.float32) +
                   (1.0 - body_mask) * original.astype(np.float32))
        
        return blended.clip(0, 255).astype(np.uint8)
    
    # ------------------------------------------------------------------
    # Warped Cloth Preview
    # ------------------------------------------------------------------
    
    def get_warped_cloth(
        self,
        person_image: np.ndarray,
        garment: Garment,
        pose_detector: PoseDetector,
    ) -> Optional[np.ndarray]:
        """
        Get the GMM-warped cloth image (without TOM synthesis).
        Useful for debugging and visualization.
        
        Returns:
            Warped cloth image (BGR uint8) or None
        """
        if not self._models_loaded:
            return None
        
        h, w = self.config.input_height, self.config.input_width
        
        agnostic = self._create_agnostic_image(person_image, pose_detector, h, w)
        pose_heatmap = self._create_pose_heatmap(pose_detector, h, w)
        body_shape = self._create_body_shape_mask(
            pose_detector, h, w, person_image=person_image
        )
        cloth, cloth_mask = self._prepare_cloth_input(garment, h, w)
        
        gmm_inputA = np.concatenate([
            agnostic, pose_heatmap, body_shape[:, :, np.newaxis]
        ], axis=2)
        
        inputA_t = self._to_tensor(gmm_inputA)
        inputB_t = self._to_tensor(cloth_mask)
        cloth_t = self._to_tensor(cloth)
        
        with torch.no_grad():
            _, grid = self.gmm_model(inputA_t, inputB_t)
            warped = F.grid_sample(
                cloth_t, grid, mode='bilinear',
                padding_mode='border', align_corners=True
            )
        
        warped_np = self._to_numpy(warped)
        warped_np = ((warped_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        
        return warped_np
    
    # ------------------------------------------------------------------
    # Fallback Mode
    # ------------------------------------------------------------------
    
    def _fallback_process(
        self,
        person_image: np.ndarray,
        garment: Garment,
        pose_detector: PoseDetector,
    ) -> Tuple[np.ndarray, Dict]:
        """Enhanced fallback using perspective warp overlay."""
        from .garment_overlay import GarmentOverlay
        
        overlay_engine = GarmentOverlay()
        landmarks_dict = pose_detector.get_landmarks_dict()
        
        result = overlay_engine.overlay_garment(
            person_image.copy(),
            garment,
            landmarks_dict,
            scale_factor=1.15
        )
        
        # Post-processing enhancements
        result = self._enhance_fallback(person_image, result)
        
        return result, {"method": "fallback", "mode": "enhanced_perspective"}
    
    def _enhance_fallback(
        self, original: np.ndarray, overlaid: np.ndarray
    ) -> np.ndarray:
        """Apply lighting matching and edge smoothing."""
        # Match brightness
        orig_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
        result_lab = cv2.cvtColor(overlaid, cv2.COLOR_BGR2LAB)
        
        orig_l = np.mean(orig_lab[:, :, 0])
        result_l = np.mean(result_lab[:, :, 0])
        
        if result_l > 10:
            scale = orig_l / result_l
            result_lab[:, :, 0] = np.clip(result_lab[:, :, 0] * scale, 0, 255)
        
        result = cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)
        
        # Edge smoothing
        smoothed = cv2.bilateralFilter(result, d=5, sigmaColor=50, sigmaSpace=50)
        result = cv2.addWeighted(smoothed, 0.9, result, 0.1, 0)
        
        return result
    
    # ------------------------------------------------------------------
    # Batch Processing
    # ------------------------------------------------------------------
    
    def process_batch(
        self,
        person_images: list,
        garments: list,
        pose_detectors: list,
        output_dir: Path
    ) -> list:
        """Process multiple person-garment pairs."""
        results = []
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for i, (person, garment, pose) in enumerate(
            zip(person_images, garments, pose_detectors)
        ):
            logger.info(f"Processing {i+1}/{len(person_images)}")
            result, meta = self.process(person, garment, pose)
            results.append((result, meta))
            
            output_path = output_dir / f"result_{i:04d}.jpg"
            cv2.imwrite(str(output_path), result)
        
        logger.info(f"Batch complete. Results in {output_dir}")
        return results
