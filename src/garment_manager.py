"""
Garment Manager Module
Handles loading, storing, and managing garment images and metadata
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from PIL import Image
from .utils.logger import logger


@dataclass
class Garment:
    """Represents a garment with its properties"""
    id: int
    name: str
    garment_type: str  # tshirt, shirt, hoodie, etc.
    image_path: str
    image: np.ndarray  # RGBA image
    description: str
    color: str
    sizes: Dict[str, Dict[str, float]]  # Size -> measurements
    anchor_points: Dict[str, Tuple[float, float]]  # Normalized positions
    
    def get_size_measurement(self, size: str, measurement: str) -> Optional[float]:
        """Get specific measurement for a size"""
        if size in self.sizes and measurement in self.sizes[size]:
            return self.sizes[size][measurement]
        return None


class GarmentManager:
    """
    Manages garment database and provides access to garment images
    """
    
    def __init__(self, garments_folder: str = "data/garments", metadata_file: str = "data/garment_metadata.json"):
        """
        Initialize garment manager
        
        Args:
            garments_folder: Path to folder containing garment images
            metadata_file: Path to JSON file with garment metadata
        """
        self.garments_folder = Path(garments_folder)
        self.metadata_file = Path(metadata_file)
        self.garments: Dict[int, Garment] = {}
        self.current_garment_id: Optional[int] = None
        
        logger.info(f"GarmentManager initializing from {garments_folder}")
        
        # Load garments
        self._load_garments()
    
    def _load_garments(self):
        """Load garments from metadata file"""
        if not self.metadata_file.exists():
            logger.warning(f"Metadata file not found: {self.metadata_file}")
            logger.info("Creating sample garment entry")
            self._create_sample_metadata()
            return
        
        try:
            with open(self.metadata_file, 'r') as f:
                data = json.load(f)
            
            garments_data = data.get('garments', [])
            
            for garment_data in garments_data:
                garment_id = garment_data['id']
                image_path = garment_data['image']
                
                # Load image
                image = self._load_garment_image(image_path)
                
                if image is not None:
                    garment = Garment(
                        id=garment_id,
                        name=garment_data['name'],
                        garment_type=garment_data['type'],
                        image_path=image_path,
                        image=image,
                        description=garment_data.get('description', ''),
                        color=garment_data.get('color', 'unknown'),
                        sizes=garment_data.get('sizes', {}),
                        anchor_points=garment_data.get('anchor_points', {})
                    )
                    
                    self.garments[garment_id] = garment
                    logger.info(f"Loaded garment: {garment.name} (ID: {garment_id})")
                else:
                    logger.warning(f"Failed to load image for garment ID {garment_id}")
            
            if self.garments:
                self.current_garment_id = list(self.garments.keys())[0]
                logger.info(f"Loaded {len(self.garments)} garment(s)")
            else:
                logger.warning("No garments loaded successfully")
        
        except Exception as e:
            logger.error(f"Error loading garments: {str(e)}")
    
    def _load_garment_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Load garment image with transparency
        
        Args:
            image_path: Path to image file
            
        Returns:
            RGBA numpy array or None if failed
        """
        full_path = Path(image_path)
        
        # Try relative to project root first
        if not full_path.exists():
            full_path = Path.cwd() / image_path
        
        if not full_path.exists():
            logger.error(f"Image not found: {image_path}")
            return None
        
        try:
            # Load with PIL to preserve transparency
            pil_image = Image.open(full_path)
            
            original_mode = pil_image.mode
            logger.info(f"Loading image: {image_path} (mode: {original_mode})")
            
            if pil_image.mode == 'RGBA':
                # Already has alpha channel - check if it's actually used
                image_np = np.array(pil_image)
                alpha = image_np[:, :, 3]
                has_transparency = np.any(alpha < 250)
                
                if has_transparency:
                    logger.info(f"Image already has transparency (min alpha: {alpha.min()})")
                else:
                    # Alpha channel exists but is fully opaque - need background removal
                    logger.info("Image has RGBA but no transparency - removing background")
                    image_np = self._remove_background(image_np)
            else:
                # Convert to RGBA and remove background
                pil_image = pil_image.convert('RGBA')
                image_np = np.array(pil_image)
                logger.info(f"Converting {original_mode} image to RGBA and removing background")
                image_np = self._remove_background(image_np)
            
            # Pre-resize large images for performance (max 800px on longest side)
            max_dim = 800
            h_img, w_img = image_np.shape[:2]
            if max(h_img, w_img) > max_dim:
                scale = max_dim / max(h_img, w_img)
                new_w = int(w_img * scale)
                new_h = int(h_img * scale)
                image_np = cv2.resize(image_np, (new_w, new_h), interpolation=cv2.INTER_AREA)
                logger.info(f"Pre-resized garment from {w_img}x{h_img} to {new_w}x{new_h}")
            
            # Crop to content bounds (remove transparent padding)
            image_np = self._crop_to_content(image_np)
            
            logger.info(f"Final garment image: {image_np.shape}")
            return image_np
        
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            return None
    
    def _crop_to_content(self, image_rgba: np.ndarray, margin: int = 5) -> np.ndarray:
        """
        Crop RGBA image to bounding box of non-transparent pixels.
        Removes empty transparent padding so perspective warp maps the
        actual garment content to body landmarks accurately.
        
        Args:
            image_rgba: RGBA numpy array
            margin: Extra pixels to keep around the content
            
        Returns:
            Cropped RGBA numpy array
        """
        alpha = image_rgba[:, :, 3]
        rows = np.any(alpha > 10, axis=1)
        cols = np.any(alpha > 10, axis=0)
        
        if not np.any(rows) or not np.any(cols):
            logger.warning("No visible content found in garment image")
            return image_rgba
        
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # Add margin
        h, w = image_rgba.shape[:2]
        rmin = max(0, rmin - margin)
        rmax = min(h - 1, rmax + margin)
        cmin = max(0, cmin - margin)
        cmax = min(w - 1, cmax + margin)
        
        cropped = image_rgba[rmin:rmax+1, cmin:cmax+1]
        logger.info(f"Cropped garment from {w}x{h} to {cropped.shape[1]}x{cropped.shape[0]} (removed transparent padding)")
        return cropped
    
    def _remove_background(self, image_rgba: np.ndarray) -> np.ndarray:
        """
        Remove background from garment image using GrabCut + edge detection.
        Works even when garment color is similar to background.
        
        Args:
            image_rgba: RGBA numpy array
            
        Returns:
            RGBA numpy array with background removed
        """
        h, w = image_rgba.shape[:2]
        rgb = image_rgba[:, :, :3]
        
        # Convert to BGR for OpenCV
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        # Method 1: GrabCut with center rectangle assumption
        # Garment is typically centered with some padding
        mask = np.zeros((h, w), np.uint8)
        
        # Define rectangle: assume garment is within 10% padding
        margin_x = int(w * 0.08)
        margin_y = int(h * 0.05)
        rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)
        
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        try:
            cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            
            # Create binary mask: foreground + probable foreground = 1
            fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            
        except Exception as e:
            logger.warning(f"GrabCut failed: {e}, falling back to edge-based method")
            # Fallback: use Canny edge detection + flood fill
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 30, 100)
            
            # Dilate edges to close gaps
            kernel = np.ones((5, 5), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=2)
            
            # Flood fill from corners (background)
            fill_mask = np.zeros((h + 2, w + 2), np.uint8)
            fg_mask = np.ones((h, w), np.uint8) * 255
            
            # Fill from all 4 corners
            for corner in [(0, 0), (w-1, 0), (0, h-1), (w-1, h-1)]:
                temp_fill = fill_mask.copy()
                cv2.floodFill(edges, temp_fill, corner, 128)
                bg_region = (edges == 128)
                fg_mask[bg_region] = 0
                edges[bg_region] = 0  # Reset for next corner
        
        # Clean up the mask
        kernel_close = np.ones((7, 7), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)
        
        kernel_open = np.ones((3, 3), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open)
        
        # Smooth edges
        fg_mask = cv2.GaussianBlur(fg_mask, (5, 5), 0)
        
        # Apply mask to alpha channel
        result = image_rgba.copy()
        result[:, :, 3] = fg_mask
        
        non_zero = np.count_nonzero(fg_mask)
        total = h * w
        logger.info(f"Background removed: {non_zero}/{total} pixels kept ({100*non_zero/total:.1f}%)")
        
        return result
    
    def _create_sample_metadata(self):
        """Create a sample metadata file for testing"""
        sample_data = {
            "garments": [
                {
                    "id": 1,
                    "name": "Sample T-Shirt",
                    "type": "tshirt",
                    "image": "data/garments/white-shirt.png",
                    "description": "Basic crew neck t-shirt for testing",
                    "color": "blue",
                    "sizes": {
                        "S": {"shoulder_width": 40, "chest_width": 48, "length": 65},
                        "M": {"shoulder_width": 44, "chest_width": 52, "length": 68},
                        "L": {"shoulder_width": 48, "chest_width": 56, "length": 71}
                    },
                    "anchor_points": {
                        "left_shoulder": [0.2, 0.1],
                        "right_shoulder": [0.8, 0.1],
                        "waist": [0.5, 0.9]
                    }
                }
            ],
            "metadata": {
                "version": "1.0",
                "total_garments": 1,
                "units": "cm"
            }
        }
        
        try:
            self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.metadata_file, 'w') as f:
                json.dump(sample_data, f, indent=2)
            logger.info(f"Created sample metadata file: {self.metadata_file}")
        except Exception as e:
            logger.error(f"Failed to create sample metadata: {str(e)}")
    
    def get_garment(self, garment_id: int) -> Optional[Garment]:
        """Get garment by ID"""
        return self.garments.get(garment_id)
    
    def get_current_garment(self) -> Optional[Garment]:
        """Get currently selected garment"""
        if self.current_garment_id is not None:
            return self.garments.get(self.current_garment_id)
        return None
    
    def set_current_garment(self, garment_id: int) -> bool:
        """
        Set current garment by ID
        
        Returns:
            True if garment exists and was set, False otherwise
        """
        if garment_id in self.garments:
            self.current_garment_id = garment_id
            logger.info(f"Selected garment: {self.garments[garment_id].name}")
            return True
        logger.warning(f"Garment ID {garment_id} not found")
        return False
    
    def next_garment(self):
        """Switch to next garment in collection"""
        if not self.garments:
            return
        
        garment_ids = list(self.garments.keys())
        if self.current_garment_id is None:
            self.current_garment_id = garment_ids[0]
        else:
            current_index = garment_ids.index(self.current_garment_id)
            next_index = (current_index + 1) % len(garment_ids)
            self.current_garment_id = garment_ids[next_index]
        
        logger.info(f"Switched to garment: {self.get_current_garment().name}")
    
    def previous_garment(self):
        """Switch to previous garment in collection"""
        if not self.garments:
            return
        
        garment_ids = list(self.garments.keys())
        if self.current_garment_id is None:
            self.current_garment_id = garment_ids[-1]
        else:
            current_index = garment_ids.index(self.current_garment_id)
            prev_index = (current_index - 1) % len(garment_ids)
            self.current_garment_id = garment_ids[prev_index]
        
        logger.info(f"Switched to garment: {self.get_current_garment().name}")
    
    def get_all_garments(self) -> List[Garment]:
        """Get list of all garments"""
        return list(self.garments.values())
    
    def get_garment_count(self) -> int:
        """Get total number of garments"""
        return len(self.garments)
    
    def has_garments(self) -> bool:
        """Check if any garments are loaded"""
        return len(self.garments) > 0


def create_sample_garment_image(output_path: str = "data/garments/white-shirt.png"):
    """
    Create a simple sample t-shirt image for testing
    
    Args:
        output_path: Path where to save the image
    """
    # Create a simple t-shirt shape
    width, height = 400, 500
    
    # Create RGBA image (transparent background)
    image = np.zeros((height, width, 4), dtype=np.uint8)
    
    # Define t-shirt color (blue)
    color = [70, 130, 180, 255]  # Steel blue with full opacity
    
    # Draw t-shirt body (rectangle)
    cv2.rectangle(image, (100, 150), (300, 450), color, -1)
    
    # Draw sleeves
    # Left sleeve
    sleeve_points_left = np.array([[50, 150], [100, 150], [100, 250], [70, 250]], np.int32)
    cv2.fillPoly(image, [sleeve_points_left], color)
    
    # Right sleeve
    sleeve_points_right = np.array([[300, 150], [350, 150], [330, 250], [300, 250]], np.int32)
    cv2.fillPoly(image, [sleeve_points_right], color)
    
    # Draw neckline (cut out)
    neck_points = np.array([[150, 80], [250, 80], [250, 150], [200, 180], [150, 150]], np.int32)
    cv2.fillPoly(image, [neck_points], [0, 0, 0, 0])  # Transparent
    
    # Add some shading for depth
    overlay = image.copy()
    cv2.rectangle(overlay, (100, 150), (150, 450), [50, 100, 150, 128], -1)
    cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
    
    # Save image
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, image)
    logger.info(f"Created sample garment image: {output_path}")


if __name__ == "__main__":
    # Test garment manager
    print("=" * 50)
    print("Garment Manager Test")
    print("=" * 50)
    
    # Create sample image if it doesn't exist
    sample_path = "data/garments/white-shirt.png"
    if not Path(sample_path).exists():
        print(f"\nCreating sample garment image...")
        create_sample_garment_image(sample_path)
    
    # Initialize manager
    print("\nInitializing GarmentManager...")
    manager = GarmentManager()
    
    print(f"\nLoaded {manager.get_garment_count()} garment(s)")
    
    if manager.has_garments():
        current = manager.get_current_garment()
        print(f"\nCurrent garment: {current.name}")
        print(f"Type: {current.garment_type}")
        print(f"Color: {current.color}")
        print(f"Image shape: {current.image.shape}")
        print(f"Sizes available: {list(current.sizes.keys())}")
    else:
        print("\n⚠️  No garments loaded. Please add garment images to data/garments/")
    
    print("\n✅ Garment Manager test complete!")
