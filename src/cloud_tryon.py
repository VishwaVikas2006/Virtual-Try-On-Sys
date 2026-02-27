"""
Cloud Virtual Try-On via HuggingFace Spaces

Uses IDM-VTON (state-of-the-art diffusion-based virtual try-on)
hosted on HuggingFace Spaces for free, high-quality results.

Primary:  yisol/IDM-VTON
Backup:   Nymbo/Virtual-Try-On

Returns a photorealistic try-on result image.
"""

import os
import cv2
import time
import shutil
import tempfile
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict

# gradio_client is used to call HuggingFace Spaces as APIs
try:
    from gradio_client import Client, handle_file
    HAS_GRADIO_CLIENT = True
except ImportError:
    HAS_GRADIO_CLIENT = False


# List of HuggingFace Spaces to try (in order of preference)
SPACES = [
    "yisol/IDM-VTON",
    "Nymbo/Virtual-Try-On",
]


class CloudTryOn:
    """
    Calls a HuggingFace Space to perform virtual try-on.
    Gives production-quality results using diffusion models.
    """

    def __init__(self):
        self.client: Optional[Client] = None
        self.space_name: Optional[str] = None
        self._connected = False

        if not HAS_GRADIO_CLIENT:
            print("[CloudTryOn] gradio_client not installed - cloud try-on unavailable")
            return

        self._connect()

    def _connect(self):
        """Try connecting to each space in order."""
        for space in SPACES:
            try:
                print(f"[CloudTryOn] Connecting to {space}...")
                self.client = Client(space, verbose=False)
                self.space_name = space
                self._connected = True
                print(f"[CloudTryOn] Connected to {space}")
                return
            except Exception as e:
                print(f"[CloudTryOn] {space} unavailable: {e}")
                continue

        print("[CloudTryOn] No HuggingFace Spaces available - will use local fallback")

    @property
    def is_available(self) -> bool:
        return self._connected and self.client is not None

    def process(
        self,
        person_image_path: str,
        garment_image_path: str,
        garment_description: str = "A garment",
        denoise_steps: int = 30,
        seed: int = 42,
    ) -> Tuple[Optional[np.ndarray], Dict]:
        """
        Send person + garment to the cloud model and get back the result.

        Args:
            person_image_path:  Path to the person photo on disk
            garment_image_path: Path to the garment image on disk
            garment_description: Text description of the garment
            denoise_steps: Diffusion denoising steps (20-40, higher = better)
            seed: Random seed for reproducibility

        Returns:
            (result_bgr_image or None, metadata_dict)
        """
        if not self.is_available:
            return None, {"error": "Cloud try-on not available"}

        try:
            start = time.time()
            print(f"[CloudTryOn] Processing via {self.space_name}...")

            result = self.client.predict(
                dict={
                    "background": handle_file(person_image_path),
                    "layers": [],
                    "composite": None,
                },
                garm_img=handle_file(garment_image_path),
                garment_des=garment_description,
                is_checked=True,
                is_checked_crop=False,
                denoise_steps=denoise_steps,
                seed=seed,
                api_name="/tryon",
            )

            elapsed = time.time() - start
            print(f"[CloudTryOn] Done in {elapsed:.1f}s")

            # result is a tuple: (output_filepath, masked_image_filepath)
            output_path = result[0] if isinstance(result, (list, tuple)) else result

            if output_path and os.path.exists(output_path):
                result_img = cv2.imread(output_path)
                if result_img is not None:
                    return result_img, {
                        "method": "cloud_idm_vton",
                        "space": self.space_name,
                        "time": f"{elapsed:.1f}s",
                        "steps": denoise_steps,
                    }

            return None, {"error": "Cloud returned empty result"}

        except Exception as e:
            print(f"[CloudTryOn] Error: {e}")
            import traceback
            traceback.print_exc()

            # Try reconnecting for next call
            self._connected = False
            try:
                self._connect()
            except Exception:
                pass

            return None, {"error": str(e)}
