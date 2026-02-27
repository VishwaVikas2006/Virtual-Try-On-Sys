"""
AI Virtual Try-On - Flask Web Application

Routes:
    /                   - Home (e-commerce catalog)
    /login              - Login page
    /logout             - Logout
    /webcam-tryon       - Live webcam try-on (upload garment)
    /static-tryon       - Upload photo + garment try-on
    /api/video-feed     - MJPEG stream for webcam
    /api/process-static - Process static image
"""

import os
import cv2
import sys
import uuid
import numpy as np
from pathlib import Path
from datetime import datetime
from functools import wraps
from threading import Lock

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, Response, jsonify, send_from_directory
)

# Setup paths
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / 'src'))

from src.pose_detection import PoseDetector
from src.garment_manager import Garment
from src.garment_overlay import GarmentOverlay
from src.body_measurements import BodyMeasurements
from src.cpvton_adapter import CPVTONAdapter, CPVTONConfig
from src.size_recommender import SizeRecommender
from src.segmentation import (
    HumanParser, LABEL_UPPER, LABEL_ARM_LEFT, LABEL_ARM_RIGHT,
    LABEL_FACE, LABEL_HAIR, LABEL_LOWER_BODY, LABEL_TORSO_SKIN,
)
from src.cloud_tryon import CloudTryOn

# ---------------------------------------------------------------------------
# App Config
# ---------------------------------------------------------------------------

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'web' / 'templates'),
    static_folder=str(BASE_DIR / 'web' / 'static'),
)
app.secret_key = 'ai-virtual-tryon-2026-secret-key'
app.config['UPLOAD_FOLDER'] = str(BASE_DIR / 'uploads')
app.config['RESULTS_FOLDER'] = str(BASE_DIR / 'results')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Create folders
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# ---------------------------------------------------------------------------
# Static Users (simple auth - no DB needed)
# ---------------------------------------------------------------------------

USERS = {
    'admin': {'password': 'admin123', 'name': 'Admin User'},
    'user': {'password': 'user123', 'name': 'Demo User'},
    'test': {'password': 'test123', 'name': 'Test User'},
}

# ---------------------------------------------------------------------------
# Static E-Commerce Catalog Data
# ---------------------------------------------------------------------------

CATALOG = [
    {
        'id': 1,
        'name': 'White T-Shirt',
        'brand': 'UrbanFit',
        'price': 599,
        'original_price': 999,
        'discount': 40,
        'rating': 4.3,
        'reviews': 2100,
        'image': 'catalog/white_tshirt.png',
        'category': 'T-Shirts',
        'sizes': ['S', 'M', 'L', 'XL'],
        'colors': ['White'],
        'description': 'Classic white cotton t-shirt.',
    },
    {
        'id': 2,
        'name': 'Black T-Shirt',
        'brand': 'StreetWear',
        'price': 699,
        'original_price': 1199,
        'discount': 42,
        'rating': 4.4,
        'reviews': 1800,
        'image': 'catalog/black_tshirt.png',
        'category': 'T-Shirts',
        'sizes': ['S', 'M', 'L', 'XL'],
        'colors': ['Black'],
        'description': 'Premium black casual t-shirt.',
    },
    {
        'id': 3,
        'name': 'Blue Velvet Top',
        'brand': 'FashionHub',
        'price': 899,
        'original_price': 1499,
        'discount': 40,
        'rating': 4.5,
        'reviews': 1200,
        'image': 'catalog/blue_dress.png',
        'category': 'Shirts',
        'sizes': ['S', 'M', 'L'],
        'colors': ['Blue'],
        'description': 'Elegant blue velvet wrap top.',
    },
    {
        'id': 4,
        'name': 'Black Elegant Dress',
        'brand': 'GlamStyle',
        'price': 1499,
        'original_price': 2499,
        'discount': 40,
        'rating': 4.6,
        'reviews': 950,
        'image': 'catalog/black_full_dress.png',
        'category': 'Formal',
        'sizes': ['S', 'M', 'L'],
        'colors': ['Black'],
        'description': 'Stylish black evening dress.',
    },
    {
        'id': 5,
        'name': 'Floral Long Dress',
        'brand': 'BloomWear',
        'price': 1799,
        'original_price': 2799,
        'discount': 36,
        'rating': 4.7,
        'reviews': 1100,
        'image': 'catalog/girl_full_dress.png',
        'category': 'Ethnic',
        'sizes': ['S', 'M', 'L'],
        'colors': ['Floral'],
        'description': 'Beautiful floral layered dress.',
    },
    {
        'id': 6,
        'name': 'White Half Dress',
        'brand': 'TrendyFit',
        'price': 799,
        'original_price': 1399,
        'discount': 43,
        'rating': 4.2,
        'reviews': 980,
        'image': 'catalog/white_half_dress.png',
        'category': 'Shirts',
        'sizes': ['S', 'M', 'L'],
        'colors': ['White'],
        'description': 'Elegant white summer top.',
    },
]
CATEGORIES = ['All', 'T-Shirts', 'Shirts', 'Polos', 'Formal', 'Ethnic']

# ---------------------------------------------------------------------------
# Global ML Components (lazy loaded)
# ---------------------------------------------------------------------------

_ml_components = {
    'pose_detector': None,
    'overlay_engine': None,
    'cpvton_adapter': None,
    'measurements': None,
    'size_recommender': None,
    'lock': Lock(),
}


def get_ml_components():
    """Lazy-load ML components on first use."""
    with _ml_components['lock']:
        if _ml_components['pose_detector'] is None:
            print("[ML] Loading pose detector...")
            _ml_components['pose_detector'] = PoseDetector()
            
            print("[ML] Loading overlay engine...")
            _ml_components['overlay_engine'] = GarmentOverlay()
            
            print("[ML] Loading measurements...")
            _ml_components['measurements'] = BodyMeasurements()
            
            print("[ML] Loading CP-VTON+ adapter...")
            config = CPVTONConfig()
            # CP-VTON+ NN disabled: pre-trained weights expect exact VITON
            # preprocessing (LIP 20-class parsing) that we cannot replicate.
            # Use segmentation-enhanced overlay instead (much better results).
            config.use_fallback = True
            _ml_components['cpvton_adapter'] = CPVTONAdapter(config=config)

            print("[ML] Loading human parser (segmentation)...")
            _ml_components['human_parser'] = HumanParser()

            print("[ML] Connecting to cloud try-on (IDM-VTON)...")
            _ml_components['cloud_tryon'] = CloudTryOn()
            
            print("[ML] Loading size recommender...")
            _ml_components['size_recommender'] = SizeRecommender()
            
            print("[ML] All components loaded!")
    
    return _ml_components

# ---------------------------------------------------------------------------
# Webcam Stream State
# ---------------------------------------------------------------------------

_webcam_state = {
    'camera': None,
    'active': False,
    'garment': None,
    'overlay_enabled': True,
    'lock': Lock(),
    'last_frame': None,
}

# ---------------------------------------------------------------------------
# Auth Decorator
# ---------------------------------------------------------------------------

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            flash('Please login to continue.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def allowed_file(filename, types=('png', 'jpg', 'jpeg', 'webp')):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in types


def _create_garment_alpha(bgr_img):
    """
    Create alpha mask for a garment image without transparency.
    
    Uses edge detection + flood fill to separate garment from background.
    Works well for product photos with solid/white backgrounds.
    """
    h, w = bgr_img.shape[:2]
    
    # Convert to grayscale
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    
    # Try to detect if background is white/light or colored
    # Sample corners to detect background color
    corner_size = max(10, min(h, w) // 20)
    corners = [
        gray[:corner_size, :corner_size],            # top-left
        gray[:corner_size, -corner_size:],           # top-right
        gray[-corner_size:, :corner_size],           # bottom-left
        gray[-corner_size:, -corner_size:],          # bottom-right
    ]
    bg_mean = np.mean([np.mean(c) for c in corners])
    
    if bg_mean > 200:
        # White/light background - threshold to remove it
        # Use adaptive approach: anything near white is background
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        
        # Also use color saturation - white bg has low saturation
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        sat_mask = (hsv[:, :, 1] > 15).astype(np.uint8) * 255
        
        # Combine: keep pixels that are either non-white OR have color
        mask = cv2.bitwise_or(mask, sat_mask)
    elif bg_mean < 30:
        # Dark/black background
        _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    else:
        # Unknown background - use GrabCut with border initialization
        mask_gc = np.zeros((h, w), np.uint8)
        mask_gc[:] = cv2.GC_PR_BGD  # Probable background
        
        # Center region is probable foreground
        border = max(10, min(h, w) // 8)
        mask_gc[border:h-border, border:w-border] = cv2.GC_PR_FGD
        
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        try:
            cv2.grabCut(bgr_img, mask_gc, None, bgd_model, fgd_model,
                       iterCount=3, mode=cv2.GC_INIT_WITH_MASK)
            mask = np.where(
                (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD),
                255, 0
            ).astype(np.uint8)
        except Exception:
            # GrabCut failed, make fully opaque
            mask = np.ones((h, w), dtype=np.uint8) * 255
    
    # Clean up mask: remove small noise, fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Keep only the largest connected component (the garment)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        clean_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(clean_mask, [largest], -1, 255, -1)
        mask = clean_mask
    
    # Slight feathering at edges
    mask = cv2.GaussianBlur(mask, (5, 5), 1)
    
    return mask


def load_garment_from_upload(filepath):
    """Load an uploaded garment image into a Garment object."""
    img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    
    # Ensure BGRA format
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        # For JPG/BGR images without alpha, try to extract garment from background
        # Use GrabCut or simple background detection
        alpha = _create_garment_alpha(img)
        img = np.dstack([img, alpha])
    
    # Crop to content (remove transparent padding)
    if img.shape[2] == 4:
        alpha_ch = img[:, :, 3]
        rows = np.any(alpha_ch > 10, axis=1)
        cols = np.any(alpha_ch > 10, axis=0)
        if np.any(rows) and np.any(cols):
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            # Add small margin
            margin = 5
            rmin = max(0, rmin - margin)
            rmax = min(img.shape[0] - 1, rmax + margin)
            cmin = max(0, cmin - margin)
            cmax = min(img.shape[1] - 1, cmax + margin)
            img = img[rmin:rmax+1, cmin:cmax+1]
    
    # Resize if too large
    max_dim = 800
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    
    garment = Garment(
        id=999,
        name="Uploaded Garment",
        garment_type="tshirt",
        image_path=filepath,
        image=img,
        description="User uploaded garment",
        color="unknown",
        sizes={
            'S': {'chest': 96, 'length': 66, 'shoulder': 42},
            'M': {'chest': 100, 'length': 68, 'shoulder': 44},
            'L': {'chest': 106, 'length': 71, 'shoulder': 46},
            'XL': {'chest': 112, 'length': 74, 'shoulder': 48},
        },
        anchor_points={},
    )
    return garment


def static_tryon_process(person_img, garment, pose_detector, overlay_engine,
                         human_parser=None):
    """
    High-quality static image try-on pipeline with body-aware segmentation.

    When a HumanParser is available the garment is placed **only** inside the
    detected upper-clothing region, preserving face, hair, arms, and lower
    body.  A luminance-transfer step gives the flat garment texture the 3-D
    shading of the original clothing.

    Falls back to the old feathered-overlay approach when no parser is given.

    Returns:
        (result_image, metadata_dict)
    """
    h, w = person_img.shape[:2]

    # ------------------------------------------------------------------
    # 1.  Perspective-warp the garment onto the body quad
    # ------------------------------------------------------------------
    prev_smooth = overlay_engine._smooth_factor
    overlay_engine._smooth_factor = 0.0
    overlay_engine._prev_pts = None

    landmarks_dict = pose_detector.get_landmarks_dict()

    # Warp garment onto the person image
    warped_result = overlay_engine.overlay_garment(
        person_img.copy(), garment, landmarks_dict, scale_factor=1.15
    )

    # Also render on black to obtain garment-only pixels + mask
    overlay_engine._prev_pts = None
    garment_only = overlay_engine.overlay_garment(
        np.zeros_like(person_img), garment, landmarks_dict, scale_factor=1.15
    )
    overlay_engine._smooth_factor = prev_smooth

    garment_gray = cv2.cvtColor(garment_only, cv2.COLOR_BGR2GRAY)
    _, garment_warp_mask = cv2.threshold(garment_gray, 3, 255, cv2.THRESH_BINARY)

    # ------------------------------------------------------------------
    # 2.  Segmentation-aware clipping (if parser available)
    # ------------------------------------------------------------------
    if human_parser is not None and pose_detector.is_pose_detected():
        try:
            parsing = human_parser.parse(person_img, pose_detector)

            # Build a mask of the region the garment is allowed to occupy:
            # upper-clothes + torso-skin (neckline area).
            clothing_mask = np.zeros((h, w), dtype=np.uint8)
            clothing_mask[parsing == LABEL_UPPER] = 255
            clothing_mask[parsing == LABEL_TORSO_SKIN] = 255

            # Dilate clothing mask slightly so garment edges aren't clipped
            # too tightly (seam tolerance).
            k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            clothing_mask = cv2.dilate(clothing_mask, k_dilate, iterations=2)

            # Also allow areas where warp mask exists but are close to the
            # clothing region (catches sleeves that protrude a little).
            close_zone = cv2.dilate(clothing_mask, k_dilate, iterations=3)
            garment_warp_mask = cv2.bitwise_and(garment_warp_mask, close_zone)

            # Final placement mask = intersection of warped-garment and
            # clothing region.
            placement_mask = cv2.bitwise_and(garment_warp_mask, clothing_mask)

            # Protect face / hair / lower body: zero out those pixels
            protect = np.zeros((h, w), dtype=np.uint8)
            for lbl in [LABEL_FACE, LABEL_HAIR, LABEL_LOWER_BODY]:
                protect[parsing == lbl] = 255
            # Also protect arm *forearms* — keep arms below elbow visible
            protect[parsing == LABEL_ARM_LEFT]  = 255
            protect[parsing == LABEL_ARM_RIGHT] = 255
            placement_mask = cv2.bitwise_and(
                placement_mask, cv2.bitwise_not(protect)
            )

            # Smooth the placement mask edges
            placement_mask = cv2.GaussianBlur(placement_mask, (9, 9), 4)

            method_tag = "segmentation_overlay"
        except Exception as e:
            print(f"[WARN] Segmentation failed ({e}), using basic overlay")
            import traceback; traceback.print_exc()
            placement_mask = garment_warp_mask.copy()
            method_tag = "basic_overlay"
    else:
        placement_mask = garment_warp_mask.copy()
        method_tag = "basic_overlay"

    # ------------------------------------------------------------------
    # 3.  Luminance transfer — give flat garment the 3-D shading of the
    #     original clothing so it looks like real fabric, not a sticker.
    # ------------------------------------------------------------------
    shaded_garment = _apply_shading(person_img, garment_only, placement_mask)

    # ------------------------------------------------------------------
    # 4.  Composite: blend shaded garment into original photo
    # ------------------------------------------------------------------
    # Build a soft alpha from the placement mask
    alpha = placement_mask.astype(np.float32) / 255.0

    # Feather edges
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    alpha_eroded = cv2.erode(alpha, kernel_erode, iterations=1)
    alpha = cv2.GaussianBlur(alpha_eroded, (15, 15), 5)
    alpha = np.clip(alpha, 0, 1)[:, :, np.newaxis]

    result = (alpha * shaded_garment.astype(np.float32) +
              (1.0 - alpha) * person_img.astype(np.float32))
    result = result.clip(0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # 5.  Edge-aware smoothing just at the boundary for seamless edges
    # ------------------------------------------------------------------
    edge_band = cv2.dilate(placement_mask, kernel_erode, iterations=3)
    inner = cv2.erode(placement_mask, kernel_erode, iterations=2)
    edge_band = cv2.subtract(edge_band, inner).astype(np.float32) / 255.0
    edge_band = np.clip(edge_band, 0, 1)[:, :, np.newaxis]

    smoothed = cv2.bilateralFilter(result, d=9, sigmaColor=40, sigmaSpace=40)
    result = (edge_band * smoothed.astype(np.float32) +
              (1.0 - edge_band) * result.astype(np.float32))
    result = result.clip(0, 255).astype(np.uint8)

    return result, {
        "method": method_tag,
        "mode": "perspective_warp + segmentation_clip + shading + feathered_blend",
    }


# ---------------------------------------------------------------------------
# Shading helpers
# ---------------------------------------------------------------------------

def _apply_shading(original: np.ndarray, garment_bgr: np.ndarray,
                   mask: np.ndarray) -> np.ndarray:
    """
    Transfer the luminance (folds / shadows / highlights) of the original
    clothing onto the flat garment texture so it looks 3-D.

    Method:
        1. Extract L channel of the original image in the clothing region.
        2. Compute a "shade map" by normalising it around 0.5 (neutral).
        3. Multiply the garment's Value channel (HSV) by the shade map.
    """
    h, w = original.shape[:2]
    result = garment_bgr.copy()

    # Where the mask is active and garment has pixels
    active = (mask > 10) & (cv2.cvtColor(garment_bgr, cv2.COLOR_BGR2GRAY) > 3)
    if np.count_nonzero(active) < 100:
        return result

    # Original luminance in LAB space
    orig_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    orig_L = orig_lab[:, :, 0]  # 0-255

    # Compute mean L in the clothing region for normalisation
    mean_L = np.mean(orig_L[active])
    if mean_L < 1:
        return result

    # Shade map: ratio around 1.0 (< 1 = shadow, > 1 = highlight)
    shade_map = orig_L / mean_L
    shade_map = np.clip(shade_map, 0.3, 1.7)  # prevent extreme values

    # Smooth the shade map to avoid high-frequency noise
    shade_map = cv2.GaussianBlur(shade_map, (15, 15), 5)

    # Apply to garment via HSV Value channel
    garment_hsv = cv2.cvtColor(garment_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    garment_hsv[:, :, 2] = np.where(
        active,
        np.clip(garment_hsv[:, :, 2] * shade_map, 0, 255),
        garment_hsv[:, :, 2],
    )
    result = cv2.cvtColor(garment_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Light colour harmonisation — nudge garment A/B channels toward original
    garment_lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.float32)
    orig_a_mean = np.mean(orig_lab[:, :, 1][active])
    orig_b_mean = np.mean(orig_lab[:, :, 2][active])
    gar_a_mean = np.mean(garment_lab[:, :, 1][active])
    gar_b_mean = np.mean(garment_lab[:, :, 2][active])

    # Subtle shift (20 % toward original colour cast)
    blend = 0.20
    garment_lab[:, :, 1] = np.where(
        active,
        garment_lab[:, :, 1] + blend * (orig_a_mean - gar_a_mean),
        garment_lab[:, :, 1],
    )
    garment_lab[:, :, 2] = np.where(
        active,
        garment_lab[:, :, 2] + blend * (orig_b_mean - gar_b_mean),
        garment_lab[:, :, 2],
    )
    garment_lab = np.clip(garment_lab, 0, 255)
    result = cv2.cvtColor(garment_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    return result


# ---------------------------------------------------------------------------
# Routes: Auth
# ---------------------------------------------------------------------------

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        if username in USERS and USERS[username]['password'] == password:
            session['user'] = username
            session['name'] = USERS[username]['name']
            flash(f'Welcome back, {USERS[username]["name"]}!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password.', 'danger')
    
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        name = request.form.get('name', '').strip()
        
        if not username or not password or not name:
            flash('All fields are required.', 'danger')
        elif username in USERS:
            flash('Username already exists.', 'danger')
        else:
            USERS[username] = {'password': password, 'name': name}
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
    
    return render_template('register.html')

# ---------------------------------------------------------------------------
# Routes: Main Pages
# ---------------------------------------------------------------------------

@app.route('/')
@login_required
def home():
    category = request.args.get('category', 'All')
    search = request.args.get('search', '').strip()
    sort_by = request.args.get('sort', 'popular')
    
    items = CATALOG
    
    if category != 'All':
        items = [i for i in items if i['category'] == category]
    
    if search:
        search_lower = search.lower()
        items = [i for i in items if 
                 search_lower in i['name'].lower() or
                 search_lower in i['brand'].lower() or
                 search_lower in i['category'].lower()]
    
    if sort_by == 'price_low':
        items = sorted(items, key=lambda x: x['price'])
    elif sort_by == 'price_high':
        items = sorted(items, key=lambda x: x['price'], reverse=True)
    elif sort_by == 'rating':
        items = sorted(items, key=lambda x: x['rating'], reverse=True)
    elif sort_by == 'discount':
        items = sorted(items, key=lambda x: x['discount'], reverse=True)
    
    return render_template('home.html',
                          catalog=items,
                          categories=CATEGORIES,
                          current_category=category,
                          search_query=search,
                          sort_by=sort_by)


@app.route('/product/<int:product_id>')
@login_required
def product_detail(product_id):
    product = next((p for p in CATALOG if p['id'] == product_id), None)
    if not product:
        flash('Product not found.', 'danger')
        return redirect(url_for('home'))
    return render_template('product_detail.html', product=product)

# ---------------------------------------------------------------------------
# Routes: Virtual Try-On
# ---------------------------------------------------------------------------

@app.route('/webcam-tryon')
@login_required
def webcam_tryon():
    session.pop('webcam_garment_path', None)
    _webcam_state['last_frame'] = None
    return render_template('webcam_tryon.html')


@app.route('/static-tryon')
@login_required
def static_tryon():
    return render_template('static_tryon.html')

# ---------------------------------------------------------------------------
# API: Webcam Video Feed (MJPEG Stream)
# ---------------------------------------------------------------------------

def generate_frames(garment_path=None):
    """Generator for MJPEG video stream with garment overlay."""
    ml = get_ml_components()
    pose_detector = ml['pose_detector']
    overlay_engine = ml['overlay_engine']
    
    # Load garment if provided
    garment = None
    if garment_path and os.path.exists(garment_path):
        garment = load_garment_from_upload(garment_path)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        # Return a placeholder frame if camera not available
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "Camera not available", (150, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        _, buf = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               buf.tobytes() + b'\r\n')
        return
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Detect pose
            pose_detector.detect(frame)
            
            # Overlay garment if available and pose detected
            if garment and pose_detector.is_pose_detected():
                landmarks_dict = pose_detector.get_landmarks_dict()
                frame = overlay_engine.overlay_garment(
                    frame, garment, landmarks_dict, scale_factor=1.15
                )
            
            # Draw pose landmarks
            if pose_detector.is_pose_detected():
                pose_detector.draw_landmarks(frame, draw_connections=True)
            
            # Add status text
            status = "Pose: Detected" if pose_detector.is_pose_detected() else "Pose: Not detected"
            color = (0, 255, 0) if pose_detector.is_pose_detected() else (0, 0, 255)
            cv2.putText(frame, status, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            if garment:
                cv2.putText(frame, f"Garment: {garment.name}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            
            _webcam_state['last_frame'] = frame.copy()
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')
    finally:
        cap.release()


@app.route('/api/video-feed')
@login_required
def video_feed():
    garment_path = session.get('webcam_garment_path')
    return Response(
        generate_frames(garment_path),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/upload-garment-webcam', methods=['POST'])
@login_required
def upload_garment_webcam():
    if 'garment' not in request.files:
        return jsonify({'error': 'No garment file uploaded'}), 400
    
    file = request.files['garment']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, or WEBP.'}), 400
    
    filename = f"webcam_{session['user']}_{uuid.uuid4().hex[:8]}{Path(file.filename).suffix}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    session['webcam_garment_path'] = filepath
    
    return jsonify({
        'success': True,
        'message': 'Garment uploaded! Starting overlay...',
        'filename': filename,
    })


@app.route('/api/capture-frame', methods=['POST'])
@login_required
def capture_frame():
    """Capture current webcam frame and process with CP-VTON+."""
    ml = get_ml_components()
    
    frame = _webcam_state.get('last_frame')
    if frame is None:
        return jsonify({'error': 'No webcam frame available. Is the camera running?'}), 400
    
    frame = frame.copy()
    
    garment_path = session.get('webcam_garment_path')
    if not garment_path or not os.path.exists(garment_path):
        return jsonify({'error': 'No garment uploaded'}), 400
    
    garment = load_garment_from_upload(garment_path)
    if garment is None:
        return jsonify({'error': 'Failed to load garment'}), 500
    
    # Process with pose detection
    ml['pose_detector'].detect(frame)
    
    if not ml['pose_detector'].is_pose_detected():
        return jsonify({'error': 'No pose detected. Stand in front of camera.'}), 400
    
    # --- Try cloud API first (IDM-VTON) for best quality ---
    cloud: CloudTryOn = ml.get('cloud_tryon')
    result = None
    metadata = {}

    if cloud and cloud.is_available:
        # Save frame to disk temporarily for the API
        tmp_person = os.path.join(app.config['UPLOAD_FOLDER'],
                                   f"webcap_{uuid.uuid4().hex[:8]}.jpg")
        cv2.imwrite(tmp_person, frame)
        result, metadata = cloud.process(tmp_person, garment_path,
                                          garment_description="upper body garment")

    # --- Fallback: local overlay ---
    if result is None:
        human_parser = ml.get('human_parser')
        result, metadata = static_tryon_process(
            frame, garment, ml['pose_detector'], ml['overlay_engine'], human_parser
        )
    
    # Save result
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_filename = f"tryon_{session['user']}_{timestamp}.jpg"
    result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
    cv2.imwrite(result_path, result)
    
    return jsonify({
        'success': True,
        'result_image': f'/results/{result_filename}',
        'method': metadata.get('method', 'unknown'),
    })

# ---------------------------------------------------------------------------
# API: Static Image Try-On
# ---------------------------------------------------------------------------

@app.route('/api/process-static', methods=['POST'])
@login_required
def process_static():
    if 'person' not in request.files or 'garment' not in request.files:
        return jsonify({'error': 'Both person photo and garment image are required.'}), 400
    
    person_file = request.files['person']
    garment_file = request.files['garment']
    
    if not allowed_file(person_file.filename) or not allowed_file(garment_file.filename):
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, or WEBP.'}), 400
    
    # Save uploads
    uid = uuid.uuid4().hex[:8]
    person_filename = f"person_{session['user']}_{uid}{Path(person_file.filename).suffix}"
    garment_filename = f"garment_{session['user']}_{uid}{Path(garment_file.filename).suffix}"
    
    person_path = os.path.join(app.config['UPLOAD_FOLDER'], person_filename)
    garment_path = os.path.join(app.config['UPLOAD_FOLDER'], garment_filename)
    
    person_file.save(person_path)
    garment_file.save(garment_path)
    
    # Load images
    person_img = cv2.imread(person_path)
    if person_img is None:
        return jsonify({'error': 'Failed to read person image.'}), 400
    
    garment = load_garment_from_upload(garment_path)
    if garment is None:
        return jsonify({'error': 'Failed to read garment image.'}), 400
    
    # Process
    ml = get_ml_components()
    pose_detector = ml['pose_detector']
    overlay_engine = ml['overlay_engine']
    
    # Detect pose in person image
    pose_detector.detect(person_img)
    
    if not pose_detector.is_pose_detected():
        return jsonify({
            'error': 'No person detected in the photo. Please upload a clear standing photo.'
        }), 400
    
    # --- Try cloud API first (IDM-VTON) for best quality ---
    cloud: CloudTryOn = ml.get('cloud_tryon')
    result = None
    metadata = {}

    if cloud and cloud.is_available:
        result, metadata = cloud.process(person_path, garment_path,
                                          garment_description="upper body garment")

    # --- Fallback: local segmentation-enhanced overlay ---
    if result is None:
        human_parser = ml.get('human_parser')
        result, metadata = static_tryon_process(
            person_img, garment, pose_detector, overlay_engine, human_parser
        )
    
    # Save result
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_filename = f"static_{session['user']}_{timestamp}.jpg"
    result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
    cv2.imwrite(result_path, result)
    
    return jsonify({
        'success': True,
        'result_image': f'/results/{result_filename}',
        'original_image': f'/uploads/{person_filename}',
        'garment_image': f'/uploads/{garment_filename}',
        'method': metadata.get('method', 'unknown'),
    })

# ---------------------------------------------------------------------------
# Serve uploaded/result files
# ---------------------------------------------------------------------------

@app.route('/uploads/<filename>')
@login_required
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/results/<filename>')
@login_required
def serve_result(filename):
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)

# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404


@app.errorhandler(413)
def too_large(e):
    flash('File too large. Maximum size is 16MB.', 'danger')
    return redirect(request.url)

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 60)
    print("  AI Virtual Try-On - Web Application")
    print("  Open: http://localhost:5000")
    print("  Login: admin/admin123 or user/user123")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
