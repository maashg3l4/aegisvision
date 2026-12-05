"""
AegisVision - Centralized Thresholds
All thresholds are defined here and imported by the router and UI.
"""

# --- Confidence Gates ---
T_CLEAN = 0.25          # Below this, we have no evidence of a defect (Advisory)
T_CONFIDENT = 0.60      # Above this, the model is confident enough to REJECT
T_CRITICAL_CONF = 0.85  # For critical classes, we need 85% to avoid human review

# --- Ambiguity Gate ---
IOU_AMBIG = 0.50        # If two overlapping boxes have IoU > 0.5...
AMBIG_MARGIN = 0.15     # ...and their confidences are within this margin, it's ambiguous.

# --- OOD Gate (Image Statistics) ---
# Calibrated from training data: steel is grayscale. High saturation = OOD.
SATURATION_THRESHOLD = 30.0 

# --- OOD Gate (Feature Distance) ---
# We will use Euclidean distance to the mean embedding (stable)
# Placeholder threshold; will calibrate after running validation.
# --- OOD Gate (Feature Distance: L2 to stored global mean, YOLO layer 10 embedding) ---
# Calibrated 2026-12 on weights sha256 4761e20f0f5c0b60 (v4.2.1 asset):
#   in-domain val (n=400): p50 3.35, p95 5.30, p99 6.13, max 8.25
#   off-domain (n=20): AUROC 0.999; all above the in-domain p95
# Provisional threshold = in-domain p99 (~1% false flag).
FEATURE_DISTANCE_THRESHOLD = 6.2 

# --- Routing Enums ---
DECISION_ACCEPT = "ACCEPT" # DISABLED for now
DECISION_HUMAN_REVIEW = "HUMAN_REVIEW"
DECISION_REJECT = "REJECT"

CRITICAL_CLASSES = ['crazing', 'rolled-in_scale', 'scratches', 'crease']
