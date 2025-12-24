import cv2
import os
import numpy as np

# -------------------------------------------------
# GEMINI AI LOGO DETECTION (TEMPLATE MATCHING)
# -------------------------------------------------
def detect_gemini_logo(
    image_path,
    logo_dir="Logo",          # ✅ MATCHES YOUR HF FOLDER
    avg_threshold=0.35,
    max_threshold=0.55
):
    """
    Gemini AI logo detection using template matching

    Returns:
        detected (bool)
        score (float) -> max similarity score
    """

    # ----------------------------
    # SAFETY CHECKS
    # ----------------------------
    if not os.path.exists(image_path) or not os.path.isdir(logo_dir):
        return False, 0.0

    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0

    h, w, _ = img.shape

    # ----------------------------
    # ROI (BOTTOM-RIGHT, LARGER)
    # ----------------------------
    x_start = int(w * 0.85)
    y_start = int(h * 0.85)

    roi = img[y_start:h, x_start:w]
    if roi.size == 0:
        return False, 0.0

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_gray = cv2.equalizeHist(roi_gray)

    scores = []

    # ----------------------------
    # TEMPLATE MATCHING (29 LOGOS)
    # ----------------------------
    for logo_name in os.listdir(logo_dir):
        logo_path = os.path.join(logo_dir, logo_name)
        logo = cv2.imread(logo_path, 0)

        if logo is None:
            continue

        # Normalize template
        logo = cv2.equalizeHist(logo)

        lh, lw = logo.shape
        rh, rw = roi_gray.shape

        if lh > rh or lw > rw:
            continue

        res = cv2.matchTemplate(
            roi_gray, logo, cv2.TM_CCOEFF_NORMED
        )
        _, score, _, _ = cv2.minMaxLoc(res)
        scores.append(score)

    if not scores:
        return False, 0.0

    avg_score = float(np.mean(scores))
    max_score = float(np.max(scores))

    # ----------------------------
    # FINAL DECISION
    # ----------------------------
    detected = (max_score >= max_threshold) or (avg_score >= avg_threshold)

    return detected, max_score
