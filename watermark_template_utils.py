import cv2
import os
import numpy as np

# -------------------------------------------------
# GEMINI AI LOGO DETECTION (TEMPLATE MATCHING)
# -------------------------------------------------
def detect_gemini_logo(
    image_path,
    logo_dir="logos/gemini",
    avg_threshold=0.45
):
    """
    Gemini AI logo detection using average template similarity

    Returns:
        detected (bool)
        avg_score (float)
    """

    if not os.path.exists(image_path) or not os.path.isdir(logo_dir):
        return False, 0.0

    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0

    h, w, _ = img.shape

    # Bottom-right ROI (Gemini watermark region)
    x_start = int(w * 0.91)
    y_start = int(h * 0.91)

    roi = img[y_start:h, x_start:w]
    if roi.size == 0:
        return False, 0.0

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    scores = []

    # Iterate over Gemini logo templates
    for logo_name in os.listdir(logo_dir):
        logo_path = os.path.join(logo_dir, logo_name)
        logo = cv2.imread(logo_path, 0)

        if logo is None:
            continue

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
    detected = avg_score >= avg_threshold

    return detected, avg_score
