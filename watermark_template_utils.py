import cv2
import os
import numpy as np

def detect_gemini_logo(image_path, avg_threshold=0.45):
    """
    Gemini AI logo detection using AVERAGE template similarity.

    SAME logic as local Windows code
    ONLY path changed for Hugging Face
    """

    # ✅ Hugging Face relative path
    LOGO_DIR = "Logo"

    # ----------------------------
    # LOAD IMAGE
    # ----------------------------
    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0

    h, w, _ = img.shape

    # ----------------------------
    # BOTTOM-RIGHT ROI (SAME)
    # ----------------------------
    x_start = int(w * 0.91)
    y_start = int(h * 0.91)

    roi = img[y_start:h, x_start:w]

    if roi.size == 0:
        return False, 0.0

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    scores = []

    # ----------------------------
    # TEMPLATE MATCHING (SAME)
    # ----------------------------
    for logo_name in os.listdir(LOGO_DIR):
        logo_path = os.path.join(LOGO_DIR, logo_name)
        logo = cv2.imread(logo_path, 0)

        if logo is None:
            continue

        lh, lw = logo.shape
        rh, rw = roi_gray.shape

        if lh > rh or lw > rw:
            continue

        res = cv2.matchTemplate(
            roi_gray,
            logo,
            cv2.TM_CCOEFF_NORMED
        )
        _, score, _, _ = cv2.minMaxLoc(res)
        scores.append(score)

    # ----------------------------
    # NO MATCH CASE (SAME)
    # ----------------------------
    if not scores:
        return False, 0.0

    avg_score = float(np.mean(scores))

    # ----------------------------
    # FINAL DECISION (SAME)
    # ----------------------------
    detected = avg_score >= avg_threshold

    return detected, avg_score
