import cv2
import os
import numpy as np

def detect_gemini_logo(
    image_path,
    avg_threshold=0.45,
    debug=True
):
    """
    Gemini AI logo detection using AVERAGE template similarity.
    Saves ROI image and score report when debug=True
    """

    LOGO_DIR = "Logo"

    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0

    h, w, _ = img.shape

    # ----------------------------
    # ROI (BOTTOM-RIGHT)
    # ----------------------------
    x_start = int(w * 0.91)
    y_start = int(h * 0.91)

    roi = img[y_start:h, x_start:w]

    if roi.size == 0:
        return False, 0.0

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # ✅ SAVE ROI IMAGE
    if debug:
        cv2.imwrite("gemini_roi.jpg", roi)

    scores = []
    score_lines = []

    # ----------------------------
    # TEMPLATE MATCHING
    # ----------------------------
    for logo_name in sorted(os.listdir(LOGO_DIR)):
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
        score_lines.append(f"{logo_name}: {score:.4f}")

    if not scores:
        return False, 0.0

    avg_score = float(np.mean(scores))
    detected = avg_score >= avg_threshold

    # ✅ SAVE SCORE REPORT
    if debug:
        with open("gemini_scores.txt", "w") as f:
            f.write("Gemini Template Matching Scores\n")
            f.write("=" * 35 + "\n")
            for line in score_lines:
                f.write(line + "\n")
            f.write("\n")
            f.write(f"AVERAGE SCORE: {avg_score:.4f}\n")
            f.write(f"THRESHOLD: {avg_threshold}\n")
            f.write(f"DETECTED: {detected}\n")

    return detected, avg_score
