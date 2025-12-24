import cv2
import pytesseract
import numpy as np
import os
from PIL import Image

# -------------------------------------------------
# POLLO AI LOGO DETECTION (EXACT JUPYTER LOGIC)
# -------------------------------------------------
def detect_pollo_logo(image_path):
    """
    Detect Pollo.ai watermark using OCR.
    Logic is IDENTICAL to Jupyter version.
    Returns:
        detected (bool)
    """

    # ---------- SAFE IMAGE LOAD ----------
    if not os.path.exists(image_path):
        return False

    try:
        # Load image
        img = np.array(Image.open(image_path).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        h, w, _ = img.shape

        # 1️⃣ TOP-RIGHT REGION (POLLO AREA) — SAME AS JUPYTER
        crop = img[
            0:int(h * 0.08),
            int(w * 0.75):w
        ]

        if crop.size == 0:
            return False

        # 2️⃣ UPSCALE (IMPORTANT — SAME)
        crop = cv2.resize(
            crop, None,
            fx=3, fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        # 3️⃣ GRAYSCALE (SAME)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 4️⃣ OCR (SAME CONFIG, NO THRESHOLDING)
        config = "--oem 3 --psm 7"
        text = pytesseract.image_to_string(gray, config=config)

        # 5️⃣ TEXT CLEANUP (SAME)
        text_clean = text.lower().replace(" ", "").replace("\n", "")

        # 6️⃣ FINAL DECISION (SAME)
        return "pollo" in text_clean

    except Exception:
        return False
