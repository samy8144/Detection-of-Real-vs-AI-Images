import cv2
import pytesseract
import numpy as np
import os
from PIL import Image

# -------------------------------------------------
# POLLO AI LOGO DETECTION USING OCR
# -------------------------------------------------
def detect_pollo_logo(image_path):
    """
    Detect Pollo.ai watermark using OCR

    Returns:
        detected (bool)
    """

    if not os.path.exists(image_path):
        return False

    try:
        img = np.array(Image.open(image_path).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        h, w, _ = img.shape

        # 1️⃣ Top-right region (Pollo watermark area)
        crop = img[
            0:int(h * 0.08),
            int(w * 0.75):w
        ]

        # 2️⃣ Upscale (important for OCR)
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        # 3️⃣ Grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 4️⃣ OCR
        config = "--oem 3 --psm 7"
        text = pytesseract.image_to_string(gray, config=config)

        text_clean = text.lower().replace(" ", "").replace("\n", "")

        # 5️⃣ Final decision
        return "pollo" in text_clean

    except Exception:
        return False
