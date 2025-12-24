import cv2
import pytesseract
import numpy as np
import os
from PIL import Image

# -------------------------------------------------
# POLLO AI LOGO DETECTION (HF SAFE)
# -------------------------------------------------
def detect_pollo_logo(image_path):
    """
    Detect Pollo.ai watermark using OCR (Hugging Face safe)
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
            0:int(h * 0.10),          # slightly larger
            int(w * 0.70):w
        ]

        if crop.size == 0:
            return False

        # 2️⃣ Upscale for OCR
        crop = cv2.resize(
            crop, None,
            fx=3, fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        # 3️⃣ Grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 4️⃣ Thresholding (VERY IMPORTANT for HF)
        _, thresh = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # 5️⃣ OCR
        config = "--oem 3 --psm 7"
        text = pytesseract.image_to_string(thresh, config=config)

        text_clean = (
            text.lower()
            .replace(" ", "")
            .replace("\n", "")
            .replace(".", "")
        )

        return "pollo" in text_clean

    except Exception:
        return False
