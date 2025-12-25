import cv2
import pytesseract
import numpy as np
import os
from PIL import Image


def detect_pollo_logo(image_path, debug=True):
    """
    Detect Pollo.ai watermark using OCR
    SAME logic as Jupyter
    HF-safe and frontend-visible
    """

    if not os.path.exists(image_path):
        return False, None

    try:
        # Load image
        img = np.array(Image.open(image_path).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        h, w, _ = img.shape

        # 1️⃣ TOP-RIGHT REGION
        crop = img[
            0:int(h * 0.08),
            int(w * 0.75):w
        ]

        if crop.size == 0:
            return False, None

        # 2️⃣ UPSCALE
        crop = cv2.resize(
            crop,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        # 3️⃣ GRAYSCALE
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 4️⃣ OCR
        config = "--oem 3 --psm 7"
        text = pytesseract.image_to_string(gray, config=config)
        text_clean = text.lower().replace(" ", "").replace("\n", "")

        detected = "pollo" in text_clean

        crop_path = None

        # 5️⃣ SAVE CROPPED IMAGE FOR FRONTEND
        if debug:
            crop_path = "pollo_crop.jpg"
            cv2.imwrite(crop_path, crop)

        return detected, crop_path

    except Exception as e:
        print("Pollo detection error:", e)
        return False, None
