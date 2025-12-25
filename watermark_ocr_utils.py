import cv2
import pytesseract
import numpy as np
import os
from PIL import Image


def detect_pollo_logo(image_path, debug=True):
    """
    Pollo.ai OCR detection — HF FIXED VERSION
    """

    if not os.path.exists(image_path):
        return False, None

    try:
        # Load image
        img = np.array(Image.open(image_path).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        h, w, _ = img.shape

        # 1️⃣ TOP-RIGHT ROI
        crop = img[
            0:int(h * 0.08),
            int(w * 0.75):w
        ]

        if crop.size == 0:
            return False, None

        # 2️⃣ UPSCALE
        crop = cv2.resize(
            crop, None,
            fx=3, fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        # 3️⃣ GRAYSCALE
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 🔑 4️⃣ BLUR + THRESHOLD (CRITICAL FIX)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(
            blur, 0, 255,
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

        detected = "pollo" in text_clean

        crop_path = None

        # 6️⃣ SAVE DEBUG FILES FOR FRONTEND
        if debug:
            crop_path = "pollo_crop.jpg"
            cv2.imwrite(crop_path, crop)
            cv2.imwrite("pollo_thresh.jpg", thresh)

            with open("pollo_ocr.txt", "w") as f:
                f.write("RAW OCR:\n" + text + "\n\n")
                f.write("CLEAN OCR:\n" + text_clean)

        return detected, crop_path

    except Exception as e:
        print("Pollo OCR error:", e)
        return False, None
