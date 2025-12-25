import cv2
import pytesseract
import numpy as np
import os
from PIL import Image


def detect_pollo_logo(image_path, show_if_detected=False, debug=False):
    """
    Detect Pollo.ai watermark using OCR
    LOGIC IS IDENTICAL TO JUPYTER VERSION
    HF-safe (no Windows paths, no GUI)
    """

    # ---------- SAFE IMAGE LOAD ----------
    if not os.path.exists(image_path):
        return False

    try:
        # Load image
        img = np.array(Image.open(image_path).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        h, w, _ = img.shape

        # 1️⃣ TOP-RIGHT REGION (EXACT SAME)
        crop = img[
            0:int(h * 0.08),
            int(w * 0.75):w
        ]

        if crop.size == 0:
            return False

        # 2️⃣ UPSCALE (EXACT SAME)
        crop = cv2.resize(
            crop,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        # 3️⃣ GRAYSCALE (EXACT SAME)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 4️⃣ OCR (EXACT SAME CONFIG)
        config = "--oem 3 --psm 7"
        text = pytesseract.image_to_string(gray, config=config)

        text_clean = text.lower().replace(" ", "").replace("\n", "")

        detected = "pollo" in text_clean

        # 5️⃣ DEBUG OUTPUT (HF-SAFE REPLACEMENT FOR plt.show)
        if detected and debug:
            cv2.rectangle(
                img,
                (int(w * 0.75), 0),
                (w, int(h * 0.08)),
                (0, 0, 255),
                3
            )
            cv2.imwrite("pollo_detected_debug.jpg", img)
            cv2.imwrite("pollo_crop_debug.jpg", crop)

        return detected

    except Exception:
        return False
