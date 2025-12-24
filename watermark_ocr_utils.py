import cv2
import pytesseract
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

# ===============================
# 🔧 TESSERACT PATH (Windows)
# ===============================
pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract\tesseract.exe"

# ===============================
# 🐔 POLLO AI LOGO DETECTION (OCR)
# ===============================
def detect_pollo_logo(image_path, show_if_detected=True):

    # ---------- SAFE IMAGE LOAD ----------
    if not os.path.exists(image_path):
        print("❌ Image path does not exist")
        return False

    img = np.array(Image.open(image_path).convert("RGB"))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    h, w, _ = img.shape

    # ===============================
    # 1️⃣ TOP-RIGHT REGION (POLLO AREA)
    # ===============================
    crop = img[
        0:int(h * 0.08),
        int(w * 0.75):w
    ]

    # ===============================
    # 2️⃣ UPSCALE (IMPORTANT)
    # ===============================
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    # ===============================
    # 3️⃣ GRAYSCALE
    # ===============================
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # ===============================
    # 4️⃣ OCR
    # ===============================
    config = r"--oem 3 --psm 7"
    text = pytesseract.image_to_string(gray, config=config)

    text_clean = text.lower().replace(" ", "").replace("\n", "")

    

    # ===============================
    # 5️⃣ FINAL DECISION
    # ===============================
    if "pollo" in text_clean:
        print("POLLO.AI LOGO DETECTED")

        if show_if_detected:
            output = img.copy()
            cv2.rectangle(
                output,
                (int(w * 0.75), 0),
                (w, int(h * 0.08)),
                (0, 0, 255),
                3
            )

            

        return True

    
    return False
