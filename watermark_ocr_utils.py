import cv2
import pytesseract
import numpy as np
import os
from PIL import Image

# -------------------------------------------------
# ENVIRONMENT CONFIG
# -------------------------------------------------
# IMPORTANT: On Hugging Face (Linux), you DO NOT need the .exe path.
# If you are testing locally on Windows, keep it. If on HF, comment it out.
if os.name == 'nt':  # Check if the system is Windows
    pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract\tesseract.exe"

def detect_pollo_logo(image_path):
    """
    Detect Pollo.ai watermark using OCR.
    """
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return False

    try:
        # Load image via PIL to handle various formats, then convert to OpenCV
        img_pil = Image.open(image_path).convert("RGB")
        img = np.array(img_pil)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        h, w, _ = img.shape

        # 1️⃣ TOP-RIGHT REGION (POLLO AREA)
        # Cropping the top 8% and the right 25% of the image
        crop = img[0:int(h * 0.08), int(w * 0.75):w]

        if crop.size == 0:
            return False

        # 2️⃣ UPSCALE (Helps Tesseract read small text)
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        # 3️⃣ GRAYSCALE
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 4️⃣ OCR CONFIG
        # --psm 7: Treat the image as a single text line.
        config = "--oem 3 --psm 7"
        text = pytesseract.image_to_string(gray, config=config)

        # 5️⃣ TEXT CLEANUP
        text_clean = text.lower().replace(" ", "").replace("\n", "").strip()

        # 6️⃣ FINAL DECISION
        # We check for 'pollo' in the string
        is_detected = "pollo" in text_clean
        
        if is_detected:
            print(f"Successfully detected: {text_clean}")
            
        return is_detected

    except Exception as e:
        print(f"OCR Error: {e}")
        return False