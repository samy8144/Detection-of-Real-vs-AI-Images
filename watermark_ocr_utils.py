import cv2
import pytesseract
import numpy as np
import os
from PIL import Image

# Automatically handle Tesseract path for Windows/Linux (Hugging Face)
if os.name == 'nt':
    pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract\tesseract.exe"

def detect_pollo_logo(image_path):
    if not os.path.exists(image_path):
        return False

    try:
        # 1. Load Image
        img_pil = Image.open(image_path).convert("RGB")
        img = np.array(img_pil)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        h, w, _ = img.shape

        # 2. Precise Crop (The logo is in the extreme top right)
        # Using 10% height and 25% width
        crop = img[0:int(h * 0.10), int(w * 0.75):w]

        # 3. Pre-processing
        # Upscale (4x) to give OCR more pixels to work with
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        
        # Grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Binary Thresholding (White text becomes pure white, background pure black)
        _, thresh = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)

        # 4. Dilation (Thickens the thin white letters)
        kernel = np.ones((3,3), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=1)

        # 5. OCR Configuration
        # --psm 6 or 7 is best for single lines/uniform blocks of text
        config = "--oem 3 --psm 6"
        text = pytesseract.image_to_string(thresh, config=config)

        # 6. Cleaning and Detection
        text_clean = text.lower().replace(" ", "").replace("\n", "").strip()
        
        # Print for debugging so you can see what OCR sees
        print(f"OCR Raw Result: {text_clean}")

        # Check for common OCR misinterpretations of "Pollo"
        target_keywords = ["pollo", "pallo", "polio", "oll", "ai"]
        if any(key in text_clean for key in target_keywords):
            print("🚨 AI GENERATED IMAGE DETECTED (Pollo.ai Watermark)")
            return True
        
        return False

    except Exception as e:
        print(f"Detection Error: {e}")
        return False