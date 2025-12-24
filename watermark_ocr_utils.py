import cv2
import pytesseract
import numpy as np
import os
from PIL import Image



if os.name == 'nt': 
    pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract\tesseract.exe"

def detect_pollo_logo(image_path):
    """
    Detects Pollo.ai watermark using OCR and Image Processing.
    Designed for Hugging Face deployment.
    """
    if not os.path.exists(image_path):
        return False

    try:
       
        img_pil = Image.open(image_path).convert("RGB")
        img = np.array(img_pil)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        h, w, _ = img.shape

        # 2️⃣ TARGETED CROP (Top-Right)
        # Your image has the logo in the extreme top right.
        crop = img[0:int(h * 0.10), int(w * 0.72):w]

        if crop.size == 0:
            return False

        # 3️⃣ ENHANCED PRE-PROCESSING
        # Upscale (4x) makes the thin font of "Pollo.ai" easier to read
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        
        # Grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Binary Thresholding: Makes white text pure white and fog black.
        # This is essential for the specific image you provided.
        _, thresh = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY)

        # Morphological Dilation: Thickens the letters slightly
        kernel = np.ones((2,2), np.uint8)
        processed_img = cv2.dilate(thresh, kernel, iterations=1)

        # 4️⃣ OCR EXECUTION
        # --psm 6 or 7: Treats the image as a single line/block of text.
        config = "--oem 3 --psm 6"
        text = pytesseract.image_to_string(processed_img, config=config)

        # 5️⃣ FUZZY DETECTION LOGIC
        # Clean text: remove spaces and newlines
        text_clean = text.lower().replace(" ", "").replace("\n", "").strip()
        
        # Log for debugging (visible in Hugging Face Space Logs)
        print(f"OCR Result: {text_clean}")

        # Check for 'pollo' or common misreads like 'pallo' or 'polio'
        keywords = ["pollo", "pallo", "poll", "oll", "ai"]
        if any(word in text_clean for word in keywords):
            print("✅ POLLO AI LOGO DETECTED")
            return True
            
        return False

    except Exception as e:
        print(f"OCR Error: {e}")
        return False