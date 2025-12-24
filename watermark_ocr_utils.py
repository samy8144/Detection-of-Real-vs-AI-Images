def detect_pollo_logo(image_path):
    if not os.path.exists(image_path):
        return False

    try:
        img_pil = Image.open(image_path).convert("RGB")
        img = np.array(img_pil)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        h, w, _ = img.shape

        # 1️⃣ CROP (Top 10% and Right 30% to be safe)
        crop = img[0:int(h * 0.10), int(w * 0.70):w]

        # 2️⃣ UPSCALE (3x is good, but 4x helps with thin fonts)
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

        # 3️⃣ GRAYSCALE
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 4️⃣ THRESHOLDING (The "Secret Sauce")
        # This converts the image to high-contrast Black & White
        # We use OTSU's method to automatically find the best contrast level
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 5️⃣ OCR
        config = "--oem 3 --psm 7"
        text = pytesseract.image_to_string(thresh, config=config)

        # 6️⃣ CLEAN & DETECT
        text_clean = text.lower().replace(" ", "").replace("\n", "").strip()
        
        # We check for 'poll' or 'ai' to handle slight OCR misreads
        if "pollo" in text_clean or "oll" in text_clean:
            print(" AI GENERATED IMAGE DETECTED (Pollo.ai Watermark found)")
            return True
        
        return False

    except Exception as e:
        print(f"Error: {e}")
        return False