import pytesseract
import re
from PIL import Image

# -------------------------------------------------
# OCR-BASED LOCATION / GPS EXTRACTION
# -------------------------------------------------
def extract_gps_from_ocr(image_path):
    """
    Detect real-world location evidence from OCR text

    Returns:
        found (bool)
        extracted_text (str)
    """

    try:
        img = Image.open(image_path).convert("RGB")
        text = pytesseract.image_to_string(img)
        text = text.lower()

        # Coordinate pattern (e.g., 12.97° n, 77.59° e)
        coord_pattern = r"\d{1,2}\.\d+\s*[°]?\s*[nsew]"

        # Generic real-world location indicators
        location_words = [
            "street", "road", "hill", "temple", "church", "beach",
            "lake", "park", "airport", "station", "city", "village",
            "district", "mount", "fort"
        ]

        has_coordinates = re.search(coord_pattern, text) is not None
        has_location_words = any(word in text for word in location_words)

        if has_coordinates or has_location_words:
            return True, text.strip()

        return False, ""

    except Exception:
        return False, ""
