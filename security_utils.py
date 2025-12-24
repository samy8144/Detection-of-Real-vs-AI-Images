import re
from stegano import lsb

# -------------------------------------------------
# IMAGE SECURITY SCAN
# -------------------------------------------------
def security_scan(path):
    """
    Scan image for hidden data, URLs, or malicious scripts

    Returns:
        result (dict)
    """

    result = {
        "hidden_data": None,
        "hidden_url": False,
        "status": "SAFE"
    }

    # -------------------------------
    # 1️⃣ STEGANOGRAPHY CHECK (LSB)
    # -------------------------------
    try:
        hidden = lsb.reveal(path)
        if hidden:
            result["hidden_data"] = hidden
            result["status"] = "SUSPICIOUS"
    except Exception:
        pass

    # -------------------------------
    # 2️⃣ RAW BYTE SCAN (URL / SCRIPT)
    # -------------------------------
    try:
        with open(path, "rb") as f:
            data = f.read().decode(errors="ignore")

        # URL patterns
        if re.search(r"http[s]?://|www\.", data):
            result["hidden_url"] = True
            result["status"] = "SUSPICIOUS"

        # Script / encoded payload patterns
        if re.search(r"<script>|eval\(|base64,", data, re.IGNORECASE):
            result["status"] = "SUSPICIOUS"

    except Exception:
        pass

    return result
