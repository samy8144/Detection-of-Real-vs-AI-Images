import os
import gradio as gr
from PIL import Image
import torch

# ------------------------------
# IMPORT YOUR MODULES
# ------------------------------
from metadata_utils import extract_metadata
from ocr_utils import extract_gps_from_ocr
from watermark_ocr_utils import detect_pollo_logo
from watermark_template_utils import detect_gemini_logo
from security_utils import security_scan
from gradcam_utils import grad_cam
from feature_extraction import image_transform
from model_loader import load_model   # ✅ NEW IMPORT

# ------------------------------
# DEVICE
# ------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------
# LOAD MODEL (FIXED & SAFE)
# ------------------------------
model = load_model("hybrid_model.pth", DEVICE)
# ❌ DO NOT call model.eval() again

# ------------------------------
# CORE ANALYSIS FUNCTION
# ------------------------------
def analyze_and_report(image: Image.Image):

    image_path = "input.jpg"
    image.save(image_path)

    report = []
    report.append("IMAGE AUTHENTICITY ANALYSIS REPORT")
    report.append("=" * 40)

    # ------------------------------
    # 1️⃣ METADATA ANALYSIS
    # ------------------------------
    meta, gps_exif, synthid = extract_metadata(image_path)
    exif_real = bool(meta or gps_exif)

    report.append("\n[1] METADATA ANALYSIS")
    if meta:
        report.append("Camera metadata detected")
    else:
        report.append("No EXIF metadata found")

    # ------------------------------
    # 2️⃣ OCR LOCATION EVIDENCE
    # ------------------------------
    ocr_gps, ocr_text = extract_gps_from_ocr(image_path)

    report.append("\n[2] OCR LOCATION ANALYSIS")
    report.append(f"Location evidence found: {ocr_gps}")

    # ------------------------------
    # 3️⃣ AI WATERMARK DETECTION
    # ------------------------------
    pollo_detected = detect_pollo_logo(image_path)
    gemini_detected, gemini_score = detect_gemini_logo(image_path)

    report.append("\n[3] AI WATERMARK ANALYSIS")
    report.append(f"Pollo watermark detected: {pollo_detected}")
    report.append(f"Gemini watermark detected: {gemini_detected}")
    report.append(f"Gemini similarity score: {gemini_score:.3f}")

    # ------------------------------
    # 4️⃣ SECURITY SCAN
    # ------------------------------
    threat = security_scan(image_path)

    report.append("\n[4] SECURITY SCAN")
    report.append(f"Security status: {threat['status']}")

    # ------------------------------
    # 5️⃣ GRAD-CAM
    # ------------------------------
    gradcam_path, pred_class, confidence = grad_cam(
        image_path=image_path,
        model=model,
        transform=image_transform,
        device=DEVICE,
        save_path="gradcam.jpg"
    )

    # ------------------------------
    # FINAL VERDICT (STRICT ORDER)
    # ------------------------------
    report.append("\nFINAL VERDICT")
    report.append("=" * 20)

    if pollo_detected:
        verdict = "AI GENERATED IMAGE (Pollo watermark detected)"
    elif gemini_detected:
        verdict = "AI GENERATED IMAGE (Gemini watermark detected)"
    elif synthid:
        verdict = "AI GENERATED IMAGE (SynthID / C2PA detected)"
    elif threat["status"] == "SUSPICIOUS":
        verdict = "AI GENERATED IMAGE (Hidden content detected)"
    elif ocr_gps:
        verdict = "REAL IMAGE (Location evidence via OCR)"
    elif exif_real:
        verdict = "REAL IMAGE (Camera metadata present)"
    else:
        verdict = "UNCERTAIN (No strong forensic evidence)"

    report.append(verdict)
    report.append(f"Model confidence: {confidence*100:.2f}%")

    # ------------------------------
    # SAVE REPORT
    # ------------------------------
    report_text = "\n".join(report)
    report_path = "analysis_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    return verdict, gradcam_path, report_path


# ------------------------------
# GRADIO INTERFACE
# ------------------------------
interface = gr.Interface(
    fn=analyze_and_report,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=[
        gr.Textbox(label="Final Verdict"),
        gr.Image(label="Grad-CAM Explanation"),
        gr.File(label="Download Analysis Report")
    ],
    title="AI vs Real Image Detection System",
    description=(
        "Upload an image to verify whether it is AI-generated or real. "
        "The system performs forensic analysis and generates a downloadable report."
    )
)

interface.launch()
