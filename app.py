import os
import gradio as gr
from PIL import Image
import torch

# ------------------------------
# IMPORT MODULES
# ------------------------------
from metadata_utils import extract_metadata
from ocr_utils import extract_gps_from_ocr
from watermark_ocr_utils import detect_pollo_logo
from watermark_template_utils import detect_gemini_logo
from security_utils import security_scan
from gradcam_utils import grad_cam
from feature_extraction import image_transform
from model_loader import load_model

# ------------------------------
# DEVICE
# ------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------
# LOAD MODEL
# ------------------------------
model = load_model("hybrid_model.pth", DEVICE)
MODEL_CONF_THRESHOLD = 0.70

# =================================================
# CORE ANALYSIS FUNCTION
# =================================================
def analyze_image(mode, quick_image, forensic_file):

    report = []
    report.append("IMAGE AUTHENTICITY ANALYSIS REPORT")
    report.append("=" * 45)

    # ------------------------------
    # MODE SELECTION
    # ------------------------------
    if mode == "Forensic Mode" and forensic_file is not None:
        image_path = forensic_file.name
        Image.open(image_path).convert("RGB")
        report.append("\nAnalysis Mode: FORENSIC MODE")

    elif mode == "Quick Check" and quick_image is not None:
        image_path = "quick_input.jpg"
        quick_image.save(image_path)
        report.append("\nAnalysis Mode: QUICK CHECK MODE")

    else:
        return "Invalid input", None, None, None, None

    # ------------------------------
    # 1️⃣ METADATA (HIGHEST PRIORITY)
    # ------------------------------
    meta, gps_exif, synthid = extract_metadata(image_path)
    exif_real = bool(meta or gps_exif)

    report.append("\n[1] METADATA ANALYSIS")
    report.append(f"Metadata present: {exif_real}")

    # 🚨 HARD STOP — REAL IMAGE IF METADATA EXISTS
    if exif_real:
        verdict = "REAL IMAGE (Camera metadata present)"

        report.append("\nFINAL VERDICT")
        report.append("=" * 20)
        report.append(verdict)
        report.append("Prediction Confidence: N/A (Forensic evidence overrides model)")

        report_path = "analysis_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report))

        return verdict, None, report_path, None, None

    # ------------------------------
    # 2️⃣ OCR LOCATION EVIDENCE
    # ------------------------------
    ocr_gps, _ = extract_gps_from_ocr(image_path)
    report.append("\n[2] OCR LOCATION EVIDENCE")
    report.append(f"Location detected: {ocr_gps}")

    # ------------------------------
    # 3️⃣ POLLO AI WATERMARK (OCR)
    # ------------------------------
    pollo, pollo_crop_path = detect_pollo_logo(image_path, debug=True)

    report.append("\n[3] AI WATERMARK DETECTION")
    report.append(f"Pollo detected: {pollo}")

    # ------------------------------
    # 4️⃣ GEMINI TEMPLATE MATCHING
    # ------------------------------
    gemini, gemini_score = detect_gemini_logo(
        image_path,
        avg_threshold=0.45,
        debug=True
    )

    report.append(f"Gemini detected: {gemini}")
    report.append(f"Gemini avg score: {gemini_score:.4f}")

    gemini_roi_path = "gemini_roi.jpg" if os.path.exists("gemini_roi.jpg") else None
    gemini_score_file = "gemini_scores.txt" if os.path.exists("gemini_scores.txt") else None

    # ------------------------------
    # 5️⃣ SECURITY SCAN
    # ------------------------------
    threat = security_scan(image_path)
    report.append("\n[4] SECURITY SCAN")
    report.append(f"Status: {threat['status']}")

    # ------------------------------
    # 6️⃣ MODEL PREDICTION (FALLBACK ONLY)
    # ------------------------------
    gradcam_path, pred_class, confidence = grad_cam(
        image_path=image_path,
        model=model,
        transform=image_transform,
        device=DEVICE,
        save_path="gradcam.jpg"
    )

    # ------------------------------
    # FINAL VERDICT (CORRECT ORDER)
    # ------------------------------
    report.append("\nFINAL VERDICT")
    report.append("=" * 20)

    if pollo:
        verdict = "AI GENERATED IMAGE (Pollo watermark detected)"

    elif gemini:
        verdict = "AI GENERATED IMAGE (Gemini watermark detected)"

    elif synthid:
        verdict = "AI GENERATED IMAGE (SynthID / C2PA detected)"

    elif threat["status"] == "SUSPICIOUS":
        verdict = "AI GENERATED IMAGE (Hidden content detected)"

    elif ocr_gps:
        verdict = "REAL IMAGE (Location evidence via OCR)"

    elif confidence >= MODEL_CONF_THRESHOLD:
        if pred_class == 0:
            verdict = "AI GENERATED IMAGE (Model prediction)"
        else:
            verdict = "REAL IMAGE (Model prediction)"

    else:
        verdict = "UNCERTAIN (Low confidence prediction)"

    report.append(verdict)
    report.append(f"Prediction Confidence: {confidence*100:.2f}%")

    # ------------------------------
    # SAVE REPORT
    # ------------------------------
    report_path = "analysis_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    return (
        verdict,
        gradcam_path,
        report_path,
        gemini_roi_path,
        gemini_score_file
    )

# =================================================
# GRADIO UI
# =================================================
interface = gr.Interface(
    fn=analyze_image,
    inputs=[
        gr.Radio(
            ["Quick Check", "Forensic Mode"],
            label="Analysis Mode"
        ),
        gr.Image(
            type="pil",
            label="Quick Check Image"
        ),
        gr.File(
            label="Forensic Mode Raw Image File"
        )
    ],
    outputs=[
        gr.Textbox(label="Final Verdict"),
        gr.Image(label="Grad-CAM Explanation"),
        gr.File(label="Download Analysis Report"),
    ],
    title="AI vs Real Image Detection (Dual Mode)",
    description=(
        "Quick Check → Fast AI-based prediction\n"
        "Forensic Mode → Metadata, OCR, watermark & template matching analysis"
    )
)

interface.launch()
