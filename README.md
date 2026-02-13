# 👁 AI vs Real Image Detector

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![Gradio](https://img.shields.io/badge/Gradio-UI-yellow)

## 📖 Project Description and Purpose

The **AI vs Real Image Detector** is an advanced deep learning application designed to distinguish between AI-generated images and authentic photographs. With the proliferation of AI image generation tools, this project addresses the critical need for robust detection mechanisms to combat misinformation and verify image authenticity.

### Key Features:
- **Dual Analysis Modes**:
  - **Quick Check**: Fast AI-based prediction using a hybrid CNN + Vision Transformer model
  - **Forensic Mode**: Comprehensive analysis including metadata extraction, OCR location evidence, watermark detection, and security scanning

- **Multi-Layer Detection**:
  - Camera metadata (EXIF) verification
  - OCR-based location evidence extraction
  - AI watermark detection (Pollo AI, Google Gemini)
  - SynthID and C2PA digital watermark detection
  - Security scanning for hidden content (steganography)
  - Deep learning model prediction with Grad-CAM visualization

- **Explainable AI**: Provides Grad-CAM heatmaps to visualize which regions of the image influenced the model's decision
- **Downloadable Reports**: Generates detailed analysis reports for documentation and verification

---

## 🛠 Complete Tech Stack

### **Programming Language**
- Python 3.8+

### **Deep Learning Frameworks**
- **PyTorch** (≥2.0.0): Core deep learning framework
- **TorchVision** (≥0.15.0): Computer vision models and transforms

### **Pre-trained Models**
- **ResNet-50**: CNN backbone for feature extraction
- **Vision Transformer (ViT-B/16)**: Transformer-based backbone
- **Hybrid Architecture**: Combines CNN and ViT features for superior performance

### **Image Processing**
- **OpenCV** (opencv-python-headless): Image manipulation and template matching
- **Pillow**: Image loading and preprocessing
- **Matplotlib**: Visualization
- **NumPy** (<2.0): Numerical operations

### **Metadata & Forensics**
- **ExifRead**: EXIF metadata extraction
- **piexif**: Advanced EXIF manipulation
- **pytesseract**: OCR for text extraction from images
- **Stegano**: Steganography detection for hidden content

### **Web Interface**
- **Gradio**: Interactive web UI for image upload and analysis

### **System Requirements**
- **Tesseract OCR**: Required for OCR functionality (install separately)

---

## 📥 Step-by-Step Setup and Installation

### **Prerequisites**
Before you begin, ensure you have the following installed:
- Python 3.8 or higher
- pip (Python package manager)
- Git
- Tesseract OCR (for OCR functionality)

### **1. Clone the Repository**
```bash
git clone https://huggingface.co/spaces/SHWETHADESAI/ai-vs-real-image-detector
cd ai-vs-real-image-detector
```

### **2. Install Tesseract OCR**

#### **Windows**
1. Download the installer from [Tesseract GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
2. Install and add to PATH
3. Verify installation:
```bash
tesseract --version
```

#### **macOS**
```bash
brew install tesseract
```

#### **Linux (Ubuntu/Debian)**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

### **3. Install Python Dependencies**
```bash
pip install -r requirements.txt
```

The `requirements.txt` includes:
- numpy<2
- torch>=2.0.0
- torchvision>=0.15.0
- opencv-python-headless
- matplotlib
- Pillow
- ExifRead
- piexif
- stegano
- pytesseract
- gradio

### **4. Download the Pre-trained Model**
Ensure the `hybrid_model.pth` file (417MB) is in the project root directory. This file should be included when cloning from Hugging Face.

### **5. Run the Application**
```bash
python app.py
```

The application will launch a Gradio web interface accessible at:
- Local URL: `http://127.0.0.1:7860`
- Public URL: (if sharing is enabled)

### **6. Using the Application**

#### **Quick Check Mode**
1. Select "Quick Check" mode
2. Upload an image using the image uploader
3. Click "Submit"
4. View the verdict, Grad-CAM visualization, and download the analysis report

#### **Forensic Mode**
1. Select "Forensic Mode"
2. Upload a raw image file (preserves metadata)
3. Click "Submit"
4. Receive comprehensive forensic analysis including:
   - Metadata verification
   - OCR location evidence
   - Watermark detection results
   - Security scan findings
   - Model prediction (if needed)

---

## 📸 Screenshots

### Home Page Interface
![Home Page](ui%20ss/HomePage.bmp)
*The main interface showing dual-mode selection and image upload options*

### AI-Generated Image Detection (Report)
![AI Detection Report](ui%20ss/AI(Report).bmp)
*Example of AI-generated image detection with detailed analysis report*

### Gemini Watermark Detection
![Gemini AI Detection](ui%20ss/AI(Gemini).jpeg)
*Detection of Google Gemini AI watermark with Grad-CAM visualization*

---

## 🏗 Project Architecture

### **Model Architecture**
The system uses a **Hybrid CNN + Vision Transformer** architecture:

```
Input Image (224x224x3)
         ↓
    ┌────────────────┐
    │  Preprocessing │
    └────────────────┘
         ↓
    ┌────────────────┐
    │   ResNet-50    │ → CNN Features (2048-d)
    │   (CNN Path)   │
    └────────────────┘
         ↓
    ┌────────────────┐
    │   ViT-B/16     │ → Transformer Features (768-d)
    │  (ViT Path)    │
    └────────────────┘
         ↓
    ┌────────────────┐
    │  Concatenate   │ → Combined Features (2816-d)
    └────────────────┘
         ↓
    ┌────────────────┐
    │  Classifier    │ → [AI-Generated, Real]
    └────────────────┘
```

### **Detection Pipeline**
1. **Metadata Analysis** (Highest Priority): Checks for camera EXIF data
2. **OCR Location Evidence**: Extracts GPS/location text
3. **Watermark Detection**: Identifies known AI generator watermarks
4. **Security Scan**: Detects steganography and hidden content
5. **Model Prediction**: Deep learning inference with Grad-CAM (fallback)

---

## 📊 Model Performance
- **Confidence Threshold**: 70%
- **Architecture**: Hybrid ResNet-50 + ViT-B/16
- **Input Size**: 224×224 pixels
- **Classes**: Binary (AI-Generated / Real)

---

## 📄 License
This project is licensed under the MIT License.

---

## 🙏 Acknowledgments
- Hugging Face for hosting infrastructure
- PyTorch and TorchVision teams
- Gradio for the amazing web UI framework

---

## 📧 Contact
For questions or contributions, please open an issue on the repository.

---

**Configuration Reference**: [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-config-reference)
