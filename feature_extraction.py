import cv2
import numpy as np
import torch
from torchvision import transforms

# -------------------------------------------------
# FFT TEXTURE FEATURE
# -------------------------------------------------
def fft_texture(img):
    """
    Extract frequency-domain texture feature from image
    Input:
        img -> PIL Image (RGB)
    Output:
        float -> mean FFT magnitude
    """

    # Convert PIL image to grayscale
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)

    # FFT
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    # Magnitude spectrum
    magnitude = np.log(np.abs(fshift) + 1)

    return float(magnitude.mean())


# -------------------------------------------------
# IMAGE TRANSFORM (FOR CNN / ViT)
# -------------------------------------------------
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
