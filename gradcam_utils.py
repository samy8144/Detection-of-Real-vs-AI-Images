import torch
import numpy as np
import cv2
from PIL import Image

# -------------------------------------------------
# GRAD-CAM FUNCTION (HUGGING FACE READY)
# -------------------------------------------------
def grad_cam(
    image_path,
    model,
    transform,
    device,
    save_path="gradcam_output.jpg"
):
    """
    Generate Grad-CAM overlay and save image

    Returns:
        save_path (str)
        pred_class (int)
        confidence (float)
    """

    model.eval()

    # ----------------------------
    # LOAD IMAGE
    # ----------------------------
    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    feature_maps = None
    gradients = None

    # ----------------------------
    # FORWARD HOOK
    # ----------------------------
    def forward_hook(module, input, output):
        nonlocal feature_maps
        feature_maps = output
        output.retain_grad()

    handle = model.cnn.layer4.register_forward_hook(forward_hook)

    # ----------------------------
    # FORWARD
    # ----------------------------
    output = model(img_t)
    pred_class = output.argmax(dim=1).item()
    confidence = torch.softmax(output, dim=1)[0, pred_class].item()

    # ----------------------------
    # BACKWARD
    # ----------------------------
    model.zero_grad()
    output[0, pred_class].backward()
    handle.remove()

    gradients = feature_maps.grad
    fmap = feature_maps[0]       # [C,H,W]
    grads = gradients[0]

    # ----------------------------
    # GRAD-CAM CORE
    # ----------------------------
    weights = grads.mean(dim=(1, 2))
    cam = torch.zeros(fmap.shape[1:], device=device)

    for i, w in enumerate(weights):
        cam += w * fmap[i]

    cam = cam.detach().cpu().numpy()
    cam = np.maximum(cam, 0)
    cam /= (cam.max() + 1e-8)

    cam = cv2.resize(cam, img.size)

    # ----------------------------
    # COLOR OVERLAY (SAFE)
    # ----------------------------
    img_np = np.array(img).astype(np.float32)
    overlay = img_np.copy()

    red_mask = (cam > 0.6).astype(np.float32)
    green_mask = (cam <= 0.6).astype(np.float32)

    overlay[:, :, 0] += red_mask * 120
    overlay[:, :, 1] += green_mask * 120

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # ----------------------------
    # SAVE OUTPUT
    # ----------------------------
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return save_path, pred_class, confidence
