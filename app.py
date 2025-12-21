import torch
import gradio as gr
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

DEVICE = "cpu"

class HybridCNNViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = models.resnet50(weights=None)
        self.cnn.fc = nn.Identity()
        self.vit = models.vit_b_16(weights=None)
        self.vit.heads = nn.Identity()
        self.classifier = nn.Linear(2048 + 768, 2)

    def forward(self, x):
        cnn_feat = self.cnn(x)
        vit_feat = self.vit(x)
        return self.classifier(torch.cat([cnn_feat, vit_feat], dim=1))

model = HybridCNNViT()
model.load_state_dict(torch.load("hybrid_model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

def predict(img):
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(img)
        probs = torch.softmax(out, dim=1)[0]
    return {
        "AI Generated": float(probs[0]),
        "Real Image": float(probs[1])
    }

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="label",
    title="AI vs Real Image Detection",
    description="Upload an image to detect whether it is AI-generated or real."
).launch()
