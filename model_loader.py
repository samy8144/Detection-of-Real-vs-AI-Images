import torch
import torch.nn as nn
from torchvision import models

# -------------------------------------------------
# HYBRID CNN + ViT MODEL (MATCHES TRAINING)
# -------------------------------------------------
class HybridModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        # -------- CNN BACKBONE --------
        self.cnn = models.resnet50(weights=None)
        cnn_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()

        # -------- ViT BACKBONE --------
        self.vit = models.vit_b_16(weights=None)
        vit_features = self.vit.heads.head.in_features
        self.vit.heads = nn.Identity()

        # -------- CLASSIFIER --------
        self.classifier = nn.Linear(
            cnn_features + vit_features,
            num_classes
        )

    def forward(self, x):
        cnn_out = self.cnn(x)
        vit_out = self.vit(x)
        combined = torch.cat((cnn_out, vit_out), dim=1)
        return self.classifier(combined)


# -------------------------------------------------
# SAFE MODEL LOADER
# -------------------------------------------------
def load_model(model_path, device):
    model = HybridModel(num_classes=2)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)   # ✅ NOW MATCHES
    model.to(device)
    model.eval()
    return model
