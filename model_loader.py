import torch
import torch.nn as nn
from torchvision import models

# -------------------------------------------------
# HYBRID CNN MODEL DEFINITION (SAME AS TRAINING)
# -------------------------------------------------
class HybridModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        # CNN backbone (ResNet)
        self.cnn = models.resnet50(weights=None)
        in_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.cnn(x)


# -------------------------------------------------
# LOAD MODEL SAFELY
# -------------------------------------------------
def load_model(model_path, device):
    model = HybridModel()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
