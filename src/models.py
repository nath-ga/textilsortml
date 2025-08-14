# src/models.py
import torch.nn as nn
import torchvision.models as tvm
from torchvision.models import ResNet18_Weights

class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        # Features: zwei Stufen mit MaxPool, anschließend ein Conv-Block
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # H/2, W/2
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # H/4, W/4
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        )
        # Macht die räumliche Größe unabhängig vom Input (z. B. 224, 236, 256 ...)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # -> [B, 128, 1, 1]
        self.classifier = nn.Sequential(
            nn.Flatten(),                    # -> [B, 128]
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x

# 🔹 ResNet18 mit Transfer Learning – stark, aber groß
class ResNet18(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNet18, self).__init__()
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# 🔹 Modell-Factory für dynamische Auswahl
def get_model(name: str, num_classes: int):
    name = name.lower()
    if name == "simple":
        return SimpleCNN(num_classes)
    elif name == "resnet":
        # ResNet18 mit ImageNet-Gewichten laden
        m = tvm.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # Fast alles einfrieren …
        for p in m.parameters():
            p.requires_grad = False
        # … nur die letzte Stufe + Kopf trainieren (lernt Texturen gut)
        for p in m.layer4.parameters():
            p.requires_grad = True
        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, num_classes)  # dieser Kopf ist trainierbar
        return m
    else:
        raise ValueError(f"Unbekanntes Modell: {name}")

