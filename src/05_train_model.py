# src/05_train_model.py (mit Augmentation)

import sys
import os

# 🔧 Path Setup
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from src.dataset_loader import TextileDataset
from src.models import get_model

from datetime import datetime
import itertools
import random
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import numpy as np
from src.augmentation import IMAGENET_MEAN, IMAGENET_STD

def denormalize(img_chw, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    import numpy as np
    img = img_chw.clone().detach().cpu().numpy()
    # 1→3 Kanäle für hübschere Vorschau
    if img.shape[0] == 1:
        img = np.repeat(img, 3, axis=0)
    for c in range(min(3, img.shape[0])):
        img[c] = img[c] * std[c] + mean[c]
    img = np.clip(img, 0.0, 1.0)
    return img

def to_numpy_img(tensor_img):
    img_dn = denormalize(tensor_img)          # C,H,W
    img_dn = np.transpose(img_dn, (1, 2, 0))  # H,W,C
    return img_dn

# Output-Verzeichnisse
FIG_DIR = os.path.join("outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
RUNSTAMP = datetime.now().strftime("%Y%m%d-%H%M%S")

# 🔧 Einstellungen
MODEL_NAME = "resnet"  # "simple" oder "resnet"
BATCH_SIZE = 1
EPOCHS = 6
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🎯 AUGMENTATION EINSTELLUNGEN zum experimentieren
AUGMENTATION_LEVEL = "medium"  # "none", "light", "medium", "strong"

print(f"🚀 Starte Training mit Augmentation: {AUGMENTATION_LEVEL}")
print(f"🖥️  Device: {DEVICE}")

# 📦 Datensätze laden MIT Augmentation
train_dataset = TextileDataset(
    "data/train.jsonl", 
    augmentation_level=AUGMENTATION_LEVEL,  # 🎯 Training mit Augmentation
    phase="train"
)

test_dataset = TextileDataset(
    "data/test.jsonl", 
    augmentation_level="none",  # 🎯 Test OHNE Augmentation!
    phase="test"
)

print(f"📊 Trainingsverteilung: {train_dataset.get_class_counts()}")
print(f"📊 Testverteilung: {test_dataset.get_class_counts()}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# 🧠 Modell vorbereiten
num_classes = len(train_dataset.classes)
model = get_model(MODEL_NAME, num_classes=num_classes)
model.to(DEVICE)

print(f"🧠 Modell: {MODEL_NAME} mit {num_classes} Klassen")

# ⚙️ Trainingssetup
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.001)  # 🎯 Weight decay gegen Overfitting
# 📊 Listen für Tracking
all_losses = []
all_train_accuracies = []

# 🚂 Training
print(f"\n🚂 Starte Training ({EPOCHS} Epochen)...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct_train = 0
    total_train = 0
    
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Training Accuracy berechnen
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(train_loader)
    train_acc = correct_train / total_train * 100
    
    print(f"🟢 Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.1f}%")

    # 📊 Werte für Tracking sammeln
    all_losses.append(avg_loss)
    all_train_accuracies.append(train_acc)

# 🧪 Evaluation
print(f"\n🧪 Teste Modell...")
model.eval()
correct = 0
total = 0

y_true, y_pred = [], []  # <— sammeln für Confusion Matrix

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # für Confusion Matrix
        y_true.extend(labels.tolist())
        y_pred.extend(predicted.tolist())

accuracy = correct / total * 100

print(f"\n✅ ERGEBNISSE:")
print(f"   Modell: {MODEL_NAME}")
print(f"   Augmentation: {AUGMENTATION_LEVEL}")
print(f"   Test Accuracy: {accuracy:.1f}%")
print(f"   Klassen: {train_dataset.classes}")

# 📉 Confusion Matrix
cm = confusion_matrix(y_true, y_pred, labels=list(range(len(train_dataset.classes))))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=train_dataset.classes)

fig_cm, ax = plt.subplots(figsize=(6, 6), dpi=200)
disp.plot(ax=ax, colorbar=False, cmap="Blues")  # schlichtes Layout, gut für Slides
ax.set_title(f"Confusion Matrix – {MODEL_NAME} | {AUGMENTATION_LEVEL}")
plt.tight_layout()

cm_path = os.path.join(FIG_DIR, f"cm_{MODEL_NAME}_{AUGMENTATION_LEVEL}_{RUNSTAMP}.png")
plt.savefig(cm_path, bbox_inches="tight")
plt.close(fig_cm)

print(f"💾 Confusion Matrix gespeichert: {cm_path}")

# 🧪 Vorher/Nachher – Augmentation-Visualisierung
def to_numpy_img(tensor_img):
    # erwartet CxHxW, skaliert auf 0..1 oder 0..255 egal — Matplotlib kommt klar
    img = tensor_img.detach().cpu().numpy()
    if img.shape[0] in (1, 3):  # C,H,W -> H,W,C
        img = img.transpose(1, 2, 0)
    # falls normalisiert wurde, kannst du hier ggf. "denormalisieren"
    # Beispiel (anpassen, falls du Normalisierung nutzt):
    # mean = [0.485, 0.456, 0.406]
    # std  = [0.229, 0.224, 0.225]
    # img = img * std + mean
    img = img.clip(0, 1)
    return img

def save_augmentation_grid(dataset_noaug, dataset_aug, indices, out_path):
    import math
    cols = 2
    rows = len(indices)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.2, rows*2.8), dpi=200)
    if rows == 1:
        axes = [axes]  # einheitliches Handling

    for r, idx in enumerate(indices):
        img_noaug, label_noaug = dataset_noaug[idx]
        img_aug,   label_aug   = dataset_aug[idx]

        img_noaug_np = to_numpy_img(img_noaug)
        img_aug_np   = to_numpy_img(img_aug)

        ax0 = axes[r][0] if rows > 1 else axes[0]
        ax1 = axes[r][1] if rows > 1 else axes[1]

        ax0.imshow(img_noaug_np)
        ax0.set_title("Original (none)")
        ax0.axis("off")

        ax1.imshow(img_aug_np)
        ax1.set_title(f"Aug: {AUGMENTATION_LEVEL}")
        ax1.axis("off")

    plt.suptitle(f"Augmentation Beispiele – {MODEL_NAME} | {AUGMENTATION_LEVEL}", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

# zwei Datasets mit identischer Quelle: eines ohne Aug, eines mit aktueller Aug-Stufe
train_noaug_vis = TextileDataset("data/train.jsonl", augmentation_level="none", phase="train")
train_aug_vis   = TextileDataset("data/train.jsonl", augmentation_level=AUGMENTATION_LEVEL, phase="train")

# sichere Side-by-Side-Beispiele (z. B. 6 Bildpaare)
N = min(6, len(train_noaug_vis))
indices = random.sample(range(len(train_noaug_vis)), k=N)

aug_grid_path = os.path.join(FIG_DIR, f"aug_examples_{MODEL_NAME}_{AUGMENTATION_LEVEL}_{RUNSTAMP}.png")
save_augmentation_grid(train_noaug_vis, train_aug_vis, indices, aug_grid_path)
print(f"💾 Augmentation-Vergleich gespeichert: {aug_grid_path}")

# 🎯 Experimentier-Tipps ausgeben
print(f"\n💡 NÄCHSTE SCHRITTE:")
if accuracy < 70:
    print("   - Versuche 'strong' Augmentation")
    print("   - Oder wechsle zu 'resnet' Modell")
elif accuracy > 95:
    print("   - Möglicherweise Overfitting, versuche 'light' Augmentation")
else:
    print("   - Gutes Ergebnis! Sammle mehr Daten für bessere Performance")

from src.experiment_tracker import save_experiment_result    

save_experiment_result(MODEL_NAME, AUGMENTATION_LEVEL, accuracy, all_losses, all_train_accuracies, EPOCHS, LEARNING_RATE, BATCH_SIZE)
