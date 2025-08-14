# src/dataset_loader.py
import os
import json
from PIL import Image
from torch.utils.data import Dataset
from src.augmentation import get_transforms

class TextileDataset(Dataset):
    def __init__(self, jsonl_file, augmentation_level="none", phase="train"):
        """
        Args:
            jsonl_file (str): Pfad zur JSONL-Datei
            augmentation_level (str): "none", "light", "medium", "strong"
            phase (str): "train" oder "test"
        """
        self.data = []
        self.classes = []
        self.class_to_idx = {}

        # 🎯 Transforms basierend auf Augmentation Level
        self.transform = get_transforms(augmentation_level, phase)
        print(f"🔧 Verwende Augmentation: {augmentation_level} ({phase})")

        # Daten laden
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                self.data.append(sample)

        # Klassen sammeln (alphabetisch, stabil!)
        class_set = set()
        for sample in self.data:
            class_set.add(sample['label'])
        self.classes = sorted(list(class_set))

        # Mapping Klassen → Indizes
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        print(f"✅ Dataset geladen: {len(self.data)} Einträge aus {os.path.basename(jsonl_file)}")
        print(f"📊 Klassen ({len(self.classes)}): {self.classes}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        img_path = sample["image_path"]

        # Automatisch Endung ergänzen, falls fehlend
        if not img_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            img_path += '.jpg'

        # Bild laden
        img = Image.open(img_path).convert("RGB")

        # 🎯 Transform anwenden (mit oder ohne Augmentation)
        if self.transform:
            img = self.transform(img)

        # Label zu Index
        label = self.class_to_idx[sample['label']]

        return img, label

    def get_class_counts(self):
        """Hilfsfunktion: Verteilung der Klassen im aktuell geladenen Split"""
        counts = {cls: 0 for cls in self.classes}
        for sample in self.data:
            counts[sample['label']] += 1
        return counts
