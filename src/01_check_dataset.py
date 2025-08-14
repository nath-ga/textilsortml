# src/01_check_dataset.py

import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

# Pfade
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "textilsort_labels.csv")
IMG_DIR = os.path.join(BASE_DIR, "data", "images")

# CSV laden
df = pd.read_csv(CSV_PATH)

# Überblick: Anzahl je Materialtyp
print("🧵 Materialverteilung:")
print(df["material_type"].value_counts())
print("\n🔩 Zubehörarten:")
print(df["accessory_type"].value_counts())

# Prüfen, ob alle Bilddateien existieren
print("\n📷 Bildprüfung:")
missing = []
for fname in df["filename"]:
    full_path = os.path.join(IMG_DIR, fname)
    if not os.path.exists(full_path):
        missing.append(fname)

if missing:
    print(f"❌ Fehlende Bilder ({len(missing)}):", missing)
else:
    print("✅ Alle Bilder vorhanden.")

# Ein Beispielbild anzeigen (optional)
example = df.sample(1).iloc[0]
img_path = os.path.join(IMG_DIR, example["filename"])
img = Image.open(img_path)

plt.imshow(img)
plt.title(f'{example["filename"]}\nMaterial: {example["material_type"]}, Zubehör: {example["accessory_type"]}')
plt.axis('off')
plt.show()
