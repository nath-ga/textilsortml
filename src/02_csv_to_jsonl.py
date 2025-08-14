# src/02_csv_to_jsonl.py

import os
import pandas as pd
import json

# Pfade definieren
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "textilsort_labels.csv")
IMG_DIR = os.path.join(BASE_DIR, "data", "images")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "dataset_textilsort.jsonl")

# CSV einlesen
df = pd.read_csv(CSV_PATH)

# JSONL schreiben
with open(OUTPUT_PATH, "w", encoding="utf-8") as f_out:
    for _, row in df.iterrows():
        json_obj = {
            "image_path": os.path.join("data/images", row["filename"]),
            "label": row["material_type"],
            "accessory": bool(row["accessory"]),
            "accessory_type": row["accessory_type"] if pd.notna(row["accessory_type"]) else ""
        }
        f_out.write(json.dumps(json_obj, ensure_ascii=False) + "\n")

print(f"✅ JSONL-Datei gespeichert unter: {OUTPUT_PATH}")
