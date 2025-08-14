# src/labeling_quality_check.py
import json
import os
from collections import Counter
import matplotlib.pyplot as plt

def check_label_consistency():
    """
    Überprüft die Konsistenz und Qualität der Labels
    """
    print("🔍 LABELING QUALITY CHECK")
    print("=" * 50)
    
    # Lade alle Labels
    train_labels = load_labels_from_jsonl("data/train.jsonl")
    test_labels = load_labels_from_jsonl("data/test.jsonl")
    all_labels = train_labels + test_labels
    
    # 1. Grundstatistiken
    print_basic_stats(train_labels, test_labels, all_labels)
    
    # 2. Label-Verteilung prüfen
    check_label_distribution(all_labels)
    
    # 3. Dateinamen-Konsistenz prüfen
    check_naming_consistency(all_labels)
    
    # 4. Fehlende Dateien finden
    check_missing_files(all_labels)
    
    # 5. Visualisierung erstellen
    create_label_visualization(all_labels)
    
    print("\n✅ Quality Check abgeschlossen!")
    print("📊 Siehe labeling_report.png für Visualisierung")

def load_labels_from_jsonl(filepath):
    """Lädt Labels aus JSONL-Datei"""
    labels = []
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line.strip())
                    labels.append(data)
    return labels

def print_basic_stats(train_labels, test_labels, all_labels):
    """Zeigt Grundstatistiken"""
    print(f"📊 DATASET STATISTIKEN")
    print(f"   Training Samples: {len(train_labels)}")
    print(f"   Test Samples: {len(test_labels)}")
    print(f"   Total Samples: {len(all_labels)}")
    
    # Unique Labels finden
    all_label_values = [item['label'] for item in all_labels]
    unique_labels = set(all_label_values)
    print(f"   Unique Labels: {len(unique_labels)}")
    print(f"   Labels: {sorted(unique_labels)}")

def check_label_distribution(all_labels):
    """Prüft Label-Verteilung auf Balance"""
    print(f"\n📈 LABEL VERTEILUNG")
    
    label_counts = Counter([item['label'] for item in all_labels])
    
    for label, count in label_counts.most_common():
        percentage = (count / len(all_labels)) * 100
        print(f"   {label}: {count} Bilder ({percentage:.1f}%)")
    
    # Balance-Warnung
    min_count = min(label_counts.values())
    max_count = max(label_counts.values())
    balance_ratio = min_count / max_count
    
    if balance_ratio < 0.8:
        print(f"   ⚠️  WARNUNG: Unbalancierte Labels (Ratio: {balance_ratio:.2f})")
        print(f"   💡 Tipp: Sammle mehr Bilder für unterrepräsentierte Klassen")
    else:
        print(f"   ✅ Labels sind gut balanciert (Ratio: {balance_ratio:.2f})")

def check_naming_consistency(all_labels):
    """Prüft Konsistenz der Dateinamen"""
    print(f"\n📁 DATEINAMEN KONSISTENZ")
    
    # Erwartete Patterns
    expected_patterns = []
    naming_issues = []
    
    for item in all_labels:
        filename = os.path.basename(item['image_path'])
        label = item['label']
        
        # Check: Enthält Filename das Label?
        if label.lower() not in filename.lower():
            naming_issues.append(f"   ❌ {filename} enthält nicht '{label}'")
        
        # Check: Hat richtige Endung?
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            naming_issues.append(f"   ❌ {filename} hat ungewöhnliche Endung")
    
    if naming_issues:
        print(f"   Gefundene Probleme:")
        for issue in naming_issues[:5]:  # Zeige max 5
            print(issue)
        if len(naming_issues) > 5:
            print(f"   ... und {len(naming_issues) - 5} weitere")
    else:
        print(f"   ✅ Alle Dateinamen sind konsistent")

def check_missing_files(all_labels):
    """Prüft ob alle referenzierten Dateien existieren"""
    print(f"\n📂 DATEI EXISTENZ CHECK")
    
    missing_files = []
    existing_files = []
    
    for item in all_labels:
        img_path = item['image_path']
        
        # Prüfe mit und ohne .jpg Endung (deine bisherige Lösung)
        if os.path.exists(img_path):
            existing_files.append(img_path)
        elif os.path.exists(img_path + '.jpg'):
            existing_files.append(img_path + '.jpg')
        else:
            missing_files.append(img_path)
    
    print(f"   Existierende Dateien: {len(existing_files)}")
    
    if missing_files:
        print(f"   ❌ Fehlende Dateien: {len(missing_files)}")
        for missing in missing_files[:3]:  # Zeige max 3
            print(f"      - {missing}")
        if len(missing_files) > 3:
            print(f"      ... und {len(missing_files) - 3} weitere")
    else:
        print(f"   ✅ Alle Dateien gefunden")

def create_label_visualization(all_labels):
    """Erstellt Visualisierung der Label-Verteilung"""
    label_counts = Counter([item['label'] for item in all_labels])
    
    # Pie Chart erstellen
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Pie Chart
    labels = list(label_counts.keys())
    sizes = list(label_counts.values())
    colors = ['lightblue', 'lightcoral', 'lightgreen', 'gold']
    
    ax1.pie(sizes, labels=labels, colors=colors[:len(labels)], autopct='%1.1f%%', startangle=90)
    ax1.set_title('Label Distribution')
    
    # Bar Chart
    ax2.bar(labels, sizes, color=colors[:len(labels)])
    ax2.set_title('Label Counts')
    ax2.set_ylabel('Number of Images')
    
    for i, count in enumerate(sizes):
        ax2.text(i, count + 0.1, str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('labeling_report.png', dpi=300, bbox_inches='tight')
    plt.close()

def suggest_improvements():
    """Gibt Verbesserungsvorschläge"""
    print(f"\n💡 VERBESSERUNGSVORSCHLÄGE")
    print(f"   1. Mindestens 100+ Bilder pro Klasse für robuste Modelle")
    print(f"   2. Konsistente Dateibenennung: [label]_[type]_[number].jpg")
    print(f"   3. Qualitätskontrolle: Doppelt-Labeling bei unsicheren Fällen")
    print(f"   4. Edge Cases dokumentieren und separate Kategorie erwägen")

if __name__ == "__main__":
    # Führe Quality Check aus
    check_label_consistency()
    suggest_improvements()