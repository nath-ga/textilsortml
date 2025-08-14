# README.md

Dieses Projekt entwickelt ein Machine-Learning-Modell zur automatischen Unterscheidung von Web- und Strickstoffen fuer den Einsatz im Textilrecycling.

## Datensammlung & Labeling

1. **Fotos** von Textilien auf neutralem Hintergrund.
   Alle Beispielbilder stammen aus eigenem Bestand, wurden selbst erstellt und dienen ausschließlich Demonstrations- und Trainingszwecken im Rahmen dieses Portfolioprojekts.
   **Hinweis:** Aus urheberrechtlichen Gründen sind im öffentlichen Repository nur ausgewählte, unkritische Beispielbilder enthalten. Das vollständige Trainingsmaterial verbleibt privat.
2. **Freistellen** für konsistente Bildausschnitte.
3. **Sprechende Dateinamen:**  
   `web_jacke_01.jpg`, `strick_pullover_01.jpg`
4. **Manuelle Aufteilung** in Train/Test (nur unbekannte Bilder im Test).
5. **Labeling-Regeln:**  
   - *Strickstoff*: sichtbare Maschen, dehnbar  
   - *Webstoff*: gewebt, rechtwinklige Fäden  
   - Bei Zweifel: Dehnbarkeitstest
6. **JSONL-Format:**  
   ```json
   {"image_path": "data/images/web_jacke_01.jpg", "label": "webstoff"}
   ```

# Empfehlung für den Praxis-Einsatz:
Mindestens 500+ Bilder je Materialart, Inter-Annotator-Agreement, klare Label-Guidelines.

## Modell-Training

- Trainingsdatensatz: 28 Bilder
- Testdatensatz: 8 Bilder
- Architekturen: SimpleCNN und ResNet18 (Transfer Learning)
- Augmentationen:
  ``` 
  AUGMENTATION_LEVEL = "none", "light", "medium", "strong"
  ```

## Ergebnisse & Evaluation

Beispiel-Lauf SimpleCNN
- Test Accuracy: 50% (ohne Augmentation, Overfitting sichtbar)
- Test Accuracy: 75% ("light" Augmentation, bestes Ergebnis)
- Test Accuracy: 50% ("medium" Augmentation)
- Test Accuracy: 37,5% ("strong" Augmentation)

ResNet18 (Transfer Learning) schwankt, bringt auf diesem Mini-Datensatz keinen Zugewinn.

## Fazit
- Mit nur 28 Trainingsbildern und 8 Testbildern lässt sich kein robustes Modell trainieren.
- "Light"-Augmentation verbessert die Baseline spürbar, stärkere Augmentationen sind kontraproduktiv.
- Komplexe Modelle wie ResNet brauchen deutlich mehr Daten (>200 je Materialart).
- Für produktive Anwendungen müssen Datensatz, Guidelines und Tests deutlich erweitert werden.

## Nächste Schritte

- Datensatz um mindestens 200–500 Bilder pro Klasse erweitern.
- Cross-Validation statt Einmal-Testlauf.
- Integration eines zweiten Labels für störende Anbauteile (Knöpfe, Reißverschlüsse, Nieten).
- Web-Demo (z. B. mit Streamlit).

## Beispielhafte JSONL-Struktur
```
{"image_path": "data/images/strick_pullover_01.jpg", "label": "strickstoff"}
```


