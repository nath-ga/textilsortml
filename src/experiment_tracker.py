# src/experiment_tracker.py
import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

class ExperimentTracker:
    """
    Verfolgt und visualisiert ML-Experimente
    """
    
    def __init__(self, results_file="experiments/results.json"):
        self.results_file = results_file
        self.ensure_directory()
        
    def ensure_directory(self):
        """Erstellt experiments/ Ordner falls nicht vorhanden"""
        os.makedirs(os.path.dirname(self.results_file), exist_ok=True)
        
    def save_experiment(self, model_name, augmentation, test_accuracy, 
                       train_losses, train_accuracies, epochs, 
                       learning_rate, batch_size, notes=""):
        """
        Speichert Experiment-Ergebnisse
        """
        experiment = {
            "timestamp": datetime.now().isoformat(),
            "model": model_name,
            "augmentation": augmentation,
            "test_accuracy": test_accuracy,
            "final_train_loss": train_losses[-1] if train_losses else 0,
            "final_train_accuracy": train_accuracies[-1] if train_accuracies else 0,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "train_losses": train_losses,
            "train_accuracies": train_accuracies,
            "notes": notes
        }
        
        # Lade existierende Experimente
        experiments = self.load_experiments()
        experiments.append(experiment)
        
        # Speichere aktualisierte Liste
        with open(self.results_file, 'w') as f:
            json.dump(experiments, f, indent=2)
            
        print(f"✅ Experiment gespeichert: {model_name} + {augmentation}")
        
    def load_experiments(self):
        """Lädt alle gespeicherten Experimente"""
        if os.path.exists(self.results_file):
            with open(self.results_file, 'r') as f:
                return json.load(f)
        return []
    
    def create_comparison_report(self):
        """Erstellt umfassendes Vergleichs-Dashboard"""
        experiments = self.load_experiments()
        if not experiments:
            print("❌ Keine Experimente gefunden!")
            return
            
        # 1. Übersichts-Tabelle erstellen
        self.create_summary_table(experiments)
        
        # 2. Test Accuracy Vergleich
        self.plot_test_accuracy_comparison(experiments)
        
        # 3. Training Curves für beste Experimente
        self.plot_training_curves(experiments)
        
        # 4. Augmentation Effekt
        self.plot_augmentation_effect(experiments)
        
        print("📊 Alle Plots erstellt in experiments/ Ordner!")
    
    def create_summary_table(self, experiments):
        """Erstellt eine übersichtliche Tabelle"""
        df_data = []
        for exp in experiments:
            df_data.append({
                'Model': exp['model'],
                'Augmentation': exp['augmentation'],
                'Test Acc (%)': f"{exp['test_accuracy']:.1f}",
                'Train Acc (%)': f"{exp['final_train_accuracy']:.1f}",
                'Final Loss': f"{exp['final_train_loss']:.3f}",
                'Epochs': exp['epochs'],
                'LR': exp['learning_rate'],
                'Date': exp['timestamp'][:10]
            })
        
        df = pd.DataFrame(df_data)
        
        # Als HTML speichern
        html_table = df.to_html(index=False, classes='table table-striped')
        with open('experiments/results_table.html', 'w') as f:
            f.write(f"""
            <html><head><title>ML Experiment Results</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .best {{ background-color: #e8f5e8; }}
            </style></head>
            <body><h1>🧪 ML Experiment Results</h1>{html_table}</body></html>
            """)
        
        # Als CSV speichern
        df.to_csv('experiments/results.csv', index=False)
        print("✅ Tabelle erstellt: experiments/results_table.html")
        
    def plot_test_accuracy_comparison(self, experiments):
        """Vergleicht Test Accuracies aller Experimente"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        models = []
        accuracies = []
        colors = []
        
        for exp in experiments:
            label = f"{exp['model']}_{exp['augmentation']}"
            models.append(label)
            accuracies.append(exp['test_accuracy'])
            
            # Farbe basierend auf Accuracy
            if exp['test_accuracy'] >= 80:
                colors.append('green')
            elif exp['test_accuracy'] >= 70:
                colors.append('orange')
            else:
                colors.append('red')
        
        bars = ax.bar(models, accuracies, color=colors, alpha=0.7)
        ax.set_ylabel('Test Accuracy (%)')
        ax.set_title('🏆 Model Performance Comparison')
        ax.set_ylim(0, 100)
        
        # Werte auf Balken anzeigen
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                   f'{acc:.1f}%', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('experiments/accuracy_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_training_curves(self, experiments):
        """Zeigt Training Curves der besten Experimente"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Top 3 Experimente finden
        top_experiments = sorted(experiments, key=lambda x: x['test_accuracy'], reverse=True)[:3]
        
        colors = ['blue', 'red', 'green']
        
        for i, exp in enumerate(top_experiments):
            label = f"{exp['model']}_{exp['augmentation']} ({exp['test_accuracy']:.1f}%)"
            
            if exp['train_losses']:
                ax1.plot(exp['train_losses'], label=label, color=colors[i])
            if exp['train_accuracies']:
                ax2.plot(exp['train_accuracies'], label=label, color=colors[i])
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Training Loss')
        ax1.set_title('📉 Training Loss Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('Epoch')  
        ax2.set_ylabel('Training Accuracy (%)')
        ax2.set_title('📈 Training Accuracy Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('experiments/training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_augmentation_effect(self, experiments):
        """Zeigt Effekt von verschiedenen Augmentation-Levels"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Gruppiere nach Modell und Augmentation
        augmentation_data = {}
        for exp in experiments:
            model = exp['model']
            aug = exp['augmentation']
            acc = exp['test_accuracy']
            
            if model not in augmentation_data:
                augmentation_data[model] = {}
            augmentation_data[model][aug] = acc
        
        # Plotte für jeden Modelltyp
        aug_levels = ['none', 'light', 'medium', 'strong']
        x_pos = range(len(aug_levels))
        
        for i, (model, data) in enumerate(augmentation_data.items()):
            accuracies = [data.get(aug, 0) for aug in aug_levels]
            ax.plot(x_pos, accuracies, marker='o', label=model, linewidth=2, markersize=8)
        
        ax.set_xlabel('Augmentation Level')
        ax.set_ylabel('Test Accuracy (%)')
        ax.set_title('🎯 Effect of Data Augmentation')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(aug_levels)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 100)
        
        plt.tight_layout()
        plt.savefig('experiments/augmentation_effect.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def get_best_experiment(self):
        """Findet das beste Experiment"""
        experiments = self.load_experiments()
        if not experiments:
            return None
            
        best = max(experiments, key=lambda x: x['test_accuracy'])
        return best

# Convenience Funktionen
def save_experiment_result(model_name, augmentation, test_accuracy, 
                          train_losses, train_accuracies, epochs=10, 
                          learning_rate=0.001, batch_size=4, notes=""):
    """Einfache Funktion zum Speichern von Ergebnissen"""
    tracker = ExperimentTracker()
    tracker.save_experiment(model_name, augmentation, test_accuracy,
                           train_losses, train_accuracies, epochs,
                           learning_rate, batch_size, notes)

def create_report():
    """Erstellt Vergleichsreport"""
    tracker = ExperimentTracker()
    tracker.create_comparison_report()

if __name__ == "__main__":
    # Test the tracker
    tracker = ExperimentTracker()
    print("🧪 Experiment Tracker bereit!")
    print("Verwende: save_experiment_result() in deinem Training Script")
    print("Und dann: create_report() für schöne Visualisierungen")