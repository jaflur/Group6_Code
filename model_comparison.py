import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import torch
import torch.nn as nn
import os
import re
from sklearn.metrics import (
    roc_curve, precision_recall_curve, auc, 
    average_precision_score, precision_score, recall_score
)
from preprocessing import X_test_rf, X_test_processed, y_test
from performance_plots import setup_style

# --- 1. Model Architecture (Required for loading state_dict) ---
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_layers=3, neurons=256, dropout=0.2):
        super(MLP, self).__init__()
        layers = []
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, neurons))
            layers.append(nn.BatchNorm1d(neurons))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = neurons
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)
    def forward(self, x):
        return self.network(x)

def load_and_predict():
    """Load stored models from disk and generate predictions."""
    print("Loading models from disk for final comparison...")
    probs = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load scikit-learn models
    probs['Random Forest'] = joblib.load('rf_best_model.joblib').predict_proba(X_test_rf)[:, 1]
    probs['LASSO'] = joblib.load('lasso_best_model.joblib').predict_proba(X_test_processed)[:, 1]
    probs['SVM'] = joblib.load('svm_best_model.joblib').predict_proba(X_test_processed)[:, 1]
    
    # Load PyTorch model
    nn_model = torch.load('nn_best_model.pth', map_location=device, weights_only=False)
    nn_model.eval()
    X_tensor = torch.tensor(X_test_processed.values, dtype=torch.float32).to(device)
    with torch.no_grad():
        probs['Neural Network'] = torch.sigmoid(nn_model(X_tensor)).squeeze().cpu().numpy()
        
    return probs

# --- 2. Metric Harvesting ---
def harvest_latex_table(model_key):
    """Parse existing LaTeX tables to extract exact reported metrics."""
    file_map = {
        'Random Forest': 'tables/table_Forest_operational.tex',
        'LASSO': 'tables/table_LASSO_operational.tex',
        'SVM': 'tables/table_SVM_operational.tex',
        'Neural Network': 'tables/table_NN_operational.tex'
    }
    path = file_map.get(model_key)
    if not path or not os.path.exists(path): return None
        
    with open(path, 'r') as f:
        content = f.read()
    
    try:
        data_match = re.search(r'\\midrule(.*?)\\bottomrule', content, re.DOTALL)
        if not data_match: return None
        
        parsed = {}
        for row in data_match.group(1).strip().split('\\\\\n'):
            if '&' not in row: continue
            parts = [p.strip() for p in row.split('&')]
            metric_name = parts[0].replace('\\textbf{', '').replace('}', '').strip()
            parsed[metric_name] = parts[1:]
        return parsed
    except: return None

# --- 3. Final Visualizations ---
def plot_overlapping_curves(y_true, all_probs):
    """Overlapping ROC/PR curves (Square, No Titles)."""
    colors = {'Random Forest': '#2E86C1', 'Neural Network': '#E74C3C', 'LASSO': '#28B463', 'SVM': '#F39C12'}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    for name, probs in all_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        ax1.plot(fpr, tpr, label=f'{name} ({auc(fpr, tpr):.3f})', color=colors[name], lw=1.5)
        
        p, r, _ = precision_recall_curve(y_true, probs)
        ax2.plot(r, p, label=f'{name} ({average_precision_score(y_true, probs):.3f})', color=colors[name], lw=1.5)

    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.2, lw=1)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    
    for ax in [ax1, ax2]:
        ax.set_aspect('equal')
        ax.legend(frameon=False, fontsize='small')
        sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig('figures/figure_comparison_performance_curves.svg', bbox_inches='tight')
    plt.close()

def plot_overlapping_dynamics(y_true, all_probs):
    """Overlapping Precision/Recall vs Threshold (No Titles)."""
    colors = {'Random Forest': '#2E86C1', 'Neural Network': '#E74C3C', 'LASSO': '#28B463', 'SVM': '#F39C12'}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    thresholds = np.linspace(0, 1, 200)

    for name, probs in all_probs.items():
        p = [precision_score(y_true, probs >= t, zero_division=0) for t in thresholds]
        r = [recall_score(y_true, probs >= t) for t in thresholds]
        ax1.plot(thresholds, p, label=name, color=colors[name], lw=1.5)
        ax2.plot(thresholds, r, label=name, color=colors[name], lw=1.5)

    ax1.set_xlabel('Decision Threshold')
    ax1.set_ylabel('Precision')
    ax2.set_xlabel('Decision Threshold')
    ax2.set_ylabel('Recall')
    
    for ax in [ax1, ax2]:
        ax.legend(frameon=False, fontsize='small')
        sns.despine(ax=ax)
        
    plt.tight_layout()
    plt.savefig('figures/figure_comparison_decision_dynamics.svg', bbox_inches='tight')
    plt.close()

# --- 4. Stakeholder Comparison Tables ---
def generate_stakeholder_tables():
    """Create comparison tables: Metrics as rows, Models as columns."""
    models = ['Random Forest', 'LASSO', 'SVM', 'Neural Network']
    harvested = {m: harvest_latex_table(m) for m in models}
    
    profile_names = ['Baseline (0.50)', 'Regulator (95% Rec)', 'Hedge Fund (80% Prec)']
    out_files = ['baseline', 'regulator', 'investor']
    metrics = ['Threshold', 'Recall', 'Precision', 'AUC-ROC', 'FPR', 'Average Precision (AP)']

    for i, profile_label in enumerate(profile_names):
        table_data = []
        for metric in metrics:
            row = [metric]
            for model in models:
                val = harvested[model][metric][i] if harvested[model] and metric in harvested[model] else "N/A"
                row.append(val)
            table_data.append(row)
            
        df_comp = pd.DataFrame(table_data, columns=['Metric'] + models).set_index('Metric')
        with open(f'tables/table_comparison_{out_files[i]}.tex', 'w') as f:
            f.write(df_comp.to_latex(bold_rows=True, column_format='lcccc'))
        print(f"Generated comparison table: {out_files[i]}")

if __name__ == "__main__":
    setup_style()
    probs = load_and_predict()
    plot_overlapping_curves(y_test, probs)
    plot_overlapping_dynamics(y_test, probs)
    generate_stakeholder_tables()
    print("\nFinal comparison complete. Visuals and harvested tables generated.")
