import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import shap
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, confusion_matrix, 
    precision_score, recall_score, average_precision_score
)

def export_model_parameters(model_name, params_dict):
    """
    Saves or updates model specifications in a centralized JSON file.
    """
    path = 'tables/model_specifications.json'
    os.makedirs('tables', exist_ok=True)
    
    # Load existing if available
    if os.path.exists(path):
        with open(path, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    else:
        data = {}
        
    # Standardize dictionary for JSON
    serializable_params = {}
    for k, v in params_dict.items():
        if isinstance(v, (np.float32, np.float64, np.int32, np.int64)):
            serializable_params[k] = float(v) if 'float' in str(type(v)) else int(v)
        elif isinstance(v, (list, tuple, dict, str, int, float, bool, type(None))):
            serializable_params[k] = v
        else:
            serializable_params[k] = str(v)
            
    data[model_name] = serializable_params
    
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Exported {model_name} specifications to {path}")

# Style Configuration
def setup_style():
    sns.set_theme(style="white")
    plt.rcParams.update({
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.edgecolor': 'black',
        'axes.linewidth': 1.2,
        'figure.dpi': 100
    })
    
    colors = {
        'healthy': '#4C72B0',
        'bankrupt': '#C44E52',
        'accent': '#55A868',
        'extra': '#8172B3'
    }
    return colors

def get_operational_thresholds(y_true, y_probs):
    precision, recall, thresholds_pr = precision_recall_curve(y_true, y_probs)
    
    p_aligned = precision[:-1]
    r_aligned = recall[:-1]
    
    t_base = 0.50
    t_reg = thresholds_pr[r_aligned >= 0.95][-1] if np.any(r_aligned >= 0.95) else thresholds_pr[0]
    t_hedge = thresholds_pr[np.where(p_aligned >= 0.80)[0][0]] if np.any(p_aligned >= 0.80) else thresholds_pr[-1]
    
    return {
        'Baseline (0.50)': t_base,
        'Regulator (95% Rec)': t_reg,
        'Hedge Fund (80% Prec)': t_hedge
    }

def plot_performance_tiers(y_true, y_probs, model_label):
    colors = setup_style()
    
    # Tier 1: Global Discriminative Power
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    for ax in [ax1, ax2]:
        ax.set_aspect('equal')
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

    ax1.plot(fpr, tpr, color=colors['extra'], lw=2, label=f'ROC (AUC={auc(fpr, tpr):.3f})')
    ax1.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.legend(loc='lower right', frameon=False)

    ax2.plot(recall, precision, color=colors['accent'], lw=2, label=f'AP={average_precision_score(y_true, y_probs):.3f}')
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.legend(loc='lower left', frameon=False)
    plt.tight_layout()
    plt.savefig(f'figures/figure_{model_label}_tier1_global.svg')
    plt.close()

    # Tier 2: Class Separation
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.hist(y_probs[y_true == 0], bins=40, alpha=0.4, color=colors['healthy'], label='Healthy', log=True)
    ax1.hist(y_probs[y_true == 1], bins=40, alpha=0.4, color=colors['bankrupt'], label='Bankrupt', log=True)
    ax1.set_xlabel('Predicted Probability')
    ax1.set_ylabel('Frequency (Log Scale)')
    ax1.set_xlim([0, 1])
    ax1.legend(frameon=False)

    sns.kdeplot(y_probs[y_true == 0], fill=True, color=colors['healthy'], alpha=0.4, label='Healthy', ax=ax2, clip=(0, 1))
    sns.kdeplot(y_probs[y_true == 1], fill=True, color=colors['bankrupt'], alpha=0.4, label='Bankrupt', ax=ax2, clip=(0, 1))
    ax2.set_xlabel('Predicted Probability')
    ax2.set_ylabel('Density')
    ax2.set_xlim([0, 1])
    ax2.legend(frameon=False)
    sns.despine(ax=ax1); sns.despine(ax=ax2)
    plt.tight_layout()
    plt.savefig(f'figures/figure_{model_label}_tier2_separation.svg')
    plt.close()

    # Tier 3: Operational Boundaries
    plt.figure(figsize=(8, 5))
    grid_ts = np.linspace(0, 1, 500)
    grid_p = [precision_score(y_true, y_probs >= t, zero_division=0) for t in grid_ts]
    grid_r = [recall_score(y_true, y_probs >= t) for t in grid_ts]
    
    plt.plot(grid_ts, grid_p, color=colors['extra'], lw=2, label='Precision')
    plt.plot(grid_ts, grid_r, color=colors['accent'], lw=2, label='Recall')
    plt.xlabel('Decision Threshold')
    plt.ylabel('')
    plt.legend(frameon=False)
    plt.xlim([0, 1])
    plt.ylim([-0.05, 1.05])
    sns.despine()
    plt.tight_layout()
    plt.savefig(f'figures/figure_{model_label}_tier3_boundaries.svg')
    plt.close()

def plot_confusion_matrix(y_true, y_probs, model_label):
    """
    Generates a confusion matrix plot styled after the provided example.
    """
    from sklearn.metrics import accuracy_score
    colors = setup_style()
    
    y_pred = (y_probs >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    n = len(y_true)
    
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Healthy', 'Bankrupt'],
                yticklabels=['Healthy', 'Bankrupt'],
                linewidths=1.5, linecolor='black',
                annot_kws={"size": 14})
    
    # Ensure text readability: white for dark cells, black for light cells
    # Since we use 'Blues', high values are dark.
    thresh = cm.max() / 2.
    for text in ax.texts:
        val = int(text.get_text())
        text.set_color("white" if val > thresh else "black")
    
    plt.title(f'Test Set Performance (accuracy={acc:.2f}, n={n})', pad=20, fontsize=12)
    plt.ylabel('True label', fontsize=11)
    plt.xlabel('Predicted label', fontsize=11)
    
    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig(f'figures/figure_{model_label}_confusion_matrix.svg')
    plt.close()
    print(f"Confusion matrix generated for {model_label}.")

def generate_latex_table(y_true, y_probs, model_label):
    os.makedirs('tables', exist_ok=True)
    profiles = get_operational_thresholds(y_true, y_probs)
    
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_probs)
    auc_roc = auc(fpr_curve, tpr_curve)
    ap_score = average_precision_score(y_true, y_probs)

    results = []
    for name, t in profiles.items():
        y_t = (y_probs >= t).astype(int)
        cm = confusion_matrix(y_true, y_t)
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = cm[0,0] if y_true.iloc[0] == 0 else 0
            fp = 0
            fn = 0
            tp = cm[0,0] if y_true.iloc[0] == 1 else 0
            
        results.append({
            'Profile': name,
            'Threshold': f"{t:.3f}",
            'Recall': f"{recall_score(y_true, y_t):.3f}",
            'Precision': f"{precision_score(y_true, y_t, zero_division=0):.3f}",
            'AUC-ROC': f"{auc_roc:.3f}",
            'FPR': f"{(fp / (fp + tn)) if (fp + tn) > 0 else 0.0:.3f}",
            'Average Precision (AP)': f"{ap_score:.3f}"
        })
    
    df_metrics = pd.DataFrame(results).set_index('Profile').T
    with open(f'tables/table_{model_label}_operational.tex', 'w') as f:
        f.write(df_metrics.to_latex(bold_rows=True, column_format='lcccc'))
    
    return df_metrics

def _get_positive_shap_values(shap_values):
    """
    Safely extract SHAP values for the positive class (bankruptcy).
    """
    if isinstance(shap_values, list):
        return shap_values[1] if len(shap_values) == 2 else shap_values[0]
    
    if hasattr(shap_values, "values"):
        shap_values = shap_values.values
        
    if isinstance(shap_values, np.ndarray):
        if len(shap_values.shape) == 3:
            idx = 1 if shap_values.shape[2] > 1 else 0
            return shap_values[:, :, idx]
        if len(shap_values.shape) == 2:
            return shap_values
            
    return shap_values

def plot_shap_comprehensive(shap_values, X, model_label):
    """
    Combines magnitude and directionality into a single figure.
    - Left: Bar chart of mean absolute SHAP (Magnitude)
    - Right: Beeswarm plot (Directionality)
    """
    colors = setup_style()
    shap_v = _get_positive_shap_values(shap_values)
    mean_abs_shap = np.abs(shap_v).mean(axis=0)
    indices = np.argsort(mean_abs_shap)[-8:]
    
    top_features = X.columns[indices].tolist()
    top_shap_values = shap_v[:, indices]
    top_X = X.iloc[:, indices]

    fig = plt.figure(figsize=(16, 8))
    from matplotlib import gridspec
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.5], wspace=0.1)
    
    # Subplot 1: Magnitude
    ax0 = plt.subplot(gs[0])
    ax0.barh(range(8), mean_abs_shap[indices], color=colors['accent'], alpha=0.8)
    ax0.set_yticks(range(8))
    ax0.set_yticklabels(top_features)
    ax0.set_xlabel('Mean Absolute SHAP Value')
    ax0.set_title('Overall Importance', fontweight='bold', pad=20)
    sns.despine(ax=ax0)

    # Subplot 2: Directionality
    ax1 = plt.subplot(gs[1])
    plt.sca(ax1)
    shap.summary_plot(top_shap_values, top_X, max_display=8, show=False, plot_type='dot', color_bar=True)
    
    x_min = np.percentile(top_shap_values, 1)
    x_max = np.percentile(top_shap_values, 99)
    padding = 0.1 * (x_max - x_min) if x_max != x_min else 0.1
    ax1.set_xlim(x_min - padding, x_max + padding)
    
    ax1.set_yticklabels([])
    ax1.set_ylabel('')
    ax1.set_xlabel('SHAP Value')
    ax1.set_title('Impact on Bankruptcy Risk', fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(f'figures/figure_{model_label}_shap_comprehensive.svg', bbox_inches='tight')
    plt.close()

def calculate_and_plot_shap(model, X_train, y_train, X_test, y_test, model_label):
    """
    SHAP calculation logic.
    """
    print(f"\nCalculating SHAP values for {model_label}...")
    np.random.seed(23)
    
    y_tr_arr = y_train.values if hasattr(y_train, 'values') else np.array(y_train)
    idx_h_tr = np.where(y_tr_arr == 0)[0]
    idx_b_tr = np.where(y_tr_arr == 1)[0]
    
    num_b_tr = len(idx_b_tr)
    num_h_tr = min(2 * num_b_tr, len(idx_h_tr))
    
    bg_idx = np.concatenate([
        np.random.choice(idx_h_tr, num_h_tr, replace=False),
        idx_b_tr
    ])
    X_bg = X_train.iloc[bg_idx]

    y_ts_arr = y_test.values if hasattr(y_test, 'values') else np.array(y_test)
    idx_h_ts = np.where(y_ts_arr == 0)[0]
    idx_b_ts = np.where(y_ts_arr == 1)[0]
    
    num_b_ts = len(idx_b_ts)
    num_h_ts = min(2 * num_b_ts, len(idx_h_ts))
    
    exp_idx = np.concatenate([
        np.random.choice(idx_h_ts, num_h_ts, replace=False),
        idx_b_ts
    ])
    X_exp = X_test.iloc[exp_idx]
    
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    import torch.nn as nn
    import torch
    
    if isinstance(model, RandomForestClassifier):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_exp)
    elif isinstance(model, LogisticRegression) or (isinstance(model, SVC) and model.kernel == 'linear'):
        explainer = shap.LinearExplainer(model, X_bg)
        shap_values = explainer.shap_values(X_exp)
    elif isinstance(model, nn.Module):
        device = next(model.parameters()).device
        bg_tensor = torch.tensor(X_bg.values, dtype=torch.float32).to(device)
        exp_tensor = torch.tensor(X_exp.values, dtype=torch.float32).to(device)
        explainer = shap.DeepExplainer(model, bg_tensor)
        shap_values = explainer.shap_values(exp_tensor)
    else:
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X_bg, 50))
        shap_values = explainer.shap_values(X_exp)
        
    plot_shap_comprehensive(shap_values, X_exp, model_label)
    print(f"SHAP reports generated for {model_label}.")
