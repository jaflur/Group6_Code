import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
import os

# Set plotting style to match the rest of the project
def setup_eda_style():
    sns.set_theme(style="white")
    plt.rcParams.update({
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.edgecolor': 'black',
        'axes.linewidth': 1.2,
        'figure.dpi': 100
    })

def run_eda():
    print("Running Exploratory Data Analysis (EDA)...")
    setup_eda_style()
    
    # Create directories if they don't exist
    os.makedirs('figures', exist_ok=True)
    os.makedirs('tables', exist_ok=True)

    # 1. Load Data (assuming preprocessing.py has already run and cached the CSV)
    csv_path = "taiwanese_bankruptcy.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Running preprocessing.py first...")
        import subprocess
        import sys
        subprocess.run([sys.executable, "preprocessing.py"], check=True)
    
    df = pd.read_csv(csv_path)
    y = df["Bankrupt?"]
    X = df.drop(columns=["Bankrupt?"])

    # =====================================================
    # SECTION 1 — Correlation Structure
    # =====================================================
    print("Generating correlation matrix...")
    corr_matrix = X.corr().abs()
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    top_corr_pairs = upper_triangle.stack().sort_values(ascending=False).head(5)
    top_corr_vars = list(set([var for pair in top_corr_pairs.index for var in pair]))
    corr_subset = corr_matrix.loc[top_corr_vars, top_corr_vars]

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_subset, annot=True, cmap="coolwarm", center=0, fmt=".2f", linewidths=0.5)
    plt.title("Correlation matrix: Top 10 most correlated financial ratios")
    plt.tight_layout()
    plt.savefig("figures/figure_eda_correlation_matrix.svg", format="svg", bbox_inches="tight")
    plt.close()

    # =====================================================
    # SECTION 2 — Skewness Analysis & Distributions
    # =====================================================
    print("Analyzing skewness and generating distribution plots...")
    skewness = X.skew().sort_values(ascending=False)
    top_features = skewness.head(4).index
    
    fig, axes = plt.subplots(len(top_features), 1, figsize=(8, 4 * len(top_features)))
    if len(top_features) == 1: axes = [axes]

    for i, feature in enumerate(top_features):
        sns.histplot(X[feature], kde=True, stat="density", bins=100, ax=axes[i], color="steelblue", edgecolor=None)
        axes[i].set_title(f"Distribution of {feature}")
        axes[i].set_xlabel(feature)
        axes[i].set_ylabel("Density")
    
    plt.tight_layout()
    plt.savefig("figures/figure_eda_skewness_distributions.svg", format="svg", bbox_inches="tight")
    plt.close()

    # =====================================================
    # SECTION 3 — VIF Analysis (Console Output Summary)
    # =====================================================
    print("Computing VIF summary...")
    def compute_vif(df_vif):
        v_df = pd.DataFrame()
        v_df["feature"] = df_vif.columns
        v_df["VIF"] = [variance_inflation_factor(df_vif.values, i) for i in range(df_vif.shape[1])]
        return v_df

    vif_res = compute_vif(X)
    print("\n===== VIF SUMMARY (Exploratory) =====")
    print(vif_res.sort_values("VIF", ascending=False).head(15))

    # =====================================================
    # SECTION 4 — Global Descriptive Statistics
    # =====================================================
    print("Generating global descriptive statistics table...")
    desc_vars = [
        ' Persistent EPS in the Last Four Seasons',
        ' Net worth/Assets',
        ' Current Liability to Assets',
        ' Net Income to Total Assets',
        ' Total debt/Total net worth',
        ' Retained Earnings to Total Assets'
    ]
    desc_vars = [v for v in desc_vars if v in X.columns]
    
    desc_table = (
        X[desc_vars]
        .describe(percentiles=[0.01, 0.5, 0.99])
        .loc[['mean', '50%', 'std', 'min', '1%', '99%', 'max']]
        .T
    )
    desc_table = desc_table.rename(columns={'50%': 'median'})
    
    # Export to LaTeX with standardized formatting (3 digits)
    with open('tables/table_eda_global_desc_key_predictors.tex', 'w') as f:
        f.write(desc_table.to_latex(
            bold_rows=True, 
            column_format='lccccccc',
            float_format="%.3f",
            caption="Global descriptive statistics of selected financial ratios",
            label="tab:global_desc_key_predictors"
        ))
    
    print("EDA assets generated successfully.")

if __name__ == "__main__":
    run_eda()
