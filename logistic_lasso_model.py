import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from preprocessing import X_train_processed, X_test_processed, y_train, y_test
from performance_plots import (
    plot_performance_tiers, generate_latex_table, 
    setup_style, calculate_and_plot_shap, export_model_parameters, plot_confusion_matrix
)

def tune_and_finalize_lasso():
    print("Starting LASSO ($L_1$) Optimization (10-fold CV)...")
    
    lasso_search = LogisticRegression(
        solver='liblinear',
        l1_ratio=1,
        class_weight='balanced',
        random_state=23,
        max_iter=200
    )

    param_grid = {
        'C': np.logspace(-2, 2, 10)
    }

    grid_search = GridSearchCV(
        estimator=lasso_search,
        param_grid=param_grid,
        cv=10,
        scoring='average_precision',
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(X_train_processed, y_train)

    best_params = grid_search.best_params_
    print(f"\nBest Regularization (C): {best_params['C']:.4f}")

    # Final Model Refit
    final_lasso = LogisticRegression(
        solver='liblinear',
        l1_ratio=1,
        class_weight='balanced',
        random_state=23,
        max_iter=5000, 
        **best_params
    )
    final_lasso.fit(X_train_processed, y_train)

    joblib.dump(final_lasso, 'lasso_best_model.joblib')
    return final_lasso

def plot_lasso_path(best_C):
    print("Generating LASSO coefficient path plot...")
    setup_style()
    
    # Range of C values for path
    c_values = np.logspace(-4, 2, 20)
    coefs = []
    
    for c in c_values:
        model = LogisticRegression(
            solver='liblinear',
            l1_ratio=1,
            C=c, 
            class_weight='balanced', 
            random_state=23,
            max_iter=1000
        )
        model.fit(X_train_processed, y_train)
        coefs.append(model.coef_.ravel())
    
    coefs = np.array(coefs)
    
    # Identify top 20 features at the weakest regularization (last index)
    last_coefs = np.abs(coefs[-1, :])
    top_indices = np.argsort(last_coefs)[-20:]
    top_features = X_train_processed.columns[top_indices]
    
    # Plotting
    plt.figure(figsize=(10, 6))
    colors = sns.color_palette("husl", 20)
    
    for i, idx in enumerate(top_indices):
        plt.plot(c_values, coefs[:, idx], label=top_features[i], color=colors[i], lw=2)
    
    # Mark the Best C from GridSearchCV
    plt.axvline(x=best_C, color='black', linestyle='--', alpha=0.6, label=f'Best C ({best_C:.2f})')
    
    plt.xscale('log')
    plt.xlabel('Inverse Regularization Strength (C)')
    plt.ylabel('Coefficient Magnitude')
    plt.title('LASSO Path: Top 20 Features', fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
    plt.grid(True, which="both", ls="-", alpha=0.1)
    
    plt.tight_layout()
    plt.savefig('figures/figure_LASSO_path.svg', bbox_inches='tight')
    plt.close()

def generate_lasso_coefficient_table(model):
    import pandas as pd
    print("Generating LASSO coefficient table...")
    coef = model.coef_.ravel()
    feature_names = X_train_processed.columns

    lasso_results = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coef,
        "Odds_Ratio": np.exp(coef)
    })

    # Sort by absolute coefficient magnitude (importance)
    lasso_results = lasso_results.loc[
        lasso_results["Coefficient"].abs().sort_values(ascending=False).index]

    retained_vars = lasso_results[lasso_results["Coefficient"] != 0]
    print(f"{len(retained_vars)} out of {len(lasso_results)} variables retained by LASSO.")

    # Export to LaTeX
    os.makedirs('tables', exist_ok=True)
    with open('tables/table_LASSO_coefficients.tex', 'w') as f:
        f.write(lasso_results.to_latex(
            index=False,
            bold_rows=True,
            column_format='lcc',
            float_format="%.3f",
            caption="LASSO Coefficients and Odds Ratios",
            label="tab:lasso_coefficients"
        ))

def evaluate_and_report_lasso(model):
    print("\nStarting centralized evaluation for LASSO...")
    
    y_probs = model.predict_proba(X_test_processed)[:, 1]
    best_C = model.get_params()['C']
    
    # 1. Performance Tiers
    plot_performance_tiers(y_test, y_probs, 'LASSO')
    plot_confusion_matrix(y_test, y_probs, 'LASSO')
    
    # 2. LaTeX Tables
    generate_latex_table(y_test, y_probs, 'LASSO')
    generate_lasso_coefficient_table(model)
    
    # 3. LASSO Path
    plot_lasso_path(best_C)
    
    # 4. SHAP Values
    calculate_and_plot_shap(model, X_train_processed, y_train, X_test_processed, y_test, 'LASSO')

if __name__ == "__main__":
    if not os.path.exists('lasso_best_model.joblib'):
        best_lasso = tune_and_finalize_lasso()
    else:
        best_lasso = joblib.load('lasso_best_model.joblib')
        
    # Export specifications uniformly
    export_model_parameters('LASSO', best_lasso.get_params())
        
    evaluate_and_report_lasso(best_lasso)
