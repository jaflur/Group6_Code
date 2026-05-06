import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
# Importing the split and properly formatted dataset from preprocessing.py
from preprocessing import X_train_rf, X_test_rf, y_train, y_test
from performance_plots import (
    plot_performance_tiers, generate_latex_table, setup_style, 
    calculate_and_plot_shap, export_model_parameters, plot_confusion_matrix
)

def tune_and_finalize_rf():
    # Hyperparameter Search
    rf_search = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=23,
    )

    param_grid = {
        'max_features': [None, 0.8, 0.6, 0.4, 0.2, 'sqrt', 'log2'],
        'max_depth': [None, 5, 10, 15, 20, 30, 40, 50]
    }

    print("Starting Grid Search with 100 trees (10-fold CV)...")
    grid_search = GridSearchCV(
        estimator=rf_search,
        param_grid=param_grid,
        cv=10,
        scoring='average_precision',
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(X_train_rf, y_train)

    best_params = grid_search.best_params_
    print(f"\nBest structural parameters: {best_params}")

    print("\nRefitting best model on full training set with 500 trees...")
    final_rf = RandomForestClassifier(
        n_estimators=500,
        class_weight='balanced',
        random_state=23,
        n_jobs=-1,
        **best_params
    )
    final_rf.fit(X_train_rf, y_train)

    # Save the finalized model
    joblib.dump(final_rf, 'rf_best_model.joblib')
    return final_rf

def evaluate_and_report(model):
    print("\nStarting evaluation and generating report artifacts...")
    
    y_probs = model.predict_proba(X_test_rf)[:, 1]
    
    # 1. Performance Tiers
    plot_performance_tiers(y_test, y_probs, 'Forest')
    plot_confusion_matrix(y_test, y_probs, 'Forest')
    
    # 2. LaTeX Tables
    generate_latex_table(y_test, y_probs, 'Forest')

    # 3. SHAP Values
    calculate_and_plot_shap(model, X_train_rf, y_train, X_test_rf, y_test, 'Forest')

if __name__ == "__main__":
    setup_style()

    # Execute tuning or load existing best model
    if not os.path.exists('rf_best_model.joblib'):
        best_rf = tune_and_finalize_rf()
    else:
        print("Loading existing Random Forest best model...")
        best_rf = joblib.load('rf_best_model.joblib')

    # Export specifications uniformly
    export_model_parameters('Random_Forest', best_rf.get_params())

    evaluate_and_report(best_rf)
