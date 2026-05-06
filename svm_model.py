import joblib
import os
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
# Importing processed data (scaled and log-transformed)
from preprocessing import X_train_processed, X_test_processed, y_train, y_test
from performance_plots import (
    plot_performance_tiers, generate_latex_table, 
    setup_style, calculate_and_plot_shap, export_model_parameters, plot_confusion_matrix
)

def tune_and_finalize_svm():
    print("Starting SVM Optimization (Linear, RBF, Poly) (10-fold CV)...")
    
    # SVC with balanced weights and probability for AP scoring
    svm_search = SVC(
        class_weight='balanced',
        probability=True,
        random_state=23,
        max_iter=50000
    )

    # Broad hyperparameter grid but with C capped for generalization
    param_grid = [
        {'C': [0.0001, 0.001, 0.01, 0.1, 1, 10], 'kernel': ['linear', 'rbf']},
        {'C': [0.0001, 0.001, 0.01, 0.1, 1, 10], 'kernel': ['poly'], 'degree': [2, 3]}
    ]

    grid_search = GridSearchCV(
        estimator=svm_search,
        param_grid=param_grid,
        cv=10,
        scoring='average_precision', # Standardized AP/PR-AUC
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(X_train_processed, y_train)

    best_params = grid_search.best_params_
    print(f"\nBest SVM Configuration: {best_params}")

    # Final Model Refit on entire training set
    final_svm = SVC(
        class_weight='balanced',
        probability=True,
        random_state=23,
        max_iter=50000, 
        **best_params
    )
    final_svm.fit(X_train_processed, y_train)

    joblib.dump(final_svm, 'svm_best_model.joblib')
    return final_svm

def evaluate_and_report_svm(model):
    print("\nStarting centralized evaluation for SVM...")
    
    # Calculate probabilities for the positive class (Bankruptcy)
    y_probs = model.predict_proba(X_test_processed)[:, 1]
    
    # 1. Performance Tiers (ROC/PR, Separation, Boundaries)
    plot_performance_tiers(y_test, y_probs, 'SVM')
    plot_confusion_matrix(y_test, y_probs, 'SVM')
    
    # 2. LaTeX Tables (Operational thresholds)
    generate_latex_table(y_test, y_probs, 'SVM')
    
    # 3. SHAP Values (Interpretability)
    calculate_and_plot_shap(model, X_train_processed, y_train, X_test_processed, y_test, 'SVM')

if __name__ == "__main__":
    setup_style()
    
    # Execute tuning or load existing best model
    if not os.path.exists('svm_best_model.joblib'):
        best_svm = tune_and_finalize_svm()
    else:
        print("Loading existing SVM best model...")
        best_svm = joblib.load('svm_best_model.joblib')
        
    # Export specifications uniformly
    export_model_parameters('SVM', best_svm.get_params())
        
    evaluate_and_report_svm(best_svm)
