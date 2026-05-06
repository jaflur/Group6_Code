import os
import subprocess
import sys
import time

def run_script(script_name):
    """Executes a python script and returns success status."""
    print(f"\n[EXEC] Running {script_name}...")
    start = time.time()
    try:
        # Using sys.executable to ensure we use the same Python environment
        subprocess.run([sys.executable, script_name], check=True)
        print(f"[DONE] {script_name} completed in {time.time() - start:.2f}s")
        return True
    except subprocess.CalledProcessError:
        print(f"[FAIL] {script_name} failed. Halting pipeline.")
        return False

def main():
    # Sequence of modeling pipeline
    pipeline = [
        "preprocessing.py",
        "eda.py",
        "logistic_lasso_model.py",
        "random_forest_model.py",
        "svm_model.py",
        "neural_network_model.py",
        "model_comparison.py"
    ]

    # Change to script directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Ensure output directories exist
    os.makedirs('figures', exist_ok=True)
    os.makedirs('tables', exist_ok=True)

    print("=" * 60)
    print("TAIWANESE BANKRUPTCY PREDICTION: MASTER PIPELINE")
    print("=" * 60)

    total_start = time.time()
    for script in pipeline:
        if not run_script(script):
            sys.exit(1)

    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE: { (time.time() - total_start) / 60:.2f} minutes")
    print("All results available in /figures and /tables.")
    print("=" * 60)

if __name__ == "__main__":
    main()
