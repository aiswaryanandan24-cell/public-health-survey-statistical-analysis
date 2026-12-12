"""
run_all.py — run the full HINTS 6 analysis pipeline end to end.
Usage (from this folder):   python run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = ["01_data_prep.py", "02_descriptives.py", "03_bivariate.py", "04_regression.py",
           "05_interactions.py", "06_sensitivity.py", "07_app_vs_website.py", "08_build_report.py", "09_crosscheck_R_version.py"]
here = Path(__file__).resolve().parent / "scripts"

for s in SCRIPTS:
    t = time.time()
    print(f"\n=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, s], cwd=here)
    if r.returncode != 0:
        sys.exit(f"Stopped: {s} failed")
    print(f"--- done in {time.time() - t:.1f}s")
print("\nAll steps finished. See RESULTS.md and the outputs/ folder.")
