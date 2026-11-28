"""Convenience root wrapper to run coin_runs from the project directory."""
import sys
from pathlib import Path

# Add coin_runs directory to python path
pkg_dir = Path(__file__).resolve().parent / "coin_runs"
sys.path.insert(0, str(pkg_dir))

from run_all import main

if __name__ == "__main__":
    main()
