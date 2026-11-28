"""Root launcher for the Coin Runs web simulator."""
import sys
from pathlib import Path

pkg_dir = Path(__file__).resolve().parent / "coin_runs"
sys.path.insert(0, str(pkg_dir))

from server import main

if __name__ == "__main__":
    main()
