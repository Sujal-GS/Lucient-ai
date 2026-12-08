"""Backend test runner for Lucent."""
import os
import sys
from pathlib import Path
import pytest

BACKEND_DIR = Path(__file__).resolve().parent / "Lucent-main [backend]" / "Lucent-main" / "backend"
os.chdir(str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR))

if __name__ == "__main__":
    args = sys.argv[1:] or ["tests", "-n", "0", "-v"]
    print(f"Running pytest in {BACKEND_DIR} with args: {args}")
    code = pytest.main(args)
    sys.exit(code)
