import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    train_py = root / "train.py"
    cmd = [sys.executable, str(train_py)] + sys.argv[1:]
    raise SystemExit(subprocess.call(cmd))
