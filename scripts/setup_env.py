#!/usr/bin/env python3
"""Create the project venv at ./.venv and install the toolkit requirements."""
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"


def main():
    if not (ROOT / "toolkit" / "requirements.txt").exists():
        sys.exit("toolkit/ is empty: run `git submodule update --init` first")
    if not VENV.exists():
        venv.create(VENV, with_pip=True)
    py = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
    subprocess.run([py, "-m", "pip", "install", "-q", "-r", ROOT / "toolkit/requirements.txt",
                    "-r", ROOT / "requirements.txt"], check=True)
    if sys.platform == "win32":
        site = subprocess.run([py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              check=True, capture_output=True, text=True).stdout.strip()
        (Path(site) / "dslab_windows_compat.pth").write_text(str(ROOT / "compat" / "windows") + "\n")
        print("Windows: installed fcntl shim from compat/windows")
    subprocess.run([py, "-m", "pip", "check"], check=True)
    print(f"Done. Python: {py}")


if __name__ == "__main__":
    main()
