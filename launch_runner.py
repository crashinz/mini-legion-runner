"""Bootstrap the Windows source checkout in its own virtual environment."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".runner-env"
PYTHON = ENV / "Scripts" / "python.exe"
LOCK = ROOT / "requirements-runner.txt"


def main():
    if not (3, 12) <= sys.version_info[:2] <= (3, 14) or struct.calcsize("P") != 8:
        sys.exit("Install 64-bit Python 3.12, 3.13 or 3.14 with Tcl/Tk, then reopen Start.cmd.")
    try:
        import tkinter
    except ImportError:
        sys.exit("Python needs Tcl/Tk. Enable it in the Python installer and retry.")
    os.chdir(ROOT)
    marker = ENV / "runner-dependencies.txt"
    digest = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    if not PYTHON.exists():
        print("Creating the local Python environment...", flush=True)
        venv.create(ENV, with_pip=True)
    if not marker.exists() or marker.read_text() != digest:
        print("First launch: installing the runner libraries in .runner-env.", flush=True)
        subprocess.run([str(PYTHON), "-m", "pip", "install", "--only-binary=:all:",
                        "--disable-pip-version-check", "-r", LOCK.name], check=True)
        subprocess.run([str(PYTHON), "app.py", "--self-test"], check=True)
        marker.write_text(digest)
    args = sys.argv[1:]
    if args not in ([], ["--self-test"], ["--smoke-test"]):
        sys.exit("Use Start.cmd, Start.cmd --self-test or Start.cmd --smoke-test.")
    return subprocess.call([str(PYTHON), "app.py", *args])


if __name__ == "__main__":
    sys.exit(main())
