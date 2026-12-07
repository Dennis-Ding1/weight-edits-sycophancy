import os
from pathlib import Path

# Make the configs resolve relative to this checkout when tests run without sourcing paths.sh.
os.environ.setdefault("HCI_ROOT", str(Path(__file__).resolve().parents[1]))
