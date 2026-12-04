r"""Build a cleaned YOLO dataset under preprocessing/cleaned_dataset.

Run from the project folder:
    .\.venv\Scripts\python.exe .\preprocessing\prepare_dataset.py
"""

from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent.parent
runpy.run_path(str(ROOT / "Untitled-2.py"), run_name="__main__")
