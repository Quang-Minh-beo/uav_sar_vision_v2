"""
Verbatim teacher baseline modules (unmodified SHA-256 copies).
Ensures teacher_base is on sys.path so internal imports (e.g., ICP -> Kalman) resolve cleanly.
"""
import pathlib
import sys

_TEACHER_BASE_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TEACHER_BASE_DIR not in sys.path:
    sys.path.insert(0, _TEACHER_BASE_DIR)
