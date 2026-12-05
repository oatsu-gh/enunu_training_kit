import sys
from pathlib import Path

# preprocess_data.py と stage0 を import できるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
