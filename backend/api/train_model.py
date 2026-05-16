# backend/api/train_model.py

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_artifacts import ACTIVE_MODEL_DIR, run_training_pipeline

if __name__ == '__main__':
    os.makedirs(ACTIVE_MODEL_DIR, exist_ok=True)
    run_training_pipeline()
