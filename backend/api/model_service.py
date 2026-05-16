import os
import pickle
import json
import threading
from typing import Dict, Any
import pandas as pd

MODEL_PATH = os.getenv('MODEL_PATH', 'model.pkl')
META_PATH = os.getenv('META_PATH', 'model_meta.json')


class ModelService:
    def __init__(self):
        self._model = None
        self._threshold = 0.5
        self._meta: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self.load()

    def load(self):
        with self._lock:
            if os.path.exists(MODEL_PATH):
                try:
                    with open(MODEL_PATH, 'rb') as f:
                        self._model = pickle.load(f)
                except Exception as e:
                    print(f"Error loading model: {e}")
                    self._model = None

            if os.path.exists(META_PATH):
                try:
                    with open(META_PATH, 'r') as f:
                        self._meta = json.load(f)
                        self._threshold = self._meta.get('threshold', 0.5)
                except Exception as e:
                    print(f"Error loading meta: {e}")
                    self._meta = {}

    def reload(self):
        self.load()

    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    def get_threshold(self) -> float:
        with self._lock:
            return self._threshold

    def get_meta(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._meta)

    def predict_proba(self, df: pd.DataFrame) -> float:
        with self._lock:
            if self._model is None:
                raise RuntimeError("Model not loaded")
            return float(self._model.predict_proba(df)[0, 1])


_model_service = None


def get_model_service() -> ModelService:
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    return _model_service
