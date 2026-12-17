"""
Загрузка итоговой модели и прогноз.

Используется и при обработке порций, и в сервисе, чтобы везде была
одна и та же модель с одним и тем же порогом.
"""

import json

import joblib

from src.features.build import CAT_COLS, NUM_COLS, ROOT, load_params


def load_model(params=None):
    """Возвращает модель и её описание из model_v1.json."""
    if params is None:
        params = load_params()
    model = joblib.load(ROOT / params["serving"]["model"])
    with open(ROOT / params["serving"]["model_info"], encoding="utf-8") as f:
        info = json.load(f)
    return model, info


def predict_proba(model, table):
    """Вероятность отмены для каждой брони таблицы признаков."""
    return model.predict_proba(table[NUM_COLS + CAT_COLS])[:, 1]


def risk_level(p, threshold, medium):
    """Категория риска по вероятности отмены."""
    if p >= threshold:
        return "высокий"
    if p >= medium:
        return "средний"
    return "низкий"
