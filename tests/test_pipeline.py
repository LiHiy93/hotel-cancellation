"""
Тесты пайплайна данных и модели.

Нужны данные после dvc repro и модель models/model_v1.joblib.
Запуск из корня репозитория:  python -m pytest tests/test_pipeline.py
"""

import hashlib
import json
import time

import numpy as np
import pandas as pd
import pytest

from src.features.build import (CAT_COLS, LABELS, NUM_COLS, ROOT,
                                add_features, check, clean, load_params,
                                prepare)
from src.models.predict import load_model, predict_proba, risk_level
from src.monitoring.batches import batch_period

params = load_params()
BATCH = ROOT / "data/incoming/batch_01.csv"
PERIOD = batch_period(1, params)


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(BATCH)


@pytest.fixture(scope="module")
def model():
    model, _ = load_model(params)
    return model


def test_clean_batch_passes(raw):
    valid, report = check(raw, params["features"], PERIOD)
    assert report["ok"]
    table, report = prepare(BATCH, PERIOD)
    assert len(table) == report["rows_out"]
    # меток в таблице признаков порции быть не должно
    for col in LABELS:
        assert col not in table.columns


def test_missing_column_blocks(raw):
    df = raw.drop(columns="adr")
    valid, report = check(df, params["features"], PERIOD)
    assert not report["ok"]
    assert report["blocking"][0].startswith("Q-02")


def test_duplicate_key_blocks(raw):
    df = pd.concat([raw, raw.head(1)])
    valid, report = check(df, params["features"], PERIOD)
    assert not report["ok"]
    assert report["blocking"][0].startswith("Q-01")


def test_invalid_records_excluded(raw):
    valid, _ = check(raw, params["features"], PERIOD)
    df = raw[valid].head(200).reset_index(drop=True)
    df.loc[0, "adr"] = 5400                       # Q-04
    df.loc[1, "stays_in_weekend_nights"] = 0      # Q-06: ноль ночей
    df.loc[1, "stays_in_week_nights"] = 0
    df.loc[2, "arrival_date_year"] = 2015         # Q-03: не тот период
    df.loc[3, "hotel"] = "Hostel"                 # Q-07
    valid, report = check(df, params["features"], PERIOD)
    assert report["ok"]
    assert list(valid[:4]) == [False, False, False, False]
    assert valid[4:].all()
    for code in ["Q-03", "Q-04", "Q-06", "Q-07"]:
        assert report["excluded"][code] == 1


def test_broken_file_blocks(raw):
    # портим 10 % записей, допустимо не больше 5 %
    df = raw.copy()
    broken = df.sample(frac=0.1, random_state=1).index
    df.loc[broken, "adr"] = -1
    valid, report = check(df, params["features"], PERIOD)
    assert not report["ok"]
    assert report["blocking"][0].startswith("Q-09")


def test_features_reproducible(tmp_path):
    sums = []
    for i in range(2):
        table, _ = prepare(BATCH, PERIOD)
        path = tmp_path / f"features_{i}.csv"
        table.to_csv(path, index=False, lineterminator="\n")
        sums.append(hashlib.md5(path.read_bytes()).hexdigest())
    assert sums[0] == sums[1]


def test_no_leakage_features():
    leak = ["reservation_status", "reservation_status_date",
            "assigned_room_type", "required_car_parking_spaces",
            "booking_changes", "country", "agent", "company",
            "arrival_date_year", "arrival_date_week_number", "is_canceled"]
    for col in leak:
        assert col not in NUM_COLS + CAT_COLS


def test_model_predicts_probabilities(model):
    table, _ = prepare(BATCH, PERIOD)
    p1 = predict_proba(model, table)
    p2 = predict_proba(model, table)
    assert p1.min() >= 0 and p1.max() <= 1
    # деревья считаются в несколько потоков, поэтому сравниваем с допуском
    assert np.allclose(p1, p2, rtol=0, atol=1e-12)


def test_unknown_categories(raw, model):
    df = add_features(clean(raw.head(20)))
    df["reserved_room_type"] = "Z"        # такого типа номера не было
    p = predict_proba(model, df)
    assert len(p) == 20
    assert np.isfinite(p).all()


def test_threshold_saved():
    with open(ROOT / "models/model_v1.json", encoding="utf-8") as f:
        info = json.load(f)
    assert info["threshold"] == params["evaluate"]["threshold"]


def test_batch_time(model):
    # самая большая порция - batch_04 (11 960 броней), лимит 2 минуты
    start = time.perf_counter()
    table, _ = prepare(ROOT / "data/incoming/batch_04.csv",
                       batch_period(4, params))
    p = predict_proba(model, table)
    risk = [risk_level(x, 0.35, 0.15) for x in p]
    assert len(risk) == len(table)
    assert time.perf_counter() - start < 120
