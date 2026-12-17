"""
Тесты сервиса прогноза и панели.

Сервис запускается отдельным процессом на порту 8001, запросы идут по
HTTP, как от системы бронирования отеля или из браузера.

Запуск из корня репозитория:  python -m pytest tests/test_api.py
"""

import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
import requests

from src.features.build import MONTHS, ROOT, load_params, prepare
from src.models.predict import load_model, predict_proba
from src.monitoring.batches import batch_period, replay

URL = "http://127.0.0.1:8001"
BATCH = ROOT / "data/incoming/batch_05.csv"


@pytest.fixture(scope="module")
def server():
    if not (ROOT / "data/mart/mart.sqlite").exists():
        replay()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn",
                             "src.api.app:app", "--port", "8001",
                             "--log-level", "warning"], cwd=ROOT)
    # ждём, пока сервис загрузит модель и начнёт отвечать
    for _ in range(100):
        try:
            requests.get(URL + "/health")
            break
        except requests.ConnectionError:
            time.sleep(0.2)
    yield
    proc.terminate()
    proc.wait()


def as_request(row):
    """Строка выгрузки порции -> JSON брони для сервиса."""
    fields = ["booking_id", "hotel", "lead_time", "stays_in_weekend_nights",
              "stays_in_week_nights", "adults", "children", "babies",
              "meal", "country", "market_segment", "distribution_channel",
              "is_repeated_guest", "previous_cancellations",
              "previous_bookings_not_canceled", "reserved_room_type",
              "deposit_type", "agent", "company", "days_in_waiting_list",
              "customer_type", "adr", "total_of_special_requests"]
    body = {}
    for f in fields:
        value = row[f]
        if pd.isna(value):
            value = None
        elif hasattr(value, "item"):
            value = value.item()        # numpy -> обычное число
        body[f] = value
    month = MONTHS.index(row["arrival_date_month"]) + 1
    body["arrival_date"] = (f"{row['arrival_date_year']}-{month:02d}-"
                            f"{row['arrival_date_day_of_month']:02d}")
    return body


@pytest.fixture(scope="module")
def booking():
    return as_request(pd.read_csv(BATCH).iloc[0])


def test_predict_one_booking(server, booking):
    r = requests.post(URL + "/predict", json=booking)
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "v1"
    assert body["threshold"] == 0.35
    pred = body["predictions"][0]
    assert 0 <= pred["probability"] <= 1
    assert pred["risk"] in ["низкий", "средний", "высокий"]


def test_same_result_as_batch(server):
    # через сервис бронь получает ту же вероятность, что и в порции
    params = load_params()
    raw = pd.read_csv(BATCH)
    table, _ = prepare(BATCH, batch_period(5, params))
    single = table[table["group_size"] == 1].sample(50, random_state=1)
    model, _ = load_model(params)
    expected = predict_proba(model, single).round(4)

    rows = raw.set_index("booking_id").loc[single["booking_id"]]
    got = []
    for _, row in rows.reset_index().iterrows():
        r = requests.post(URL + "/predict", json=as_request(row))
        got.append(r.json()["predictions"][0]["probability"])
    assert np.allclose(got, expected, atol=1e-4)


def test_group_booking(server, booking):
    # три одинаковых номера групповой брони в одном запросе
    group = []
    for i in [1, 2, 3]:
        b = dict(booking)
        b["booking_id"] = i
        group.append(b)
    r = requests.post(URL + "/predict", json={"bookings": group})
    assert r.status_code == 200
    probs = [p["probability"] for p in r.json()["predictions"]]
    assert len(set(probs)) == 1


def test_invalid_booking_rejected(server, booking):
    bad = dict(booking)
    bad["adr"] = 5400
    r = requests.post(URL + "/predict", json=bad)
    assert r.status_code == 422
    assert r.json()["violations"] == {"Q-04": 1}


def test_bad_format_rejected(server, booking):
    bad = dict(booking)
    del bad["hotel"]
    r = requests.post(URL + "/predict", json=bad)
    assert r.status_code == 422


def test_dashboard(server):
    r = requests.get(URL + "/dashboard?batch=5")
    assert r.status_code == 200
    assert "Прогнозная доля отмен" in r.text
    assert "Брони высокого риска" in r.text
    assert "Мониторинг модели по порциям" in r.text
    assert len(requests.get(URL + "/api/batches").json()) == 5
    assert requests.get(URL + "/api/high-risk?batch=5&limit=10").ok


def test_latency_p95(server, booking):
    # N-02: не дольше 300 мс для 95 % запросов
    times = []
    for _ in range(200):
        start = time.perf_counter()
        r = requests.post(URL + "/predict", json=booking)
        times.append(time.perf_counter() - start)
        assert r.status_code == 200
    assert np.percentile(times, 95) < 0.3
