"""
Веб-сервис: прогноз отмены брони и панель ревеню-менеджера.

Адреса:
    POST /predict         прогноз для одной брони или списка броней
    GET  /dashboard       панель (batch - номер порции)
    GET  /api/batches     показатели по всем порциям
    GET  /api/high-risk   брони высокого риска порции
    GET  /health          проверка, что сервис работает

Запуск из корня репозитория:
    uvicorn src.api.app:app --port 8000
"""

import sqlite3

import pandas as pd
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.routing import Route

from src.api.dashboard import render
from src.api.schemas import Booking, BookingList
from src.features.build import (MONTHS, ROOT, SCHEMA, add_features, check,
                                clean, load_params)
from src.models.predict import load_model, predict_proba, risk_level

params = load_params()
model, info = load_model(params)
# для одной брони прогноз в один поток быстрее
model.set_params(model__n_jobs=1)
threshold = info["threshold"]
medium = params["serving"]["risk_medium"]
mart_path = ROOT / params["serving"]["mart"]

# проверка качества та же, что для порций, но без Q-09 (доля
# исключённых записей): в запросе может быть всего одна бронь
check_params = dict(params["features"])
check_params["max_excluded_share"] = 1.0


def bookings_to_table(bookings):
    """Брони из запроса -> таблица в том же виде, что выгрузка порции."""
    rows = []
    for i, booking in enumerate(bookings):
        row = booking.model_dump()
        day = row.pop("arrival_date")
        if row["booking_id"] is None:
            row["booking_id"] = i + 1
        row["arrival_date_year"] = day.year
        row["arrival_date_month"] = MONTHS[day.month - 1]
        row["arrival_date_week_number"] = day.isocalendar()[1]
        row["arrival_date_day_of_month"] = day.day
        # эти поля известны только при заезде, модель их не использует
        row["assigned_room_type"] = row["reserved_room_type"]
        row["booking_changes"] = 0
        row["required_car_parking_spaces"] = 0
        rows.append(row)

    df = pd.DataFrame(rows)[list(SCHEMA)]
    for col in SCHEMA:
        if SCHEMA[col] == "num":
            df[col] = df[col].astype(float)
    return df


async def predict(request):
    try:
        data = await request.json()
    except ValueError:
        return JSONResponse({"error": "Тело запроса не JSON"},
                            status_code=400)
    try:
        if isinstance(data, dict) and "bookings" in data:
            bookings = BookingList(**data).bookings
        else:
            bookings = [Booking(**data)]
    except (ValidationError, TypeError) as e:
        return JSONResponse({"error": "Неверный формат запроса",
                             "details": str(e)}, status_code=422)
    if len(bookings) == 0:
        return JSONResponse({"error": "Пустой список броней"},
                            status_code=422)

    raw = bookings_to_table(bookings)
    valid, report = check(raw, check_params)
    if not report["ok"]:
        return JSONResponse({"error": "Нарушена схема данных",
                             "details": report["blocking"]},
                            status_code=422)
    violations = {}
    for code, count in report["excluded"].items():
        if count > 0:
            violations[code] = count
    if not valid.any():
        return JSONResponse({"error": "Бронь не прошла проверку качества",
                             "violations": violations}, status_code=422)

    table = add_features(clean(raw[valid]))
    proba = predict_proba(model, table)
    predictions = []
    for booking_id, p in zip(table["booking_id"], proba):
        predictions.append({"booking_id": int(booking_id),
                            "probability": round(float(p), 4),
                            "risk": risk_level(p, threshold, medium)})

    answer = {"model_version": info["version"], "threshold": threshold,
              "predictions": predictions}
    excluded = raw.loc[~valid, "booking_id"].astype(int).tolist()
    if excluded:
        answer["excluded"] = excluded
        answer["violations"] = violations
    return JSONResponse(answer)


def get_batches(request):
    con = sqlite3.connect(mart_path)
    metrics = pd.read_sql("SELECT * FROM batch_metrics ORDER BY batch", con)
    psi = pd.read_sql("SELECT * FROM psi", con)
    con.close()

    result = []
    for row in metrics.drop(columns="quality").to_dict(orient="records"):
        part = psi[psi["batch"] == row["batch"]]
        row["psi"] = dict(zip(part["feature"], part["value"]))
        result.append(row)
    return JSONResponse(result)


def get_high_risk(request):
    batch = int(request.query_params.get("batch", 1))
    limit = int(request.query_params.get("limit", 100))
    con = sqlite3.connect(mart_path)
    rows = pd.read_sql(
        "SELECT booking_id, hotel, arrival_date, probability, risk, "
        "ROUND(adr * total_nights, 2) AS revenue, "
        "ROUND(adr * total_nights * probability, 2) AS expected_loss "
        "FROM predictions WHERE batch = ? AND risk = 'высокий' "
        "ORDER BY expected_loss DESC LIMIT ?",
        con, params=(batch, limit))
    con.close()
    return JSONResponse(rows.to_dict(orient="records"))


def dashboard(request):
    batch = request.query_params.get("batch")
    if batch is not None:
        batch = int(batch)
    return HTMLResponse(render(mart_path, params, info, batch))


def health(request):
    return JSONResponse({"status": "ok", "model_version": info["version"],
                         "threshold": threshold})


def index(request):
    return RedirectResponse("/dashboard")


app = Starlette(routes=[
    Route("/", index),
    Route("/predict", predict, methods=["POST"]),
    Route("/dashboard", dashboard),
    Route("/api/batches", get_batches),
    Route("/api/high-risk", get_high_risk),
    Route("/health", health),
])
