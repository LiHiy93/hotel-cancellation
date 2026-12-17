"""
Обработка порций новых данных и витрина.

Порция проходит тот же пайплайн, что и обучающие данные, модель
считает вероятность отмены для каждой брони, а в витрину (база SQLite
data/mart/mart.sqlite) записываются прогнозы, показатели порции и PSI
ключевых признаков. Когда приходят метки порции, в витрину добавляются
фактическая доля отмен, ROC-AUC и оценка Брайера.

Запуск из корня репозитория:
    python -m src.monitoring.batches score data/incoming/batch_01.csv
    python -m src.monitoring.batches labels data/labels/batch_01.csv
    python -m src.monitoring.batches replay   (все порции по порядку)
"""

import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.features.build import ROOT, TARGET, load_params, prepare
from src.models.predict import load_model, predict_proba, risk_level
from src.models.validation import split_by_time

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    batch INTEGER, booking_id INTEGER, arrival_date TEXT, hotel TEXT,
    market_segment TEXT, deposit_type TEXT, lead_time INTEGER,
    adr REAL, total_nights INTEGER, probability REAL, risk TEXT,
    model_version TEXT, scored_at TEXT);
CREATE TABLE IF NOT EXISTS batch_metrics (
    batch INTEGER PRIMARY KEY, period_start TEXT, period_end TEXT,
    rows_in INTEGER, rows_out INTEGER, excluded_share REAL,
    rows_city INTEGER, rows_resort INTEGER,
    pred_share REAL, pred_share_city REAL, pred_share_resort REAL,
    high_risk INTEGER, high_risk_share REAL, lost_revenue REAL,
    seconds REAL, model_version TEXT, quality TEXT, scored_at TEXT,
    actual_share REAL, roc_auc REAL, brier REAL, labels_at TEXT);
CREATE TABLE IF NOT EXISTS psi (
    batch INTEGER, feature TEXT, value REAL);
"""


def open_mart(params):
    path = ROOT / params["serving"]["mart"]
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def batch_number(path):
    # batch_03.csv -> 3
    return int(Path(path).stem.split("_")[1])


def batch_period(k, params):
    """Даты заезда порции k (как при разбиении в split.py)."""
    months = params["split"]["batch_months"]
    start = pd.Timestamp(params["split"]["initial_end"]) + pd.Timedelta(days=1)
    start = start + pd.DateOffset(months=(k - 1) * months)
    end = start + pd.DateOffset(months=months) - pd.Timedelta(days=1)
    return start.date().isoformat(), end.date().isoformat()


def load_train(params):
    """Обучающая выборка модели, с ней сравниваются порции."""
    table = pd.read_csv(ROOT / "data/features/initial.csv")
    train, _ = split_by_time(table, params["train"]["test_start"])
    return train


def psi(ref, cur, eps=1e-4):
    """Индекс стабильности распределения по долям в интервалах."""
    ref = np.clip(ref, eps, None)
    cur = np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def feature_psi(train, batch, mon):
    """PSI ключевых признаков порции.

    Числовые признаки делятся на децили обучающей выборки, у страны
    редкие значения объединяются в Other.
    """
    result = {}
    for col in mon["psi_features"]:
        a = train[col]
        b = batch[col]
        if pd.api.types.is_numeric_dtype(a):
            edges = np.quantile(a, np.linspace(0, 1, mon["psi_bins"] + 1))
            edges = np.unique(edges)
            edges[0] = -np.inf
            edges[-1] = np.inf
            pa = np.histogram(a, edges)[0] / len(a)
            pb = np.histogram(b, edges)[0] / len(b)
        else:
            if col == "country":
                top = a.value_counts().index[:mon["psi_top_countries"]]
                a = a.where(a.isin(top), "Other")
                b = b.where(b.isin(top), "Other")
            cats = sorted(set(a) | set(b))
            pa = a.value_counts(normalize=True).reindex(cats, fill_value=0)
            pb = b.value_counts(normalize=True).reindex(cats, fill_value=0)
            pa = pa.values
            pb = pb.values
        result[col] = round(psi(pa, pb), 4)
    return result


def score(path, params=None, model=None, info=None, train=None):
    """Порция: проверка, признаки, прогноз, показатели и PSI."""
    if params is None:
        params = load_params()
    if model is None:
        model, info = load_model(params)
    if train is None:
        train = load_train(params)
    k = batch_number(path)
    period = batch_period(k, params)
    threshold = info["threshold"]
    medium = params["serving"]["risk_medium"]

    start = time.perf_counter()
    table, report = prepare(path, period)
    if table is None:
        print(f"Порция {k:02d} не принята: " + "; ".join(report["blocking"]))
        return None
    p = predict_proba(model, table)
    seconds = time.perf_counter() - start
    now = datetime.now().isoformat(timespec="seconds")

    pred = table[["booking_id", "arrival_date", "hotel", "market_segment",
                  "deposit_type", "lead_time", "adr", "total_nights"]].copy()
    pred.insert(0, "batch", k)
    pred["probability"] = p.round(4)
    pred["risk"] = [risk_level(x, threshold, medium) for x in p]
    pred["model_version"] = info["version"]
    pred["scored_at"] = now

    city = (pred["hotel"] == "City Hotel").values
    high = (pred["risk"] == "высокий").values
    metrics = {
        "batch": k,
        "period_start": period[0],
        "period_end": period[1],
        "rows_in": report["rows_in"],
        "rows_out": report["rows_out"],
        "excluded_share": report["excluded_share"],
        "rows_city": int(city.sum()),
        "rows_resort": int((~city).sum()),
        "pred_share": float(p.mean()),
        "pred_share_city": float(p[city].mean()),
        "pred_share_resort": float(p[~city].mean()),
        "high_risk": int(high.sum()),
        "high_risk_share": float(high.mean()),
        # ожидаемая потерянная выручка: цена * ночи * вероятность отмены
        "lost_revenue": float((pred["adr"] * pred["total_nights"] * p).sum()),
        "seconds": round(seconds, 3),
        "model_version": info["version"],
        "quality": json.dumps(report, ensure_ascii=False),
        "scored_at": now,
    }
    psi_values = feature_psi(train, table, params["monitoring"])
    psi_table = pd.DataFrame({"batch": k, "feature": list(psi_values.keys()),
                              "value": list(psi_values.values())})

    con = open_mart(params)
    # при повторной обработке порции старые строки удаляются
    con.execute("DELETE FROM predictions WHERE batch = ?", (k,))
    con.execute("DELETE FROM psi WHERE batch = ?", (k,))
    con.execute("DELETE FROM batch_metrics WHERE batch = ?", (k,))
    pred.to_sql("predictions", con, if_exists="append", index=False)
    psi_table.to_sql("psi", con, if_exists="append", index=False)
    pd.DataFrame([metrics]).to_sql("batch_metrics", con,
                                   if_exists="append", index=False)
    con.commit()
    con.close()
    print(f"batch_{k:02d}: {report['rows_out']} броней, прогнозная доля "
          f"отмен {p.mean():.1%}, высокий риск {int(high.sum())}, "
          f"{seconds:.2f} с")
    return metrics


def add_labels(path, params=None):
    """Метки порции: фактическая доля отмен и качество прогнозов."""
    if params is None:
        params = load_params()
    k = batch_number(path)
    labels = pd.read_csv(path)[["booking_id", TARGET]]
    con = open_mart(params)
    pred = pd.read_sql("SELECT booking_id, probability FROM predictions "
                       "WHERE batch = ?", con, params=(k,))
    if len(pred) == 0:
        con.close()
        raise ValueError(f"Порция {k:02d} ещё не обработана")
    df = pred.merge(labels, on="booking_id")
    y = df[TARGET]
    p = df["probability"]
    actual = float(y.mean())
    auc = float(roc_auc_score(y, p))
    brier = float(brier_score_loss(y, p))
    now = datetime.now().isoformat(timespec="seconds")
    con.execute("UPDATE batch_metrics SET actual_share = ?, roc_auc = ?, "
                "brier = ?, labels_at = ? WHERE batch = ?",
                (actual, auc, brier, now, k))
    con.commit()
    con.close()
    print(f"batch_{k:02d}: метки получены, фактическая доля отмен "
          f"{actual:.1%}, ROC-AUC {auc:.3f}")


def replay(params=None):
    """Все порции по порядку: сначала порция, потом её метки."""
    if params is None:
        params = load_params()
    model, info = load_model(params)
    train = load_train(params)
    for path in sorted((ROOT / "data/incoming").glob("batch_*.csv")):
        score(path, params, model, info, train)
        add_labels(ROOT / "data/labels" / path.name, params)


def alerts(metrics, psi_values, mon, train_share):
    """Критерии мониторинга для порции (пороги в params.yaml).

    Для каждого критерия возвращается пара (сработал или нет, значение).
    Пока меток порции нет, критерии по меткам равны (None, None).
    """
    drifted = []
    for feature, value in psi_values.items():
        if value > mon["psi_limit"]:
            drifted.append(feature)
    pred_dev = abs(metrics["pred_share"] - train_share) * 100
    result = {
        "psi": (len(drifted) > 0, ", ".join(drifted) if drifted else "нет"),
        "pred_drift": (pred_dev > mon["drift_pp"], pred_dev),
        "fact_gap": (None, None),
        "auc_drop": (None, None),
    }
    if metrics.get("actual_share") is not None:
        gap = abs(metrics["actual_share"] - metrics["pred_share"]) * 100
        drop = mon["reference_auc"] - metrics["roc_auc"]
        result["fact_gap"] = (gap > mon["drift_pp"], gap)
        result["auc_drop"] = (drop > mon["auc_drop"], drop)
    return result


def decision(result, psi_values, mon):
    """Что делать по результатам мониторинга."""
    structure_changed = False
    for feature in mon["structure_features"]:
        if psi_values.get(feature, 0) > mon["psi_limit"]:
            structure_changed = True
    if result["auc_drop"][0] or structure_changed:
        return "внеплановая проверка и переобучение"
    if result["pred_drift"][0] or result["fact_gap"][0]:
        return "проверка калибровки, плановое переобучение"
    if result["psi"][0]:
        return "сравнение с сезоном прошлого года"
    return "плановое переобучение"


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "score":
        score(sys.argv[2])
    elif len(sys.argv) > 2 and sys.argv[1] == "labels":
        add_labels(sys.argv[2])
    else:
        replay()
