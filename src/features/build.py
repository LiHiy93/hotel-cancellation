"""
Пайплайн подготовки данных и признаков.

Один и тот же код обрабатывает исходную часть (при обучении) и каждую
новую порцию: загрузка -> проверка качества -> очистка -> новые
признаки. У этих шагов нет параметров, которые оцениваются по данным.
Кодирование категорий и масштабирование чисел такие параметры имеют,
поэтому они собраны в make_pipeline() и обучаются вместе с моделью.

Запуск из корня репозитория (любой файл -> таблица признаков):
    python -m src.features.build data/initial/initial.csv \\
        data/features/initial.csv
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
TARGET = "is_canceled"
LABELS = ["is_canceled", "reservation_status", "reservation_status_date"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# поля порции: схема исходной части без трёх полей меток (Q-02)
SCHEMA = {
    "booking_id": "num", "hotel": "cat", "lead_time": "num",
    "arrival_date_year": "num", "arrival_date_month": "cat",
    "arrival_date_week_number": "num", "arrival_date_day_of_month": "num",
    "stays_in_weekend_nights": "num", "stays_in_week_nights": "num",
    "adults": "num", "children": "num", "babies": "num", "meal": "cat",
    "country": "cat", "market_segment": "cat",
    "distribution_channel": "cat", "is_repeated_guest": "num",
    "previous_cancellations": "num",
    "previous_bookings_not_canceled": "num", "reserved_room_type": "cat",
    "assigned_room_type": "cat", "booking_changes": "num",
    "deposit_type": "cat", "agent": "num", "company": "num",
    "days_in_waiting_list": "num", "customer_type": "cat", "adr": "num",
    "required_car_parking_spaces": "num",
    "total_of_special_requests": "num",
}

# справочники категорий исходной части (Q-07)
CATEGORIES = {
    "hotel": ["City Hotel", "Resort Hotel"],
    "meal": ["BB", "HB", "FB", "SC", "Undefined"],
    "market_segment": ["Online TA", "Offline TA/TO", "Groups", "Direct",
                       "Corporate", "Complementary", "Aviation"],
    "distribution_channel": ["TA/TO", "Direct", "Corporate", "GDS"],
    "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
    "customer_type": ["Transient", "Transient-Party", "Contract",
                      "Group"],
}

# признаки модели; поля с утечкой (assigned_room_type,
# required_car_parking_spaces, booking_changes), год и неделя заезда,
# идентификаторы agent и company в модель не подаются
NUM_BASE = ["lead_time", "arrival_date_day_of_month",
            "stays_in_weekend_nights", "stays_in_week_nights", "adults",
            "children", "babies", "is_repeated_guest",
            "previous_cancellations", "previous_bookings_not_canceled",
            "days_in_waiting_list", "adr", "total_of_special_requests"]
CAT_BASE = ["hotel", "arrival_date_month", "meal", "market_segment",
            "distribution_channel", "reserved_room_type", "deposit_type",
            "customer_type"]
NUM_NEW = ["total_nights", "has_special_requests", "had_cancellations",
           "group_size", "has_agent", "has_company"]
CAT_NEW = ["lead_time_group", "arrival_weekday"]
NUM_COLS = NUM_BASE + NUM_NEW
CAT_COLS = CAT_BASE + CAT_NEW
# страна остаётся в таблице признаков, но в модель не подаётся:
# она уточняется при заезде, у незаехавших броней значение ненадёжно
EXTRA_COLS = ["country"]


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def arrival_date(df):
    """Дата заезда из трёх полей; несуществующая дата -> NaT."""
    month = df["arrival_date_month"].map(
        {name: i for i, name in enumerate(MONTHS, start=1)})
    return pd.to_datetime(pd.DataFrame({
        "year": df["arrival_date_year"], "month": month,
        "day": df["arrival_date_day_of_month"]}), errors="coerce")


def check(df, params, period=None):
    """Проверка требований Q-01–Q-09 к качеству данных.

    Возвращает маску записей, прошедших проверку, и отчёт. Нарушения
    Q-01, Q-02 и Q-09 блокирующие: порция не обрабатывается.
    """
    rep = {"rows_in": len(df), "blocking": [], "excluded": {},
           "warnings": []}
    # Q-01, Q-02: ключ и схема порции
    if df["booking_id"].isna().any() or df["booking_id"].duplicated().any():
        rep["blocking"].append("Q-01: booking_id пуст или не уникален")
    absent = [c for c in SCHEMA if c not in df.columns]
    wrong = [c for c, t in SCHEMA.items() if c in df.columns and t == "num"
             and not pd.api.types.is_numeric_dtype(df[c])]
    if absent or wrong:
        rep["blocking"].append(f"Q-02: нет полей {absent}, "
                               f"нечисловые поля {wrong}")
    if rep["blocking"]:
        rep["ok"] = False
        return None, rep

    # Q-03–Q-07: записи с нарушениями исключаются
    date = arrival_date(df)
    in_period = date.notna()
    if period is not None:
        in_period &= date.between(pd.Timestamp(period[0]),
                                  pd.Timestamp(period[1]))
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    rules = {
        "Q-03": in_period,
        "Q-04": df["adr"].between(0, 1000),
        "Q-05": ((df[["adults", "babies"]].ge(0).all(axis=1))
                 & (df["children"].fillna(0) >= 0)
                 & (guests > 0) & (df["adults"] <= 10)),
        "Q-06": ((df["stays_in_weekend_nights"] >= 0)
                 & (df["stays_in_week_nights"] >= 0) & (nights > 0)),
        "Q-07": pd.concat([df[c].isin(v) for c, v in CATEGORIES.items()],
                          axis=1).all(axis=1),
    }
    valid = pd.Series(True, index=df.index)
    for code, ok in rules.items():
        rep["excluded"][code] = int((~ok).sum())
        valid &= ok
    if ((df["adults"] == 0) & (guests > 0)).any():
        rep["warnings"].append(
            "Нет взрослых, только дети: "
            f"{int(((df['adults'] == 0) & (guests > 0)).sum())} записей")

    # Q-08: доля пропусков children и country (пропуски заполняются)
    for col in ["children", "country"]:
        share = df[col].isna().mean()
        if share > params["max_missing_share"]:
            rep["warnings"].append(f"Q-08: пропусков {col} {share:.1%}")

    # Q-09: доля исключённых записей
    rep["excluded_total"] = int((~valid).sum())
    rep["excluded_share"] = round(rep["excluded_total"] / len(df), 4)
    if rep["excluded_share"] > params["max_excluded_share"]:
        rep["blocking"].append(
            f"Q-09: исключено {rep['excluded_share']:.1%} записей")
    rep["rows_out"] = int(valid.sum())
    rep["ok"] = not rep["blocking"]
    return valid, rep


def clean(df):
    """Заполнение пропусков и замена Undefined (без параметров)."""
    df = df.copy()
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("Unknown")
    df["meal"] = df["meal"].replace("Undefined", "SC")
    return df


def add_features(df):
    """Новые признаки по плану признаков проекта."""
    df = df.copy()
    date = arrival_date(df)
    df["arrival_date"] = date.dt.strftime("%Y-%m-%d")  # не признак
    df["lead_time_group"] = pd.cut(
        df["lead_time"], [-1, 7, 30, 90, 180, 365, 100_000],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", "366+"],
    ).astype(str)
    df["total_nights"] = (df["stays_in_weekend_nights"]
                          + df["stays_in_week_nights"])
    df["arrival_weekday"] = date.dt.day_name()
    df["has_special_requests"] = (df["total_of_special_requests"]
                                  > 0).astype(int)
    df["had_cancellations"] = (df["previous_cancellations"]
                               > 0).astype(int)
    # число одинаковых броней в таблице: групповая бронь туроператора
    booking = [c for c in SCHEMA if c != "booking_id"]
    df["group_size"] = (df.groupby(booking, dropna=False)["booking_id"]
                        .transform("size"))
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)
    return df


def prepare(path, period=None):
    """Файл (исходная часть или порция) -> таблица признаков и отчёт.

    Таблица содержит ключ booking_id, дату заезда, признаки модели и,
    если в файле есть метки, целевую переменную is_canceled.
    """
    params = load_params()["features"]
    raw = pd.read_csv(path)
    valid, rep = check(raw, params, period)
    rep["file"] = Path(path).as_posix()
    if not rep["ok"]:
        return None, rep
    df = add_features(clean(raw[valid]))
    keep = ["booking_id", "arrival_date"]
    keep += [TARGET] if TARGET in df.columns else []
    keep += NUM_COLS + CAT_COLS + EXTRA_COLS
    return df[keep].reset_index(drop=True), rep


def make_pipeline(model, num_cols=NUM_COLS, cat_cols=CAT_COLS):
    """Предобработка с параметрами + модель в одном объекте.

    Медиана, среднее и стандартное отклонение, список категорий
    оцениваются только при fit (на обучающих данных) и сохраняются
    вместе с моделью; к новым данным они только применяются.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist",
                                min_frequency=50, sparse_output=False)
    prep = ColumnTransformer([("num", numeric, num_cols),
                              ("cat", categorical, cat_cols)])
    return Pipeline([("prep", prep), ("model", model)])


def main(src, dst):
    table, rep = prepare(src)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if table is None:
        sys.exit("Порция не обработана: " + "; ".join(rep["blocking"]))
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # "\n" вместо системного перевода строки: одинаковый файл
    # (и контрольная сумма) в Windows и Linux
    table.to_csv(dst, index=False, lineterminator="\n")
    dst.with_name(dst.stem + "_quality.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{dst.as_posix()}: {len(table)} записей, "
          f"{len(NUM_COLS) + len(CAT_COLS)} признаков модели")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
