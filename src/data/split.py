"""
Разбиение исходного набора бронирований на исходную часть и порции
«новых» данных.

Исходный файл data/raw/hotel_bookings.csv не изменяется. Набор делится
по дате заезда: брони с заездом до initial_end (около 60 % записей)
образуют исходную часть, остальные режутся на порции по batch_months
месяцев. Порция имитирует выгрузку из системы бронирования, в которой
исход брони ещё неизвестен, поэтому целевая переменная и поля статуса
сохраняются отдельно, в файлы меток.

Параметры берутся из params.yaml (раздел split).
Запуск из корня репозитория:  python src/data/split.py   (или dvc repro)
"""

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/hotel_bookings.csv"
INITIAL_DIR = ROOT / "data/initial"
INCOMING_DIR = ROOT / "data/incoming"
LABELS_DIR = ROOT / "data/labels"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def arrival_date(df):
    """Дата заезда из трёх столбцов: год, название месяца, день."""
    month = df["arrival_date_month"].map(
        {name: i for i, name in enumerate(MONTHS, start=1)})
    return pd.to_datetime(pd.DataFrame({
        "year": df["arrival_date_year"],
        "month": month,
        "day": df["arrival_date_day_of_month"],
    }))


def split(df, initial_end, batch_months):
    """Возвращает исходную часть и список порций (по датам заезда)."""
    date = arrival_date(df)
    end = pd.Timestamp(initial_end)
    initial = df[date <= end]

    # номер порции: сколько полных периодов по batch_months месяцев
    # прошло от первого месяца после исходной части
    rest = date > end
    months_after = ((date.dt.year - end.year) * 12
                    + date.dt.month - end.month - 1)
    batch_no = months_after[rest] // batch_months + 1
    batches = [df[rest][batch_no == k] for k in sorted(batch_no.unique())]
    return initial, batches


def main():
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)["split"]
    labels = params["label_columns"]

    df = pd.read_csv(RAW)
    # в исходных данных нет номера брони: ключом служит номер строки файла
    df.insert(0, "booking_id", range(1, len(df) + 1))
    # строки упорядочиваются по дате заезда (при равенстве — по ключу)
    df = df.assign(_date=arrival_date(df)).sort_values(
        ["_date", "booking_id"], kind="stable").drop(columns="_date")

    initial, batches = split(df, params["initial_end"],
                             params["batch_months"])
    if not 3 <= len(batches) <= 5:
        raise ValueError(f"Получилось {len(batches)} порций, нужно от 3 до 5")

    for folder in (INITIAL_DIR, INCOMING_DIR, LABELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    initial.to_csv(INITIAL_DIR / "initial.csv", index=False)
    print(f"initial.csv: {len(initial)} записей "
          f"({len(initial) / len(df):.1%})")

    for k, batch in enumerate(batches, start=1):
        name = f"batch_{k:02d}.csv"
        # порция без целевой переменной и полей статуса брони
        batch.drop(columns=labels).to_csv(INCOMING_DIR / name, index=False)
        # метки той же порции: становятся известны после даты заезда
        batch[["booking_id"] + labels].to_csv(LABELS_DIR / name, index=False)
        dates = arrival_date(batch)
        print(f"{name}: {len(batch)} записей ({len(batch) / len(df):.1%}), "
              f"заезд {dates.min():%d.%m.%Y}–{dates.max():%d.%m.%Y}")


if __name__ == "__main__":
    main()
