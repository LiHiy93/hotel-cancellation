# hotel-cancellation

Курсовая работа: система анализа бронирований отелей для прогнозирования
отмены бронирования методами машинного обучения.

Данные: Hotel Booking Demand, https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
(подробнее в `data/README.md`).

## Что где лежит

- `src/data/split.py` - разбиение набора на исходную часть и 5 порций
- `src/features/build.py` - проверка качества данных, очистка, признаки
- `src/models/` - эксперименты, обучение итоговой модели, прогноз
- `src/monitoring/batches.py` - обработка порций, витрина, PSI
- `src/api/` - сервис: API прогноза и панель ревеню-менеджера
- `tests/` - тесты
- `notebooks/01_eda.ipynb` - разведочный анализ
- `docs/diagrams/` - диаграммы C4 и UML (PlantUML)
- `params.yaml` - параметры, `dvc.yaml` - этапы конвейера DVC

## Запуск

Нужны Python 3.11+ и uv.

```
uv sync
uv run dvc pull
uv run dvc repro
```

Хранилище DVC локальное. Если его нет, нужно скачать `hotel_bookings.csv`
с Kaggle в папку `data/raw/` и запустить `dvc repro`.

Сервис и панель:

```
uv run python -m src.monitoring.batches replay
uv run uvicorn src.api.app:app --port 8000
```

Панель открывается по адресу http://127.0.0.1:8000/dashboard

Тесты:

```
uv run python -m pytest tests
```
