# Данные проекта

Источник: Hotel Booking Demand, https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
(N. Antonio, A. de Almeida, L. Nunes. Hotel booking demand datasets // Data in Brief. 2019. Vol. 22.
P. 41–49. DOI 10.1016/j.dib.2018.11.126). Лицензия CC BY 4.0.

Все файлы хранятся в DVC (удалённое хранилище `storage`), в Git лежат только файлы-описания
`*.dvc` и `dvc.lock`. Файл `data/raw/hotel_bookings.csv` не изменяется, остальные файлы
получаются из него командой `dvc repro` (этап `split`).

| Файл | Строк | Размер, байт | MD5 |
|---|---:|---:|---|
| raw/hotel_bookings.csv | 119390 | 16855599 | 5bf588c5a949443e021fb7c847d31b27 |
| initial/initial.csv | 70389 | 10447284 | c92043472a3fc49002ca4b65b36eba74 |
| incoming/batch_01.csv | 8314 | 1054500 | b64a6017440fc9766b4932de9fb6d8e4 |
| incoming/batch_02.csv | 7858 | 982506 | fe3019c9f4468674de583b86662eab61 |
| incoming/batch_03.csv | 10631 | 1320514 | 337a7dfce36010614f97afd44575ee19 |
| incoming/batch_04.csv | 11960 | 1470550 | ff80fb7c7ca8a5272d04861225a956a7 |
| incoming/batch_05.csv | 10238 | 1279969 | 6b12f39cf1fc7f82890ee0e04e1dd04a |
| labels/batch_01.csv | 8314 | 240490 | 45f0229685ea7018899a5a666f5d8a5e |
| labels/batch_02.csv | 7858 | 227839 | 7f91120e68e55c8ad4a07a7d7c4d9242 |
| labels/batch_03.csv | 10631 | 308219 | 6470464c733348ab04b3c52fff98366c |
| labels/batch_04.csv | 11960 | 345989 | 0405d4dd1e9df4e45505a8e42ddb3076 |
| labels/batch_05.csv | 10238 | 297278 | b5c782da009e177a8e4586f70af2c4bc |

Порция `incoming/batch_XX.csv` — брони с датой заезда за два месяца без полей
`is_canceled`, `reservation_status`, `reservation_status_date`. Эти поля для той же
порции лежат в `labels/batch_XX.csv` (ключ `booking_id`) и становятся известны после заезда.
