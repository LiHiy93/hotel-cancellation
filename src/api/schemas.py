"""
Формат запроса к сервису: данные брони.

Поля такие же, как в выгрузке порции, только дата заезда передаётся
одной строкой. Поля, которые известны только при заезде, не нужны.
"""

from datetime import date

from pydantic import BaseModel


class Booking(BaseModel):
    booking_id: int | None = None
    hotel: str
    lead_time: int
    arrival_date: date
    stays_in_weekend_nights: int
    stays_in_week_nights: int
    adults: int
    children: int = 0
    babies: int = 0
    meal: str = "BB"
    country: str | None = None
    market_segment: str
    distribution_channel: str
    is_repeated_guest: int = 0
    previous_cancellations: int = 0
    previous_bookings_not_canceled: int = 0
    reserved_room_type: str
    deposit_type: str = "No Deposit"
    agent: int | None = None
    company: int | None = None
    days_in_waiting_list: int = 0
    customer_type: str = "Transient"
    adr: float
    total_of_special_requests: int = 0


class BookingList(BaseModel):
    # несколько броней сразу, например все номера групповой брони
    bookings: list[Booking]
