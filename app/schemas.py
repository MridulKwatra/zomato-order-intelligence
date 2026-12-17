"""Request validation (Pydantic). The same field list is used by the tests and the load simulation."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

City = Literal["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune"]
Weather = Literal["clear", "rain", "heavy_rain"]
Payment = Literal["upi", "cod", "wallet", "card"]

ORDER_FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                "rider_load", "weather", "payment_mode", "promo_used"]


class OrderRequest(BaseModel):
    """What is known when an order is placed (prep_time_min is deliberately not accepted: it is not known yet)."""
    model_config = ConfigDict(extra="forbid")
    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(description="ISO timestamp, for example 2026-02-11 13:47:00")
    city: City
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=100000)
    distance_km: float = Field(ge=0, le=100)
    rider_load: float = Field(ge=0, le=50)
    weather: Weather
    payment_mode: Payment
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def _timestamp(cls, v):
        datetime.fromisoformat(v)             # raises ValueError (HTTP 422) if it cannot be parsed
        return v


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=500)
