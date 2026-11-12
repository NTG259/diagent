"""Pydantic request contracts for the REST API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=1500)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1500)
    history: list[Message] = Field(default_factory=list, max_length=10)


class AssessRequest(BaseModel):
    kind: Literal["cdc", "pima"] = "cdc"
    features: dict[str, float]
    measurements: dict[str, float] = Field(default_factory=dict)
    glucose_unit: Literal["mg/dL", "mmol/L"] = "mg/dL"  # unit of every glucose value in the request

    @field_validator("features")
    @classmethod
    def non_negative(cls, v):
        bad = [k for k, x in v.items() if x < 0 or x > 1000]
        if bad:
            raise ValueError(f"Giá trị không hợp lệ: {bad}")
        return v


class ForecastRequest(BaseModel):
    readings: list[float] = Field(min_length=8, max_length=200)
    hours: list[float] | None = None
    steps: int = Field(default=3, ge=1, le=6)

    @field_validator("readings")
    @classmethod
    def plausible(cls, v):
        if any(x < 20 or x > 600 for x in v):
            raise ValueError("Đường huyết phải trong khoảng 20–600 mg/dL")
        return v


class PlanRequest(BaseModel):
    profile: dict[str, float]
    months: int = Field(default=6, ge=1, le=12)
