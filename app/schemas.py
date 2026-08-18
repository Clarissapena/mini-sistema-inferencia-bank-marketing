from typing import Literal

from pydantic import BaseModel, Field


class ClienteRequest(BaseModel):
    age: int = Field(ge=18, le=100)
    job: str
    marital: str
    education: str
    balance: float
    housing: Literal["yes", "no"]
    loan: Literal["yes", "no"]
    campaign: int = Field(ge=1, le=100)


class PrediccionResponse(BaseModel):
    prediction: str
    probability: float
    classification: str