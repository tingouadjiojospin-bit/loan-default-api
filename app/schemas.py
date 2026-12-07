"""Request and response models (validated by Pydantic)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EXAMPLE = {"age": 35, "ed": 2, "employ": 8, "address": 6, "income": 45,
           "debtinc": 12.5, "creddebt": 1.8, "othdebt": 3.8}


class Customer(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE})

    age: int = Field(..., ge=18, le=100, description="Age in years")
    ed: int = Field(..., ge=1, le=5, description="Education: 1 no high school, 2 high school, 3 some college, "
                                                  "4 college degree, 5 postgraduate")
    employ: int = Field(..., ge=0, le=60, description="Years with the current employer")
    address: int = Field(..., ge=0, le=80, description="Years at the current address")
    income: float = Field(..., gt=0, le=2000, description="Household income, in thousands of dollars")
    debtinc: float = Field(..., ge=0, le=100, description="Debt to income ratio, in %")
    creddebt: float = Field(..., ge=0, le=500, description="Credit card debt, in thousands of dollars")
    othdebt: float = Field(..., ge=0, le=500, description="Other debt, in thousands of dollars")

    @model_validator(mode="after")
    def check_years(self):
        if self.employ > self.age or self.address > self.age:
            raise ValueError("employ and address cannot be larger than age")
        return self


class Prediction(BaseModel):
    default_probability: float = Field(..., description="Probability that the customer defaults (0 to 1)")
    predicted_default: bool
    risk_level: Literal["low", "medium", "high"]


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
