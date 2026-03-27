from pydantic import BaseModel

class UserProfile(BaseModel):
    income: str
    investment_amount: float
    risk_appetite: str
    goal: str
    time_horizon: str