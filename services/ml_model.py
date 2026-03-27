# services/ml_model.py

from sklearn.ensemble import RandomForestClassifier
from services.allocation import get_allocation
import numpy as np

# ─────────────────────────────────────────
# Generate synthetic training data
# ─────────────────────────────────────────

X = []
y = []

for _ in range(500):
    risk_score         = np.random.randint(0, 100)
    income             = np.random.choice([5, 10, 20])
    total_investments  = np.random.randint(50000, 2000000)
    investment_horizon = np.random.randint(1, 15)

    X.append([risk_score, income, total_investments, investment_horizon])

    if risk_score < 40:
        y.append("conservative")
    elif risk_score < 70:
        y.append("balanced")
    else:
        y.append("aggressive")

X = np.array(X)

# ─────────────────────────────────────────
# Train model
# ─────────────────────────────────────────

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)


# ─────────────────────────────────────────
# Original predict function — unchanged
# ─────────────────────────────────────────

def predict_strategy(risk_score: float, income: float,
                     total_investments: float, horizon: float) -> str:
    features = [[risk_score, income, total_investments, horizon]]
    return model.predict(features)[0]


# ─────────────────────────────────────────
# Pipeline wrapper — used by routes/recommend.py
# ─────────────────────────────────────────

def get_strategy(risk_score: int,
                 income: str = "10-20",
                 risk_appetite: str = "moderate",
                 time_horizon: str = "5-10",
                 goal: str = "wealth-creation") -> dict:

    # Convert income string → number
    if "50" in income:
        income_num = 20
    elif "20" in income:
        income_num = 20
    elif "10" in income:
        income_num = 10
    else:
        income_num = 5

    # Convert horizon string → years
    if "10" in time_horizon:
        horizon_num = 12
    elif "5" in time_horizon:
        horizon_num = 7
    elif "3" in time_horizon:
        horizon_num = 4
    else:
        horizon_num = 2

    # Predict using trained model
    label = predict_strategy(
        risk_score        = float(risk_score),
        income            = float(income_num),
        total_investments = 500000.0,
        horizon           = float(horizon_num)
    )
    # label is "conservative" / "balanced" / "aggressive"

    allocation = get_allocation(label)

    return {
        "strategy": label.upper(),
        "equity":   allocation.get("equity", 0),
        "debt":     allocation.get("bonds", 0) + allocation.get("fixed_deposits", 0),
        "gold":     allocation.get("gold", 0),
        "full_allocation": allocation
    }