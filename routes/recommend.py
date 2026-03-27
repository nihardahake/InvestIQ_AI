# routes/recommend.py

from fastapi import APIRouter, HTTPException
from models.user_profile import UserProfile
from services.risk_calculator import calculate_risk_score
from services.ml_model import get_strategy
from services.allocation import map_rupee_amounts
from services.recommender import recommend_stocks
from services.explanation import generate_explanation

router = APIRouter()

@router.post("/recommend")
async def recommend(user: UserProfile):
    try:
        risk_score = calculate_risk_score(
            user.income,
            user.risk_appetite,
            user.time_horizon,
            user.goal
        )

        strategy = get_strategy(risk_score)

        allocation = map_rupee_amounts(
            {
                "equity": strategy["equity"],
                "debt":   strategy["debt"],
                "gold":   strategy["gold"]
            },
            user.investment_amount
        )

        stocks = recommend_stocks(
            allocation = {
                "equity": strategy["equity"],
                "debt":   strategy["debt"],
                "gold":   strategy["gold"]
            },
            risk_score = risk_score,
            amount     = user.investment_amount
        )

        explanation = generate_explanation(
            strategy   = strategy["strategy"],
            allocation = allocation,
            stocks     = stocks,
            risk_score = risk_score
        )

        return {
            "strategy":    strategy["strategy"],
            "risk_score":  risk_score,
            "allocation":  allocation,
            "stocks":      stocks,
            "explanation": explanation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))