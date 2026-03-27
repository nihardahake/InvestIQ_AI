import json
from services.recommender import recommend_stocks

result = recommend_stocks(
    allocation={"equity": 60, "debt": 30, "gold": 10},
    risk_score=58,
    amount=500000
)

print("\n=== RECOMMENDATIONS ===\n")
print(json.dumps(result, indent=2))