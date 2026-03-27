import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def generate_explanation(
    strategy: str,
    allocation: dict,
    stocks: dict,
    risk_score: int
) -> str:

    equity_stocks = stocks["equity"]["stocks"]
    debt_stocks = stocks["debt"]["stocks"]
    gold_stocks = stocks["gold"]["stocks"]

    prompt = f"""
You are a friendly Indian investment advisor.

Client Profile:
- Risk Score: {risk_score}/100
- Strategy: {strategy}
- Allocation: {allocation['equity_pct']}% Equity, {allocation['debt_pct']}% Debt, {allocation['gold_pct']}% Gold

- Equity Stocks: {", ".join(equity_stocks)}
- Debt Instruments: {", ".join(debt_stocks)}
- Gold ETF: {", ".join(gold_stocks)}

Explain in 4-5 simple lines:
1. Why this strategy suits them
2. Why these stocks were chosen
3. What they should expect

Keep it simple. No jargon.
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200
    )

    return response.choices[0].message.content.strip()