"""
Budget Analysis Agent: Implements Tool-Use / ReAct Pattern to calculate health metrics,
categorize spending, and generate structured BudgetSummary messages.
"""

from typing import List
from src.utils.schemas import UserFinancialProfile, BudgetSummary, ExpenseItem
from src.config import Config
from src.utils.llm_factory import LLMFactory

class BudgetAnalysisAgent:
    def __init__(self, provider: str = "groq", api_key: str = None):
        self.provider = provider
        self.api_key = api_key
        self.model = Config.DEFAULT_ANALYSIS_MODEL

    def analyze_profile(self, profile: UserFinancialProfile) -> BudgetSummary:
        """
        Executes internal tool-use calculations to generate a structured BudgetSummary.
        """
        income = max(1.0, profile.monthly_income)
        
        # Tool 1: Compute category totals
        total_needs = 0.0
        total_wants = 0.0
        total_savings_allocated = 0.0
        total_expenses = 0.0
        
        overbudget_categories = []
        
        for exp in profile.expenses:
            amt = exp.amount
            total_expenses += amt
            cat_lower = exp.category.lower()
            
            if "sav" in cat_lower or "invest" in cat_lower or "emergency" in cat_lower:
                total_savings_allocated += amt
            elif exp.is_essential or any(k in cat_lower for k in ["rent", "housing", "util", "groc", "transport", "bill", "debt"]):
                total_needs += amt
            else:
                total_wants += amt
                
        # Tool 2: Calculate percentage ratios
        needs_pct = round((total_needs / income) * 100, 1)
        wants_pct = round((total_wants / income) * 100, 1)
        savings_rate_pct = round(((income - total_needs - total_wants) / income) * 100, 1)
        net_cash_flow = round(income - total_expenses, 2)
        
        # Tool 3: Threshold alert evaluation
        alerts = []
        if needs_pct > 50.0:
            alerts.append(f"⚠️ Essential Needs consume {needs_pct}% of income (exceeds recommended 50% target).")
            overbudget_categories.append("Needs / Living Essentials")
            
        if wants_pct > 30.0:
            alerts.append(f"⚠️ Discretionary Wants consume {wants_pct}% of income (exceeds recommended 30% ceiling).")
            overbudget_categories.append("Discretionary Wants")
            
        if savings_rate_pct < 20.0:
            alerts.append(f"⚠️ Net Savings Rate is {savings_rate_pct}% (below recommended 20% floor).")
            overbudget_categories.append("Savings Rate Deficit")

        if net_cash_flow < 0:
            alerts.append(f"🚨 CRITICAL OVERSPENDING: Deficit of ${abs(net_cash_flow):,.2f} per month.")

        summary = BudgetSummary(
            total_income=round(income, 2),
            total_expenses=round(total_expenses, 2),
            total_needs=round(total_needs, 2),
            total_wants=round(total_wants, 2),
            total_savings_allocated=round(total_savings_allocated, 2),
            net_cash_flow=net_cash_flow,
            savings_rate_pct=savings_rate_pct,
            needs_pct=needs_pct,
            wants_pct=wants_pct,
            overbudget_categories=overbudget_categories,
            alerts=alerts
        )
        return summary
