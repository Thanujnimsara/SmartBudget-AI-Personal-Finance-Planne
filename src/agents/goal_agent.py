"""
Goal Planning Agent: Calculates savings goal timelines and projects milestones.
"""

import math
from typing import Dict, Any

class GoalPlanningAgent:
    def calculate_goal_projection(self, target_amount: float, monthly_contribution: float, current_savings: float = 0.0) -> Dict[str, Any]:
        """
        Calculates time required to reach savings target based on monthly cash allocation.
        """
        remaining = max(0.0, target_amount - current_savings)
        
        if remaining == 0:
            return {
                "months_required": 0,
                "years_required": 0.0,
                "message": "🎉 Target savings goal already achieved!"
            }
            
        if monthly_contribution <= 0:
            return {
                "months_required": float("inf"),
                "years_required": float("inf"),
                "message": "⚠️ Monthly contribution must be greater than zero to reach target."
            }
            
        months = math.ceil(remaining / monthly_contribution)
        years = round(months / 12.0, 1)
        
        return {
            "target_amount": target_amount,
            "current_savings": current_savings,
            "monthly_contribution": monthly_contribution,
            "months_required": months,
            "years_required": years,
            "message": f"At ${monthly_contribution:,.2f}/month, you will reach your ${target_amount:,.2f} goal in approximately {months} months ({years} years)."
        }
