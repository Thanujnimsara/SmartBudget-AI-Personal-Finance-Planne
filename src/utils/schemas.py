"""
Structured Schemas for Agent-to-Agent Communication and Data Exchange
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field

class ExpenseItem(BaseModel):
    category: str = Field(description="Expense category: Housing, Utilities, Groceries, Transport, Dining, Entertainment, Debt, Savings, Misc")
    amount: float = Field(description="Amount spent in local currency")
    is_essential: bool = Field(default=True, description="Whether this expenditure is considered an essential need")

class UserFinancialProfile(BaseModel):
    monthly_income: float = Field(description="Total net take-home monthly income")
    expenses: List[ExpenseItem] = Field(default_factory=list, description="List of user expense items")
    savings_goal: float = Field(default=0.0, description="Target monthly savings amount")
    current_savings: float = Field(default=0.0, description="Current emergency/savings balance")

class BudgetSummary(BaseModel):
    total_income: float
    total_expenses: float
    total_needs: float
    total_wants: float
    total_savings_allocated: float
    net_cash_flow: float
    savings_rate_pct: float
    needs_pct: float
    wants_pct: float
    overbudget_categories: List[str]
    alerts: List[str]

class RAGContext(BaseModel):
    query: str
    retrieved_chunks: List[Dict[str, Any]]
    relevance_scores: List[float]

class AgentResponse(BaseModel):
    route_taken: str
    budget_summary: Optional[BudgetSummary] = None
    rag_context: Optional[RAGContext] = None
    financial_advice: str
    reflection_notes: str
    actionable_steps: List[str]
    model_used: str
    latency_ms: float
