"""
Multi-Agent Orchestrator: Coordinates agent-to-agent message passing, routing,
and execution flow for SmartBudget AI.
"""

import time
from typing import List, Dict, Any, Optional
from src.utils.schemas import UserFinancialProfile, ExpenseItem, AgentResponse
from src.rag.retriever import FinancialRAGRetriever
from src.agents.router_agent import RouterAgent
from src.agents.budget_agent import BudgetAnalysisAgent
from src.agents.advice_agent import FinancialAdviceAgent
from src.agents.goal_agent import GoalPlanningAgent

class SmartBudgetOrchestrator:
    def __init__(self, provider: str = "groq", api_key: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        
        # Initialize RAG retriever
        self.retriever = FinancialRAGRetriever()
        
        # Initialize Agents
        self.router_agent = RouterAgent(provider=provider, api_key=api_key)
        self.budget_agent = BudgetAnalysisAgent(provider=provider, api_key=api_key)
        self.advice_agent = FinancialAdviceAgent(retriever=self.retriever, provider=provider, api_key=api_key)
        self.goal_agent = GoalPlanningAgent()

    def process_financial_request(self, profile: UserFinancialProfile, user_query: str = "") -> AgentResponse:
        start_time = time.time()
        
        # Step 1: Router Agent classifies intent
        has_data = len(profile.expenses) > 0 or profile.monthly_income > 0
        route = self.router_agent.route(user_query or "Analyze my monthly budget", has_financial_data=has_data)
        
        # Step 2: Budget Analysis Agent computes structured message (Agent 1)
        budget_summary = self.budget_agent.analyze_profile(profile)
        
        # Step 3: Agent-to-Agent Transfer -> Financial Advice Agent (Agent 2) consumes Agent 1 output + RAG
        advice_text, reflection_notes, rag_context, actionable_steps = self.advice_agent.generate_advice(
            summary=budget_summary,
            user_query=user_query
        )
        
        # Step 4: Optional Goal Planning Agent calculation
        if profile.savings_goal > 0:
            monthly_avail = max(0.0, budget_summary.net_cash_flow)
            goal_res = self.goal_agent.calculate_goal_projection(
                target_amount=profile.savings_goal,
                monthly_contribution=monthly_avail,
                current_savings=profile.current_savings
            )
            actionable_steps.append(goal_res["message"])

        latency_ms = round((time.time() - start_time) * 1000, 2)
        
        return AgentResponse(
            route_taken=route,
            budget_summary=budget_summary,
            rag_context=rag_context,
            financial_advice=advice_text,
            reflection_notes=reflection_notes,
            actionable_steps=actionable_steps,
            model_used=f"{self.provider.upper()} ({self.advice_agent.model})",
            latency_ms=latency_ms
        )
