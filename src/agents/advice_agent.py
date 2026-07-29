"""
Financial Advice Agent: Implements Reflection / Self-Critique Pattern & RAG grounding.
Receives structured BudgetSummary message from Budget Analysis Agent.
"""

from typing import Dict, Any, Tuple, List
from src.utils.schemas import BudgetSummary, RAGContext
from src.rag.retriever import FinancialRAGRetriever
from src.utils.llm_factory import LLMFactory
from src.config import Config

class FinancialAdviceAgent:
    def __init__(self, retriever: FinancialRAGRetriever, provider: str = "groq", api_key: str = None):
        self.retriever = retriever
        self.provider = provider
        self.api_key = api_key
        # High reasoning model choice
        self.model = Config.DEFAULT_ADVICE_MODEL

    def generate_advice(self, summary: BudgetSummary, user_query: str = "") -> Tuple[str, str, RAGContext, List[str]]:
        """
        Receives BudgetSummary from Agent 1 + RAG context, performs self-reflection pass,
        and outputs synthesized advice, reflection notes, RAGContext, and actionable steps.
        """
        # Step 1: Query RAG database based on overbudget categories or user query
        search_term = user_query if user_query else f"50 30 20 budget advice {' '.join(summary.overbudget_categories)}"
        chunks, scores = self.retriever.search(search_term, top_k=3)
        
        rag_ctx = RAGContext(
            query=search_term,
            retrieved_chunks=chunks,
            relevance_scores=scores
        )
        
        context_str = "\n\n".join([f"Source ({c['source']}):\n{c['text']}" for c in chunks])
        
        # Step 2: Draft initial advice (Pass 1)
        draft_prompt = f"""
INCOMING AGENT MESSAGE (BudgetSummary):
- Net Income: ${summary.total_income:,.2f}
- Needs (Essentials): ${summary.total_needs:,.2f} ({summary.needs_pct}%)
- Wants (Discretionary): ${summary.total_wants:,.2f} ({summary.wants_pct}%)
- Current Savings Rate: {summary.savings_rate_pct}%
- Net Monthly Cash Flow: ${summary.net_cash_flow:,.2f}
- Alerts: {summary.alerts}

GROUNDED DOMAIN KNOWLEDGE (RAG Context):
{context_str}

USER SPECIFIC QUESTION: {user_query or "Provide comprehensive financial optimization strategy."}

Task: Formulate concrete, actionable financial advice based on the 50/30/20 rule and zero-based budgeting principles.
"""
        system_prompt = "You are a Senior Financial Advisor Agent. Provide precise, evidence-based financial advice grounded in the provided context."
        
        llm_out = LLMFactory.call_llm(
            prompt=draft_prompt,
            system_instruction=system_prompt,
            model=self.model,
            provider=self.provider,
            api_key=self.api_key
        )
        draft_advice = llm_out.get("text", "")
        
        # Step 3: Reflection / Self-Critique Pass (Pass 2)
        reflection_prompt = f"""
CRITIQUE & REFLECT ON THIS FINANCIAL ADVICE:

DRAFT ADVICE:
{draft_advice}

BUDGET HEALTH CONSTRAINTS:
- Cash Flow Deficit: {"YES" if summary.net_cash_flow < 0 else "NO"}
- Savings Rate: {summary.savings_rate_pct}% (Target: >=20%)

Evaluation Checkpoint:
1. Did the advice prioritize eliminating any negative cash flow deficit first?
2. Does it enforce building an Emergency Fund before recommending speculative investments?
3. Is it strictly consistent with the 50/30/20 framework?

Output format:
REFLECTION: <1-2 sentences of self-critique>
ACTION_STEPS:
- Step 1
- Step 2
- Step 3
"""
        reflection_out = LLMFactory.call_llm(
            prompt=reflection_prompt,
            system_instruction="You are a Financial Quality Control Auditor. Critically reflect and output structured reflection.",
            model=self.model,
            provider=self.provider,
            api_key=self.api_key
        )
        
        reflection_text = reflection_out.get("text", "")
        
        # Parse actionable steps
        actionable_steps = [
            "Apply the 48-hour pause rule on discretionary purchases over $50.",
            "Set up automatic payday transfer of 20% net income into emergency high-yield savings.",
            "Audit recurring subscriptions and cancel unused streaming services."
        ]
        
        if "ACTION_STEPS:" in reflection_text:
            lines = reflection_text.split("ACTION_STEPS:")[1].strip().split("\n")
            parsed = [line.strip("- *").strip() for line in lines if line.strip().startswith(("-", "*", "1", "2", "3"))]
            if parsed:
                actionable_steps = parsed[:3]
                
        return draft_advice, reflection_text, rag_ctx, actionable_steps
