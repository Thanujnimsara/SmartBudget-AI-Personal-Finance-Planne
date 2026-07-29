"""
Router Agent: Implements Router Pattern to analyze request intent and select execution flow.
"""

from src.utils.llm_factory import LLMFactory
from src.config import Config

class RouterAgent:
    def __init__(self, provider: str = "groq", api_key: str = None):
        self.provider = provider
        self.api_key = api_key
        # Model: Llama 3.1 8B Instant (Groq) for ultra-fast low-cost routing
        self.model = Config.DEFAULT_ROUTER_MODEL

    def route(self, user_text: str, has_financial_data: bool = True) -> str:
        """
        Routes query into: BUDGET_ANALYSIS, FINANCIAL_ADVICE, or GOAL_PLANNING
        """
        if has_financial_data:
            system_prompt = (
                "You are an intent router for a personal finance system. "
                "Classify the input into exactly one of these tokens:\n"
                "- BUDGET_ANALYSIS (if user is submitting income/expense data or asking for budget health breakdown)\n"
                "- FINANCIAL_ADVICE (if user is asking general personal finance questions or debt/savings advice)\n"
                "- GOAL_PLANNING (if user is asking about achieving a specific target savings goal or timeframe)\n"
                "Respond ONLY with the category token."
            )
            
            result = LLMFactory.call_llm(
                prompt=user_text,
                system_instruction=system_prompt,
                model=self.model,
                provider=self.provider,
                api_key=self.api_key
            )
            
            token = result.get("text", "").strip().upper()
            if "GOAL" in token:
                return "GOAL_PLANNING"
            elif "ADVICE" in token:
                return "FINANCIAL_ADVICE"
            else:
                return "BUDGET_ANALYSIS"
                
        return "FINANCIAL_ADVICE"
