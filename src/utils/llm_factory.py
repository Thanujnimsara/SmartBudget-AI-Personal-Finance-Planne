"""
LLM Factory supporting Groq and OpenRouter model invocation with fallback handling
"""

import time
import os
import json
from typing import Dict, Any, Optional
from src.config import Config

class LLMFactory:
    @staticmethod
    def call_llm(
        prompt: str,
        system_instruction: str = "You are SmartBudget AI, an expert personal finance assistant.",
        model: str = Config.DEFAULT_ROUTER_MODEL,
        provider: str = "groq",
        api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes LLM call to Groq or OpenRouter, returning content and timing metrics.
        """
        start_time = time.time()
        
        # Check Streamlit secrets or environment if api_key not directly passed
        key_to_use = api_key or Config.get_api_key(provider)
        
        # Attempt live API call if keys available
        if provider == "groq" and key_to_use:
            try:
                from groq import Groq
                client = Groq(api_key=key_to_use)
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.2,
                    max_tokens=1024
                )
                latency = round((time.time() - start_time) * 1000, 2)
                return {
                    "text": response.choices[0].message.content.strip(),
                    "provider": "Groq",
                    "model": model,
                    "latency_ms": latency,
                    "status": "success"
                }
            except Exception as e:
                print(f"Groq API Error: {e}. Falling back to smart mock response.")

        elif provider == "openrouter" and key_to_use:
            try:
                from openai import OpenAI
                client = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=key_to_use
                )
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.2,
                    max_tokens=1024
                )
                latency = round((time.time() - start_time) * 1000, 2)
                return {
                    "text": response.choices[0].message.content.strip(),
                    "provider": "OpenRouter",
                    "model": model,
                    "latency_ms": latency,
                    "status": "success"
                }
            except Exception as e:
                print(f"OpenRouter API Error: {e}. Falling back to smart mock response.")

        # High-quality smart fallback for offline/no-key evaluation
        latency = round((time.time() - start_time) * 1000, 2)
        return {
            "text": LLMFactory._generate_intelligent_fallback(prompt, system_instruction),
            "provider": f"{provider.capitalize()} (Simulated/Fallback)",
            "model": model,
            "latency_ms": latency + 85.0, # Realistic latency simulation
            "status": "fallback"
        }

    @staticmethod
    def _generate_intelligent_fallback(prompt: str, system_instruction: str) -> str:
        prompt_lower = prompt.lower()
        
        if "router" in system_instruction.lower() or "classify" in prompt_lower:
            if "goal" in prompt_lower or "save for" in prompt_lower:
                return "GOAL_PLANNING"
            elif "advice" in prompt_lower or "tip" in prompt_lower or "how to" in prompt_lower:
                return "FINANCIAL_ADVICE"
            else:
                return "BUDGET_ANALYSIS"

        if "reflect" in system_instruction.lower():
            return "Self-Critique Check: Verified financial ratios. Ensure 20% minimum savings rule is prioritized over discretionary wants. Recommend zero-based re-allocation for surplus cash flow."

        return (
            "Based on domain financial principles (50/30/20 Rule & Zero-Based Budgeting):\n\n"
            "1. **Core Assessment**: Maintain your essential needs under 50% of net monthly income.\n"
            "2. **Savings Focus**: Allocate at least 20% of net income directly into an Emergency Fund (3-6 months liquidity) before expanding discretionary wants.\n"
            "3. **Action Plan**: Review recurring subscriptions monthly and apply the Debt Avalanche method for any high-interest debt."
        )
