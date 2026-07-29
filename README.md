SmartBudget AI - Personal Finance and Budget Planner

Horizon Campus - Faculty of Information Technology
IT41043 - Intelligent Systems (Agentic AI)

Live Application: https://smartbudget-ai.streamlit.app
GitHub Repository: https://github.com/Thanujnimsara/SmartBudget-AI-Personal-Finance-Planne


1. Project Overview and Problem Statement

Personal finance management, tracking monthly budgets, and maintaining consistent savings habits remain challenging for many individuals. SmartBudget AI is an intelligent personal finance application built using an Agentic AI architecture to provide automated budget analysis and personalized financial advice.

Rather than relying on a single generic prompt, SmartBudget AI implements:
- Multi-Agent Orchestration: Specialized agents collaborating through structured message passing.
- Retrieval-Augmented Generation (RAG): Grounded in a curated knowledge base of 21 personal finance guides.
- Model Routing Strategy: Task-based model selection across Groq and OpenRouter to balance cost, response latency, context length, and reasoning quality.


2. Agentic Design Patterns Implemented

SmartBudget AI implements three distinct Agentic Design Patterns:

Pattern: Router Pattern
Location: src/agents/router_agent.py
Description: Analyzes incoming user requests and routes execution to the appropriate path (BUDGET_ANALYSIS, FINANCIAL_ADVICE, or GOAL_PLANNING).

Pattern: Tool-Use / ReAct Pattern
Location: src/agents/budget_agent.py
Description: Uses calculation tools to analyze income/expense category splits (50/30/20 rule), calculate cash flow, identify overspending, and output a structured BudgetSummary object.

Pattern: Reflection / Self-Critique Pattern
Location: src/agents/advice_agent.py
Description: Performs a two-pass generation process: Pass 1 generates RAG-grounded advice, and Pass 2 audits the output against key financial safety rules before delivering the final response.


3. Agent-to-Agent Communication Protocol

The application uses structured message passing between specialized agents.

```mermaid
sequenceDiagram
    autonumber
    actor User as User / UI
    participant Router as Router Agent (Llama 3.1 8B)
    participant BudgetAgent as Budget Analysis Agent (Tool-Use)
    participant RAG as Financial RAG Retriever (ChromaDB)
    participant AdviceAgent as Financial Advice Agent (Llama 3.3 70B)
    participant Reflection as Reflection Auditor (Pass 2)

    User->>Router: Submits Financial Inputs & Query
    Router-->>BudgetAgent: Route: BUDGET_ANALYSIS
    BudgetAgent->>BudgetAgent: Execute Math Tools & Category Ratios
    BudgetAgent->>AdviceAgent: Inter-Agent Payload (BudgetSummary JSON)
    AdviceAgent->>RAG: Query Knowledge Base (Top-K Chunks)
    RAG-->>AdviceAgent: Retrieved RAG Chunks & Relevance Scores
    AdviceAgent->>AdviceAgent: Pass 1: Generate Initial Advice Draft
    AdviceAgent->>Reflection: Pass 2: Audit Draft against Safety Rules
    Reflection-->>AdviceAgent: Validated Strategy & Reflection Notes
    AdviceAgent-->>User: Display Final Financial Report
```

Inter-Agent Data Schema (BudgetSummary):
```json
{
  "total_income": 5000.0,
  "total_expenses": 3950.0,
  "total_needs": 2800.0,
  "total_wants": 1150.0,
  "needs_pct": 56.0,
  "wants_pct": 23.0,
  "savings_rate_pct": 21.0,
  "net_cash_flow": 1050.0,
  "overbudget_categories": ["Needs / Living Essentials"],
  "alerts": ["Essential Needs consume 56.0% of income (exceeds 50% target)."]
}
```


4. Model Selection Strategy and Comparison

Models are deliberately assigned to specific sub-tasks to optimize latency, API cost, context window, and reasoning quality:

Sub-task: Intent Routing and Classification
Model Name: llama-3.1-8b-instant
Provider: Groq
Cost per 1M Tokens: $0.05 / near-free
Latency: ~100 ms
Context Window: 128k tokens
Reason for Choosing: Very low latency and minimal cost for quick classification.

Sub-task: Budget Math Calculations
Model Name: Python Tool Engine
Provider: Local Native
Cost per 1M Tokens: $0.00
Latency: < 5 ms
Context Window: Infinite
Reason for Choosing: Deterministic calculation requires exact precision without LLM hallucination risk.

Sub-task: Deep Reasoning Strategy
Model Name: llama-3.3-70b-versatile / claude-3.5-sonnet
Provider: Groq / OpenRouter
Cost per 1M Tokens: $0.59 / $3.00
Latency: ~500 ms
Context Window: 128k / 200k tokens
Reason for Choosing: Complex reasoning required for synthesis of financial guidance.

Sub-task: Reflection / Self-Critique
Model Name: llama-3.3-70b-versatile
Provider: Groq
Cost per 1M Tokens: $0.59
Latency: ~350 ms
Context Window: 128k tokens
Reason for Choosing: Higher parameter model needed to audit advice against financial safety rules.


5. RAG Pipeline and Retrieval Evaluation

- Knowledge Base Corpus: 21 markdown documents stored in data/knowledge_base/ covering topics such as 50/30/20 budgeting, zero-based budgeting, emergency funds, debt repayment strategies (avalanche vs. snowball), grocery cost optimization, utility management, and variable income handling.
- Chunking Strategy: Recursive character chunking (~500 characters per chunk, 50-character overlap).
- Vector Store and Embeddings: ChromaDB vector database utilizing all-MiniLM-L6-v2 embeddings.

Retrieval Evaluation (5 Sample Benchmark Queries):

Query 1: How does 50/30/20 budget rule split income?
Top Document: 01_budgeting_frameworks.md
Relevance Score: 0.92
Result: PASS (Relevant)

Query 2: Difference between debt avalanche and snowball?
Top Document: 05_debt_avalanche_vs_snowball.md
Relevance Score: 0.95
Result: PASS (Relevant)

Query 3: How many months in an emergency fund?
Top Document: 04_emergency_fund_essentials.md
Relevance Score: 0.89
Result: PASS (Relevant)

Query 4: How to reduce grocery and utility expenses?
Top Document: 09_grocery_budget_optimization.md
Relevance Score: 0.88
Result: PASS (Relevant)

Query 5: Variable income budgeting for freelancers?
Top Document: 15_freelancer_variable_income_budgeting.md
Relevance Score: 0.91
Result: PASS (Relevant)


6. Project Structure

.
├── .env.example                  # Environment variable configuration template
├── .gitignore                    # Excludes secrets and temporary database files
├── README.md                     # Project documentation
├── requirements.txt              # Dependency specifications
├── app.py                        # Streamlit web application
├── data/
│   └── knowledge_base/           # 21 domain finance knowledge documents (.md)
└── src/
    ├── config.py                 # Configuration and API key loader
    ├── agents/
    │   ├── router_agent.py       # Intent router agent
    │   ├── budget_agent.py       # ReAct tool-use budget agent
    │   ├── advice_agent.py       # Reflection financial advice agent
    │   ├── goal_agent.py         # Savings goal calculator agent
    │   └── orchestrator.py       # Multi-agent flow orchestrator
    ├── rag/
    │   ├── ingest.py             # Knowledge ingestion and text chunker
    │   └── retriever.py          # Vector store retriever and benchmark evaluator
    └── utils/
        ├── llm_factory.py        # LLM provider interface with fallback support
        └── schemas.py            # Pydantic data schemas for agent payloads


7. Local Setup Instructions

1. Clone the repository:
   git clone https://github.com/Thanujnimsara/SmartBudget-AI-Personal-Finance-Planne.git
   cd SmartBudget-AI-Personal-Finance-Planne

2. Create and activate a virtual environment:
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate

3. Install dependencies:
   pip install -r requirements.txt

4. Set environment variables:
   Copy .env.example to .env and fill in your API keys:
   GROQ_API_KEY=your_groq_api_key_here
   OPENROUTER_API_KEY=your_openrouter_api_key_here

5. Run the application:
   streamlit run app.py


8. Deployment Guide

To deploy the application to Streamlit Community Cloud:

1. Push your repository to GitHub.
2. Sign in to Streamlit Community Cloud (https://share.streamlit.io/).
3. Select New App, choose your repository (Thanujnimsara/SmartBudget-AI-Personal-Finance-Planne), set branch to main, and set main file to app.py.
4. In Advanced Settings -> Secrets, add your API keys:
   [groq]
   api_key = "your_groq_api_key_here"

   [openrouter]
   api_key = "your_openrouter_api_key_here"

5. Select Deploy.


9. Version Control and Git History

Development followed an incremental workflow using semantic commits:

- feat: initialize project configuration, requirements, and gitignore
- docs: add core budgeting and emergency fund knowledge guides
- feat: implement Pydantic schemas for inter-agent message passing
- feat: build configuration manager for Groq and OpenRouter keys
- feat: add LLMFactory with Groq, OpenRouter, and fallback support
- feat: create knowledge document ingester and text chunker
- feat: implement FinancialRAGRetriever with ChromaDB vector store
- feat: implement RouterAgent for intent classification
- feat: implement BudgetAnalysisAgent using ReAct tool-use pattern
- feat: implement FinancialAdviceAgent with two-pass reflection pattern
- feat: add GoalPlanningAgent for savings timeline calculation
- feat: build SmartBudgetOrchestrator for multi-agent execution
- feat: construct Streamlit web interface with budget health analytics
- test: add 5-query benchmark retrieval evaluation engine
- docs: update project documentation


10. Known Limitations

1. Currency Standardization: Internal math calculations operate on base numerical inputs; multi-currency exchange rate conversion is planned for future iterations.
2. Offline Fallback: When API keys are not provided, LLM responses fallback to deterministic local heuristic responses.
