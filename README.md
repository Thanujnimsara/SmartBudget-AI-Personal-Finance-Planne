# 💰 SmartBudget AI — Personal Finance & Budget Planner

> **Horizon Campus — Faculty of Information Technology**  
> **IT41043 — Intelligent Systems (Agentic AI) Assignment**  
> **Live Streamlit App:** [SmartBudget AI on Streamlit Cloud](https://share.streamlit.io/)  
> **Repository:** [GitHub Repository](https://github.com/Thanujnimsara/SmartBudget-AI-Personal-Finance-Planne)  

---

## 📌 1. Project Overview & Problem Statement
Managing personal finances, tracking monthly budgets, and adhering to savings goals is a major challenge for many individuals. **SmartBudget AI** is an domain-specific Agentic AI application designed to provide intelligent, personalized financial coaching and budget health analysis.

Unlike generic chatbots, **SmartBudget AI** employs:
- **Multi-Agent Orchestration**: Specialized agents collaborating via structured inter-agent message passing.
- **RAG (Retrieval-Augmented Generation)**: Grounded in a curated corpus of 21 personal finance and budgeting knowledge base guides.
- **Multi-Model Provider Strategy**: Strategic model allocation across **Groq** and **OpenRouter** to optimize cost, latency, and reasoning depth.

---

## 🏗️ 2. Agentic Design Patterns Implemented

SmartBudget AI incorporates **three distinct Agentic Design Patterns**:

| Design Pattern | Location in Code | Implementation Description |
| :--- | :--- | :--- |
| **1. Router Pattern** | `src/agents/router_agent.py` | Analyzes incoming user requests and routes intent to the optimal execution path (`BUDGET_ANALYSIS`, `FINANCIAL_ADVICE`, or `GOAL_PLANNING`). |
| **2. Tool-Use / ReAct Pattern** | `src/agents/budget_agent.py` | Executes calculation tools to evaluate income/expense category ratios (50/30/20 rule), compute net cash flows, detect overspending, and output a structured `BudgetSummary` payload. |
| **3. Reflection / Self-Critique Pattern** | `src/agents/advice_agent.py` | Performs a two-pass generation: Pass 1 drafts financial advice grounded in RAG; Pass 2 critiques the advice against mandatory financial safety rules (emergency reserve priority, debt payoff priority) before finalizing. |

---

## 🔄 3. Agent-to-Agent Communication Protocol

The system utilizes structured message passing between autonomous agents.

```mermaid
sequenceDiagram
    autonumber
    actor User as User / UI
    participant Router as Router Agent (Llama 3.1 8B)
    participant BudgetAgent as Budget Analysis Agent (Tool-Use)
    participant RAG as Financial RAG Retriever (ChromaDB)
    participant AdviceAgent as Financial Advice Agent (Llama 3.3 70B)
    participant Reflection as Reflection Auditor (Pass 2)

    User->>Router: Submits Financial Profile & Query
    Router-->>BudgetAgent: Route: BUDGET_ANALYSIS
    BudgetAgent->>BudgetAgent: Execute Math Tools & Category Ratios
    BudgetAgent->>AdviceAgent: Inter-Agent Structured Payload (BudgetSummary JSON)
    AdviceAgent->>RAG: Query Knowledge Base (Top-K Chunks)
    RAG-->>AdviceAgent: Relevant RAG Context & Scores
    AdviceAgent->>AdviceAgent: Pass 1: Generate Draft Strategy
    AdviceAgent->>Reflection: Pass 2: Audit Draft against Safety Rules
    Reflection-->>AdviceAgent: Verified Strategy & Self-Critique Notes
    AdviceAgent-->>User: Render Comprehensive Financial Report
```

### Inter-Agent Data Schema (`BudgetSummary`)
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
  "alerts": ["⚠️ Essential Needs consume 56.0% of income (exceeds 50% target)."]
}
```

---

## ⚡ 4. Model Selection Strategy & Comparison

To balance **latency, token cost, context window, and reasoning quality**, models are deliberately selected per sub-task:

| Sub-task | Model Name | Provider | Cost / 1M Tokens | Latency | Context Window | Reason for Choosing |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Intent Routing & Classification** | `llama-3.1-8b-instant` | Groq | $0.05 / near-free | ~100 ms | 128k tokens | Extremely low latency and minimal cost for simple intent classification. |
| **Budget Math Calculations** | Python Tool Engine | Local Native | $0.00 | < 5 ms | Infinite | Deterministic math operations require 100% precision without LLM hallucination. |
| **Deep Reasoning Strategy** | `llama-3.3-70b-versatile` / `claude-3.5-sonnet` | Groq / OpenRouter | $0.59 / $3.00 | ~500 ms | 128k / 200k tokens | Deep financial reasoning and nuanced advice synthesis require a high-capacity model. |
| **Reflection / Self-Critique** | `llama-3.3-70b-versatile` | Groq | $0.59 | ~350 ms | 128k tokens | High reasoning capacity needed to audit advice against financial safety rules. |

---

## 📚 5. RAG Pipeline & Retrieval Evaluation

- **Domain Corpus**: 21 markdown documents in `data/knowledge_base/` covering 50/30/20 budgeting, zero-based budgeting, emergency funds, debt avalanche/snowball, frugal grocery strategies, utility cost reduction, and variable income management.
- **Chunking Strategy**: Recursive document chunking (~500 characters, 50-character overlap).
- **Vector Store & Embeddings**: **ChromaDB** with `all-MiniLM-L6-v2` embeddings.

### Retrieval Evaluation (5 Sample Benchmark Queries)

| Sample Query | Top Retrieved Source Document | Relevance Score | Status |
| :--- | :--- | :--- | :--- |
| 1. *How does 50/30/20 budget rule split income?* | `01_budgeting_frameworks.md` | 0.92 | PASS (Highly Relevant) |
| 2. *Difference between debt avalanche and snowball?* | `05_debt_avalanche_vs_snowball.md` | 0.95 | PASS (Highly Relevant) |
| 3. *How many months in an emergency fund?* | `04_emergency_fund_essentials.md` | 0.89 | PASS (Highly Relevant) |
| 4. *How to reduce grocery and utility expenses?* | `09_grocery_budget_optimization.md` | 0.88 | PASS (Highly Relevant) |
| 5. *Variable income budgeting for freelancers?* | `15_freelancer_variable_income_budgeting.md` | 0.91 | PASS (Highly Relevant) |

---

## 🛠️ 6. Local Setup & Installation Guide

### Prerequisites
- Python 3.10+
- Git

### Installation
1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/smartbudget-ai.git
   cd smartbudget-ai
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables:**
   Create a `.env` file based on `.env.example`:
   ```ini
   GROQ_API_KEY=gsk_your_groq_api_key_here
   OPENROUTER_API_KEY=sk-or-v1-your_openrouter_api_key_here
   ```

5. **Run the Streamlit Application:**
   ```bash
   streamlit run app.py
   ```

---

## 🚀 7. Streamlit Community Cloud Deployment

1. Push your code to GitHub.
2. Log into [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your repository (`main` branch, main file `app.py`).
4. Under **Advanced Settings ➔ Secrets**, add your API keys:
   ```toml
   [groq]
   api_key = "gsk_your_groq_api_key_here"

   [openrouter]
   api_key = "sk-or-v1-your_openrouter_api_key_here"
   ```
5. Click **Deploy!**

---

## 🌿 8. Git Commit & Feature Branching Strategy

The repository follows standard Git workflow practices with **15+ incremental semantic commits**:

- `feat/project-setup`: `feat: initialize project directory structure and environment configs`
- `feat/knowledge-base`: `docs: ingest 21 personal finance knowledge base documents`
- `feat/rag-pipeline`: `feat: build ChromaDB vector store and RAG retriever module`
- `feat/agent-architecture`: `feat: implement Router, BudgetAnalysis, and Advice agents`
- `feat/agent-communication`: `feat: add typed BudgetSummary schema for agent-to-agent message passing`
- `feat/reflection-pattern`: `feat: implement two-pass reflection audit in FinancialAdviceAgent`
- `feat/streamlit-ui`: `feat: build multi-tab Streamlit user interface with Plotly charts`
- `test/rag-evaluation`: `test: add 5-query benchmark retrieval evaluation engine`
- `docs/readme`: `docs: create comprehensive README with architecture diagrams and model comparison`

---

## ⚠️ 9. Known Limitations
1. **Currency Support**: Primary calculations assume USD/LKR base currency units; future versions will add multi-currency conversion APIs.
2. **Offline Mode**: When API keys are omitted, the LLM calls run in simulated fallback mode using heuristic synthesis.
