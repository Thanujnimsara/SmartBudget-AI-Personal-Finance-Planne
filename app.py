"""
SmartBudget AI - Personal Finance & Budget Planner
Streamlit Web Application built with Agentic AI Architecture, RAG Pipeline, and Multi-Model Selection.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import json

from src.utils.schemas import UserFinancialProfile, ExpenseItem
from src.agents.orchestrator import SmartBudgetOrchestrator
from src.config import Config

# Page Configuration
st.set_page_config(
    page_title="SmartBudget AI - Agentic Finance Planner",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Glassmorphism Theme)
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4F46E5, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #9CA3AF;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #1E293B;
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .agent-box {
        background-color: #0F172A;
        border-left: 4px solid #6366F1;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1rem;
    }
    .reflection-box {
        background-color: #1E1B4B;
        border-left: 4px solid #A855F7;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding-left: 16px;
        padding-right: 16px;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "profile" not in st.session_state:
    st.session_state.profile = UserFinancialProfile(
        monthly_income=4500.0,
        expenses=[
            ExpenseItem(category="Housing Rent", amount=1500.0, is_essential=True),
            ExpenseItem(category="Utilities & Gas", amount=300.0, is_essential=True),
            ExpenseItem(category="Groceries", amount=600.0, is_essential=True),
            ExpenseItem(category="Transport / Fuel", amount=350.0, is_essential=True),
            ExpenseItem(category="Restaurant Dining", amount=650.0, is_essential=False),
            ExpenseItem(category="Entertainment & Subscriptions", amount=300.0, is_essential=False),
            ExpenseItem(category="Emergency Savings", amount=400.0, is_essential=True)
        ],
        savings_goal=10000.0,
        current_savings=2500.0
    )

# Sidebar Configuration
st.sidebar.image("https://img.icons8.com/isometric-folders/100/financial-growth-analysis.png", width=80)
st.sidebar.title("SmartBudget AI Settings")

provider = st.sidebar.selectbox("Select Model Provider", ["groq", "openrouter"], index=0)

# Fetch key from environment or secrets or user input
env_key = Config.get_api_key(provider)
if not env_key:
    try:
        if provider in st.secrets:
            env_key = st.secrets[provider].get("api_key", "")
    except Exception:
        env_key = ""

api_key = st.sidebar.text_input(
    f"{provider.upper()} API Key",
    value=env_key,
    type="password",
    help="Provided API key will be used for live agent inference. Leave blank to run resilient fallback mode."
)

st.sidebar.markdown("---")
st.sidebar.subheader("Presets & Scenarios")

preset = st.sidebar.radio("Load Sample Financial Profile:", ["Custom Inputs", "Balanced Earner", "High Discretionary Overspender", "Freelancer Low Income"])

if preset == "Balanced Earner":
    st.session_state.profile = UserFinancialProfile(
        monthly_income=5000.0,
        expenses=[
            ExpenseItem(category="Housing Rent", amount=1600.0, is_essential=True),
            ExpenseItem(category="Utilities", amount=300.0, is_essential=True),
            ExpenseItem(category="Groceries", amount=600.0, is_essential=True),
            ExpenseItem(category="Transport", amount=300.0, is_essential=True),
            ExpenseItem(category="Dining Out", amount=400.0, is_essential=False),
            ExpenseItem(category="Subscriptions", amount=150.0, is_essential=False),
            ExpenseItem(category="Emergency Savings", amount=1000.0, is_essential=True)
        ],
        savings_goal=15000.0,
        current_savings=5000.0
    )
elif preset == "High Discretionary Overspender":
    st.session_state.profile = UserFinancialProfile(
        monthly_income=4000.0,
        expenses=[
            ExpenseItem(category="Luxury Apartment", amount=2100.0, is_essential=True),
            ExpenseItem(category="Utilities", amount=350.0, is_essential=True),
            ExpenseItem(category="Organic Groceries", amount=700.0, is_essential=True),
            ExpenseItem(category="Nightlife & Fine Dining", amount=950.0, is_essential=False),
            ExpenseItem(category="Designer Apparel", amount=450.0, is_essential=False),
            ExpenseItem(category="Gym & Spa", amount=200.0, is_essential=False)
        ],
        savings_goal=8000.0,
        current_savings=500.0
    )
elif preset == "Freelancer Low Income":
    st.session_state.profile = UserFinancialProfile(
        monthly_income=2800.0,
        expenses=[
            ExpenseItem(category="Shared Rent", amount=900.0, is_essential=True),
            ExpenseItem(category="Utilities & Fiber", amount=220.0, is_essential=True),
            ExpenseItem(category="Staple Groceries", amount=400.0, is_essential=True),
            ExpenseItem(category="Public Transport", amount=150.0, is_essential=True),
            ExpenseItem(category="Takeouts", amount=250.0, is_essential=False),
            ExpenseItem(category="Emergency Savings", amount=200.0, is_essential=True)
        ],
        savings_goal=5000.0,
        current_savings=1200.0
    )

# Main Application Header
st.markdown('<div class="main-title">SmartBudget AI — Personal Finance Planner</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Intelligent Multi-Agent System (Router, ReAct Tool-Use, Reflection) with Domain RAG & Groq/OpenRouter Integration</div>', unsafe_allow_html=True)

# Instantiate Multi-Agent Orchestrator
@st.cache_resource
def get_orchestrator(provider_choice, key_choice):
    return SmartBudgetOrchestrator(provider=provider_choice, api_key=key_choice)

orchestrator = SmartBudgetOrchestrator(provider=provider, api_key=api_key)

# Execute Multi-Agent Workflow
response = orchestrator.process_financial_request(st.session_state.profile)

# Main Tabs Navigation
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Budget Health & Analytics",
    "🤖 Multi-Agent Advisory & Reflection",
    "📚 RAG Knowledge Base & Evaluator",
    "🔄 Architecture & Model Router",
    "🎯 Savings Goal Calculator"
])

# TAB 1: Budget Health & Analytics
with tab1:
    st.subheader("Financial Overview & 50/30/20 Breakdown")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Net Monthly Income", f"${response.budget_summary.total_income:,.2f}")
    with col2:
        st.metric("Total Expenses", f"${response.budget_summary.total_expenses:,.2f}")
    with col3:
        st.metric("Net Monthly Cash Flow", f"${response.budget_summary.net_cash_flow:,.2f}", delta=f"{response.budget_summary.net_cash_flow:,.2f}")
    with col4:
        st.metric("Savings Rate", f"{response.budget_summary.savings_rate_pct}%", delta="Target: ≥20%")

    if response.budget_summary.alerts:
        st.markdown("### ⚠️ Active Financial Health Alerts")
        for alert in response.budget_summary.alerts:
            st.error(alert)
    else:
        st.success("✅ Budget aligns with recommended 50/30/20 target thresholds!")

    st.markdown("---")
    
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.subheader("50/30/20 Category Distribution")
        cat_df = pd.DataFrame({
            "Category": ["Needs (Essentials)", "Wants (Discretionary)", "Savings & Reserve"],
            "Amount": [
                response.budget_summary.total_needs,
                response.budget_summary.total_wants,
                max(0.0, response.budget_summary.net_cash_flow + response.budget_summary.total_savings_allocated)
            ]
        })
        fig1 = px.pie(cat_df, values="Amount", names="Category", color="Category",
                      color_discrete_map={"Needs (Essentials)": "#EF4444", "Wants (Discretionary)": "#F59E0B", "Savings & Reserve": "#10B981"},
                      hole=0.4)
        fig1.update_layout(margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig1, use_container_width=True)

    with chart_col2:
        st.subheader("Detailed Expense Items Breakdown")
        items_data = [{"Category": exp.category, "Amount ($)": exp.amount, "Type": "Essential Need" if exp.is_essential else "Discretionary Want"} for exp in st.session_state.profile.expenses]
        df_items = pd.DataFrame(items_data)
        fig2 = px.bar(df_items, x="Category", y="Amount ($)", color="Type", color_discrete_map={"Essential Need": "#3B82F6", "Discretionary Want": "#EC4899"})
        fig2.update_layout(xaxis_tickangle=-45, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("📝 Edit Financial Inputs")
    with st.expander("Update Income and Expense Line Items"):
        inc = st.number_input("Monthly Income ($)", value=st.session_state.profile.monthly_income, step=100.0)
        st.session_state.profile.monthly_income = inc
        
        st.write("Current Expenses:")
        for idx, exp in enumerate(st.session_state.profile.expenses):
            ec1, ec2, ec3 = st.columns([3, 2, 2])
            with ec1:
                new_cat = st.text_input(f"Expense #{idx+1} Name", value=exp.category, key=f"cat_{idx}")
            with ec2:
                new_amt = st.number_input(f"Amount ($)", value=exp.amount, step=50.0, key=f"amt_{idx}")
            with ec3:
                new_ess = st.checkbox("Essential?", value=exp.is_essential, key=f"ess_{idx}")
            st.session_state.profile.expenses[idx] = ExpenseItem(category=new_cat, amount=new_amt, is_essential=new_ess)

# TAB 2: Multi-Agent Advisory & Reflection
with tab2:
    st.subheader("🤖 Multi-Agent Communication & Synthesis")
    
    st.info(f"**Execution Flow**: Router Agent ({response.route_taken}) ➔ Budget Analysis Agent ➔ Agent-to-Agent Structured Message ➔ Financial Advice Agent ➔ Reflection Pass")
    
    col_a, col_b = st.columns([3, 2])
    
    with col_a:
        st.markdown('<div class="agent-box">', unsafe_allow_html=True)
        st.markdown("### 💡 Financial Strategy Advice (Agent 2 Synthesis)")
        st.markdown(response.financial_advice)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="reflection-box">', unsafe_allow_html=True)
        st.markdown("### 🔍 Reflection & Self-Critique (Pass 2)")
        st.markdown(response.reflection_notes)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_b:
        st.subheader("⚡ Actionable Recommendations")
        for step in response.actionable_steps:
            st.success(f"📌 {step}")
            
        st.subheader("📩 Inter-Agent Message Payload")
        with st.expander("View Structured BudgetSummary Payload (Agent 1 ➔ Agent 2)"):
            st.json(response.budget_summary.model_dump())

# TAB 3: RAG Knowledge Base & Evaluator
with tab3:
    st.subheader("📚 RAG Corpus Knowledge Base & Retrieval Evaluator")
    st.markdown("Knowledge Base contains **21 domain-specific personal finance documents** indexed with vector chunking.")
    
    search_query = st.text_input("Test Knowledge Retrieval Query:", value="How does the 50/30/20 budget rule split income?")
    
    if search_query:
        chunks, scores = orchestrator.retriever.search(search_query, top_k=3)
        st.markdown("### Retrieved Context Chunks & Relevance Scores:")
        for idx, (c, score) in enumerate(zip(chunks, scores)):
            st.markdown(f"**Chunk #{idx+1} — Source: `{c['source']}` (Relevance Score: `{score}`)**")
            st.info(c["text"])

    st.markdown("---")
    st.subheader("📋 Mandatory RAG Retrieval Evaluation (5 Benchmark Queries)")
    if st.button("Run 5-Query RAG Benchmark Evaluation"):
        eval_data = orchestrator.retriever.evaluate_retrieval_quality()
        df_eval = pd.DataFrame(eval_data)
        st.table(df_eval)

# TAB 4: Architecture & Model Router
with tab4:
    st.subheader("🔄 Multi-Agent System Architecture & Model Selection Strategy")
    
    st.markdown("""
    ### 1. Implemented Agentic Design Patterns
    - **Router Pattern**: Evaluates user input and routes to appropriate execution workflow (`BUDGET_ANALYSIS`, `FINANCIAL_ADVICE`, `GOAL_PLANNING`).
    - **ReAct / Tool-Use Pattern**: `BudgetAnalysisAgent` uses internal calculation tools to evaluate spending thresholds, net cash flows, and category alerts.
    - **Reflection / Self-Critique Pattern**: `FinancialAdviceAgent` conducts a two-pass critique verifying financial safety rules (emergency reserves, debt payoff) prior to final output.
    """)

    st.markdown("### 2. Model Choice Comparison Table")
    model_table = pd.DataFrame({
        "Sub-Task": ["Intent Routing & Categorization", "Budget Calculations (Tool-Use)", "Deep Reasoning & Strategy Advice", "Self-Critique / Reflection Pass"],
        "Model (Provider)": ["Llama 3.1 8B Instant (Groq)", "Rule-based Math / Llama 3.1 8B", "Llama 3.3 70B / Claude 3.5 (OpenRouter)", "Llama 3.3 70B Versatile (Groq)"],
        "Latency": ["~80 - 150 ms", "< 10 ms", "~400 - 800 ms", "~300 - 600 ms"],
        "Cost per 1M tokens": ["$0.05 / near-free", "$0.00", "$0.59 / $3.00", "$0.59"],
        "Justification": ["Very low latency, near-free token cost, ideal for lightweight routing", "Instant deterministic calculations", "High reasoning capacity required for personalized financial strategy", "High reasoning capacity required to critique financial safety compliance"]
    })
    st.table(model_table)

    st.markdown("### 3. Agent Communication Sequence")
    st.code("""
    [User Input / Profile] 
           │
           ▼
    ┌──────────────────────┐
    │     Router Agent     │ (Llama 3.1 8B - Groq)
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────┐
    │ Budget Analysis Agent│ (ReAct Tool Calculations)
    └──────────┬───────────┘
               │ [Structured BudgetSummary Message Payload]
               ▼
    ┌──────────────────────┐      ┌─────────────────────────┐
    │Financial Advice Agent│ ◄───┤ Financial RAG Retriever │ (21 Finance Docs)
    └──────────┬───────────┘      └─────────────────────────┘
               │ [Draft Advice]
               ▼
    ┌──────────────────────┐
    │ Reflection Audit Pass│ (Self-Critique Safety Rules)
    └──────────┬───────────┘
               │
               ▼
    [Final Synthesized Strategy Output]
    """, language="text")

# TAB 5: Savings Goal Calculator
with tab5:
    st.subheader("🎯 Savings Goal Calculator")
    
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        target = st.number_input("Target Savings Goal ($)", value=st.session_state.profile.savings_goal, step=1000.0)
        curr = st.number_input("Current Savings ($)", value=st.session_state.profile.current_savings, step=500.0)
        monthly_cap = st.number_input("Monthly Contribution ($)", value=max(100.0, response.budget_summary.net_cash_flow), step=50.0)
        
    with col_g2:
        res = orchestrator.goal_agent.calculate_goal_projection(target, monthly_cap, curr)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown(f"### ⏳ Projection Summary")
        st.markdown(f"**Target Amount**: ${target:,.2f}")
        st.markdown(f"**Months Required**: `{res['months_required']}` months (`{res['years_required']}` years)")
        st.info(res["message"])
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("SmartBudget AI | Horizon Campus IT41043 Intelligent Systems Assignment | OpenRouter & Groq Integration")
