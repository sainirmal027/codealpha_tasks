import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.model import (
    REQUIRED_INPUT_COLUMNS,
    build_sample_batch,
    predict_applicant,
    score_batch_applicants,
    train_credit_models,
)

st.set_page_config(
    page_title="CreditPulse | Credit Risk Workbench",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #E2E8F0;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(20, 184, 166, 0.14), transparent 36%),
            radial-gradient(circle at 88% 12%, rgba(59, 130, 246, 0.14), transparent 38%),
            #090D16;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .app-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 1.1rem;
        margin-bottom: 1.35rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    }

    .app-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }

    .app-title span {
        color: #2DD4BF;
    }

    .app-subtitle {
        font-size: 0.88rem;
        color: #94A3B8;
        margin-top: 0.2rem;
    }

    .pill-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #5EEAD4;
        background: rgba(20, 184, 166, 0.1);
        border: 1px solid rgba(45, 212, 191, 0.28);
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 14px !important;
        padding: 0.5rem 0.65rem;
    }

    .label-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #2DD4BF;
        margin-bottom: 0.2rem;
    }

    .panel-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.05rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-bottom: 0.85rem;
    }

    .score-box {
        background: rgba(9, 13, 22, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin-bottom: 0.85rem;
    }

    .status-ok {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #34D399;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(52, 211, 153, 0.35);
    }

    .status-warn {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #FBBF24;
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(251, 191, 36, 0.35);
    }

    .action-note {
        background: rgba(45, 212, 191, 0.07);
        border-left: 3px solid #2DD4BF;
        border-radius: 0 10px 10px 0;
        padding: 0.75rem 0.9rem;
        font-size: 0.84rem;
        color: #CBD5E1;
        margin-top: 0.75rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(9, 13, 22, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.2rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_system():
    return train_credit_models()


def render_gauge(score: int, prob: float, approved: bool) -> str:
    ratio = max(0.0, min(1.0, (score - 300) / 550.0))
    arc = 235.6
    offset = arc * (1 - ratio)
    color = "#34D399" if approved else "#FBBF24"
    tier = (
        "Prime Plus"
        if score >= 760
        else "Prime"
        if score >= 680
        else "Fair"
        if score >= 600
        else "High Risk"
    )
    badge = (
        '<span class="status-ok">Creditworthy · Low Risk</span>'
        if approved
        else '<span class="status-warn">High Risk · Action Needed</span>'
    )

    return f"""
    <div class="score-box">
        <div class="label-kicker" style="margin-bottom:0.2rem;">ESTIMATED SCORE · {tier.upper()}</div>
        <svg viewBox="0 0 200 110" width="200" height="112" style="display:block; margin:0 auto;">
            <path d="M 24 94 A 76 76 0 0 1 176 94"
                  fill="none" stroke="#1E293B" stroke-width="10" stroke-linecap="round" />
            <path d="M 24 94 A 76 76 0 0 1 176 94"
                  fill="none" stroke="{color}" stroke-width="10" stroke-linecap="round"
                  stroke-dasharray="{arc}" stroke-dashoffset="{offset:.1f}" />
            <text x="100" y="77" text-anchor="middle" fill="#F8FAFC"
                  font-family="JetBrains Mono, monospace" font-size="31" font-weight="600">{score}</text>
            <text x="100" y="97" text-anchor="middle" fill="#94A3B8"
                  font-family="Inter, sans-serif" font-size="10.5">Approval probability: {prob * 100:.1f}%</text>
        </svg>
        <div style="margin-top:0.2rem;">{badge}</div>
    </div>
    """


def build_recommendations(
    dti: float,
    util: float,
    late_payments: int,
    credit_history: int,
    total_debt: int,
    annual_income: int,
    current_balance: int,
    credit_limit: int,
) -> list[str]:
    tips = []
    target_debt = int(annual_income * 0.35)
    if dti > 36 and total_debt > target_debt:
        tips.append(f"Lower total debt by **${total_debt - target_debt:,}** to bring DTI under **36%**.")

    target_bal = int(credit_limit * 0.30)
    if util > 30 and current_balance > target_bal:
        tips.append(f"Pay down card balance by **${current_balance - target_bal:,}** to keep card usage under **30%**.")

    if late_payments > 0:
        tips.append(f"Maintain **0 late payments** going forward (currently **{late_payments}** in the last 12 months).")

    if credit_history < 3:
        tips.append("Keep oldest accounts open to build longer credit history beyond **3+ years**.")

    if not tips:
        tips.append("Profile metrics are healthy—keep card utilization under **30%** and payments on time.")

    return tips


system = load_system()
model_names = list(system["pipelines"].keys())

st.markdown(
    """
<div class="app-header">
    <div>
        <h1 class="app-title">Credit<span>Pulse</span> Workbench</h1>
        <div class="app-subtitle">Single-applicant scoring, improvement actions, batch CSV screening &amp; model metrics</div>
    </div>
    <div class="pill-tag">CodeAlpha · ML Task 1</div>
</div>
""",
    unsafe_allow_html=True,
)

top_ctrl_1, top_ctrl_2, _ = st.columns([1.2, 1.3, 1.5])
selected_model = top_ctrl_1.selectbox("Active ML Model", model_names)
preset_name = top_ctrl_2.selectbox(
    "Quick Applicant Profile",
    ["Custom", "Low-Risk Salaried", "Borderline Balance", "High-Risk Profile"],
)

profiles = {
    "Custom": (65000, 15000, 25000, 6000, 0, 6, 5, "Full-Time"),
    "Low-Risk Salaried": (120000, 14000, 40000, 4500, 0, 10, 6, "Full-Time"),
    "Borderline Balance": (58000, 22000, 15000, 10500, 1, 4, 4, "Self-Employed"),
    "High-Risk Profile": (35000, 28000, 8000, 7200, 4, 1, 3, "Unemployed"),
}
p_inc, p_debt, p_lim, p_bal, p_late, p_hist, p_acc, p_emp = profiles[preset_name]
emp_choices = ["Full-Time", "Self-Employed", "Part-Time", "Unemployed"]

st.write("")
tab_single, tab_batch, tab_metrics = st.tabs(
    ["Single Applicant", "Batch CSV Scorer", "Model Benchmarks"]
)

with tab_single:
    col_left, col_right = st.columns([1.3, 1], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="label-kicker">01 · Inputs</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Applicant Financial Data</div>', unsafe_allow_html=True)

            r1_a, r1_b = st.columns(2)
            annual_income = r1_a.number_input("Annual Income ($)", 5000, 500000, p_inc, step=1000)
            total_debt = r1_b.number_input("Total Debt ($)", 0, 300000, p_debt, step=500)

            r2_a, r2_b = st.columns(2)
            credit_limit = r2_a.number_input("Credit Limit ($)", 1000, 200000, p_lim, step=500)
            current_balance = r2_b.number_input("Current Balance ($)", 0, 200000, p_bal, step=500)

            r3_a, r3_b = st.columns(2)
            late_payments_12m = r3_a.slider("Late Payments (12m)", 0, 12, p_late)
            credit_history_years = r3_b.slider("Credit History (Years)", 0, 35, p_hist)

            r4_a, r4_b = st.columns(2)
            open_accounts = r4_a.slider("Open Accounts", 1, 20, p_acc)
            employment_type = r4_b.selectbox(
                "Employment Type", emp_choices, index=emp_choices.index(p_emp)
            )

    applicant = {
        "annual_income": annual_income,
        "total_debt": total_debt,
        "credit_limit": credit_limit,
        "current_balance": current_balance,
        "late_payments_12m": late_payments_12m,
        "credit_history_years": credit_history_years,
        "open_accounts": open_accounts,
        "employment_type": employment_type,
    }

    active_pipe = system["pipelines"][selected_model]
    pred, prob = predict_applicant(active_pipe, applicant)
    score = int(300 + prob * 550)
    approved = pred == 1

    # Check consensus across all trained models
    agree_count = sum(
        predict_applicant(pipe, applicant)[0] == pred
        for pipe in system["pipelines"].values()
    )

    dti = (total_debt / annual_income) * 100 if annual_income > 0 else 0.0
    util = (current_balance / credit_limit) * 100 if credit_limit > 0 else 0.0

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="label-kicker">02 · Assessment</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Risk Decision &amp; Next Steps</div>', unsafe_allow_html=True)

            st.markdown(render_gauge(score, prob, approved), unsafe_allow_html=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("DTI Ratio", f"{dti:.1f}%")
            m2.metric("Utilization", f"{util:.1f}%")
            m3.metric("Model Vote", f"{agree_count}/{len(model_names)}")

            tips = build_recommendations(
                dti=dti,
                util=util,
                late_payments=late_payments_12m,
                credit_history=credit_history_years,
                total_debt=total_debt,
                annual_income=annual_income,
                current_balance=current_balance,
                credit_limit=credit_limit,
            )
            tips_html = "<br>".join(f"• {t}" for t in tips)
            st.markdown(
                f'<div class="action-note"><b>Actionable adjustments:</b><br>{tips_html}</div>',
                unsafe_allow_html=True,
            )

with tab_batch:
    with st.container(border=True):
        st.markdown('<div class="label-kicker">Bulk Screening</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Score Multiple Applicants via CSV</div>', unsafe_allow_html=True)
        st.caption(
            "Required columns: " + ", ".join(f"`{col}`" for col in REQUIRED_INPUT_COLUMNS)
        )

        u_col1, u_col2 = st.columns([2, 1])
        uploaded_file = u_col1.file_uploader("Upload applicants CSV", type=["csv"])
        use_sample = u_col2.checkbox("Use sample batch (12 rows)", value=True)

        batch_source = None
        if uploaded_file is not None:
            batch_source = pd.read_csv(uploaded_file)
        elif use_sample:
            batch_source = build_sample_batch(n=12)

        if batch_source is not None:
            try:
                scored_df = score_batch_applicants(system["pipelines"][selected_model], batch_source)
                st.dataframe(scored_df, hide_index=True, use_container_width=True)
                st.download_button(
                    label="Download Scored Results (CSV)",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="credit_scoring_results.csv",
                    mime="text/csv",
                )
            except ValueError as err:
                st.error(str(err))

with tab_metrics:
    with st.container(border=True):
        st.markdown('<div class="label-kicker">Model Evaluation</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Classifier Benchmark Table</div>', unsafe_allow_html=True)
        results_df = system.get("results")
        if isinstance(results_df, pd.DataFrame):
            st.dataframe(results_df, hide_index=True, use_container_width=True)