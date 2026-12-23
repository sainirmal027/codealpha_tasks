import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.model import (
    DISEASE_CONFIGS,
    classify_triage_band,
    get_sample_patient_batch,
    predict_patient,
    score_patient_batch,
    train_disease_models,
)

st.set_page_config(
    page_title="MedPulse | Multi-Disease Clinical Triage",
    page_icon="✚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #E5E7EB;
    }

    .stApp {
        background:
            radial-gradient(ellipse 65% 40% at 15% 0%, rgba(20, 184, 166, 0.15), transparent 60%),
            radial-gradient(ellipse 55% 35% at 85% 5%, rgba(244, 63, 94, 0.11), transparent 60%),
            #07090E;
    }

    .block-container {
        max-width: 1220px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .pulse-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 1rem;
        margin-bottom: 1.3rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    }

    .pulse-brand {
        font-family: 'Instrument Serif', serif;
        font-size: 2.35rem;
        line-height: 1;
        color: #F9FAFB;
        margin: 0;
    }

    .pulse-brand em {
        color: #2DD4BF;
        font-style: italic;
    }

    .pulse-sub {
        font-size: 0.86rem;
        color: #9CA3AF;
        margin-top: 0.3rem;
    }

    .pulse-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #5EEAD4;
        background: rgba(20, 184, 166, 0.1);
        border: 1px solid rgba(45, 212, 191, 0.28);
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(13, 18, 28, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.15) !important;
        border-radius: 16px !important;
        padding: 0.55rem 0.7rem;
    }

    .micro-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #2DD4BF;
        margin-bottom: 0.2rem;
    }

    .box-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #F9FAFB;
        margin-bottom: 0.85rem;
    }

    .triage-card {
        background: rgba(7, 9, 14, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
        margin-bottom: 0.85rem;
    }

    .triage-pill {
        display: inline-block;
        padding: 0.26rem 0.78rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.25rem;
    }

    .radar-tile {
        background: rgba(7, 9, 14, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 0.8rem 0.9rem;
    }

    .radar-name {
        font-size: 0.78rem;
        color: #9CA3AF;
        margin-bottom: 0.25rem;
    }

    .radar-pct {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.35rem;
        font-weight: 600;
        color: #F9FAFB;
    }

    .delta-banner {
        background: rgba(45, 212, 191, 0.07);
        border: 1px solid rgba(45, 212, 191, 0.22);
        border-radius: 12px;
        padding: 0.8rem 0.95rem;
        font-size: 0.83rem;
        color: #D1D5DB;
        margin-top: 0.75rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(7, 9, 14, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 11px;
        padding: 0.7rem 0.85rem;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.18rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_all_bundles():
    return {name: train_disease_models(name) for name in DISEASE_CONFIGS}


def render_dial(prob: float, label: str) -> str:
    pct = max(0.0, min(1.0, prob))
    arc = 235.6
    offset = arc * (1 - pct)
    band, color = classify_triage_band(pct)
    pill_bg = f"{color}22"
    pill_border = f"{color}66"

    return f"""
    <div class="triage-card">
        <div class="micro-label" style="margin-bottom:0.2rem;">{label.upper()}</div>
        <svg viewBox="0 0 200 110" width="200" height="112" style="display:block; margin:0 auto;">
            <path d="M 24 94 A 76 76 0 0 1 176 94"
                  fill="none" stroke="#1F2937" stroke-width="10" stroke-linecap="round" />
            <path d="M 24 94 A 76 76 0 0 1 176 94"
                  fill="none" stroke="{color}" stroke-width="10" stroke-linecap="round"
                  stroke-dasharray="{arc}" stroke-dashoffset="{offset:.1f}" />
            <text x="100" y="77" text-anchor="middle" fill="#F9FAFB"
                  font-family="JetBrains Mono, monospace" font-size="30" font-weight="600">{pct * 100:.1f}%</text>
            <text x="100" y="97" text-anchor="middle" fill="#9CA3AF"
                  font-family="Plus Jakarta Sans, sans-serif" font-size="10.5">Estimated risk score</text>
        </svg>
        <div class="triage-pill" style="color:{color}; background:{pill_bg}; border:1px solid {pill_border};">{band}</div>
    </div>
    """


all_bundles = load_all_bundles()
default_disease = "Heart Disease"
model_names = list(all_bundles[default_disease]["pipelines"].keys())

st.markdown(
    """
<div class="pulse-head">
    <div>
        <h1 class="pulse-brand">Med<em>Pulse</em> Triage</h1>
        <div class="pulse-sub">Cross-condition clinical triage matrix, what-if intervention simulator &amp; cohort CSV scoring</div>
    </div>
    <div class="pulse-tag">CodeAlpha · ML Task 4</div>
</div>
""",
    unsafe_allow_html=True,
)

c_top1, c_top2, _ = st.columns([1.2, 1.3, 1.5])
primary_disease = c_top1.selectbox("Primary Focus Condition", list(DISEASE_CONFIGS.keys()))
selected_model = c_top2.selectbox("Classifier Engine", model_names)

st.write("")
tab_triage, tab_batch, tab_bench = st.tabs(
    ["Clinical Triage & What-If", "Cohort CSV Batch", "Model Benchmarks"]
)

with tab_triage:
    col_in, col_out = st.columns([1.3, 1], gap="large")
    patient = {}

    with col_in:
        with st.container(border=True):
            st.markdown('<div class="micro-label">01 · Patient Vitals &amp; Markers</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="box-title">{primary_disease} Clinical Inputs</div>', unsafe_allow_html=True)

            i1, i2 = st.columns(2)
            if primary_disease == "Heart Disease":
                patient["age"] = i1.number_input("Age (years)", 20, 95, 56, step=1)
                patient["sex"] = i2.selectbox("Biological Sex", ["Male", "Female"])
                patient["resting_bp"] = i1.number_input("Resting BP (mm Hg)", 80, 220, 146, step=2)
                patient["cholesterol"] = i2.number_input("Cholesterol (mg/dL)", 100, 450, 245, step=5)
                patient["fasting_bs_high"] = i1.selectbox("Fasting Sugar > 120 mg/dL", ["No", "Yes"])
                patient["max_hr"] = i2.number_input("Max Heart Rate", 60, 220, 138, step=2)
                patient["exercise_angina"] = i1.selectbox("Exercise Angina", ["No", "Yes"])
                patient["st_depression"] = i2.slider("ST Depression", 0.0, 6.0, 1.4, step=0.1)
            elif primary_disease == "Diabetes":
                patient["age"] = i1.number_input("Age (years)", 18, 95, 45, step=1)
                patient["glucose"] = i2.number_input("Glucose (mg/dL)", 50, 280, 142, step=2)
                patient["blood_pressure"] = i1.number_input("Diastolic BP (mm Hg)", 40, 140, 82, step=2)
                patient["skin_thickness"] = i2.number_input("Skin Thickness (mm)", 5, 80, 29, step=1)
                patient["insulin"] = i1.number_input("Insulin (mu U/mL)", 10, 500, 135, step=5)
                patient["bmi"] = i2.number_input("BMI", 14.0, 55.0, 30.2, step=0.1)
                patient["diabetes_pedigree"] = i1.slider("Pedigree Score", 0.05, 2.50, 0.70, step=0.05)
                patient["family_history"] = i2.selectbox("Family History", ["No", "Yes"])
            else:
                patient["age"] = i1.number_input("Age (years)", 20, 95, 51, step=1)
                patient["mean_radius"] = i2.number_input("Mean Radius", 5.0, 30.0, 15.8, step=0.2)
                patient["mean_texture"] = i1.number_input("Mean Texture", 8.0, 40.0, 20.4, step=0.2)
                patient["mean_perimeter"] = i2.number_input("Mean Perimeter", 35.0, 200.0, 102.0, step=1.0)
                patient["mean_area"] = i1.number_input("Mean Area", 150.0, 2500.0, 760.0, step=10.0)
                patient["mean_smoothness"] = i2.slider("Mean Smoothness", 0.04, 0.20, 0.104, step=0.002)
                patient["mean_compactness"] = i1.slider("Mean Compactness", 0.02, 0.40, 0.165, step=0.005)
                patient["family_history"] = i2.selectbox("Family History", ["No", "Yes"])

            st.markdown('<div class="micro-label" style="margin-top:0.9rem;">02 · What-If Intervention</div>', unsafe_allow_html=True)
            sim_intensity = st.slider(
                "Simulated Risk Reduction Intensity (%)",
                min_value=0,
                max_value=40,
                value=15,
                step=5,
                help="Simulates moderate improvement in modifiable risk markers.",
            )

    active_bundle = all_bundles[primary_disease]
    active_pipe = active_bundle["pipelines"][selected_model]
    pred, prob = predict_patient(active_pipe, patient, primary_disease)
    agree_count = sum(
        predict_patient(pipe, patient, primary_disease)[0] == pred
        for pipe in active_bundle["pipelines"].values()
    )

    # Counterfactual patient with scaled-down modifiable markers
    sim_patient = dict(patient)
    scale = 1.0 - (sim_intensity / 100.0)
    if primary_disease == "Heart Disease":
        sim_patient["resting_bp"] = max(90, int(round(patient["resting_bp"] * (1.0 - sim_intensity * 0.004))))
        sim_patient["cholesterol"] = max(120, int(round(patient["cholesterol"] * scale)))
        sim_patient["st_depression"] = round(max(0.0, patient["st_depression"] * scale), 1)
    elif primary_disease == "Diabetes":
        sim_patient["glucose"] = max(70, int(round(patient["glucose"] * scale)))
        sim_patient["bmi"] = round(max(18.5, patient["bmi"] * (1.0 - sim_intensity * 0.004)), 1)
    else:
        sim_patient["mean_radius"] = round(max(6.0, patient["mean_radius"] * scale), 2)
        sim_patient["mean_compactness"] = round(max(0.02, patient["mean_compactness"] * scale), 3)

    _, sim_prob = predict_patient(active_pipe, sim_patient, primary_disease)
    prob_delta_pts = (sim_prob - prob) * 100.0

    # Cross-condition baseline snapshot using shared age/risk context
    cross_scores = {}
    for d_name, d_bundle in all_bundles.items():
        if d_name == primary_disease:
            cross_scores[d_name] = prob
        else:
            sample_row = get_sample_patient_batch(d_name, n=1, seed=77).iloc[0].to_dict()
            sample_row["age"] = patient.get("age", sample_row["age"])
            if "family_history" in sample_row and "family_history" in patient:
                sample_row["family_history"] = patient["family_history"]
            _, c_prob = predict_patient(d_bundle["pipelines"][selected_model], sample_row, d_name)
            cross_scores[d_name] = c_prob

    with col_out:
        with st.container(border=True):
            st.markdown('<div class="micro-label">03 · Triage Decision</div>', unsafe_allow_html=True)
            st.markdown('<div class="box-title">Risk Estimate &amp; Intervention Delta</div>', unsafe_allow_html=True)

            st.markdown(
                render_dial(prob, DISEASE_CONFIGS[primary_disease]["target_label"]),
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            m1.metric("Model Consensus", f"{agree_count}/{len(model_names)}")
            m2.metric("What-If Risk", f"{sim_prob * 100:.1f}%", delta=f"{prob_delta_pts:+.1f} pts")

            st.markdown(
                f"""
                <div class="delta-banner">
                    <b>What-If Projection ({sim_intensity}% reduction):</b> Risk shifts from
                    <b>{prob * 100:.1f}%</b> to <b>{sim_prob * 100:.1f}%</b>
                    (<b>{prob_delta_pts:+.1f} percentage points</b>).<br>
                    <i>Educational ML demonstration only; not clinical medical advice.</i>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="micro-label">04 · Cross-Condition Triage Matrix</div>', unsafe_allow_html=True)
        st.markdown('<div class="box-title">Multi-Disease Snapshot (Age-Aligned)</div>', unsafe_allow_html=True)
        r_cols = st.columns(3)
        for idx, d_name in enumerate(["Heart Disease", "Diabetes", "Breast Cancer"]):
            c_val = cross_scores[d_name]
            c_band, c_col = classify_triage_band(c_val)
            with r_cols[idx]:
                st.markdown(
                    f"""
                    <div class="radar-tile">
                        <div class="radar-name">{d_name}</div>
                        <div class="radar-pct" style="color:{c_col};">{c_val * 100:.1f}%</div>
                        <div style="font-size:0.76rem; color:#9CA3AF; margin-top:0.2rem;">{c_band}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

with tab_batch:
    with st.container(border=True):
        st.markdown('<div class="micro-label">Cohort Triage</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="box-title">Batch CSV Scoring · {primary_disease}</div>', unsafe_allow_html=True)
        req = DISEASE_CONFIGS[primary_disease]["required_cols"]
        st.caption("Required CSV columns: " + ", ".join(f"`{c}`" for c in req))

        b1, b2 = st.columns([2, 1])
        up_file = b1.file_uploader("Upload patient CSV", type=["csv"])
        use_sample = b2.checkbox("Use sample patient cohort (12)", value=True)

        source_df = None
        if up_file is not None:
            source_df = pd.read_csv(up_file)
        elif use_sample:
            source_df = get_sample_patient_batch(primary_disease, n=12)

        if source_df is not None:
            try:
                scored = score_patient_batch(
                    all_bundles[primary_disease]["pipelines"][selected_model],
                    source_df,
                    primary_disease,
                )
                st.dataframe(scored, hide_index=True, use_container_width=True)
                st.download_button(
                    label="Download Triage Results (CSV)",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name=f"{primary_disease.lower().replace(' ', '_')}_triage.csv",
                    mime="text/csv",
                )
            except ValueError as err:
                st.error(str(err))

with tab_bench:
    with st.container(border=True):
        st.markdown('<div class="micro-label">Validation Suite</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="box-title">Classifier Benchmarks · {primary_disease}</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(all_bundles[primary_disease]["results"], hide_index=True, use_container_width=True)