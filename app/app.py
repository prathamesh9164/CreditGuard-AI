"""CreditGuard AI research dashboard. Run with streamlit run app/app.py."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import load_artifact, log_summary, read_customer_csv, read_events, safe_csv, score
from src.preprocessing import BILLS, DELAYS, EMPLOYMENT_TYPES, PAYMENTS, RAW_FEATURES, FeatureEngineer

st.set_page_config(page_title="CreditGuard AI", page_icon="🛡️", layout="wide")
st.markdown("""<style>
 .stApp {background:#f5f7fb} [data-testid="stSidebar"] {background:#101c35}
 [data-testid="stSidebar"] * {color:#e6edfa}
 .block-container {padding-top:2.1rem;max-width:1400px}
 h1,h2,h3 {letter-spacing:-.035em;color:#14213a}
 [data-testid="stMetric"] {background:white;border:1px solid #e4e9f2;border-radius:12px;padding:16px}
 [data-testid="stMetricValue"] {font-size:1.8rem}
 @media(max-width:1100px) {
   [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
   [data-testid="stColumn"] {flex:1 1 240px!important;width:auto!important;min-width:0!important}
   .block-container {padding-left:1.5rem;padding-right:1.5rem}
 }
 .eyebrow {color:#377a70;font-size:12px;letter-spacing:2px;font-weight:700}
 .hero {background:linear-gradient(110deg,#142440,#203e62);padding:30px 34px;border-radius:18px;margin:12px 0 24px}
 .hero h2 {color:white;margin:0;font-size:30px}.hero p {color:#cad7e9;margin:10px 0 0;max-width:760px}
 .tag {display:inline-block;background:#dceee8;color:#22584f;border-radius:6px;padding:4px 10px;font-size:12px}
 div.stButton>button[kind="primary"] {background:#137b6f;border-color:#137b6f}
 </style>""", unsafe_allow_html=True)


@st.cache_resource
def cached_model(path, modified):
    return load_artifact(path)


path = ROOT / "models" / "creditguard_model.joblib"
if not path.exists():
    st.title("CreditGuard AI")
    st.info("Train the model to start assessing customer profiles.")
    st.code("python -m src.train\npython -m streamlit run app/app.py", language="bash")
    st.stop()
try:
    artifact = cached_model(str(path), path.stat().st_mtime_ns)
except Exception:
    st.error("The model could not be loaded. Use the pinned runtime dependencies or retrain the model.")
    st.stop()
meta = artifact["metadata"]

with st.sidebar:
    st.markdown("## ◈ CreditGuard AI")
    st.caption("CREDIT RISK WORKSPACE")
    page = st.radio("Workspace", ["Overview", "Assess customer", "Batch scoring", "Model evidence"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Research environment**")
    st.caption("Synthetic data · Local deployment")
    st.caption(f"{meta['model_name']} · Feature set {meta['feature_set']}")
    st.caption(f"Run {meta['run_id']}")

st.markdown('<span class="eyebrow">CREDIT INTELLIGENCE / RESEARCH EDITION</span>', unsafe_allow_html=True)
st.title(page if page != "Overview" else "Understand risk. Make informed reviews.")
st.caption("Synthetic-data model estimates for academic demonstration. Real-world lending performance has not been established.")


def metric_cards(metrics):
    for col, name, value in zip(st.columns(4), ["ROC-AUC", "Average precision", "Default recall", "Precision"],
                              [metrics["roc_auc"], metrics["average_precision"], metrics["recall"], metrics["precision"]]):
        col.metric(name, f"{value:.3f}" if name in ["ROC-AUC", "Average precision"] else f"{value:.1%}")


def log_event(summary):
    try:
        log_summary(summary)
    except Exception:
        st.warning("Scoring succeeded, but the local aggregate event log could not be written.")


def threshold_control(key):
    custom = st.checkbox("Explore a custom review threshold", key=f"custom_{key}")
    if custom:
        return st.slider("Default probability threshold", 0.0, 1.0, float(meta["threshold"]), 0.01, key=key)
    st.caption(f"Review threshold: {meta['threshold']:.1%}, selected by validation F1.")
    return meta["threshold"]


if page == "Overview":
    st.markdown('<div class="hero"><span class="tag">MODEL READY</span><h2>Your credit risk research, in one place.</h2>'
        '<p>Explore the model evidence, assess a customer profile, or score a portfolio from CSV. Every prediction uses the same preprocessing pipeline as training.</p></div>', unsafe_allow_html=True)
    st.subheader("Test-set performance")
    metric_cards(meta["test"])
    left, right = st.columns([1.5, 1])
    with left, st.container(border=True):
        st.subheader("What the model relies on")
        importance = pd.DataFrame(meta["feature_importance"]).head(8).iloc[::-1]
        fig = px.bar(importance, x="importance", y="feature", orientation="h",
            labels={"importance": "Decrease in average precision", "feature": ""}, color_discrete_sequence=["#177f73"])
        fig.update_layout(height=350, margin=dict(l=0, r=10, t=10, b=0), plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
        st.caption("Validation permutation importance, two repeats on sampled rows. Model dependence does not establish causation.")
    with right, st.container(border=True):
        st.subheader("Dataset at a glance")
        st.metric("Customers across all partitions", f"{sum(meta[s]['rows'] for s in ['train','validation','test']):,}")
        st.write(f"**{meta['train']['default_rate']:.1%}** training default rate")
        st.write(f"**{len(RAW_FEATURES)}** raw inputs · **{15 if meta['feature_set']=='A' else 25}** selected model features")
        st.write("**70 / 15 / 15** train, validation and test split")
        st.write(f"**{meta['calibration_method']}** probability calibration")
        st.caption("The existing synthetic dataset differs from the original dataset described in the project brief.")
    with st.expander("Development milestones", expanded=False):
        st.markdown("1. **Understand the data:** existing cleaning and EDA notebooks.\n2. **Compare models:** eight baseline experiments across two feature sets.\n3. **Optimize:** training-only cross-validation, calibration, validation threshold, test report.\n4. **Use the model:** this app, batch CLI, versioned artifacts and aggregate local monitoring.")

elif page == "Assess customer":
    st.write("Enter a customer profile and six months of repayment history. Month 1 is the most recent month.")
    st.caption("Use the same monetary unit as the training dataset; currency was not documented in the source data.")
    threshold = threshold_control("single_threshold")
    with st.form("customer_form"):
        st.subheader("Financial profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            income = st.number_input("Monthly income", min_value=0., value=50000., step=1000.)
            limit = st.number_input("Credit limit", min_value=0., value=200000., step=10000.)
            outstanding = st.number_input("Current outstanding", min_value=0., value=90000., step=1000.)
            employment = st.selectbox("Employment type", EMPLOYMENT_TYPES)
        with c2:
            utilization = st.number_input("Credit utilization (ratio)", min_value=0., value=0.45, step=0.01,
                help="0.45 means 45%. This is a separate source field; it is not silently replaced by outstanding / limit.")
            debt = st.number_input("Debt-to-income (ratio)", min_value=0., value=0.20, step=0.01)
            spend = st.number_input("Average monthly spend", min_value=0., value=25000., step=1000.)
            cash = st.number_input("Cash advances over 6 months", min_value=0., value=5000., step=500.)
        with c3:
            loans = st.number_input("Active loans", min_value=0, value=1)
            cards = st.number_input("Credit cards", min_value=0, value=2)
            inquiries = st.number_input("Credit inquiries over 6 months", min_value=0, value=1)
            missed = st.number_input("Missed payments over 12 months", min_value=0, value=1)
            transactions = st.number_input("Transactions over 6 months", min_value=0, value=40)
        st.subheader("Repayment history")
        st.caption("Delay is the number of months overdue: 0 = no delay. Blank history cells use training-fitted imputation.")
        initial = pd.DataFrame({"Month": [f"Month {i}" for i in range(1, 7)],
            "Bill amount": [90000., 87000., 82000., 85000., 80000., 79000.],
            "Payment amount": [65000., 62000., 64000., 62000., 60000., 59000.],
            "Delay (months)": [0., 0., 0., 0., 0., 0.]})
        history = st.data_editor(initial, hide_index=True, disabled=["Month"], width="stretch", key="history",
            column_config={name: st.column_config.NumberColumn(min_value=0.) for name in initial.columns if name != "Month"})
        submitted = st.form_submit_button("Assess default risk", type="primary")
    if submitted:
        record = dict(monthly_income=income, employment_type=employment, credit_limit=limit,
            credit_utilization=utilization, current_outstanding=outstanding, debt_to_income=debt,
            num_active_loans=loans, credit_inquiries_6m=inquiries, missed_payment_count_12m=missed,
            cash_advance_6m=cash, avg_monthly_spend=spend, num_credit_cards=cards, transactions_6m=transactions)
        for i in range(6):
            record.update({BILLS[i]: history.iloc[i]["Bill amount"], PAYMENTS[i]: history.iloc[i]["Payment amount"],
                           DELAYS[i]: history.iloc[i]["Delay (months)"]})
        try:
            frame = pd.DataFrame([record])
            result, summary = score(frame, artifact, threshold)
            st.session_state.single_result = (result, frame, meta["run_id"])
            log_event(summary)
        except ValueError as error:
            st.session_state.pop("single_result", None)
            st.error(str(error))
    if "single_result" in st.session_state:
        result, frame, result_run = st.session_state.single_result
        if result_run != meta["run_id"]:
            st.info("The model changed. Submit the profile again to refresh the result.")
        else:
            row = result.iloc[0]
            st.divider()
            st.subheader("Assessment result")
            st.caption("Result reflects the last submitted profile and threshold. Submit again after editing inputs.")
            a, b, c = st.columns(3)
            a.metric("Estimated default probability", f"{row.default_probability:.1%}")
            b.metric("Review flag", row.review_flag)
            c.metric("Threshold used", f"{row.threshold:.1%}")
            st.caption("A review flag is a model classification, not a credit approval or rejection.")
            if row.missing_inputs:
                st.warning(f"{int(row.missing_inputs)} missing inputs were imputed using training data.")
            if row.outside_training_range:
                st.warning(f"{int(row.outside_training_range)} inputs fall outside the training range. Treat this estimate cautiously.")
            derived = FeatureEngineer().transform(frame).iloc[0]
            st.write(f"Profile summary: **{int(derived.delayed_months)} / 6** months with delays; "
                     f"**{derived.payment_coverage_ratio:.1%}** payment coverage; "
                     f"**{derived.credit_utilization:.1%}** reported utilization.")
            st.caption("These are descriptive profile indicators, not explanations of an individual model decision.")
            st.download_button("Download assessment CSV", safe_csv(result), "creditguard_assessment.csv", "text/csv")

elif page == "Batch scoring":
    st.write("Upload customer records to generate default probabilities and review flags for each row.")
    template = (ROOT / "examples" / "sample_customers.csv").read_bytes()
    st.download_button("Download example CSV", template, "sample_customers.csv", "text/csv")
    with st.expander("CSV format"):
        st.write("Use the 31 columns in the example. Optional customer_id is copied to results. Extra columns are ignored. "
                 "Blank cells are imputed, but required column headers must be present. Ratios use decimals, not percentages.")
        st.code(", ".join(RAW_FEATURES), language=None)
    threshold = threshold_control("batch_threshold")
    upload = st.file_uploader("Customer CSV (UTF-8, up to 10 MB / 10,000 rows)", type=["csv"])
    if st.button("Score portfolio", type="primary", disabled=upload is None):
        st.session_state.pop("batch_result", None)
        try:
            if upload.size > 10 * 1024 * 1024:
                raise ValueError("Upload a file smaller than 10 MB.")
            frame = read_customer_csv(upload.getvalue())
            if len(frame) > 10000:
                raise ValueError("Use at most 10,000 rows per upload, or use the batch CLI for larger files.")
            with st.spinner("Scoring customer records..."):
                results, summary = score(frame, artifact, threshold)
            st.session_state.batch_result = (results, summary)
            log_event(summary)
        except (ValueError, UnicodeError, pd.errors.ParserError) as error:
            st.error(str(error))
    if "batch_result" in st.session_state:
        results, summary = st.session_state.batch_result
        st.caption(f"Last scored batch · run {summary['run_id']} · threshold {summary['threshold']:.1%}. Score again after changing the file or threshold.")
        a, b, c = st.columns(3)
        a.metric("Customers scored", f"{summary['rows']:,}")
        b.metric("Above review threshold", f"{summary['flagged_rows']:,}")
        c.metric("Mean estimated probability", f"{summary['mean_probability']:.1%}")
        if summary["rows_with_missing"] or summary["rows_outside_training_range"]:
            st.warning(f"{summary['rows_with_missing']} rows contain missing inputs; {summary['rows_outside_training_range']} rows have inputs outside the training range. See the result columns.")
        st.dataframe(results, hide_index=True, width="stretch")
        st.download_button("Download scored CSV", safe_csv(results), "creditguard_predictions.csv", "text/csv")
        if summary["probability_psi"] is not None:
            st.caption(f"Probability-distribution PSI: {summary['probability_psi']:.3f}. This measures distribution change, not accuracy or fairness.")

else:
    st.subheader("Evaluation on the existing test partition")
    metric_cards(meta["test"])
    st.caption(f"F1 {meta['test']['f1']:.3f} · Brier score {meta['test']['brier_score']:.3f} · "
               f"Accuracy {meta['test']['accuracy']:.1%} · Threshold {meta['threshold']:.1%}")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Confusion matrix")
        matrix = pd.DataFrame(meta["test"]["confusion_matrix"],
            index=["Actual: no default", "Actual: default"], columns=["Predicted: no default", "Predicted: default"])
        st.dataframe(matrix, width="stretch")
        st.caption("False negatives are actual defaults classified below the review threshold.")
    with right, st.container(border=True):
        st.subheader("Probability calibration")
        curve = meta["test_calibration"]
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line=dict(dash="dash", color="#bcc7d5"))
        fig.add_scatter(x=curve["predicted"], y=curve["observed"], mode="lines+markers", name="Model", line=dict(color="#137b6f"))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Predicted probability",
            yaxis_title="Observed default rate", legend=dict(orientation="h", y=1.2))
        st.plotly_chart(fig, width="stretch")
    st.subheader("Baseline comparison")
    st.caption("Validation metrics at threshold 0.50; calibrated final-model metrics above use the selected threshold.")
    comparison = ROOT / "reports" / "runs" / meta["run_id"] / "model_comparison.csv"
    if comparison.exists():
        st.dataframe(pd.read_csv(comparison)[["model", "feature_set", "average_precision", "roc_auc", "recall", "f1", "ap_gap"]],
            hide_index=True, width="stretch")
    st.subheader("Threshold trade-off on validation data")
    fig = px.line(pd.DataFrame(meta["validation_thresholds"]), x="threshold", y=["precision", "recall", "f1"],
        color_discrete_sequence=["#137b6f", "#536ba1", "#bd8840"])
    fig.update_layout(height=300, xaxis_title="Review threshold", yaxis_title="Score")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Method, provenance and limitations", expanded=True):
        st.write(meta["threshold_policy"])
        for limitation in meta["limitations"]:
            st.write("• " + limitation)
        st.json({"versions": meta["versions"], "best_cv_parameters": meta["best_cv_parameters"], "data_sha256": meta["data_sha256"]})
    with st.expander("Local aggregate monitoring"):
        st.caption("Recent scoring events contain counts, mean probability, missingness, range checks and latency. Customer inputs and identifiers are not logged. Accuracy monitoring requires later observed outcomes.")
        events = read_events()
        if events:
            st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch")
        else:
            st.info("No scoring events yet. Assess a customer or score a CSV to create an event.")
