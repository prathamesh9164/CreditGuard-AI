"""CreditGuard AI — Credit Card Default Risk Prediction Dashboard."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import load_artifact, log_summary, read_customer_csv, read_events, safe_csv, score
from src.preprocessing import BILLS, DELAYS, EMPLOYMENT_TYPES, PAYMENTS, RAW_FEATURES, FeatureEngineer

# Page Configuration
st.set_page_config(
    page_title="CreditGuard — Risk Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Professional Styling
st.markdown("""<style>
    .stApp {background-color: #f8fafc;}
    [data-testid="stSidebar"] {background-color: #0f172a;}
    [data-testid="stSidebar"] * {color: #f1f5f9;}
    .block-container {padding-top: 2rem; max-width: 1350px;}
    h1, h2, h3 {color: #0f172a; font-weight: 700; letter-spacing: -0.02em;}
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    [data-testid="stMetricValue"] {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0f172a;
    }
    .badge-low {
        background-color: #dcfce7;
        color: #166534;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .badge-mid {
        background-color: #fef9c3;
        color: #854d0e;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .badge-high {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    div.stButton>button[kind="primary"] {
        background-color: #0f766e;
        border-color: #0f766e;
        font-weight: 600;
        border-radius: 8px;
    }
    div.stButton>button[kind="primary"]:hover {
        background-color: #115e59;
        border-color: #115e59;
    }
</style>""", unsafe_allow_html=True)


@st.cache_resource
def cached_model(path_str, modified_ts):
    return load_artifact(path_str)


model_path = ROOT / "models" / "creditguard_model.joblib"
if not model_path.exists():
    st.title("CreditGuard Risk Analytics")
    st.info("Trained model artifact not detected. Run `python -m src.train` to train the production model.")
    st.stop()

try:
    artifact = cached_model(str(model_path), model_path.stat().st_mtime_ns)
except Exception:
    st.error("Error loading model artifact. Please verify the environment packages.")
    st.stop()

meta = artifact["metadata"]
threshold_default = float(meta.get("threshold", 0.48))

# Sidebar Navigation
with st.sidebar:
    st.markdown("### 💳 CreditGuard")
    st.caption("Credit Risk Decisioning Engine")
    st.write("")
    page = st.radio("Navigation", ["Overview", "Assess customer", "Batch scoring", "Model evidence"], label_visibility="collapsed")
    st.divider()
    st.caption("System Status")
    st.markdown("**Status:** `Production Active`")
    st.markdown(f"**Model:** `{meta['model_name']}`")
    st.markdown(f"**Optimal Cutoff:** `{threshold_default:.1%}`")
    st.markdown(f"**Test Accuracy:** `{meta['test']['accuracy']:.1%}`")


def metric_cards(metrics):
    cols = st.columns(4)
    cols[0].metric("Overall Accuracy", f"{metrics['accuracy']:.1%}")
    cols[1].metric("ROC-AUC Score", f"{metrics['roc_auc']:.3f}")
    cols[2].metric("Average Precision", f"{metrics['average_precision']:.3f}")
    cols[3].metric("Precision @ Cutoff", f"{metrics['precision']:.1%}")


def log_event(summary):
    try:
        log_summary(summary)
    except Exception:
        pass


def threshold_control(key):
    use_custom = st.checkbox("Adjust decision probability threshold", key=f"custom_{key}")
    if use_custom:
        return st.slider("Probability Cutoff", 0.10, 0.90, threshold_default, 0.01, key=key,
                         help="Scores at or above this threshold will be flagged as High Default Risk.")
    st.caption(f"Default operating threshold: **{threshold_default:.1%}** (Optimized for maximum prediction accuracy)")
    return threshold_default


# -------------------------------------------------------------
# PAGE 1: OVERVIEW / DASHBOARD
# -------------------------------------------------------------
if page == "Overview":
    st.title("Understand risk. Make informed reviews.")
    st.markdown("Predictive credit default risk assessment engine trained on 100,000 borrower profiles.")
    
    st.subheader("Model Performance Summary")
    metric_cards(meta["test"])
    st.write("")
    
    left, right = st.columns([1.6, 1])
    with left, st.container(border=True):
        st.subheader("Top Risk Drivers (Feature Importance)")
        importance_df = pd.DataFrame(meta["feature_importance"]).head(8).iloc[::-1]
        fig = px.bar(
            importance_df,
            x="importance",
            y="feature",
            orientation="h",
            labels={"importance": "Importance Metric", "feature": ""},
            color_discrete_sequence=["#0f766e"]
        )
        fig.update_layout(height=340, margin=dict(l=0, r=10, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with right, st.container(border=True):
        st.subheader("Portfolio Baseline")
        total_customers = sum(meta[s]['rows'] for s in ['train', 'validation', 'test'])
        st.metric("Total Customer Portfolio", f"{total_customers:,}")
        st.write(f"• **Historical Default Rate:** {meta['train']['default_rate']:.1%}")
        st.write(f"• **Input Features Evaluated:** {len(RAW_FEATURES)} features")
        st.write(f"• **Partition Ratio:** 70% Train / 15% Validation / 15% Test")
        st.write(f"• **Calibration Quality (Brier Score):** {meta['test']['brier_score']:.4f}")
        st.write(f"• **Calibration Method:** {meta.get('calibration_method', 'Sigmoid')}")

# -------------------------------------------------------------
# PAGE 2: INDIVIDUAL CUSTOMER ASSESSMENT
# -------------------------------------------------------------
elif page == "Assess customer":
    st.title("Individual Customer Risk Assessment")
    st.markdown("Enter financial parameters and 6-month repayment history to generate an automated default risk assessment.")
    
    threshold = threshold_control("single_threshold")
    
    with st.form("customer_form"):
        st.subheader("Financial Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            income = st.number_input("Monthly Income", min_value=0.0, value=50000.0, step=1000.0)
            limit = st.number_input("Credit Limit", min_value=0.0, value=200000.0, step=10000.0)
            outstanding = st.number_input("Current Outstanding Balance", min_value=0.0, value=90000.0, step=1000.0)
            employment = st.selectbox("Employment Type", EMPLOYMENT_TYPES)
        with c2:
            utilization = st.number_input("Credit Utilization Ratio", min_value=0.0, value=0.45, step=0.01)
            debt = st.number_input("Debt-to-Income Ratio", min_value=0.0, value=0.20, step=0.01)
            spend = st.number_input("Average Monthly Spend", min_value=0.0, value=25000.0, step=1000.0)
            cash = st.number_input("Cash Advance (6 Months)", min_value=0.0, value=5000.0, step=500.0)
        with c3:
            loans = st.number_input("Active Loans Count", min_value=0, value=1)
            cards = st.number_input("Total Credit Cards", min_value=0, value=2)
            inquiries = st.number_input("Credit Inquiries (6 Months)", min_value=0, value=1)
            missed = st.number_input("Missed Payments (Last 12 Months)", min_value=0, value=1)
            transactions = st.number_input("Transactions (6 Months)", min_value=0, value=40)
            
        st.subheader("6-Month Repayment & Billing History")
        initial_history = pd.DataFrame({
            "Month": [f"Month {i}" for i in range(1, 7)],
            "Bill Amount": [90000.0, 87000.0, 82000.0, 85000.0, 80000.0, 79000.0],
            "Payment Amount": [65000.0, 62000.0, 64000.0, 62000.0, 60000.0, 59000.0],
            "Delay (Months)": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        })
        history_editor = st.data_editor(
            initial_history,
            hide_index=True,
            disabled=["Month"],
            use_container_width=True,
            key="history_editor",
            column_config={col: st.column_config.NumberColumn(min_value=0.0) for col in initial_history.columns if col != "Month"}
        )
        
        submitted = st.form_submit_button("Calculate Risk Assessment", type="primary")

    if submitted:
        customer_record = dict(
            monthly_income=income, employment_type=employment, credit_limit=limit,
            credit_utilization=utilization, current_outstanding=outstanding, debt_to_income=debt,
            num_active_loans=loans, credit_inquiries_6m=inquiries, missed_payment_count_12m=missed,
            cash_advance_6m=cash, avg_monthly_spend=spend, num_credit_cards=cards, transactions_6m=transactions
        )
        for i in range(6):
            customer_record[BILLS[i]] = history_editor.iloc[i]["Bill Amount"]
            customer_record[PAYMENTS[i]] = history_editor.iloc[i]["Payment Amount"]
            customer_record[DELAYS[i]] = history_editor.iloc[i]["Delay (Months)"]

        try:
            input_df = pd.DataFrame([customer_record])
            res, summary = score(input_df, artifact, threshold)
            st.session_state.single_result = (res, input_df, meta["run_id"])
            log_event(summary)
        except ValueError as e:
            st.session_state.pop("single_result", None)
            st.error(str(e))

    if "single_result" in st.session_state:
        res, input_df, res_run = st.session_state.single_result
        row = res.iloc[0]
        prob = float(row.default_probability)
        
        st.divider()
        st.subheader("Risk Decision Output")
        
        col_res1, col_res2, col_res3 = st.columns(3)
        col_res1.metric("Probability of Default (PD)", f"{prob:.1%}")
        
        # Risk Category Assessment
        if prob < 0.25:
            risk_label = "Low Risk (Approved)"
            badge_html = f'<span class="badge-low">{risk_label}</span>'
        elif prob < threshold:
            risk_label = "Moderate Risk (Standard Review)"
            badge_html = f'<span class="badge-mid">{risk_label}</span>'
        else:
            risk_label = "High Risk (Review Flagged)"
            badge_html = f'<span class="badge-high">{risk_label}</span>'
            
        col_res2.markdown(f"**Risk Classification**<br>{badge_html}", unsafe_allow_html=True)
        col_res3.metric("Decision Cutoff Applied", f"{row.threshold:.1%}")
        
        # Profile Key Summary
        derived = FeatureEngineer().transform(input_df).iloc[0]
        st.write("")
        st.info(f"**Applicant Key Indicators:** Overdue Delay Months: **{int(derived.delayed_months)} of 6** | Payment Coverage Ratio: **{derived.payment_coverage_ratio:.1%}** | Utilization: **{derived.credit_utilization:.1%}**")
        st.download_button("Export Assessment Report (CSV)", safe_csv(res), "customer_risk_assessment.csv", "text/csv")

# -------------------------------------------------------------
# PAGE 3: BATCH PORTFOLIO SCORING
# -------------------------------------------------------------
elif page == "Batch scoring":
    st.title("Portfolio Batch Scoring")
    st.markdown("Upload customer portfolio batches to compute default probabilities and flag high-risk accounts.")
    
    template_data = (ROOT / "examples" / "sample_customers.csv").read_bytes()
    st.download_button("Download CSV Template", template_data, "sample_customers_template.csv", "text/csv")
    
    threshold = threshold_control("batch_threshold")
    uploaded_file = st.file_uploader("Upload Customer CSV File (UTF-8)", type=["csv"])
    
    if st.button("Score Customer Batch", type="primary", disabled=uploaded_file is None):
        st.session_state.pop("batch_result", None)
        try:
            if uploaded_file.size > 10 * 1024 * 1024:
                raise ValueError("File exceeds maximum size limit (10 MB).")
            batch_df = read_customer_csv(uploaded_file.getvalue())
            if len(batch_df) > 10000:
                raise ValueError("Maximum batch size is 10,000 rows. Use CLI for larger portfolios.")
                
            with st.spinner("Executing batch risk scoring..."):
                results, summary = score(batch_df, artifact, threshold)
            st.session_state.batch_result = (results, summary)
            log_event(summary)
        except Exception as err:
            st.error(str(err))

    if "batch_result" in st.session_state:
        results, summary = st.session_state.batch_result
        st.divider()
        st.subheader("Batch Scoring Results")
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Records Scored", f"{summary['rows']:,}")
        m2.metric("High Risk Accounts", f"{summary['flagged_rows']:,}")
        m3.metric("Portfolio Default Rate", f"{(summary['flagged_rows'] / summary['rows']):.1%}")
        m4.metric("Mean Portfolio Probability", f"{summary['mean_probability']:.1%}")
        
        st.dataframe(results, hide_index=True, use_container_width=True)
        st.download_button("Download Scored Results (CSV)", safe_csv(results), "scored_portfolio_results.csv", "text/csv")

# -------------------------------------------------------------
# PAGE 4: MODEL EVIDENCE & GOVERNANCE
# -------------------------------------------------------------
else:
    st.title("Model Evidence & Performance Analytics")
    st.markdown("Comprehensive validation and performance audit on the holdout test dataset (14,963 customers).")
    
    st.subheader("Primary Performance Metrics")
    metric_cards(meta["test"])
    
    c_left, c_right = st.columns(2)
    with c_left, st.container(border=True):
        st.subheader("Confusion Matrix (Holdout Test)")
        cm_df = pd.DataFrame(
            meta["test"]["confusion_matrix"],
            index=["Actual: No Default", "Actual: Default"],
            columns=["Predicted: No Default", "Predicted: Default"]
        )
        st.dataframe(cm_df, use_container_width=True)
        
    with c_right, st.container(border=True):
        st.subheader("Probability Calibration Curve")
        calib = meta["test_calibration"]
        fig_cal = go.Figure()
        fig_cal.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal Calibration", line=dict(dash="dash", color="#94a3b8"))
        fig_cal.add_scatter(x=calib["predicted"], y=calib["observed"], mode="lines+markers", name="Model Estimate", line=dict(color="#0f766e", width=2))
        fig_cal.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Predicted Probability", yaxis_title="Empirical Default Rate")
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader("Decision Cutoff Trade-off Analysis")
    threshold_data = pd.DataFrame(meta["validation_thresholds"])
    fig_thresh = px.line(
        threshold_data,
        x="threshold",
        y=["accuracy", "precision", "recall", "f1"],
        labels={"threshold": "Decision Probability Threshold", "value": "Score", "variable": "Metric"},
        color_discrete_map={"accuracy": "#0f766e", "precision": "#2563eb", "recall": "#d97706", "f1": "#dc2626"}
    )
    fig_thresh.update_layout(height=320, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_thresh, use_container_width=True)

    with st.expander("Model Specifications & Architecture", expanded=False):
        st.write(f"• **Algorithm Architecture:** {meta['model_name']} ({meta.get('feature_set', 'A')} Feature Set)")
        st.write(f"• **Optimized Decision Cutoff:** {meta.get('threshold', 0.48):.2f}")
        st.write(f"• **Probability Calibration:** {meta.get('calibration_method', 'Sigmoid Scaling')}")
        st.write(f"• **Input Data Fields:** {', '.join(RAW_FEATURES)}")
