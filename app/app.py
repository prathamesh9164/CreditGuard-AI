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
    [data-testid="stSidebar"] code {
        background-color: #1e293b !important;
        color: #38bdf8 !important;
        border: 1px solid #334155 !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
    }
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
def cached_model(path_str, modified_ts, meta_modified_ts=0):
    return load_artifact(path_str)


model_path = ROOT / "models" / "creditguard_model.joblib"
meta_path = ROOT / "models" / "model_metadata.json"
if not model_path.exists():
    st.title("CreditGuard Risk Analytics")
    st.info("Trained model artifact not detected. Run `python -m src.train` to train the production model.")
    st.stop()

try:
    meta_mtime = meta_path.stat().st_mtime_ns if meta_path.exists() else 0
    artifact = cached_model(str(model_path), model_path.stat().st_mtime_ns, meta_mtime)
except Exception:
    st.error("Error loading model artifact. Please verify the environment packages.")
    st.stop()

meta = artifact["metadata"]
threshold_default = float(meta.get("threshold", 0.3185))

# Sidebar Navigation
with st.sidebar:
    st.markdown("### 💳 CreditGuard")
    st.caption("Credit Risk Decisioning Engine")
    st.write("")
    page = st.radio("Navigation", ["Overview", "Assess customer", "Batch scoring", "Model evidence"], label_visibility="collapsed")
    st.divider()
    st.caption("SYSTEM STATUS")
    st.markdown(
        f"""
        <div style="background:#1e293b; border:1px solid #334155; border-radius:8px; padding:12px 14px; font-size:0.85rem; line-height:2.0;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="color:#94a3b8;">Status</span>
                <span style="background:#064e3b; color:#34d399; padding:2px 8px; border-radius:4px; font-weight:600; font-size:0.75rem;">Active</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="color:#94a3b8;">Model</span>
                <span style="color:#f8fafc; font-weight:600;">{meta['model_name'].title()}</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="color:#94a3b8;">Optimal Cutoff</span>
                <span style="color:#f8fafc; font-weight:600;">{threshold_default:.1%}</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="color:#94a3b8;">Test Accuracy</span>
                <span style="color:#38bdf8; font-weight:600;">{meta['test']['accuracy']:.1%}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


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
    policy = meta.get("threshold_policy", "Selected on validation data")
    st.caption(f"Default operating threshold: **{threshold_default:.1%}** ({policy})")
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
        st.plotly_chart(fig, width="stretch")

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
    st.markdown("Enter financial parameters to generate an automated default risk assessment.")
    
    threshold = threshold_control("single_threshold")

    # Quick profile presets for 1-click evaluation
    presets = {
        "Custom": {
            "income": 50000.0, "limit": 200000.0, "outstanding": 90000.0,
            "employment": "Salaried", "debt": 0.20, "missed": 1,
            "delay_status": "Current (No delays)", "coverage": "Partial Payment (~70%)",
            "loans": 1, "cards": 2, "inquiries": 1, "cash": 5000.0, "spend": 25000.0, "tx": 40
        },
        "🟢 Prime / Low Risk Profile": {
            "income": 85000.0, "limit": 250000.0, "outstanding": 30000.0,
            "employment": "Salaried", "debt": 0.12, "missed": 0,
            "delay_status": "Current (No delays)", "coverage": "Full Payment (100%)",
            "loans": 0, "cards": 2, "inquiries": 0, "cash": 0.0, "spend": 18000.0, "tx": 45
        },
        "🟡 Near-Prime / Moderate Risk Profile": {
            "income": 45000.0, "limit": 150000.0, "outstanding": 70000.0,
            "employment": "Salaried", "debt": 0.35, "missed": 1,
            "delay_status": "Minor Delinquency (1 month late)", "coverage": "Partial Payment (~70%)",
            "loans": 2, "cards": 3, "inquiries": 2, "cash": 4000.0, "spend": 22000.0, "tx": 35
        },
        "🔴 Subprime / High Risk Profile": {
            "income": 28000.0, "limit": 80000.0, "outstanding": 72000.0,
            "employment": "Self-employed", "debt": 0.60, "missed": 3,
            "delay_status": "Severe Delinquency (2+ months late)", "coverage": "Minimum Only (~15%)",
            "loans": 3, "cards": 4, "inquiries": 4, "cash": 12000.0, "spend": 24000.0, "tx": 20
        }
    }
    
    col_pre, col_spacer = st.columns([1.5, 2])
    with col_pre:
        preset_choice = st.selectbox(
            "Quick Load Applicant Profile",
            list(presets.keys()),
            help="Select a benchmark profile to pre-fill the form, or select Custom to adjust values."
        )
    p = presets[preset_choice]

    with st.form("customer_form"):
        st.subheader("Core Financial Profile")
        c1, c2 = st.columns(2)
        with c1:
            income = st.number_input("Monthly Income ($)", min_value=0.0, value=p["income"], step=1000.0)
            limit = st.number_input("Credit Limit ($)", min_value=1000.0, value=p["limit"], step=5000.0)
        with c2:
            outstanding = st.number_input("Current Outstanding Balance ($)", min_value=0.0, value=p["outstanding"], step=1000.0)
            emp_idx = EMPLOYMENT_TYPES.index(p["employment"]) if p["employment"] in EMPLOYMENT_TYPES else 0
            employment = st.selectbox("Employment Type", EMPLOYMENT_TYPES, index=emp_idx)
        
        raw_util = outstanding / max(limit, 1.0)
        calc_util = min(raw_util, 2.0)
        if raw_util > 2.0:
            st.caption(f"Calculated Credit Utilization: **{calc_util:.1%}** (Capped at 200% UI guardrail; raw ratio {raw_util:.1%})")
        else:
            st.caption(f"Calculated Credit Utilization: **{calc_util:.1%}** (Auto-computed from Outstanding / Limit)")

        st.subheader("Repayment & Delinquency Status")
        c3, c4 = st.columns(2)
        with c3:
            debt = st.number_input("Debt-to-Income (DTI) Ratio", min_value=0.0, max_value=2.0, value=p["debt"], step=0.02,
                                   help="Total monthly debt payments divided by gross monthly income.")
            missed = st.number_input("Missed Payments (Last 12 Months)", min_value=0, max_value=12, value=p["missed"],
                                     help="Number of delinquent billing cycles over the past year.")
        with c4:
            status_options = [
                "Current (No delays)",
                "Minor Delinquency (1 month late)",
                "Severe Delinquency (2+ months late)"
            ]
            status_idx = status_options.index(p["delay_status"]) if p["delay_status"] in status_options else 0
            delay_status = st.selectbox("Recent Repayment Status", status_options, index=status_idx)
            
            cov_options = ["Full Payment (100%)", "Partial Payment (~70%)", "Minimum Only (~15%)"]
            cov_idx = cov_options.index(p["coverage"]) if p["coverage"] in cov_options else 1
            coverage_type = st.selectbox("Payment Behavior", cov_options, index=cov_idx)

        # Advanced expander for optional fine-tuning
        with st.expander("Advanced: Month-by-Month Breakdown & Additional Attributes", expanded=False):
            st.caption("Optional: fine-tune secondary bureau metrics or override the 6-month billing table.")
            ca1, ca2, ca3 = st.columns(3)
            with ca1:
                spend = st.number_input("Avg Monthly Spend ($)", min_value=0.0, value=p["spend"], step=1000.0)
                cash = st.number_input("Cash Advance (6 Months) ($)", min_value=0.0, value=p["cash"], step=500.0)
            with ca2:
                loans = st.number_input("Active Loans Count", min_value=0, value=p["loans"])
                cards = st.number_input("Total Credit Cards", min_value=0, value=p["cards"])
            with ca3:
                inquiries = st.number_input("Credit Inquiries (6 Months)", min_value=0, value=p["inquiries"])
                transactions = st.number_input("Transactions (6 Months)", min_value=0, value=p["tx"])

            override_history = st.checkbox("Manually override 6-month table values", value=False)
            
            cov_multiplier = 1.0 if "100%" in coverage_type else (0.70 if "70%" in coverage_type else 0.15)
            default_delay = 0 if "Current" in delay_status else (1 if "Minor" in delay_status else 2)
            delays_arr = [default_delay, max(0, default_delay - 1), 0, 0, 0, 0] if default_delay > 0 else [0] * 6

            auto_history = pd.DataFrame({
                "Month": [f"Month {i}" for i in range(1, 7)],
                "Bill Amount": [round(outstanding * f, 2) for f in [1.0, 0.98, 0.95, 0.94, 0.92, 0.90]],
                "Payment Amount": [round(outstanding * f * cov_multiplier, 2) for f in [1.0, 0.98, 0.95, 0.94, 0.92, 0.90]],
                "Delay (Months)": delays_arr
            })
            history_editor = st.data_editor(
                auto_history,
                hide_index=True,
                disabled=["Month"],
                width="stretch",
                key="history_editor",
                column_config={
                    "Bill Amount": st.column_config.NumberColumn(min_value=0.0),
                    "Payment Amount": st.column_config.NumberColumn(min_value=0.0),
                    "Delay (Months)": st.column_config.NumberColumn(min_value=0, step=1, format="%d")
                }
            )

        submitted = st.form_submit_button("Calculate Risk Assessment", type="primary")

    if submitted:
        cov_multiplier = 1.0 if "100%" in coverage_type else (0.70 if "70%" in coverage_type else 0.15)
        default_delay = 0 if "Current" in delay_status else (1 if "Minor" in delay_status else 2)
        delays_arr = [default_delay, max(0, default_delay - 1), 0, 0, 0, 0] if default_delay > 0 else [0] * 6
        
        customer_record = dict(
            monthly_income=income, employment_type=employment, credit_limit=limit,
            credit_utilization=calc_util, current_outstanding=outstanding, debt_to_income=debt,
            num_active_loans=loans, credit_inquiries_6m=inquiries, missed_payment_count_12m=missed,
            cash_advance_6m=cash, avg_monthly_spend=spend, num_credit_cards=cards, transactions_6m=transactions
        )
        
        # Populate 6-month history: from editor if manually overridden, else auto-synthesized
        if override_history:
            for i in range(6):
                customer_record[BILLS[i]] = history_editor.iloc[i]["Bill Amount"]
                customer_record[PAYMENTS[i]] = history_editor.iloc[i]["Payment Amount"]
                customer_record[DELAYS[i]] = history_editor.iloc[i]["Delay (Months)"]
        else:
            factors = [1.0, 0.98, 0.95, 0.94, 0.92, 0.90]
            for i in range(6):
                bill_val = round(outstanding * factors[i], 2)
                customer_record[BILLS[i]] = bill_val
                customer_record[PAYMENTS[i]] = round(bill_val * cov_multiplier, 2)
                customer_record[DELAYS[i]] = delays_arr[i]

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
        
        # Binary classification flag uses the selected cutoff; tier badges are presentation-only
        if prob < 0.15:
            risk_label = "Low Risk (Below Cutoff)"
            badge_html = f'<span class="badge-low">{risk_label}</span>'
        elif prob < float(row.threshold):
            risk_label = "Moderate Risk (Below Cutoff)"
            badge_html = f'<span class="badge-mid">{risk_label}</span>'
        else:
            risk_label = "High Risk (Above Cutoff)"
            badge_html = f'<span class="badge-high">{risk_label}</span>'

        col_res2.markdown(f"**Risk Classification**<br>{badge_html}", unsafe_allow_html=True)
        col_res3.metric("Decision Cutoff Applied", f"{row.threshold:.1%}")
        st.caption(
            f"Classification flag: **{row.review_flag}** at **{row.threshold:.1%}** cutoff. "
            "Tier labels are presentation-only and not calibrated business credit policies."
        )
        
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
        
        st.dataframe(results, hide_index=True, width="stretch")
        st.download_button("Download Scored Results (CSV)", safe_csv(results), "scored_portfolio_results.csv", "text/csv")

# -------------------------------------------------------------
# PAGE 4: MODEL EVIDENCE & GOVERNANCE
# -------------------------------------------------------------
else:
    st.title("Model Evidence & Performance Analytics")
    st.markdown(f"Comprehensive validation and performance audit on the holdout test dataset ({meta['test']['rows']:,} customers).")
    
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
        st.dataframe(cm_df, width="stretch")
        
    with c_right, st.container(border=True):
        st.subheader("Probability Calibration Curve")
        calib = meta["test_calibration"]
        fig_cal = go.Figure()
        fig_cal.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal Calibration", line=dict(dash="dash", color="#94a3b8"))
        fig_cal.add_scatter(x=calib["predicted"], y=calib["observed"], mode="lines+markers", name="Model Estimate", line=dict(color="#0f766e", width=2))
        fig_cal.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Predicted Probability", yaxis_title="Empirical Default Rate")
        st.plotly_chart(fig_cal, width="stretch")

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
    st.plotly_chart(fig_thresh, width="stretch")

    with st.expander("Model Specifications & Architecture", expanded=False):
        st.write(f"• **Algorithm Architecture:** {meta['model_name']} ({meta.get('feature_set', 'A')} Feature Set)")
        st.write(f"• **Optimized Decision Cutoff:** {meta.get('threshold', 0.3185):.4f}")
        st.write(f"• **Probability Calibration:** {meta.get('calibration_method', 'Sigmoid Scaling')}")
        st.write(f"• **Input Data Fields:** {', '.join(RAW_FEATURES)}")
