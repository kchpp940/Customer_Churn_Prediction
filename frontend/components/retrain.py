import streamlit as st
import requests
import os
from datetime import datetime

API_URL = os.getenv("API_URL", "http://backend:8000")


def fetch_model_info():
    try:
        response = requests.get(f"{API_URL}/model/info", timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


def display_model_info(info):
    if not info:
        st.warning("Unable to fetch model information")
        return

    st.subheader("Current Model")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Status", "✅ Loaded" if info.get("loaded") else "❌ Not loaded")
    with col2:
        st.metric("Threshold", f"{info.get('threshold', 0):.2f}")
    with col3:
        meta = info.get("meta", {})
        updated_at = meta.get("updated_at", "Unknown")
        if updated_at != "Unknown":
            try:
                dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                updated_at = dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            except Exception:
                pass
        st.metric("Last Updated", updated_at)

    metrics = meta.get("metrics", {})
    if metrics:
        st.subheader("Performance Metrics")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
        with m2:
            st.metric("ROC AUC", f"{metrics.get('roc_auc', 0):.4f}")
        with m3:
            st.metric("F1 Score", f"{metrics.get('f1_score', 0):.4f}")

        st.write(f"**Training samples:** {metrics.get('train_samples', 'N/A')}")
        st.write(f"**Test samples:** {metrics.get('test_samples', 'N/A')}")


def retrain_model():
    st.header("🔄 Retrain Model")
    st.markdown("Upload a new CSV file with training data to retrain the model.")

    info = fetch_model_info()
    display_model_info(info)

    st.divider()

    st.subheader("Upload Training Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        st.info(f"File selected: **{uploaded_file.name}** ({uploaded_file.size:,} bytes)")

        if st.button("Start Retraining", type="primary"):
            with st.spinner("Training in progress... This may take a few minutes."):
                try:
                    response = requests.post(
                        f"{API_URL}/retrain",
                        files={"file": uploaded_file},
                        timeout=300
                    )

                    if response.status_code == 200:
                        result = response.json()
                        st.success("🎉 Model retrained and deployed successfully!")

                        data = result.get("data", {})
                        metrics = data.get("metrics", {})

                        st.subheader("New Model Metrics")
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
                        with c2:
                            st.metric("ROC AUC", f"{metrics.get('roc_auc', 0):.4f}")
                        with c3:
                            st.metric("F1 Score", f"{metrics.get('f1_score', 0):.4f}")

                        with st.expander("View Classification Report"):
                            cr = metrics.get("classification_report", {})
                            if isinstance(cr, dict):
                                report_df = []
                                for label, stats in cr.items():
                                    if isinstance(stats, dict):
                                        row = {"Class": label}
                                        row.update(stats)
                                        report_df.append(row)
                                if report_df:
                                    import pandas as pd
                                    st.dataframe(pd.DataFrame(report_df))

                        st.info("The new model is now active and will be used for all future predictions.")
                        st.rerun()
                    else:
                        error_detail = response.json().get("detail", response.text) if response.headers.get("content-type", "").startswith("application/json") else response.text
                        st.error(f"Retraining failed ({response.status_code}): {error_detail}")

                except requests.exceptions.Timeout:
                    st.error("Request timed out. The training might still be running in the background.")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

    with st.expander("📋 Required CSV Format"):
        st.markdown("""
        The CSV file must contain the following columns:

        | Column | Type | Description |
        |--------|------|-------------|
        | `tenure` | integer | Months with company |
        | `monthly_charges` | float | Monthly charges in $ |
        | `total_charges` | float | Total charges to date |
        | `churn` | string | 'Yes' or 'No' |
        | `contract` | string | Contract type |
        | `gender` | string | 'Female' or 'Male' |
        | `senior_citizen` | integer | 0 or 1 |
        | `partner` | string | 'Yes' or 'No' |
        | `dependents` | string | 'Yes' or 'No' |
        | `internet_service` | string | Internet service type |
        | `multiple_lines` | string | 'Yes' or 'No' |
        | `online_security` | string | 'Yes' or 'No' |
        | `online_backup` | string | 'Yes' or 'No' |
        | `device_protection` | string | 'Yes' or 'No' |
        | `tech_support` | string | 'Yes' or 'No' |
        | `streaming_tv` | string | 'Yes' or 'No' |
        | `streaming_movies` | string | 'Yes' or 'No' |
        | `paperless_billing` | string | 'Yes' or 'No' |
        | `payment_method` | string | Payment method |
        """)
