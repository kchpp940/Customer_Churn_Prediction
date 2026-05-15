import streamlit as st
from metrics_calculator import calculate_summary_metrics


def _safe_metric(label, value, fmt="{:.2f}", suffix=""):
    if value is None:
        st.metric(label, "—")
    else:
        st.metric(label, f"{fmt.format(value)}{suffix}")


def display_summary_metrics(df):
    if df.empty:
        st.info("ℹ️ No data available to display metrics.")
        return

    metrics = calculate_summary_metrics(df)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _safe_metric("👥 Total Customers", metrics['total_customers'], fmt="{:,.0f}")
    with col2:
        _safe_metric("📉 Churn Rate (%)", metrics['churn_rate'], suffix="%")
    with col3:
        _safe_metric("💰 Avg. Monthly Charges", metrics['avg_monthly_charges'], fmt="${:.2f}")
    with col4:
        _safe_metric("⏳ Avg. Tenure (months)", metrics['avg_tenure'], fmt="{:.1f}")


def download_filtered_data(df):
    if df.empty:
        st.info("ℹ️ No data available for download.")
        return

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv,
        file_name="filtered_data.csv",
        mime="text/csv"
    )
