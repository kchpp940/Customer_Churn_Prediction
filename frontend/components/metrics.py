import streamlit as st
import pandas as pd

def safe_get_column(df, col_name):
    """Safely get a column, return None if not available."""
    if col_name in df.columns:
        return df[col_name]
    return None

def display_summary_metrics(df):
    """Display core summary metrics with graceful degradation."""
    total_customers = df.shape[0]
    churn_col = safe_get_column(df, 'churn')
    monthly_col = safe_get_column(df, 'monthly_charges')
    tenure_col = safe_get_column(df, 'tenure')

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("👥 Total Customers", total_customers)

    if churn_col is not None:
        churn_rate = (churn_col.astype(str).str.lower() == 'yes').mean() * 100
        col2.metric("📉 Churn Rate (%)", f"{churn_rate:.2f}%")
    else:
        col2.metric("📉 Churn Rate (%)", "N/A", help="Missing 'churn' field")

    if monthly_col is not None:
        avg_monthly = monthly_col.mean()
        col3.metric("💰 Avg. Monthly Charges", f"${avg_monthly:.2f}")
    else:
        col3.metric("💰 Avg. Monthly Charges", "N/A", help="Missing 'monthly_charges' field")

    if tenure_col is not None:
        avg_tenure = tenure_col.mean()
        col4.metric("⏳ Avg. Tenure (months)", f"{avg_tenure:.1f}")
    else:
        col4.metric("⏳ Avg. Tenure (months)", "N/A", help="Missing 'tenure' field")

def display_business_profile(df):
    """Display comprehensive business profile metrics."""
    st.subheader("📊 Business Profile")

    churn_col = safe_get_column(df, 'churn')
    contract_col = safe_get_column(df, 'contract')
    monthly_col = safe_get_column(df, 'monthly_charges')
    tenure_col = safe_get_column(df, 'tenure')

    profile_col1, profile_col2 = st.columns(2)

    with profile_col1:
        if churn_col is not None and contract_col is not None:
            st.markdown("#### Churn by Contract Type")
            contract_churn = df.groupby(contract_col.name)[churn_col.name].apply(
                lambda x: (x.astype(str).str.lower() == 'yes').mean() * 100
            ).sort_values(ascending=False)

            for contract_type, rate in contract_churn.items():
                st.metric(
                    f"📄 {contract_type}",
                    f"{rate:.1f}%",
                    delta=None
                )
        else:
            st.info("⚠️ Contract churn distribution is not available (missing 'contract' or 'churn' field)")

    with profile_col2:
        if monthly_col is not None and churn_col is not None:
            st.markdown("#### Churn Risk by Monthly Charge")
            df_temp = df.copy()
            df_temp['monthly_bucket'] = pd.cut(
                df_temp[monthly_col.name],
                bins=[0, 30, 60, 90, 130, float('inf')],
                labels=['$0-30', '$30-60', '$60-90', '$90-130', '$130+']
            )
            bucket_churn = df_temp.groupby('monthly_bucket', observed=True)[churn_col.name].apply(
                lambda x: (x.astype(str).str.lower() == 'yes').mean() * 100
            )

            for bucket, rate in bucket_churn.items():
                st.metric(
                    f"💵 {bucket}",
                    f"{rate:.1f}%",
                    delta=None
                )
        else:
            st.info("⚠️ Monthly charge risk analysis is not available (missing 'monthly_charges' or 'churn' field)")

    st.markdown("---")

    risk_col1, risk_col2, risk_col3 = st.columns(3)

    with risk_col1:
        if churn_col is not None:
            churned_count = (churn_col.astype(str).str.lower() == 'yes').sum()
            churned_pct = (churned_count / len(df)) * 100
            st.metric(
                "⚠️ Churned Customers",
                f"{churned_count}",
                f"{churned_pct:.1f}%"
            )
        else:
            st.metric("⚠️ Churned Customers", "N/A", help="Missing 'churn' field")

    with risk_col2:
        if tenure_col is not None and churn_col is not None:
            high_risk_mask = (tenure_col <= 12) & (churn_col.astype(str).str.lower() == 'yes')
            high_risk_count = high_risk_mask.sum()
            high_risk_pct = (high_risk_count / len(df)) * 100
            st.metric(
                "🔥 High-Risk Customers",
                f"{high_risk_count}",
                f"{high_risk_pct:.1f}%"
            )
        else:
            st.metric("🔥 High-Risk Customers", "N/A", help="Missing 'tenure' or 'churn' field")

    with risk_col3:
        if tenure_col is not None:
            loyal_mask = tenure_col > 48
            loyal_count = loyal_mask.sum()
            loyal_pct = (loyal_count / len(df)) * 100
            st.metric(
                "💎 Loyal Customers",
                f"{loyal_count}",
                f"{loyal_pct:.1f}%"
            )
        else:
            st.metric("💎 Loyal Customers", "N/A", help="Missing 'tenure' field")

def download_filtered_data(df):
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv,
        file_name="filtered_data.csv",
        mime="text/csv"
    )
