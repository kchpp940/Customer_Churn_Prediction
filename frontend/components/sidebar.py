import streamlit as st
from frontend_errors import check_columns, warn_missing_columns

def filter_data(df):
    required_cols = ['contract', 'gender', 'payment_method', 'internet_service', 'partner', 'dependents', 'tenure']
    ok, missing = check_columns(df, required_cols)
    if not ok:
        warn_missing_columns(missing)
        return df

    st.sidebar.markdown(
        """
        <div style="padding: 10px; background-color: #f8f9fa; border-radius: 5px; margin-bottom: 10px;">
            <h2 style="color: #111111; font-family: 'Segoe UI', sans-serif; text-align: center;">🔎 Filter Options</h2>
            <p style="font-size: 14px; text-align: center; color: #333333;">Use the options below to refine the data view</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if 'contract' in df.columns:
        contracts = sorted(df['contract'].unique())
        selected_contracts = st.sidebar.multiselect("📄 Contract Type", contracts, default=contracts, key="contract_multiselect")
        df = df[df['contract'].isin(selected_contracts)]

    if 'gender' in df.columns:
        genders = sorted(df['gender'].unique())
        selected_genders = st.sidebar.multiselect("👤 Gender", genders, default=genders, key="gender_multiselect")
        df = df[df['gender'].isin(selected_genders)]

    if 'payment_method' in df.columns:
        payment_methods = sorted(df['payment_method'].unique())
        selected_payments = st.sidebar.multiselect("💳 Payment Method", payment_methods, default=payment_methods, key="payment_multiselect")
        df = df[df['payment_method'].isin(selected_payments)]

    if 'internet_service' in df.columns:
        internet_services = sorted(df['internet_service'].unique())
        selected_internet = st.sidebar.multiselect("🌐 Internet Service", internet_services, default=internet_services, key="internet_multiselect")
        df = df[df['internet_service'].isin(selected_internet)]

    if 'partner' in df.columns:
        partner_options = sorted(df['partner'].unique())
        selected_partner = st.sidebar.multiselect("💑 Partner", partner_options, default=partner_options, key="partner_multiselect")
        df = df[df['partner'].isin(selected_partner)]

    if 'dependents' in df.columns:
        dependents_options = sorted(df['dependents'].unique())
        selected_dependents = st.sidebar.multiselect("👨‍👩‍👧 Dependents", dependents_options, default=dependents_options, key="dependents_multiselect")
        df = df[df['dependents'].isin(selected_dependents)]

    if 'tenure' in df.columns:
        min_tenure, max_tenure = int(df['tenure'].min()), int(df['tenure'].max())
        tenure_range = st.sidebar.slider("⏳ Tenure Range (months)", min_value=min_tenure, max_value=max_tenure, value=(min_tenure, max_tenure), key="tenure_slider")
        df = df[(df['tenure'] >= tenure_range[0]) & (df['tenure'] <= tenure_range[1])]

    return df
