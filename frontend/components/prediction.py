import streamlit as st
from api_client import api_post

def prediction_form():
    st.header("🔮 Customer Churn Prediction")
    st.markdown(
        "Fill in the customer's profile below. "
        "Hover over any input for guidance on how to choose."
    )
    with st.form("prediction_form"):
        tenure = st.number_input(
            "⏳ Tenure (months)",
            min_value=0, max_value=100, value=12,
            help="How many months this customer has been with the company."
        )
        monthly_charges = st.number_input(
            "💰 Monthly Charges ($)",
            min_value=0.0, value=70.0, format="%.2f",
            help="What the customer pays every month, on average."
        )

        contract = st.selectbox(
            "📄 Contract Type",
            ["Month-to-month", "One year", "Two year"],
            help=(
                "Month-to-month contracts often see higher churn.\n"
                "One- and two-year contracts generally retain customers longer."
            )
        )
        gender = st.selectbox(
            "👤 Gender",
            ["Female", "Male"],
            help="Select the customer's reported gender."
        )
        senior_citizen = st.selectbox(
            "🧓 Senior Citizen",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            help="Whether the customer is a senior citizen (1 = Yes)."
        )
        partner = st.selectbox(
            "💑 Has Partner?",
            ["Yes", "No"],
            help="Whether the customer has a partner."
        )
        dependents = st.selectbox(
            "👨‍👩‍👧 Has Dependents?",
            ["Yes", "No"],
            help="Whether the customer has dependents."
        )

        internet_service = st.selectbox(
            "🌐 Internet Service",
            ["DSL", "Fiber optic", "No"],
            help=(
                "Type of internet service the customer uses. "
                "Customers with Fiber optic historically churn more."
            )
        )
        paperless_billing = st.selectbox(
            "🧾 Paperless Billing?",
            ["Yes", "No"],
            help="Whether the customer uses paperless billing."
        )
        payment_method = st.selectbox(
            "💳 Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            help=(
                "How the customer pays their bill. "
                "Electronic check users are often at higher churn risk."
            )
        )

        services_list = st.multiselect(
            "🛎️ Optional Services",
            ["Multiple Lines", "Online Security", "Online Backup",
             "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies"],
            help=(
                "Choose all optional services the customer subscribes to. "
                "More services generally indicate lower churn risk."
            )
        )

        submitted = st.form_submit_button("Predict Churn")
        if submitted:
            payload = {
                "tenure": tenure,
                "monthly_charges": monthly_charges,
                "contract": contract,
                "gender": gender,
                "senior_citizen": senior_citizen,
                "partner": partner,
                "dependents": dependents,
                "internet_service": internet_service,
                "paperless_billing": paperless_billing,
                "payment_method": payment_method,
                "services_list": services_list
            }
            result = api_post("/predict", json=payload)
            st.success(
                f"**Prediction:** {result['prediction']}  \n"
                f"**Churn Probability:** {result['probability']:.2%}"
            )
