import streamlit as st
from utils import load_data
from components.sidebar import filter_data
from components.metrics import display_summary_metrics, display_business_profile, download_filtered_data
from components.plots import (
    plot_churn_distribution, plot_tenure_boxplot, plot_monthly_charges_histogram,
    plot_tenure_vs_charges, plot_payment_method_breakdown, plot_contract_churn,
    plot_sunburst_chart, plot_internet_service_donut, expander_explanation,
    plot_null_values_heatmap, plot_senior_vs_churn, plot_partner_dependents_vs_churn,
    plot_gender_vs_churn, plot_service_usage_vs_churn, plot_paperlessbilling_vs_churn,
    plot_totalcharges_boxplot, plot_scatter_matrix, plot_kmeans_clusters,
    plot_contract_churn_rate, plot_monthly_charges_risk
)
from components.insights import insights_tab
from components.prediction import prediction_form
from components.about import about_tab

st.set_page_config(
    page_title="Customer Churn Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

CORE_PROFILE_FIELDS = ['churn', 'contract', 'monthly_charges', 'tenure']

def main():
    st.title("Customer Churn Dashboard")
    st.markdown("""
    Welcome to the **Customer Churn Dashboard**. This interactive tool allows you to explore key insights from the Telco Customer Churn data.
    Use the sidebar to filter data and switch between tabs for an in-depth look at visualizations, insights, predictions, and more.
    """)

    data, error = load_data()

    if data is None:
        st.error(f"⚠️ {error or 'Unable to load data'}")
        st.info("Please check your database connection configuration or contact an administrator to load data.")
        return

    missing_core = [f for f in CORE_PROFILE_FIELDS if f not in data.columns]
    core_fields_ok = len(missing_core) == 0

    if error:
        st.warning(f"⚠️ {error}")

    if not core_fields_ok:
        st.warning(f"⚠️ Core business profile fields are missing: {', '.join(missing_core)}. Showing raw data only.")
        st.subheader("Data Preview")
        st.dataframe(data)
        download_filtered_data(data)
        return

    filtered_data = filter_data(data)

    tabs = st.tabs(["🏠 Overview", "📊 Insights", "🔮 Prediction", "ℹ️ About"])

    with tabs[0]:
        st.header("🏠 Overview")
        display_summary_metrics(filtered_data)
        download_filtered_data(filtered_data)

        display_business_profile(filtered_data)

        st.subheader("General Visualizations")
        col1, col2 = st.columns(2)
        with col1:
            fig_cc = plot_contract_churn_rate(filtered_data)
            if fig_cc:
                st.plotly_chart(fig_cc, use_container_width=True, key="plot_contract_churn_rate")
            else:
                st.info("⚠️ Contract churn rate chart is not available")

            st.plotly_chart(plot_churn_distribution(filtered_data), use_container_width=True, key="plot_churn_distribution")
            with st.expander("About Churn Distribution"):
                st.markdown(expander_explanation("churn_distribution"))
            st.plotly_chart(plot_tenure_boxplot(filtered_data), use_container_width=True, key="plot_tenure_boxplot")
            with st.expander("About Tenure Distribution"):
                st.markdown(expander_explanation("tenure_boxplot"))
        with col2:
            fig_mc = plot_monthly_charges_risk(filtered_data)
            if fig_mc:
                st.plotly_chart(fig_mc, use_container_width=True, key="plot_monthly_charges_risk")
            else:
                st.info("⚠️ Monthly charges risk chart is not available")

            st.plotly_chart(plot_monthly_charges_histogram(filtered_data), use_container_width=True, key="plot_monthly_charges_histogram")
            with st.expander("About Monthly Charges Distribution"):
                st.markdown(expander_explanation("monthly_charges"))
            st.plotly_chart(plot_tenure_vs_charges(filtered_data), use_container_width=True, key="plot_tenure_vs_charges")
            with st.expander("About Tenure vs. Monthly Charges"):
                st.markdown(expander_explanation("tenure_vs_charges"))

        st.markdown("### Additional Visualizations")
        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(plot_payment_method_breakdown(filtered_data), use_container_width=True, key="plot_payment_method_breakdown")
            with st.expander("About Payment Method Breakdown"):
                st.markdown(expander_explanation("payment_method"))
        with col4:
            st.plotly_chart(plot_contract_churn(filtered_data), use_container_width=True, key="plot_contract_churn")
            with st.expander("About Churn by Contract"):
                st.markdown(expander_explanation("contract_churn"))

        st.plotly_chart(plot_sunburst_chart(filtered_data), use_container_width=True, key="plot_sunburst_chart_1")
        with st.expander("About Customer Segmentation"):
            st.markdown(expander_explanation("sunburst"))

        st.plotly_chart(plot_internet_service_donut(filtered_data), use_container_width=True, key="plot_internet_service_donut")
        with st.expander("About Internet Service Usage"):
            st.markdown(expander_explanation("internet_service"))

        st.subheader("Data Preview")
        st.dataframe(filtered_data.head(20))

        st.markdown("## Category-Based Analysis")
        with st.expander("🧩 Dataset Understanding and Initial Exploration"):
            st.info("Checking for missing values:")
            null_fig = plot_null_values_heatmap(filtered_data)
            if null_fig:
                st.plotly_chart(null_fig, use_container_width=True, key="plot_null_values_heatmap")
            else:
                st.info("No missing values detected.")

        with st.expander("🔍 Demographic Analysis"):
            st.plotly_chart(plot_gender_vs_churn(filtered_data), use_container_width=True, key="plot_gender_vs_churn")
            st.plotly_chart(plot_senior_vs_churn(filtered_data), use_container_width=True, key="plot_senior_vs_churn")
            st.plotly_chart(plot_partner_dependents_vs_churn(filtered_data), use_container_width=True, key="plot_partner_dependents_vs_churn")

        with st.expander("📶 Service Usage and Subscription Type"):
            st.plotly_chart(plot_service_usage_vs_churn(filtered_data), use_container_width=True, key="plot_service_usage_vs_churn")

        with st.expander("💰 Tenure and Payment Patterns"):
            fig_pb = plot_paperlessbilling_vs_churn(filtered_data)
            if fig_pb:
                st.plotly_chart(fig_pb, use_container_width=True, key="plot_paperlessbilling_vs_churn")
            else:
                st.info("No 'PaperlessBilling' column found.")
            fig_total = plot_totalcharges_boxplot(filtered_data)
            if fig_total:
                st.plotly_chart(fig_total, use_container_width=True, key="plot_totalcharges_boxplot")
            else:
                st.info("No 'TotalCharges' data available.")
            st.plotly_chart(plot_scatter_matrix(filtered_data), use_container_width=True, key="plot_scatter_matrix")

        with st.expander("📈 Correlations and Feature Importance"):
            st.plotly_chart(plot_scatter_matrix(filtered_data), use_container_width=True, key="plot_scatter_matrix_2")

        with st.expander("🧠 Segment-Based Analysis"):
            fig_km = plot_kmeans_clusters(filtered_data)
            if fig_km:
                st.plotly_chart(fig_km, use_container_width=True, key="plot_kmeans_clusters")
            else:
                st.info("Cluster analysis is not available.")

    with tabs[1]:
        insights_tab(filtered_data)

    with tabs[2]:
        st.header("🔮 Prediction")
        st.markdown("Enter customer details below to predict churn using our trained model.")
        prediction_form()

    with tabs[3]:
        about_tab()

if __name__ == "__main__":
    main()
