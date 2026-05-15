import streamlit as st
from utils import load_data
from components.sidebar import filter_data
from components.metrics import display_summary_metrics, download_filtered_data
from components.plots import (
    plot_churn_distribution, plot_tenure_boxplot, plot_monthly_charges_histogram,
    plot_tenure_vs_charges, plot_payment_method_breakdown, plot_contract_churn,
    plot_sunburst_chart, plot_internet_service_donut, expander_explanation,
    plot_null_values_heatmap, plot_senior_vs_churn, plot_partner_dependents_vs_churn,
    plot_gender_vs_churn, plot_service_usage_vs_churn, plot_paperlessbilling_vs_churn,
    plot_totalcharges_boxplot, plot_scatter_matrix, plot_kmeans_clusters
)
from components.insights import insights_tab
from components.prediction import prediction_form
from components.about import about_tab

st.set_page_config(
    page_title="Customer Churn Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

SIDEBAR_REQUIRED_FIELDS = [
    'contract', 'gender', 'payment_method', 'internet_service',
    'partner', 'dependents', 'tenure'
]

INSIGHTS_REQUIRED_FIELDS = [
    'churn', 'tenure', 'monthly_charges', 'total_charges'
]

OVERVIEW_PLOT_REQUIREMENTS = {
    'plot_churn_distribution': ['churn'],
    'plot_tenure_boxplot': ['churn', 'tenure'],
    'plot_monthly_charges_histogram': ['churn', 'monthly_charges'],
    'plot_tenure_vs_charges': ['tenure', 'monthly_charges'],
    'plot_payment_method_breakdown': ['payment_method', 'churn'],
    'plot_contract_churn': ['contract', 'churn'],
    'plot_sunburst_chart': ['contract', 'payment_method', 'churn'],
    'plot_internet_service_donut': ['internet_service', 'churn'],
    'plot_gender_vs_churn': ['gender', 'churn'],
    'plot_senior_vs_churn': ['senior_citizen', 'churn'],
    'plot_partner_dependents_vs_churn': ['partner', 'dependents', 'churn'],
    'plot_service_usage_vs_churn': ['customer_id', 'churn'],
    'plot_paperlessbilling_vs_churn': ['paperless_billing', 'churn'],
    'plot_totalcharges_boxplot': ['total_charges', 'churn'],
    'plot_scatter_matrix': ['tenure', 'monthly_charges'],
    'plot_kmeans_clusters': ['tenure', 'monthly_charges'],
}


def _check_fields(df, required_fields):
    if df.empty:
        return False, []
    missing = [f for f in required_fields if f not in df.columns]
    return len(missing) == 0, missing


def _safe_plot(plot_func, df, key, required_fields=None):
    if required_fields:
        has_fields, missing = _check_fields(df, required_fields)
        if not has_fields:
            st.info(f"ℹ️ Missing columns: {', '.join(missing)}")
            return
    fig = plot_func(df)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, key=key)
    else:
        st.info("ℹ️ Insufficient data for this visualization.")


def _render_data_preview(df, missing_fields=None):
    st.subheader("Data Preview")
    if df.empty:
        st.info("ℹ️ No data to preview.")
    else:
        st.dataframe(df.head(20))
        if missing_fields:
            st.warning(f"⚠️ Some features are unavailable: {', '.join(missing_fields)}")


def _render_overflow_tab(df, has_core_fields):
    st.header("🏠 Overview")

    if not has_core_fields:
        _render_data_preview(df)
        return

    display_summary_metrics(df)
    download_filtered_data(df)

    st.subheader("General Visualizations")
    col1, col2 = st.columns(2)
    with col1:
        _safe_plot(plot_churn_distribution, df, "plot_churn_distribution", ['churn'])
        with st.expander("About Churn Distribution"):
            st.markdown(expander_explanation("churn_distribution"))
        _safe_plot(plot_tenure_boxplot, df, "plot_tenure_boxplot", ['churn', 'tenure'])
        with st.expander("About Tenure Distribution"):
            st.markdown(expander_explanation("tenure_boxplot"))
    with col2:
        _safe_plot(plot_monthly_charges_histogram, df, "plot_monthly_charges_histogram", ['churn', 'monthly_charges'])
        with st.expander("About Monthly Charges Distribution"):
            st.markdown(expander_explanation("monthly_charges"))
        _safe_plot(plot_tenure_vs_charges, df, "plot_tenure_vs_charges", ['tenure', 'monthly_charges'])
        with st.expander("About Tenure vs. Monthly Charges"):
            st.markdown(expander_explanation("tenure_vs_charges"))

    st.markdown("### Additional Visualizations")
    col3, col4 = st.columns(2)
    with col3:
        _safe_plot(plot_payment_method_breakdown, df, "plot_payment_method_breakdown", ['payment_method', 'churn'])
        with st.expander("About Payment Method Breakdown"):
            st.markdown(expander_explanation("payment_method"))
    with col4:
        _safe_plot(plot_contract_churn, df, "plot_contract_churn", ['contract', 'churn'])
        with st.expander("About Churn by Contract"):
            st.markdown(expander_explanation("contract_churn"))

    _safe_plot(plot_sunburst_chart, df, "plot_sunburst_chart_1", ['contract', 'payment_method', 'churn'])
    with st.expander("About Customer Segmentation"):
        st.markdown(expander_explanation("sunburst"))

    _safe_plot(plot_internet_service_donut, df, "plot_internet_service_donut", ['internet_service', 'churn'])
    with st.expander("About Internet Service Usage"):
        st.markdown(expander_explanation("internet_service"))

    _render_data_preview(df)

    st.markdown("## Category-Based Analysis")
    with st.expander("🧩 Dataset Understanding and Initial Exploration"):
        st.info("Checking for missing values:")
        null_fig = plot_null_values_heatmap(df)
        if null_fig:
            st.plotly_chart(null_fig, use_container_width=True, key="plot_null_values_heatmap")
        else:
            st.info("No missing values detected.")

    with st.expander("🔍 Demographic Analysis"):
        _safe_plot(plot_gender_vs_churn, df, "plot_gender_vs_churn", ['gender', 'churn'])
        _safe_plot(plot_senior_vs_churn, df, "plot_senior_vs_churn", ['senior_citizen', 'churn'])
        _safe_plot(plot_partner_dependents_vs_churn, df, "plot_partner_dependents_vs_churn", ['partner', 'dependents', 'churn'])

    with st.expander("📶 Service Usage and Subscription Type"):
        _safe_plot(plot_service_usage_vs_churn, df, "plot_service_usage_vs_churn", ['customer_id', 'churn'])

    with st.expander("💰 Tenure and Payment Patterns"):
        _safe_plot(plot_paperlessbilling_vs_churn, df, "plot_paperlessbilling_vs_churn", ['paperless_billing', 'churn'])
        _safe_plot(plot_totalcharges_boxplot, df, "plot_totalcharges_boxplot", ['total_charges', 'churn'])
        _safe_plot(plot_scatter_matrix, df, "plot_scatter_matrix", ['tenure', 'monthly_charges'])

    with st.expander("📈 Correlations and Feature Importance"):
        _safe_plot(plot_scatter_matrix, df, "plot_scatter_matrix_2", ['tenure', 'monthly_charges'])

    with st.expander("🧠 Segment-Based Analysis (Clustering)"):
        _safe_plot(plot_kmeans_clusters, df, "plot_kmeans_clusters", ['tenure', 'monthly_charges'])


def main():
    st.title("Customer Churn Dashboard")
    st.markdown("""
    Welcome to the **Customer Churn Dashboard**. This interactive tool allows you to explore key insights from the Telco Customer Churn data.
    Use the sidebar to filter data and switch between tabs for an in-depth look at visualizations, insights, predictions, and more.
    """)

    try:
        data = load_data()
    except Exception as e:
        st.error(f"❌ Failed to load data: {str(e)}")
        return

    has_sidebar_fields, sidebar_missing = _check_fields(data, SIDEBAR_REQUIRED_FIELDS)
    has_insights_fields, insights_missing = _check_fields(data, INSIGHTS_REQUIRED_FIELDS)
    has_core_fields = has_sidebar_fields and has_insights_fields

    filtered_data = data.copy()
    if has_sidebar_fields:
        try:
            filtered_data = filter_data(data)
        except Exception as e:
            st.warning(f"⚠️ Filter options unavailable: {str(e)}")
    else:
        st.sidebar.info(f"ℹ️ Filter options unavailable. Missing: {', '.join(sidebar_missing)}")

    tabs = st.tabs(["🏠 Overview", "📊 Insights", "🔮 Prediction", "ℹ️ About"])

    with tabs[0]:
        _render_overflow_tab(filtered_data, has_core_fields)

    with tabs[1]:
        if has_insights_fields:
            try:
                insights_tab(filtered_data)
            except Exception as e:
                st.error(f"❌ Insights unavailable: {str(e)}")
                _render_data_preview(filtered_data, insights_missing)
        else:
            st.info(f"ℹ️ Insights tab unavailable. Missing required columns: {', '.join(insights_missing)}")
            _render_data_preview(filtered_data, insights_missing)

    with tabs[2]:
        st.header("🔮 Prediction")
        st.markdown("Enter customer details below to predict churn using our trained model.")
        prediction_form()

    with tabs[3]:
        about_tab()


if __name__ == "__main__":
    main()
