import plotly.express as px
import pandas as pd
from sklearn.cluster import KMeans
from metrics_calculator import prepare_service_usage_data, prepare_cluster_data


def _has_col(df, col):
    return col in df.columns and not df[col].dropna().empty


def plot_monthly_charges_histogram(df):
    if not _has_col(df, 'monthly_charges') or not _has_col(df, 'churn'):
        return None

    fig = px.histogram(
        df,
        x='monthly_charges',
        nbins=30,
        title="Monthly Charges Distribution",
        color='churn',
        marginal="box",
        template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.Plotly,
        hover_data={'tenure': True, 'total_charges': True} if _has_col(df, 'total_charges') else {'tenure': True}
    )
    fig.update_layout(
        xaxis_title="Monthly Charges ($)",
        yaxis_title="Number of Customers",
        title_font=dict(size=18, family="Segoe UI", color="#111111"),
        legend_title="Churn Status"
    )
    return fig


def plot_tenure_vs_charges(df):
    if not _has_col(df, 'tenure') or not _has_col(df, 'monthly_charges'):
        return None

    hover_data = {}
    if _has_col(df, 'gender'):
        hover_data['gender'] = True
    if _has_col(df, 'contract'):
        hover_data['contract'] = True

    fig = px.scatter(
        df,
        x='tenure',
        y='monthly_charges',
        color='churn' if _has_col(df, 'churn') else None,
        trendline="ols",
        title="Relationship Between Tenure and Monthly Charges",
        template="plotly_white",
        opacity=0.7,
        color_discrete_sequence=px.colors.qualitative.Plotly,
        hover_data=hover_data if hover_data else None
    )
    fig.update_layout(
        xaxis_title="Tenure (Months)",
        yaxis_title="Monthly Charges ($)",
        title_font=dict(size=18, family="Segoe UI", color="#111111"),
        legend_title="Churn Status",
        hovermode="closest"
    )
    return fig


def plot_churn_distribution(df):
    if not _has_col(df, 'churn'):
        return None

    churn_counts = df['churn'].value_counts().reset_index()
    churn_counts.columns = ['churn', 'count']
    fig = px.pie(
        churn_counts,
        names='churn',
        values='count',
        title="Churn Distribution",
        hole=0.4,
        template="plotly_white"
    )
    fig.update_traces(textinfo='percent+label')
    return fig


def plot_tenure_boxplot(df):
    if not _has_col(df, 'tenure') or not _has_col(df, 'churn'):
        return None

    fig = px.box(
        df,
        x='churn',
        y='tenure',
        title="Tenure Distribution by Churn",
        template="plotly_white"
    )
    fig.update_layout(
        xaxis_title="Churn",
        yaxis_title="Tenure (Months)",
        title_font=dict(size=18, family="Segoe UI", color="#111111")
    )
    return fig


def plot_payment_method_breakdown(df):
    if not _has_col(df, 'payment_method') or not _has_col(df, 'churn'):
        return None

    pm_data = df.groupby(['payment_method', 'churn']).size().reset_index(name='count')
    fig = px.bar(
        pm_data,
        x='payment_method',
        y='count',
        color='churn',
        barmode='group',
        title="Payment Method Breakdown by Churn",
        template="plotly_white"
    )
    fig.update_layout(xaxis_title="Payment Method", yaxis_title="Count")
    return fig


def plot_contract_churn(df):
    if not _has_col(df, 'contract') or not _has_col(df, 'churn'):
        return None

    contract_data = df.groupby(['contract', 'churn']).size().reset_index(name='count')
    fig = px.bar(
        contract_data,
        x='contract',
        y='count',
        color='churn',
        barmode='group',
        title="Churn by Contract Type",
        template="plotly_white"
    )
    fig.update_layout(xaxis_title="Contract Type", yaxis_title="Count")
    return fig


def plot_sunburst_chart(df):
    path_cols = []
    for col in ['contract', 'payment_method', 'churn']:
        if _has_col(df, col):
            path_cols.append(col)

    if len(path_cols) < 2:
        return None

    fig = px.sunburst(
        df,
        path=path_cols,
        title="Customer Segmentation by Contract, Payment Method, and Churn",
        template="plotly_white"
    )
    return fig


def plot_internet_service_donut(df):
    if not _has_col(df, 'internet_service') or not _has_col(df, 'churn'):
        return None

    internet_data = df.groupby(['internet_service', 'churn']).size().reset_index(name='count')
    fig = px.pie(
        internet_data,
        names='internet_service',
        values='count',
        title="Internet Service Usage",
        hole=0.5,
        template="plotly_white"
    )
    return fig


def expander_explanation(plot_name):
    explanations = {
        "churn_distribution": "This donut chart displays the overall proportion of customers who have churned versus those who have not. It provides a quick visual summary of the churn status.",
        "monthly_charges": "This histogram, with a marginal box plot, illustrates the distribution of monthly charges among customers. The box shows medians, quartiles, and potential outliers.",
        "tenure_vs_charges": "This scatter plot depicts the relationship between customer tenure and monthly charges. The OLS trendline reveals the overall trend and highlights clusters or outliers.",
        "tenure_boxplot": "This box plot compares tenure distributions for churned vs. non-churned customers, highlighting differences in customer loyalty.",
        "payment_method": "This bar chart shows how payment methods correlate with churn, indicating which methods may be linked to higher churn rates.",
        "contract_churn": "This visualization breaks down churn by contract type, showing that month-to-month contracts often have higher churn rates.",
        "sunburst": "The sunburst chart provides a multi-level view of customer segmentation by contract type, payment method, and churn status.",
        "internet_service": "This donut chart represents the usage of different internet service types and their relation to churn."
    }
    return explanations.get(plot_name, "No explanation available.")


def plot_null_values_heatmap(df):
    if df.isnull().sum().sum() == 0:
        return None
    missing = df.isnull().astype(int)
    fig = px.imshow(missing, color_continuous_scale='Blues', title="Missing Values Heatmap", template="plotly_white")
    return fig


def plot_senior_vs_churn(df):
    if not _has_col(df, 'senior_citizen') or not _has_col(df, 'churn'):
        return None

    df_copy = df.copy()
    df_copy['SeniorCitizenCat'] = df_copy['senior_citizen'].apply(lambda x: 'Yes' if x == 1 else 'No')
    senior_counts = df_copy.groupby(['SeniorCitizenCat', 'churn']).size().reset_index(name='count')
    fig = px.bar(senior_counts, x='SeniorCitizenCat', y='count', color='churn',
                 title="Senior Citizen vs. Churn", barmode='group', template="plotly_white")
    fig.update_layout(xaxis_title="Senior Citizen", yaxis_title="Count")
    return fig


def plot_partner_dependents_vs_churn(df):
    if not _has_col(df, 'partner') or not _has_col(df, 'dependents') or not _has_col(df, 'churn'):
        return None

    df_copy = df.copy()
    df_copy['PartnerDependents'] = df_copy['partner'] + " & " + df_copy['dependents']
    pd_counts = df_copy.groupby(['PartnerDependents', 'churn']).size().reset_index(name='count')
    fig = px.bar(pd_counts, x='PartnerDependents', y='count', color='churn',
                 title="Partner & Dependents vs. Churn", barmode='group', template="plotly_white")
    fig.update_layout(xaxis_title="Partner & Dependents", yaxis_title="Count")
    return fig


def plot_gender_vs_churn(df):
    if not _has_col(df, 'gender') or not _has_col(df, 'churn'):
        return None

    gender_counts = df.groupby(['gender', 'churn']).size().reset_index(name='count')
    fig = px.bar(gender_counts, x='gender', y='count', color='churn',
                 title="Gender vs. Churn", barmode='group', template="plotly_white")
    fig.update_layout(xaxis_title="Gender", yaxis_title="Count")
    return fig


def plot_service_usage_vs_churn(df):
    usage_data = prepare_service_usage_data(df)
    if usage_data is None:
        return None

    fig = px.bar(
        usage_data,
        x='Service',
        y='Usage',
        color='churn',
        barmode='group',
        title="Service Usage vs. Churn",
        template="plotly_white"
    )
    fig.update_layout(xaxis_title="Service", yaxis_title="Count of 'Yes'")
    return fig


def plot_paperlessbilling_vs_churn(df):
    if not _has_col(df, 'paperless_billing') or not _has_col(df, 'churn'):
        return None

    pb_counts = df.groupby(['paperless_billing', 'churn']).size().reset_index(name='count')
    fig = px.bar(pb_counts, x='paperless_billing', y='count', color='churn',
                 title="Paperless Billing vs. Churn", barmode='group', template="plotly_white")
    fig.update_layout(xaxis_title="Paperless Billing", yaxis_title="Count")
    return fig


def plot_totalcharges_boxplot(df):
    if not _has_col(df, 'total_charges') or not _has_col(df, 'churn'):
        return None

    fig = px.box(df, x='churn', y='total_charges', title="Total Charges by Churn", template="plotly_white")
    fig.update_layout(xaxis_title="Churn", yaxis_title="Total Charges ($)")
    return fig


def plot_scatter_matrix(df):
    numeric_columns = []
    for col in ['tenure', 'monthly_charges']:
        if _has_col(df, col):
            numeric_columns.append(col)
    if _has_col(df, 'total_charges'):
        numeric_columns.append('total_charges')

    if len(numeric_columns) < 2:
        return None

    fig = px.scatter_matrix(
        df,
        dimensions=numeric_columns,
        color='churn' if _has_col(df, 'churn') else None,
        template="plotly_white",
        title="Scatter Matrix for Numerical Features",
        height=800,
        width=800
    )
    fig.update_traces(diagonal_visible=False, marker=dict(size=3, opacity=0.7))
    fig.update_layout(
        title_font=dict(size=18, family="Segoe UI", color="#111111"),
        margin=dict(l=50, r=50, b=50, t=50),
        plot_bgcolor="white"
    )
    return fig


def plot_kmeans_clusters(df):
    cluster_data = prepare_cluster_data(df)
    if cluster_data is None or cluster_data.empty:
        return None

    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(cluster_data)
    cluster_data['Cluster'] = clusters.astype(str)

    if _has_col(df, 'churn'):
        cluster_data['churn'] = df.loc[cluster_data.index, 'churn']

    fig = px.scatter(
        cluster_data,
        x='tenure',
        y='monthly_charges',
        color='Cluster',
        symbol='churn' if 'churn' in cluster_data.columns else None,
        title="KMeans Clusters of Customers",
        template="plotly_white"
    )
    fig.update_layout(xaxis_title="Tenure (Months)", yaxis_title="Monthly Charges ($)")
    return fig
