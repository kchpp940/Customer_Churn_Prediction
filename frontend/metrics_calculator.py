import pandas as pd
from typing import Dict, List, Optional, Tuple


def _is_churn(series: pd.Series) -> pd.Series:
    return series.str.strip().str.lower() == 'yes'


def _has_col(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and not df[col].dropna().empty


def calculate_summary_metrics(df: pd.DataFrame) -> Dict[str, Optional[float]]:
    if df.empty:
        return {
            'total_customers': 0,
            'churn_rate': None,
            'avg_monthly_charges': None,
            'avg_tenure': None
        }

    total_customers = df.shape[0]
    churn_rate = _is_churn(df['churn']).mean() * 100 if _has_col(df, 'churn') else None
    avg_monthly_charges = df['monthly_charges'].mean() if _has_col(df, 'monthly_charges') else None
    avg_tenure = df['tenure'].mean() if _has_col(df, 'tenure') else None

    return {
        'total_customers': total_customers,
        'churn_rate': churn_rate,
        'avg_monthly_charges': avg_monthly_charges,
        'avg_tenure': avg_tenure
    }


def calculate_churn_rate_by_segment(df: pd.DataFrame, segment_col: str) -> Optional[pd.DataFrame]:
    if not _has_col(df, 'churn') or not _has_col(df, segment_col):
        return None

    result = df.groupby(segment_col)['churn'].apply(
        lambda x: _is_churn(x).mean() * 100
    ).reset_index(name='churn_rate')
    return result


def calculate_insights(df: pd.DataFrame) -> List[str]:
    insights = []

    if df.empty or not _has_col(df, 'churn'):
        return ["No sufficient data to generate insights."]

    overall_churn_rate = _is_churn(df['churn']).mean() * 100
    insights.append(f"**Overall Churn Rate:** {overall_churn_rate:.2f}% of customers have churned.")

    if _has_col(df, 'contract'):
        contract_churn = calculate_churn_rate_by_segment(df, 'contract')
        if contract_churn is not None:
            for _, row in contract_churn.iterrows():
                insights.append(f"**Churn Rate for {row['contract']} Contracts:** {row['churn_rate']:.2f}%")

    if _has_col(df, 'internet_service'):
        internet_churn = calculate_churn_rate_by_segment(df, 'internet_service')
        if internet_churn is not None:
            for _, row in internet_churn.iterrows():
                insights.append(f"**Churn Rate for {row['internet_service']} Service:** {row['churn_rate']:.2f}%")

    if _has_col(df, 'monthly_charges'):
        avg_charges = df.groupby('churn')['monthly_charges'].mean().reset_index()
        for _, row in avg_charges.iterrows():
            insights.append(f"**Avg. Monthly Charge for churn = '{row['churn']}':** ${row['monthly_charges']:.2f}")

    if _has_col(df, 'tenure'):
        avg_tenure = df.groupby('churn')['tenure'].mean().reset_index()
        for _, row in avg_tenure.iterrows():
            insights.append(f"**Avg. Tenure for churn = '{row['churn']}':** {row['tenure']:.1f} months")

    return insights


def calculate_correlation_matrix(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    numeric_cols = [col for col in ['tenure', 'monthly_charges', 'total_charges'] if _has_col(df, col)]
    if len(numeric_cols) < 2:
        return None
    return df[numeric_cols].corr()


def calculate_overall_churn_rate(df: pd.DataFrame) -> Optional[float]:
    if not _has_col(df, 'churn'):
        return None
    return _is_churn(df['churn']).mean() * 100


def calculate_avg_charges_by_churn(df: pd.DataFrame) -> Optional[Tuple[float, float]]:
    if not _has_col(df, 'churn') or not _has_col(df, 'monthly_charges'):
        return None

    churned_mask = _is_churn(df['churn'])
    avg_charge_churned = df[churned_mask]['monthly_charges'].mean() if churned_mask.any() else None
    avg_charge_non_churned = df[~churned_mask]['monthly_charges'].mean() if (~churned_mask).any() else None

    return avg_charge_churned, avg_charge_non_churned


def prepare_service_usage_data(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    service_cols = [
        "multiple_lines", "online_security", "online_backup",
        "device_protection", "tech_support", "streaming_tv", "streaming_movies"
    ]
    available_cols = [col for col in service_cols if _has_col(df, col)]

    if not available_cols or not _has_col(df, 'churn') or not _has_col(df, 'customer_id'):
        return None

    melted = df.melt(
        id_vars=['customer_id', 'churn'],
        value_vars=available_cols,
        var_name="Service",
        value_name="Usage"
    )
    melted['Usage'] = melted['Usage'].apply(
        lambda x: 1 if str(x).strip().lower() == 'yes' else 0
    )
    usage = melted.groupby(['Service', 'churn'])['Usage'].sum().reset_index()
    return usage


def prepare_cluster_data(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    numeric_columns = [col for col in ['tenure', 'monthly_charges', 'total_charges'] if _has_col(df, col)]
    if len(numeric_columns) < 2:
        return None
    return df[numeric_columns].dropna()
