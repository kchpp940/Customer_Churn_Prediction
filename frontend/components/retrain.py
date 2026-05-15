import streamlit as st
import requests
from datetime import datetime

API_URL = 'http://localhost:8000'


def fetch_current_model_version():
    try:
        response = requests.get(f"{API_URL}/current-model-version")
        if response.status_code == 200:
            return response.json().get("current")
    except Exception as e:
        st.error(f"Error fetching current model version: {e}")
    return None


def fetch_model_versions():
    try:
        response = requests.get(f"{API_URL}/model-versions", params={"limit": 10})
        if response.status_code == 200:
            return response.json().get("versions", [])
    except Exception as e:
        st.error(f"Error fetching model versions: {e}")
    return []


def format_datetime(iso_str):
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return iso_str


def retrain_model():
    st.header("🔄 Retrain Model")

    current = fetch_current_model_version()

    if current:
        st.success(
            f"**Prediction Service is using Model Version:** `{current['version_id']}`"
        )
        st.caption(
            f"Trained at: {format_datetime(current['training_time'])} — "
            f"Model path: `{current['model_path']}`"
        )
    else:
        st.warning("No trained model found. Train a model first to enable predictions.")

    st.markdown("---")

    st.subheader("Upload Training Data")
    st.markdown("Upload a CSV file to retrain the model.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        if st.button("🚀 Start Retraining", type="primary"):
            with st.status("Training in progress...", expanded=True) as status:
                st.write("Sending training request...")
                try:
                    response = requests.post(
                        f"{API_URL}/retrain", files={"file": uploaded_file}
                    )
                    if response.status_code == 200:
                        result = response.json()
                        new_version_id = result.get("version_id", "N/A")
                        status.update(
                            label=f"✅ Training complete! New version: {new_version_id}",
                            state="complete",
                            expanded=False,
                        )
                        st.success(
                            f"Model retrained successfully! **New active version:** `{new_version_id}`"
                        )
                        st.info("Prediction service will now use this new version.")
                        st.rerun()
                    else:
                        status.update(label="❌ Training failed", state="error", expanded=True)
                        error_detail = response.json().get("detail", "Unknown error")
                        st.error(f"Retraining failed: {error_detail}")
                except Exception as e:
                    status.update(label="❌ Error", state="error", expanded=True)
                    st.error(f"Error: {e}")

    versions = fetch_model_versions()
    if versions:
        st.markdown("---")
        with st.expander("📜 View Training History"):
            st.write(f"Last {len(versions)} training sessions:")
            for v in versions:
                is_current = current and v["version_id"] == current["version_id"]
                label = " ⭐ CURRENT" if is_current else ""
                st.markdown(
                    f"- **Version `{v['version_id']}`**{label} — "
                    f"{format_datetime(v['training_time'])} — "
                    f"Accuracy: {v.get('accuracy', 0):.4f} — "
                    f"ROC AUC: {v.get('roc_auc', 0):.4f} — "
                    f"Rows: {v.get('data_rows', 0):,}"
                )
