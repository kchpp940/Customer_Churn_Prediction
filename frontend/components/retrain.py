import streamlit as st
from api_client import api_upload

def retrain_model():
    st.header("🔄 Retrain Model")
    st.markdown("Upload a new CSV file with training data to retrain the model.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        if st.button("Retrain Model"):
            result = api_upload("/retrain", files={"file": uploaded_file})
            st.success("Model retrained successfully!")
            st.write("Accuracy:", result['accuracy'])
            st.write("Classification Report:", result['classification_report'])
