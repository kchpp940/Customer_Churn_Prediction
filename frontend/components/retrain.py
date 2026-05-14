import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import API_URL, api_request

def retrain_model():
    st.header("🔄 Retrain Model")
    st.markdown("Upload a new CSV file with training data to retrain the model.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        if st.button("Retrain Model"):
            files = {"file": uploaded_file}
            response, error_msg = api_request('post', '/retrain', files=files)
            
            if error_msg:
                st.error(error_msg)
            elif response.status_code == 200:
                result = response.json()
                st.success("Model retrained successfully!")
                st.write("Accuracy:", result.get('accuracy'))
                st.write("Classification Report:", result.get('classification_report'))
            else:
                st.error(f"Retraining failed ({response.status_code}): {response.text}")
