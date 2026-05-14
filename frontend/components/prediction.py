import streamlit as st
import requests
import os
import pandas as pd

API_URL = os.getenv("API_URL", "http://backend:8000")

SAMPLE_CSV_DATA = """tenure,monthly_charges,contract,gender,senior_citizen,partner,dependents,internet_service,paperless_billing,payment_method,multiple_lines,online_security,online_backup,device_protection,tech_support,streaming_tv,streaming_movies
1,29.85,Month-to-month,Female,0,Yes,No,DSL,Yes,Electronic check,No,No,Yes,No,No,No,No
34,56.95,One year,Male,0,No,No,DSL,No,Mailed check,No,Yes,No,Yes,No,No,No
2,53.85,Month-to-month,Male,0,No,No,DSL,Yes,Mailed check,No,Yes,Yes,No,No,No,No
"""

def prediction_form():
    st.header("🔮 Customer Churn Prediction")
    st.markdown(
        "Fill in the customer’s profile below. "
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
            help="Select the customer’s reported gender."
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
            try:
                response = requests.post(f"{API_URL}/predict", json=payload)
                if response.status_code == 200:
                    result = response.json()
                    st.success(
                        f"**Prediction:** {result['prediction']}  \n"
                        f"**Churn Probability:** {result['probability']:.2%}"
                    )
                else:
                    st.error(f"Prediction failed ({response.status_code}): {response.text}")
            except Exception as e:
                st.error(f"Error: {e}")

def batch_prediction_form():
    st.header("📦 Batch Prediction")
    st.markdown(
        "Upload a CSV file containing multiple customer records to predict churn in bulk. "
        "**High risk** (probability ≥ 70%) customers are highlighted."
    )

    with st.expander("📋 CSV Format Requirements (click to expand)"):
        st.markdown("""
        **Required columns:**
        - `tenure` (non-negative integer, e.g. 12)
        - `monthly_charges` (non-negative number, e.g. 70.50)
        - `contract` (Month-to-month / One year / Two year)
        - `gender` (Female / Male)
        - `senior_citizen` (0 or 1)
        - `partner` (Yes / No)
        - `dependents` (Yes / No)
        - `internet_service` (DSL / Fiber optic / No)
        - `paperless_billing` (Yes / No)
        - `payment_method` (Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic))

        **Optional columns (leave blank = No):**
        - `multiple_lines`, `online_security`, `online_backup`, `device_protection`
        - `tech_support`, `streaming_tv`, `streaming_movies` (each: Yes / No)
        """)

        st.download_button(
            label="📥 Download Sample CSV",
            data=SAMPLE_CSV_DATA,
            file_name="sample_customers.csv",
            mime="text/csv"
        )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="Upload a CSV file with customer data for batch prediction"
    )

    if uploaded_file is not None:
        if st.button("🚀 Run Batch Prediction", key="batch_predict_btn"):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                response = requests.post(f"{API_URL}/predict/batch", files=files)

                try:
                    result = response.json()
                except Exception:
                    st.error(
                        f"❌ 批量预测失败 (HTTP {response.status_code})\n\n"
                        f"**错误详情:** {response.text}"
                    )
                    return

                if response.status_code == 200 and result.get("ok"):
                    predictions_df = pd.DataFrame(result["predictions"])

                    predictions_df.rename(
                        columns={
                            "row_index": "CSV行号",
                            "probability": "流失概率",
                            "prediction": "预测结果",
                            "high_risk": "高风险"
                        },
                        inplace=True
                    )
                    predictions_df["流失概率"] = predictions_df["流失概率"].apply(lambda x: f"{x:.2%}")
                    predictions_df["高风险"] = predictions_df["高风险"].apply(lambda x: "⚠️ 是" if x else "否")

                    st.success(
                        f"✅ 批量预测完成！共处理 **{result['total_records']}** 条记录，"
                        f"其中 **{result['high_risk_count']}** 条为高风险客户。"
                    )

                    st.subheader("📊 Prediction Results")

                    def highlight_high_risk(row):
                        return [
                            "background-color: #ffe0e0; color: #8b0000"
                            if row["高风险"] == "⚠️ 是" else ""
                            for _ in row
                        ]

                    st.dataframe(
                        predictions_df.style.apply(highlight_high_risk, axis=1),
                        use_container_width=True
                    )

                    high_risk_df = predictions_df[predictions_df["高风险"] == "⚠️ 是"]
                    if len(high_risk_df) > 0:
                        st.subheader("⚠️ High Risk Customers")
                        st.dataframe(high_risk_df, use_container_width=True)

                        csv_output = high_risk_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download High Risk List",
                            data=csv_output,
                            file_name="high_risk_customers.csv",
                            mime="text/csv"
                        )

                else:
                    errors = result.get("errors", [])
                    st.error("❌ 批量预测失败，请检查以下问题：")

                    for err in errors:
                        err_type = err.get("type", "unknown")

                        if err_type == "missing_fields":
                            fields = err.get("fields", [])
                            st.markdown(
                                f"**🔴 缺少必需字段:** {', '.join(fields)}\n\n"
                                f"请在 CSV 中添加以上列后重试。"
                            )

                        elif err_type == "invalid_field_value":
                            field = err.get("field", "unknown")
                            csv_col = err.get("csv_column", field)
                            valid_vals = err.get("valid_values", [])
                            invalid_rows = err.get("invalid_rows", [])
                            valid_str = ", ".join(str(v) for v in valid_vals) if valid_vals else "见格式说明"
                            rows_str = ", ".join(invalid_rows) if invalid_rows else "未知"
                            st.markdown(
                                f"**🔴 字段 `{csv_col}` 值非法**\n\n"
                                f"- 位置: 第 {rows_str} 行\n"
                                f"- 合法值: {valid_str}"
                            )

                        elif err_type == "file_format_error":
                            st.markdown(f"**🔴 文件格式错误:** {err.get('message', '')}")

                        elif err_type == "file_parse_error":
                            st.markdown(f"**🔴 无法解析文件:** {err.get('message', '')}")

                        elif err_type == "empty_file":
                            st.markdown(f"**🔴 文件为空:** {err.get('message', '')}")

                        else:
                            st.markdown(f"**🔴 错误 ({err_type}):** {err}")

                    st.info("请参考上方的格式说明或下载示例 CSV 检查格式。")

            except requests.exceptions.ConnectionError:
                st.error(
                    "❌ 无法连接到后端 API。\n\n"
                    "请确保后端服务正在运行。"
                )
            except Exception as e:
                st.error(f"❌ 发生错误: {str(e)}")
