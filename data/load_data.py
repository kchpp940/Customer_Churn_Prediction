import os
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError

db_user = os.getenv('DB_USER', 'user')
db_password = os.getenv('DB_PASSWORD', 'password')
db_host = os.getenv('DB_HOST', 'localhost')
db_port = os.getenv('DB_PORT', '5432')
db_name = os.getenv('DB_NAME', 'churn_db')

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file_path = os.path.join(script_dir, 'Telco-Customer-Churn.csv')

engine = create_engine(f'postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}')

with engine.connect() as conn:
    try:
        result = conn.execute(text("SELECT COUNT(*) FROM customers"))
        if result.scalar() > 0:
            print("Data already exists in 'customers' table. Skipping import.")
            exit(0)
    except ProgrammingError:
        print("Table 'customers' does not exist. Please run schema initialization first.")
        print("In Docker Compose, ensure ./postgres/create_schema.sql is mounted.")
        exit(1)

try:
    df = pd.read_csv(csv_file_path)
    print("CSV loaded successfully.")
except Exception as e:
    print("Error loading CSV:", e)
    exit(1)

df.columns = df.columns.str.strip()

df = df.rename(columns={
    'customerID': 'customer_id',
    'SeniorCitizen': 'senior_citizen',
    'PhoneService': 'phone_service',
    'MultipleLines': 'multiple_lines',
    'InternetService': 'internet_service',
    'OnlineSecurity': 'online_security',
    'OnlineBackup': 'online_backup',
    'DeviceProtection': 'device_protection',
    'TechSupport': 'tech_support',
    'StreamingTV': 'streaming_tv',
    'StreamingMovies': 'streaming_movies',
    'PaperlessBilling': 'paperless_billing',
    'MonthlyCharges': 'monthly_charges',
    'TotalCharges': 'total_charges',
    'PaymentMethod': 'payment_method',
    'Churn': 'churn',
    'Partner': 'partner',
    'Dependents': 'dependents',
    'Contract': 'contract'
})

for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].str.strip()

missing_counts = df.isna().sum()
print("Missing values per column:")
print(missing_counts)

df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
initial_rows = df.shape[0]
df = df.dropna(subset=['total_charges'])
dropped_rows = initial_rows - df.shape[0]
if dropped_rows > 0:
    print(f"Dropped {dropped_rows} rows due to non-numeric TotalCharges.")

initial_rows = df.shape[0]
df = df.drop_duplicates(subset=['customer_id'])
duplicates_removed = initial_rows - df.shape[0]
if duplicates_removed > 0:
    print(f"Removed {duplicates_removed} duplicate rows based on customer_id.")

df['senior_citizen'] = df['senior_citizen'].astype(int)

try:
    df.to_sql('customers', engine, if_exists='append', index=False)
    print("Data loaded into the 'customers' table successfully.")
except Exception as e:
    print("Error inserting data into the database:", e)
