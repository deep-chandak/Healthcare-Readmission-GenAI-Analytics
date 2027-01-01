import getpass
import os
import pandas as pd
from sqlalchemy import URL, create_engine, text

PASSWORD = input("Enter MySQL root password: ").strip()


url = URL.create(
    drivername="mysql+pymysql",
    username="root",
    password=PASSWORD,
    host="127.0.0.1",
    port=3306,
    database="healthcare_readmission_analytics",
)
engine = create_engine(url, pool_pre_ping=True, pool_recycle=280)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")

tables = [
    ("mediclaim_policies", "mediclaim_policies.csv"),
    ("patients", "patients.csv"),
    ("admissions", "admissions.csv"),
    ("treatments_labs", "treatments_labs.csv"),
    ("billing_outcomes", "billing_outcomes.csv"),
]

try:
    with engine.begin() as conn:
        conn.execute(text("SET FOREIGN_KEY_CHECKS = 0;"))
        for table_name, _ in reversed(tables):
            conn.execute(text(f"DROP TABLE IF EXISTS `{table_name}`;"))
        for table_name, file_name in tables:
            df = pd.read_csv(os.path.join(data_dir, file_name), keep_default_na=False)
            df.to_sql(table_name, con=conn, if_exists="append", index=False, chunksize=250)
            print(f"Loaded {len(df):,} rows into {table_name}")
        conn.execute(text("SET FOREIGN_KEY_CHECKS = 1;"))
    print("All 5 tables loaded into MySQL successfully!")
except Exception as e:
    print("EXACT ERROR:", e)
