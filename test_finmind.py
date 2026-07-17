from FinMind.data import DataLoader
from dotenv import load_dotenv
import os

load_dotenv()

token = os.getenv("FINMIND_TOKEN")

print("Token存在:", token is not None)

api = DataLoader()

api.login_by_token(
    api_token=token
)

print("登入成功")

df = api.taiwan_stock_daily(
    stock_id="2330",
    start_date="2025-01-01",
    end_date="2025-02-01"
)

print(df.head())
print("筆數:", len(df))