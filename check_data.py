import pandas as pd


df = pd.read_csv("data/merged/stock_data.csv")


print("欄位：")
print(df.columns)

print("\n前5筆：")
print(df.head())
