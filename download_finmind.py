from backend.api.finmind import download_finmind_data


print("""
=================================
📥 開始下載 FinMind 股票資料
=================================
""")


result = download_finmind_data()


print("""
=================================
✅ FinMind 下載完成
=================================
""")


print(result)