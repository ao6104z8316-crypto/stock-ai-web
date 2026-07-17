import os
import sys


def run(cmd):
    """
    執行 Python 指令
    """
    print("\n" + "=" * 50)
    print("執行：", cmd)
    print("=" * 50)

    result = os.system(cmd)

    if result != 0:
        print("❌ 發生錯誤，流程中止")
        sys.exit(1)

    print("✅ 完成")


# =====================================================
# 主流程
# =====================================================

print("""
===================================
🚀 AI 股票每日自動更新開始
===================================
""")


# 1. 更新股票池
run(
    "python update_stock_pool.py"
)


# 2. 下載最新股票資料
# 如果你有 download_finmind.py 就改這個名稱
run(
    "python download_finmind.py"
)


# 3. 合併資料
run(
    "python merge_data.py"
)


# 4. 建立 Label（裡面已包含 Features）
run(
    "python create_label.py"
)


# 5. 重新訓練 AI 模型
run(
    "python train_model.py"
)


# 6. 產生今日推薦
run(
    "python predict_today.py"
)


print("""
===================================
🎉 全部流程完成！
===================================

查看結果：

data/merged/today_pick.csv

這就是今天 AI 推薦股票
""")