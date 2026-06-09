import pandas as pd

# خواندن فایل طراحی آزمایش‌ها (Design of Experiments)
doe_path = "doe.csv"

try:
    df = pd.read_csv(doe_path)
    print("فایل DoE با موفقیت خوانده شد!\n")
    print("--- لیست پارامترهای ورودی (ستون‌ها) ---")
    print(df.columns.tolist())

    print("\n--- ۵ نمونه اول از داده‌ها ---")
    print(df.head())

    print(f"\nابعاد جدول: {df.shape}")
except FileNotFoundError:
    print("فایل doe.csv پیدا نشد! مطمئن شو که کنار فایل پایتون قرار دارد.")
