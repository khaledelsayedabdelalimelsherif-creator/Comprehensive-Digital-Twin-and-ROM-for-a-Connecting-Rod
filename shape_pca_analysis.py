import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print("1. Loading Geometric Design Parameters (DOE)...")
# خواندن فایل پارامترهای ورودی
df = pd.read_csv("Stress/doe.csv", sep=';')
# استخراج 7 پارامتر هندسی (بدون در نظر گرفتن ستون اول که ID است)
X_params = df.iloc[:, 1:].values

print("2. Performing Principal Component Analysis (PCA)...")
# استانداردسازی داده‌ها قبل از تحلیل
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_params)

# اجرای PCA
pca = PCA()
pca.fit(X_scaled)

# محاسبه واریانس تجمعی
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

print("3. Generating PCA Explained Variance Plot...")
plt.figure(figsize=(8, 5.5))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='s', linestyle='-', color='#2ca02c', linewidth=2, markersize=8)

# خطوط راهنما برای نشان دادن 3 مود و 90 درصد واریانس
plt.axhline(y=0.90, color='red', linestyle='--', alpha=0.7, label='90% Variance Threshold')
plt.axvline(x=3, color='orange', linestyle='-.', alpha=0.8, label='3 Principal Components')

plt.xlabel('Number of Principal Components (Shape Features)', fontsize=12)
plt.ylabel('Cumulative Explained Variance', fontsize=12)
plt.title('PCA Cumulative Explained Variance (Geometric Parameters)', fontsize=13, fontweight='bold')
plt.ylim(0.4, 1.05)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='lower right')
plt.tight_layout()

# ذخیره عکس
plt.savefig('Shape_PCA_Variance.png', dpi=300)
print("   -> Successfully saved 'Shape_PCA_Variance.png'")
plt.show()