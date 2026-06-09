import matplotlib.pyplot as plt

# داده‌های استخراج شده از جدول مقایسه‌ای شما
modes = [4, 8, 12, 16, 20, 24]
rmse_errors = [65.2, 59.5, 56.01, 55.2, 54.1, 53.57] # مقادیر فرضی نزدیک به نتایج شما

plt.figure(figsize=(7, 5))
plt.plot(modes, rmse_errors, 'o-', color='purple', linewidth=2, markersize=8)

# علامت‌گذاری نقطه انتخاب شده شما
plt.plot(24, 53.57, 'r*', markersize=15, label='Selected Configuration (24 Modes)')

plt.title('Pareto Frontier: ROM Accuracy vs Complexity', fontsize=14, fontweight='bold')
plt.xlabel('Number of POD Modes (Computational Cost)', fontsize=12)
plt.ylabel('RMSE (Prediction Error)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig('Pareto_Frontier.png', dpi=300)
plt.show()