"""
第三阶段(21维最终版)：模型训练、评测与SHAP解释
============================================================
输入: final_selected_data_21.csv (21特征 + Label)
输出: ROC曲线、SHAP蜂巢图、SHAP条形图、指标文件
依赖: pip install lightgbm shap matplotlib pandas numpy scikit-learn
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("第三阶段(21维最终版)")
print("="*60)

# 1. 读取21维数据
df = pd.read_csv("final_selected_data_21.csv")
X = df.drop(columns=['Label'])
y = df['Label']
print(f"数据: {df.shape[0]}行 x {df.shape[1]}列 (21特征+Label)")
print(f"正: {(y==1).sum()}, 负: {(y==0).sum()}")

# 2. 8:2划分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")

# 3. LightGBM训练
print("\n训练 LightGBM...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=6,
    random_state=42, n_jobs=-1, verbose=-1,
    reg_alpha=0.1, reg_lambda=0.1, min_child_samples=20
)
lgb_model.fit(X_train, y_train)
y_prob = lgb_model.predict_proba(X_test)[:, 1]
y_pred = lgb_model.predict(X_test)
print("✅ LightGBM 完成!")

# 4. 指标评测
print("\n指标评测...")
def gmean_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    s = tp / (tp + fn) if (tp + fn) > 0 else 0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0
    return np.sqrt(s * sp)

auc = roc_auc_score(y_test, y_prob)
f1 = f1_score(y_test, y_pred)
gmean = gmean_score(y_test, y_pred)

print(f"AUC: {auc:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"G-mean: {gmean:.4f}")

with open("model_metrics_21.txt", "w") as f:
    f.write(f"第三阶段(21维) - 模型评测结果\n")
    f.write(f"LightGBM: AUC={auc:.4f}, F1={f1:.4f}, G-mean={gmean:.4f}\n")
print("✅ 指标已保存: model_metrics_21.txt")

# 5. ROC曲线
print("\n绘制 ROC曲线...")
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'LightGBM (AUC={auc:.4f})', linewidth=2, color='#2E86AB')
plt.plot([0, 1], [0, 1], 'k--', label='Random', alpha=0.5)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - 21 Features', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ROC_curve_21.png", dpi=300, bbox_inches='tight')
plt.show()
print("✅ ROC_curve_21.png")

# 6. SHAP解释
print("\nSHAP解释...")
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer.shap_values(X_test)

# SHAP蜂巢图
plt.figure(figsize=(10, 10))
shap.summary_plot(shap_values, X_test, max_display=21, show=False, plot_size=(10, 10))
plt.title("SHAP Summary Plot (Beeswarm)\n21 Features", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("SHAP_summary_plot_21.png", dpi=300, bbox_inches='tight')
plt.show()
print("✅ SHAP_summary_plot_21.png")

# SHAP条形图
plt.figure(figsize=(8, 10))
shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=21, show=False, plot_size=(8, 10))
plt.title("SHAP Bar Plot\n21 Feature Importance", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("SHAP_bar_plot_21.png", dpi=300, bbox_inches='tight')
plt.show()
print("✅ SHAP_bar_plot_21.png")

# 保存SHAP重要性
shap_importance = pd.DataFrame({
    'feature': X_test.columns,
    'importance': np.abs(shap_values).mean(axis=0)
}).sort_values('importance', ascending=False)
shap_importance.to_csv("shap_feature_importance_21.csv", index=False)
print("✅ shap_feature_importance_21.csv")

print(f"\n{'='*60}")
print(f"第三阶段(21维)完成!")
print(f"AUC={auc:.4f}, F1={f1:.4f}, G-mean={gmean:.4f}")
print(f"Top1: {shap_importance.iloc[0]['feature']} ({shap_importance.iloc[0]['importance']:.4f})")
print(f"{'='*60}")
