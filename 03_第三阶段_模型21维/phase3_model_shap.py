"""
第三阶段：模型训练、评测与SHAP解释
============================================================
任务: 1) 用228维训练LightGBM + SHAP选Top21
      2) 用Top21重新训练 + SHAP图表
输入: final_selected_data.csv (228维)
输出: ROC曲线、SHAP蜂巢图、SHAP条形图、指标文件
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适合脚本运行
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("第三阶段：模型训练、评测与SHAP解释")
print("="*70)
print("流程: 228维训练 → SHAP选Top21 → 21维重新训练 → SHAP图表")
print("="*70)

# ===================== 第1步：读取228维数据 =====================
print("\n[Step 1] 读取 final_selected_data.csv (228维)...")
df = pd.read_csv("../02_第二阶段_弹性网络降维/final_selected_data.csv")
X = df.drop(columns=['Label'])
y = df['Label']
print(f"数据: {X.shape[0]}行 x {X.shape[1]}列 (228特征+Label)")
print(f"正: {(y==1).sum()}, 负: {(y==0).sum()}")

# ===================== 第2步：8:2划分 =====================
print("\n[Step 2] 8:2划分训练集/测试集...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"训练集: {len(X_train)} ({(y_train==1).sum()}正/{(y_train==0).sum()}负)")
print(f"测试集: {len(X_test)} ({(y_test==1).sum()}正/{(y_test==0).sum()}负)")

# ===================== 第3步：228维训练LightGBM =====================
print("\n[Step 3] 228维训练LightGBM...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=6,
    random_state=42, n_jobs=-1, verbose=-1,
    reg_alpha=0.1, reg_lambda=0.1, min_child_samples=20
)
lgb_model.fit(X_train, y_train)
y_prob = lgb_model.predict_proba(X_test)[:, 1]
y_pred = lgb_model.predict(X_test)
print("✅ LightGBM完成!")

# 指标
def gmean_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    s = tp / (tp + fn) if (tp + fn) > 0 else 0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0
    return np.sqrt(s * sp)

auc = roc_auc_score(y_test, y_prob)
f1 = f1_score(y_test, y_pred)
gmean = gmean_score(y_test, y_pred)
print(f"228维模型指标: AUC={auc:.4f}, F1={f1:.4f}, G-mean={gmean:.4f}")

# ===================== 第4步：SHAP解释228个特征 =====================
print("\n[Step 4] SHAP解释228个特征...")
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer.shap_values(X_test)

shap_importance = pd.DataFrame({
    'feature': X_test.columns,
    'importance': np.abs(shap_values).mean(axis=0)
}).sort_values('importance', ascending=False)

print(f"SHAP Top 10:")
print(shap_importance.head(10).to_string(index=False))

# ===================== 第5步：SHAP选Top 21 =====================
print("\n[Step 5] 从SHAP中选Top 21...")
top21_features = shap_importance.head(21)['feature'].tolist()
print(f"{'='*70}")
print(f"🎯 SHAP选出的Top 21核心特征:")
for i, feat in enumerate(top21_features, 1):
    imp = shap_importance[shap_importance['feature']==feat]['importance'].values[0]
    print(f"  {i:2d}. {feat:<25s} (SHAP={imp:.4f})")
print(f"{'='*70}")

# 保存21个特征名
with open("selected_feature_names_21.txt", "w") as f:
    f.write("21个核心特征（SHAP重要性排序）:\n")
    f.write(f"="*60 + "\n")
    f.write(f"来源: 先用228维训练LightGBM → SHAP解释 → 选Top21\n\n")
    for i, feat in enumerate(top21_features, 1):
        imp = shap_importance[shap_importance['feature']==feat]['importance'].values[0]
        f.write(f"{i:2d}. {feat:<25s} (SHAP={imp:.4f})\n")
print("✅ Top21特征名已保存")

# ===================== 第6步：Top21重新训练 =====================
print("\n[Step 6] Top21重新训练LightGBM...")
X_21 = X[top21_features]
X_train_21, X_test_21, y_train_21, y_test_21 = train_test_split(
    X_21, y, test_size=0.2, random_state=42, stratify=y
)

lgb_model_21 = lgb.LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=6,
    random_state=42, n_jobs=-1, verbose=-1,
    reg_alpha=0.1, reg_lambda=0.1, min_child_samples=20
)
lgb_model_21.fit(X_train_21, y_train_21)
y_prob_21 = lgb_model_21.predict_proba(X_test_21)[:, 1]
y_pred_21 = lgb_model_21.predict(X_test_21)
print("✅ Top21模型训练完成!")

auc_21 = roc_auc_score(y_test_21, y_prob_21)
f1_21 = f1_score(y_test_21, y_pred_21)
gmean_21 = gmean_score(y_test_21, y_pred_21)

print(f"\n{'='*70}")
print(f"🎯 最终模型指标（Top21特征）:")
print(f"{'='*70}")
print(f"AUC:      {auc_21:.4f}")
print(f"F1-score: {f1_21:.4f}")
print(f"G-mean:   {gmean_21:.4f}")
print(f"{'='*70}")

# 保存指标
with open("model_metrics_21.txt", "w") as f:
    f.write("第三阶段 - 模型评测结果 (Top21特征)\n")
    f.write(f"="*60 + "\n")
    f.write(f"方法: 228维训练 → SHAP选Top21 → 21维重新训练\n\n")
    f.write(f"LightGBM: AUC={auc_21:.4f}, F1={f1_21:.4f}, G-mean={gmean_21:.4f}\n")
    f.write(f"\nTop5特征 (SHAP重要性):\n")
    for i, feat in enumerate(top21_features[:5], 1):
        imp = shap_importance[shap_importance['feature']==feat]['importance'].values[0]
        f.write(f"  {i}. {feat} (SHAP={imp:.4f})\n")
print("✅ 指标已保存: model_metrics_21.txt")

# ===================== 第7步：ROC曲线 =====================
print("\n[Step 7] 绘制ROC曲线...")
fpr, tpr, _ = roc_curve(y_test_21, y_prob_21)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'LightGBM (AUC={auc_21:.4f})', linewidth=2, color='#2E86AB')
plt.plot([0, 1], [0, 1], 'k--', label='Random', alpha=0.5)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - 21 Features (SHAP Selected)', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ROC_curve_21.png", dpi=300, bbox_inches='tight')
plt.close()
print("✅ ROC_curve_21.png")

# ===================== 第8步：SHAP解释（21个特征）=====================
print("\n[Step 8] 最终SHAP解释（Top21特征）...")
explainer_21 = shap.TreeExplainer(lgb_model_21)
shap_values_21 = explainer_21.shap_values(X_test_21)

shap_imp_21 = pd.DataFrame({
    'feature': X_test_21.columns,
    'importance': np.abs(shap_values_21).mean(axis=0)
}).sort_values('importance', ascending=False)

# SHAP蜂巢图
plt.figure(figsize=(10, 10))
shap.summary_plot(shap_values_21, X_test_21, max_display=21, show=False, plot_size=(10, 10))
plt.title("SHAP Summary Plot (Beeswarm)\nTop 21 Features from SHAP Selection",
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("SHAP_summary_plot_21.png", dpi=300, bbox_inches='tight')
plt.close()
print("✅ SHAP_summary_plot_21.png")

# SHAP条形图
plt.figure(figsize=(8, 10))
shap.summary_plot(shap_values_21, X_test_21, plot_type="bar", max_display=21, show=False, plot_size=(8, 10))
plt.title("SHAP Bar Plot\nTop 21 Feature Importance (SHAP Selected)",
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("SHAP_bar_plot_21.png", dpi=300, bbox_inches='tight')
plt.close()
print("✅ SHAP_bar_plot_21.png")

# 保存SHAP数据
shap_imp_21.to_csv("shap_feature_importance_21.csv", index=False)

# ===================== 汇总 =====================
print(f"\n{'='*70}")
print(f"🎉 第三阶段全部完成！")
print(f"{'='*70}")
print(f"流程: 228维训练 → SHAP选Top21 → 21维重新训练 → SHAP图表")
print(f"")
print(f"最终指标:")
print(f"  AUC:      {auc_21:.4f}")
print(f"  F1-score: {f1_21:.4f}")
print(f"  G-mean:   {gmean_21:.4f}")
print(f"")
print(f"Top1特征: {shap_imp_21.iloc[0]['feature']} (SHAP={shap_imp_21.iloc[0]['importance']:.4f})")
print(f"")
print(f"交付文件:")
print(f"  1. ROC_curve_21.png")
print(f"  2. SHAP_summary_plot_21.png")
print(f"  3. SHAP_bar_plot_21.png")
print(f"  4. model_metrics_21.txt")
print(f"  5. selected_feature_names_21.txt")
print(f"  6. shap_feature_importance_21.csv")
print(f"{'='*70}")
