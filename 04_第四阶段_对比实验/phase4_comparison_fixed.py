"""
第四阶段：三个对比实验 + 组合ROC曲线图
============================================================
任务:
  1. 基线1: 450维原始不平衡数据 + LightGBM
  2. 基线2: 450维 + SMOTE传统平衡 + LightGBM
  3. Proposed Method: 21维 + Copula平衡 + LightGBM
  4. 画组合ROC曲线图（3线合一）
  5. 生成对比数据表（AUC/F1/G-mean）

输入:
  - ../01_第一阶段_数据矩阵/data_matrix.csv (450维原始)
  - ../02_第二阶段_弹性网络降维/final_selected_data.csv (228维)
  - ../02_第二阶段_弹性网络降维/selected_feature_names_21.txt (21个特征名)

输出:
  - ROC_comparison.png (组合ROC曲线图)
  - comparison_table.csv / .txt (对比数据表)

依赖: pip install lightgbm pandas numpy matplotlib scikit-learn imbalanced-learn
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, confusion_matrix
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("第四阶段：三个对比实验 + 组合ROC曲线图")
print("="*70)

# ===================== 数据准备 =====================
print("\n【数据准备】")

# 基线数据: 450维原始
df_450 = pd.read_csv("../01_第一阶段_数据矩阵/data_matrix.csv")
X_450 = df_450.drop(columns=['sample_id', 'Label'])
y_450 = df_450['Label']

# Proposed Method data: 228维
df_228 = pd.read_csv("../02_第二阶段_弹性网络降维/final_selected_data.csv")

print(f"基线(450维): {X_450.shape}, 正{(y_450==1).sum()}/负{(y_450==0).sum()}")
print(f"Proposed (228维): {df_228.shape}, 正{(df_228['Label']==1).sum()}/负{(df_228['Label']==0).sum()}")

# G-mean计算函数
def gmean_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    s = tp/(tp+fn) if (tp+fn)>0 else 0
    sp = tn/(tn+fp) if (tn+fp)>0 else 0
    return np.sqrt(s*sp)

# 统一8:2划分 (random_state=42, stratify)
X450_train, X450_test, y450_train, y450_test = train_test_split(
    X_450, y_450, test_size=0.2, random_state=42, stratify=y_450)

# Proposed Method: read 21 feature names (UTF-8 encoding!)
top21_features = []
try:
    with open("../02_第二阶段_弹性网络降维/selected_feature_names_21.txt", "r", encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines:
        if line.strip() and line[0].isdigit():
            parts = line.strip().split('. ', 1)
            if len(parts) == 2:
                feat_part = parts[1].split(' (')[0].strip()
                top21_features.append(feat_part)
except Exception as e:
    print(f"读取特征名文件出错: {e}")
    print("使用前21列作为备选...")

if len(top21_features) != 21:
    print(f"⚠️ 读到{len(top21_features)}个特征，使用前21列")
    top21_features = df_228.drop(columns=['Label']).columns[:21].tolist()

X_21 = df_228[top21_features]
y_21 = df_228['Label']

X21_train, X21_test, y21_train, y21_test = train_test_split(
    X_21, y_21, test_size=0.2, random_state=42, stratify=y_21)

print(f"\n划分完成:")
print(f"  450维训练: {len(X450_train)}, 测试: {len(X450_test)}")
print(f"  21维训练:  {len(X21_train)}, 测试:  {len(X21_test)}")

# ===================== 实验1: 基线1 (450维裸跑) =====================
print("\n【实验1】基线1: 450维原始不平衡数据")
lgb_b1 = lgb.LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=6,
    random_state=42, n_jobs=-1, verbose=-1)
lgb_b1.fit(X450_train, y450_train)
yprob_b1 = lgb_b1.predict_proba(X450_test)[:, 1]
ypred_b1 = lgb_b1.predict(X450_test)

auc_b1 = roc_auc_score(y450_test, yprob_b1)
f1_b1 = f1_score(y450_test, ypred_b1)
gmean_b1 = gmean_score(y450_test, ypred_b1)
print(f"AUC={auc_b1:.4f}, F1={f1_b1:.4f}, G-mean={gmean_b1:.4f}")

# ===================== 实验2: 基线2 (450维 + SMOTE) =====================
print("\n【实验2】基线2: 450维 + SMOTE传统平衡")
print("对训练集应用SMOTE...")
smote = SMOTE(random_state=42)
X450_train_smote, y450_train_smote = smote.fit_resample(X450_train, y450_train)
print(f"SMOTE后: 正{(y450_train_smote==1).sum()}/负{(y450_train_smote==0).sum()}")

lgb_b2 = lgb.LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=6,
    random_state=42, n_jobs=-1, verbose=-1)
lgb_b2.fit(X450_train_smote, y450_train_smote)
yprob_b2 = lgb_b2.predict_proba(X450_test)[:, 1]
ypred_b2 = lgb_b2.predict(X450_test)

auc_b2 = roc_auc_score(y450_test, yprob_b2)
f1_b2 = f1_score(y450_test, ypred_b2)
gmean_b2 = gmean_score(y450_test, ypred_b2)
print(f"AUC={auc_b2:.4f}, F1={f1_b2:.4f}, G-mean={gmean_b2:.4f}")

# ===================== Experiment 3: Proposed Method (21D + Copula) =====================
print("\n【Experiment 3】Proposed Method: 21D + Copula balancing")
lgb_our = lgb.LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=6,
    random_state=42, n_jobs=-1, verbose=-1,
    reg_alpha=0.1, reg_lambda=0.1, min_child_samples=20)
lgb_our.fit(X21_train, y21_train)
yprob_our = lgb_our.predict_proba(X21_test)[:, 1]
ypred_our = lgb_our.predict(X21_test)

auc_our = roc_auc_score(y21_test, yprob_our)
f1_our = f1_score(y21_test, ypred_our)
gmean_our = gmean_score(y21_test, ypred_our)
print(f"AUC={auc_our:.4f}, F1={f1_our:.4f}, G-mean={gmean_our:.4f}")

# ===================== 组合ROC曲线图 =====================
print("\n【组合ROC曲线图】")
fpr_b1, tpr_b1, _ = roc_curve(y450_test, yprob_b1)
fpr_b2, tpr_b2, _ = roc_curve(y450_test, yprob_b2)
fpr_our, tpr_our, _ = roc_curve(y21_test, yprob_our)

plt.figure(figsize=(10, 8))

# 基线1: 灰色虚线
plt.plot(fpr_b1, tpr_b1, '--', color='gray', linewidth=1.5,
         label=f'Baseline 1: Raw 450D (AUC={auc_b1:.4f})', alpha=0.7)

# 基线2: 蓝色虚线
plt.plot(fpr_b2, tpr_b2, '--', color='#4682B4', linewidth=1.5,
         label=f'Baseline 2: 450D + SMOTE (AUC={auc_b2:.4f})', alpha=0.7)

# Proposed Method: red solid line, bold
plt.plot(fpr_our, tpr_our, '-', color='#DC143C', linewidth=3.0,
         label=f'Ours: 21D + Copula (AUC={auc_our:.4f})')

# 对角线
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3, label='Random')

plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.title('ROC Curve Comparison\nThree Experimental Conditions',
          fontsize=16, fontweight='bold')
plt.legend(loc='lower right', fontsize=12, frameon=True, shadow=True)
plt.grid(True, alpha=0.3)
plt.xlim([-0.02, 1.02])
plt.ylim([-0.02, 1.02])
plt.tight_layout()
plt.savefig("ROC_comparison.png", dpi=300, bbox_inches='tight')
plt.show()
print("✅ ROC_comparison.png")

# ===================== 对比数据表 =====================
print("\n【对比数据表】")
comparison = pd.DataFrame({
    'Method': ['Baseline 1: Raw 450D', 'Baseline 2: 450D + SMOTE', 'Ours: 21D + Copula'],
    'Dimension': [450, 450, 21],
    'Balance': ['None', 'SMOTE', 'Copula'],
    'AUC': [auc_b1, auc_b2, auc_our],
    'F1-score': [f1_b1, f1_b2, f1_our],
    'G-mean': [gmean_b1, gmean_b2, gmean_our]
})
print(comparison.to_string(index=False))

# 提升幅度
auc_imp_b1 = (auc_our - auc_b1) / auc_b1 * 100
auc_imp_b2 = (auc_our - auc_b2) / auc_b2 * 100
f1_imp_b1 = (f1_our - f1_b1) / f1_b1 * 100
f1_imp_b2 = (f1_our - f1_b2) / f1_b2 * 100

print(f"\n{'='*70}")
print(f"Proposed Method vs Baseline improvement:")
print(f"  vs Baseline 1: AUC +{auc_imp_b1:.1f}%, F1 +{f1_imp_b1:.1f}%")
print(f"  vs Baseline 2: AUC +{auc_imp_b2:.1f}%, F1 +{f1_imp_b2:.1f}%")
print(f"{'='*70}")

# 保存
comparison.to_csv("comparison_table.csv", index=False)
with open("comparison_table.txt", "w", encoding='utf-8') as f:
    f.write("第四阶段 - 三个对比实验结果\n")
    f.write("="*70 + "\n\n")
    f.write(comparison.to_string(index=False) + "\n\n")
    f.write("Proposed Method vs Baseline 1:\n")
    f.write(f"  AUC improvement: +{auc_imp_b1:.1f}%\n")
    f.write(f"  F1 improvement:  +{f1_imp_b1:.1f}%\n\n")
    f.write("Proposed Method vs Baseline 2:\n")
    f.write(f"  AUC improvement: +{auc_imp_b2:.1f}%\n")
    f.write(f"  F1 improvement:  +{f1_imp_b2:.1f}%\n")

print("✅ comparison_table.csv + comparison_table.txt")

print(f"\n{'='*70}")
print(f"🎉 第四阶段全部完成！")
print(f"{'='*70}")
