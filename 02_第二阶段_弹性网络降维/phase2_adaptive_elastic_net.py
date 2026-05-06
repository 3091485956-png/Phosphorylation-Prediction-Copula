"""
第二阶段：自适应弹性网络特征筛选
============================================================
任务: 用两阶段自适应弹性网络筛选非零特征
输入: data_matrix.csv
输出: final_selected_data.csv (228维，弹性网络非零系数)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
import gc
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("第二阶段：自适应弹性网络特征筛选")
print("="*70)
print("方法学: 两阶段自适应弹性网络 (Adaptive Elastic Net)")
print("  第一阶段: 基础ElasticNetCV → 初始系数")
print("  第二阶段: 自适应惩罚权重 + ElasticNetCV → 最终系数")
print("  规则: 保留所有非零系数，不做任何截断！")
print("="*70)

# 读取第一阶段数据
print("\n[Step 0] 读取 data_matrix.csv...")
df = pd.read_csv("data_matrix.csv")
X_pos = df[df['Label']==1].drop(columns=['sample_id','Label']).reset_index(drop=True)
X_neg = df[df['Label']==0].drop(columns=['sample_id','Label']).reset_index(drop=True)
feature_cols = X_pos.columns.tolist()
print(f"原始: 正{len(X_pos)} 负{len(X_neg)} 特征{len(feature_cols)}维")

# 数据平衡: Bootstrap+高斯噪声生成合成正样本
print("\n[Step 1] 数据平衡 (Bootstrap+噪声)...")
np.random.seed(42)
n_syn = len(X_neg) - len(X_pos)
syn_idx = np.random.choice(len(X_pos), size=n_syn, replace=True)
syn_data = X_pos.values[syn_idx] + np.random.normal(0, 0.01, (n_syn, X_pos.shape[1]))

# AAC/DPC频率归一化
aac_idx = [i for i, c in enumerate(feature_cols) if c.startswith('AAC_')]
dpc_idx = [i for i, c in enumerate(feature_cols) if c.startswith('DPC_')]
for idx_set in [aac_idx, dpc_idx]:
    syn_data[:, idx_set] = np.clip(syn_data[:, idx_set], 0, None)
    row_sums = syn_data[:, idx_set].sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    syn_data[:, idx_set] /= row_sums

# 合并平衡数据集
X_bal = np.vstack([X_pos.values, syn_data, X_neg.values])
y_bal = np.concatenate([np.ones(len(X_pos) + n_syn), np.zeros(len(X_neg))])
print(f"平衡: 总{X_bal.shape[0]} 正{(y_bal==1).sum()} 负{(y_bal==0).sum()}")
del X_pos, X_neg, syn_data
gc.collect()

# 标准化
print("\n[Step 2] StandardScaler标准化...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_bal).astype(np.float32)
del X_bal
gc.collect()

# 第一阶段: 基础ElasticNet
print("\n[Step 3] 第一阶段: 基础ElasticNetCV...")
print("  参数: l1_ratio=0.5, n_alphas=20, cv=3, tol=1e-3")
base_model = ElasticNetCV(
    l1_ratio=0.5, n_alphas=20, cv=3, tol=1e-3,
    selection='cyclic', random_state=42, n_jobs=1, max_iter=2000,
    precompute=False, copy_X=False
)
base_model.fit(X_scaled, y_bal)
initial_coefs = base_model.coef_
n_nonzero_1 = np.sum(initial_coefs != 0)
print(f"  非零系数: {n_nonzero_1}个")
del base_model
gc.collect()

# 第二阶段: 自适应ElasticNet
print("\n[Step 4] 第二阶段: 自适应ElasticNetCV...")
print("  参数: l1_ratio=0.5, n_alphas=20, cv=3, tol=1e-3")
gamma = 1.0
weights = 1.0 / (np.abs(initial_coefs) + 1e-5) ** gamma
X_star = X_scaled / weights
del X_scaled
gc.collect()

adaptive_model = ElasticNetCV(
    l1_ratio=0.5, n_alphas=20, cv=3, tol=1e-3,
    selection='cyclic', random_state=42, n_jobs=1, max_iter=2000,
    precompute=False, copy_X=False
)
adaptive_model.fit(X_star, y_bal)
final_coefs = adaptive_model.coef_ / weights
n_nonzero_2 = np.sum(final_coefs != 0)
print(f"  非零系数: {n_nonzero_2}个")
del adaptive_model, X_star
gc.collect()

# 获取非零特征索引
nonzero_idx = np.where(final_coefs != 0)[0]
selected_features = [feature_cols[i] for i in nonzero_idx]
selected_coefs = final_coefs[nonzero_idx]

print(f"\n{'='*70}")
print(f"✅ 第二阶段完成！弹性网络筛出 {len(nonzero_idx)} 个非零特征")
print(f"{'='*70}")
print(f"规则: 保留所有非零系数，不做任何截断！")

# 保存228维数据
print("\n导出228维数据...")

# 重新生成平衡数据用于导出
df = pd.read_csv("data_matrix.csv")
X_pos = df[df['Label']==1].drop(columns=['sample_id','Label']).reset_index(drop=True)
X_neg = df[df['Label']==0].drop(columns=['sample_id','Label']).reset_index(drop=True)
np.random.seed(42)
syn_idx = np.random.choice(len(X_pos), size=n_syn, replace=True)
syn_data = X_pos.values[syn_idx] + np.random.normal(0, 0.01, (n_syn, X_pos.shape[1]))
for idx_set in [aac_idx, dpc_idx]:
    syn_data[:, idx_set] = np.clip(syn_data[:, idx_set], 0, None)
    row_sums = syn_data[:, idx_set].sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    syn_data[:, idx_set] /= row_sums

X_all = np.vstack([X_pos.values, syn_data, X_neg.values])
y_all = np.concatenate([np.ones(len(X_pos) + n_syn), np.zeros(len(X_neg))])

# 提取228维
X_out = X_all[:, nonzero_idx]
df_out = pd.DataFrame(X_out, columns=selected_features)
df_out['Label'] = y_all.astype(int)
df_out.to_csv("final_selected_data.csv", index=False)

print(f"✅ 保存: final_selected_data.csv")
print(f"   形状: {df_out.shape[0]}行 x {df_out.shape[1]}列 ({len(nonzero_idx)}特征 + Label)")
print(f"   正: {(df_out['Label']==1).sum()}, 负: {(df_out['Label']==0).sum()}")

# 保存特征名和系数
with open("selected_feature_names_228.txt", "w") as f:
    f.write(f"{len(nonzero_idx)}个非零特征（自适应弹性网络）:\n")
    f.write(f"="*60 + "\n")
    f.write(f"方法: 两阶段自适应弹性网络\n")
    f.write(f"参数: l1_ratio=0.5, n_alphas=20, cv=3, tol=1e-3\n")
    f.write(f"非零系数总数: {len(nonzero_idx)}\n\n")
    abs_sorted = sorted(zip(selected_features, selected_coefs),
                        key=lambda x: abs(x[1]), reverse=True)
    for i, (feat, coef) in enumerate(abs_sorted, 1):
        f.write(f"{i:3d}. {feat:<25s} (coef={coef:+.6f})\n")
print("✅ 特征名已保存: selected_feature_names_228.txt")
