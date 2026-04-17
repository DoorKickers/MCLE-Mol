import pandas as pd
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.cluster import KMeans  # 替换了 MiniBatchKMeans
import warnings
import argparse

warnings.filterwarnings('ignore')

# 读取数据路径请根据实际情况调整
parser = argparse.ArgumentParser()

parser.add_argument("--csv_path", type=str)

parser.add_argument("--output_path", type=str)

parser.add_argument("--n_sample", type=int)

parser.add_argument("--n_minor", type=int)

args = parser.parse_args()

datas = pd.read_csv(args.csv_path)
def get_fingerprint(smiles):
    """辅助函数：SMILES 转指纹"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    except:
        pass
    return None

def fp_to_numpy(fp):
    """辅助函数：指纹转 Numpy"""
    arr = np.zeros((1,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def select_by_clustering(df, n_select, random_state=42):
    """
    辅助函数：通用聚类采样逻辑
    使用 KMeans 寻找中心，并选择离中心最近的样本
    """
    if len(df) <= n_select:
        return df
    
    # 指纹转矩阵
    X = np.array([fp_to_numpy(fp) for fp in df['mol_fp']])
    
    # 使用标准 KMeans (非 MiniBatch)
    kmeans = KMeans(n_clusters=n_select, random_state=random_state, n_init=10)
    kmeans.fit(X)
    dists = kmeans.transform(X)
    
    # 选出距离每个聚类中心最近的样本索引
    selected_indices = []
    for i in range(n_select):
        # 找到第 i 个 cluster 中心最近的样本
        min_idx = np.argmin(dists[:, i])
        selected_indices.append(min_idx)
    
    # 去重（防止极端情况同一个点是两个中心的最近点）
    selected_indices = list(set(selected_indices))
    
    selected_df = df.iloc[selected_indices]
    
    # 如果去重后数量不足，从剩余样本中随机补齐
    if len(selected_df) < n_select:
        diff = n_select - len(selected_df)
        pool = df.drop(selected_df.index)
        if len(pool) > 0:
            makeup = pool.sample(n=min(diff, len(pool)), random_state=random_state)
            selected_df = pd.concat([selected_df, makeup])
            
    return selected_df

def mixed_strategy_sampling_v2(df, k, n_minority_keep, smiles_col='smiles', label_col='label', hard_ratio=0.5, target_minority_label=None):
    """
    修改后的混合采样策略：
    1. 少数类：不再全量保留，而是聚类抽取 n_minority_keep 个 (n)。
    2. 多数类：抽取 k - n 个，其中一部分是难例(Hard)，一部分是聚类(Cluster)。
    3. 聚类算法：统一使用 KMeans (非 MiniBatch)。
    
    参数:
        k: 期望返回的总样本数
        n_minority_keep: 规定从少数类中抽取的数量 (n)
        hard_ratio: 多数类配额中，难例所占比例
    """
    
    print(f"--- 开始处理数据 (Total Input: {len(df)}) ---")
    
    df = df.copy()
    # 1. 计算指纹并去空
    if 'mol_fp' not in df.columns:
        df['mol_fp'] = df[smiles_col].apply(get_fingerprint)
    df = df.dropna(subset=['mol_fp'])
    
    # 2. 自动判定少数类和多数类
    counts = df[label_col].value_counts()
    if target_minority_label is not None:
        minority_label = target_minority_label
    else:
        minority_label = counts.idxmin()
    
    print(f"标签分布: {counts.to_dict()}")
    print(f"目标 -> 总数(k): {k} | 少数类目标(n): {n_minority_keep} | 多数类目标(k-n): {k - n_minority_keep}")
    
    # 分割数据
    minority_df = df[df[label_col] == minority_label].copy()
    majority_df = df[df[label_col] != minority_label].copy()
    
    # =========================================================
    # 3. 步骤一：处理少数类 (聚类抽取 n 个)
    # =========================================================
    print(f"正在对少数类进行聚类采样 (Target: {n_minority_keep})...")
    if len(minority_df) <= n_minority_keep:
        print(f"  提示: 少数类原始数量 ({len(minority_df)}) <= 目标数量，保留全部少数类。")
        selected_minority = minority_df
        # 修正 n，如果少数类不够，n 就变成了实际数量
        actual_n_minority = len(minority_df)
    else:
        selected_minority = select_by_clustering(minority_df, n_select=n_minority_keep)
        actual_n_minority = len(selected_minority)
        
    # =========================================================
    # 4. 步骤二：计算多数类需要的数量
    # =========================================================
    n_majority_needed = k - actual_n_minority
    
    if n_majority_needed <= 0:
        print("警告: 少数类样本已填满或超过总额 k，不再抽取多数类。")
        return selected_minority.drop(columns=['mol_fp'])

    # 分配 难例 vs 聚类 的配额
    n_hard = int(n_majority_needed * hard_ratio)
    n_cluster = n_majority_needed - n_hard
    print(f"多数类分配 -> 难例(Hard): {n_hard} | 聚类(Cluster): {n_cluster}")

    # =========================================================
    # 5. 步骤三：多数类难例挖掘 (Hard Negative Mining)
    # =========================================================
    # 注意：为了准确找到"难"样本，我们计算多数类样本与【所有原始少数类样本】的相似度，
    # 而不仅仅是刚才选出来的 n 个，这样更能反映真实的分类边界。
    min_fps_all = list(minority_df['mol_fp'])
    maj_fps = list(majority_df['mol_fp'])
    
    hard_maj_df = pd.DataFrame()
    remaining_maj_df = majority_df.copy()

    if n_hard > 0:
        print("正在挖掘多数类难例...")
        max_sims = []
        for maj_fp in maj_fps:
            sims = DataStructs.BulkTanimotoSimilarity(maj_fp, min_fps_all)
            max_sims.append(max(sims)) 
            
        temp_maj = majority_df.copy()
        temp_maj['max_sim_to_minority'] = max_sims
        
        # 选出最像少数类的 Top-K
        hard_maj_df = temp_maj.nlargest(n_hard, 'max_sim_to_minority')
        
        # 从备选池剔除
        remaining_maj_df = temp_maj.drop(hard_maj_df.index)
        
        # 清理
        hard_maj_df = hard_maj_df.drop(columns=['max_sim_to_minority'])
        remaining_maj_df = remaining_maj_df.drop(columns=['max_sim_to_minority'])

    # =========================================================
    # 6. 步骤四：多数类剩余聚类 (Clustering on Majority)
    # =========================================================
    cluster_maj_df = pd.DataFrame()
    
    if n_cluster > 0:
        print(f"正在对剩余多数类进行聚类采样 (Target: {n_cluster})...")
        cluster_maj_df = select_by_clustering(remaining_maj_df, n_select=n_cluster)

    # =========================================================
    # 7. 合并与输出
    # =========================================================
    final_df = pd.concat([selected_minority, hard_maj_df, cluster_maj_df])
    
    # 确保没有重复 (虽然逻辑上不应该有)
    final_df = final_df.drop_duplicates(subset=[smiles_col])
    
    # 打乱顺序
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    final_df = final_df.drop(columns=['mol_fp'])
    
    print(f"--- 完成 ---")
    cnt_min = len(final_df[final_df[label_col] == minority_label])
    cnt_maj = len(final_df) - cnt_min
    print(f"最终结果 -> 少数类: {cnt_min}, 多数类: {cnt_maj} (Total: {len(final_df)})")
    
    return final_df

# ================= 使用示例 =================

# 假设你要总共抽 500 个 (k=500)
# 其中少数类通过聚类抽 50 个 (n=50)
# 剩余 450 个从多数类出 (其中 50% 难例, 50% 聚类)
# datas 是你之前读取的 dataframe

final_df = mixed_strategy_sampling_v2(
    datas, 
    k=args.n_sample,                  # 总样本数
    n_minority_keep=args.n_minor,     # 指定抽取的少数类数量 (n)
    smiles_col="SMILES", 
    label_col="label", 
    hard_ratio=0.5          # 多数类中难例的比例
)

save_path = args.output_path
final_df.to_csv(save_path, index=False)
print(f"保存至: {save_path}")