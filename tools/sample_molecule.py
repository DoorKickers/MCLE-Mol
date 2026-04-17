import pandas as pd
import numpy as np
import argparse
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.cluster import MiniBatchKMeans
from dataclasses import dataclass

@dataclass
class Config:
    only_des_input_path: str = ""
    sampled_output_path: str = ""

def get_config_from_args():
    parser = argparse.ArgumentParser()

    # 全部必需参数
    parser.add_argument(
        "--only_des_input_path",
        type=str,
        required=True,
        help="Path to the input CSV with only descriptions"
    )

    parser.add_argument(
        "--sampled_output_path",
        type=str,
        required=True,
        help="Path to output sampled CSV file"
    )

    args = parser.parse_args()

    # 返回 Config 实例
    return Config(
        only_des_input_path=args.only_des_input_path,
        sampled_output_path=args.sampled_output_path
    )

# ----------------------------------
GLOBAL_CONFIG = get_config_from_args()

def get_stratified_samples(df, smiles_col='SMILES', target_samples=1300, n_clusters=50, random_state=42):
    """
    1. 计算分子指纹。
    2. 将数据聚类为 n_clusters 个合理的化学家族（默认50个）。
    3. 按比例从每个簇中抽取样本，总共获得 target_samples 条数据。
    """
    # 0. 基础检查
    total_count = len(df)
    if total_count <= target_samples:
        print(f"数据总量 ({total_count}) 小于等于目标数 ({target_samples})，直接返回全部。")
        return df

    print(f"正在计算分子指纹 (总数: {total_count})...")
    
    # 1. 计算指纹
    def compute_fp(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None: return None
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            # 转为 numpy
            arr = np.zeros((0,), dtype=np.int8)
            Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            return arr
        except:
            return None

    # 使用 list 存储指纹，保持与 df 索引对应
    fps = [compute_fp(s) for s in df[smiles_col]]
    
    # 找出有效指纹的索引
    valid_indices = [i for i, fp in enumerate(fps) if fp is not None]
    
    # 构建矩阵用于聚类
    X = np.stack([fps[i] for i in valid_indices])
    df_valid = df.iloc[valid_indices].copy() # 使用 copy 避免 SettingWithCopyWarning
    
    print(f"开始聚类: 将数据划分为 {n_clusters} 个化学家族...")
    
    # 2. K-Means 聚类 (划分合理的簇)
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, 
                             random_state=random_state, 
                             batch_size=256,
                             n_init='auto')
    cluster_labels = kmeans.fit_predict(X)
    
    # 将聚类标签赋给数据
    df_valid['cluster_label'] = cluster_labels
    
    print("正在进行分层抽样...")
    
    # 3. 分层抽样 (Stratified Sampling)
    # 计算抽样比例
    sample_ratio = target_samples / len(df_valid)
    
    sampled_indices = []
    
    # 按簇遍历，按比例抽取
    grouped = df_valid.groupby('cluster_label')
    for label, group in grouped:
        # 该簇应该抽多少条？(向上取整或四舍五入，确保不少于1条如果可能)
        n_sub_samples = int(round(len(group) * sample_ratio))
        
        # 边界处理：如果计算结果为0但簇内有数据，至少抽1条保证覆盖性；如果超过簇大小，全取
        if n_sub_samples == 0 and len(group) > 0:
            n_sub_samples = 1
        n_sub_samples = min(n_sub_samples, len(group))
        
        # 在该簇内随机抽取
        sampled_group = group.sample(n=n_sub_samples, random_state=random_state)
        sampled_indices.extend(sampled_group.index.tolist())
    
    # 4. 数量修正 (因为四舍五入，总数可能略多或略少于 target_samples)
    final_df = df_valid.loc[sampled_indices].drop(columns=['cluster_label']) # 删除标签列，保持干净
    
    current_count = len(final_df)
    if current_count > target_samples:
        # 如果多了，随机删掉多余的
        final_df = final_df.sample(n=target_samples, random_state=random_state)
    elif current_count < target_samples:
        # 如果少了 (比较少见)，从剩下的数据里再随机补齐
        remaining_indices = list(set(df_valid.index) - set(sampled_indices))
        n_needed = target_samples - current_count
        if remaining_indices:
            supplement = df_valid.loc[remaining_indices].sample(n=min(n_needed, len(remaining_indices)), random_state=random_state)
            # 注意：补齐的数据也需要drop cluster_label
            supplement = supplement.drop(columns=['cluster_label'])
            final_df = pd.concat([final_df, supplement])
    
    #最后重置索引
    final_df = final_df.reset_index(drop=True)
    
    print(f"采样完成。目标: {target_samples}, 实际: {len(final_df)}")
    return final_df

def main():
    smiles_dataset = pd.read_csv(GLOBAL_CONFIG.only_des_input_path)
    # pos = smiles_dataset[smiles_dataset["label"] == 1]
    # neg = smiles_dataset[smiles_dataset["label"] == 0]

    # num_pos = len(pos)
    # num_neg = len(neg)

    # print("total number pos sample is : ", num_pos)
    # print("total number neg sample is : ", num_neg)

    # # return

    # neg_sampled_dataset = get_stratified_samples(neg, 
    #                                         smiles_col='SMILES', 
    #                                         target_samples=25, 
    #                                         n_clusters=25) 
    # # pos_sampled_dataset = pos
    # pos_sampled_dataset = get_stratified_samples(pos, 
    #                                         smiles_col='SMILES', 
    #                                         target_samples=25, 
    #                                         n_clusters=25)
    sampled_smiles_dataset = get_stratified_samples(smiles_dataset, smiles_col='SMILES', target_samples=50, n_clusters=25)

    # sampled_smiles_dataset = pd.concat([pos_sampled_dataset, neg_sampled_dataset], ignore_index=True).sample(frac=1).reset_index(drop=True)

    # print("total number sampled pos sample is : ", len(neg_sampled_dataset))
    # print("total number sampled neg sample is : ", len(pos_sampled_dataset))

    print("total sampled number : ", len(sampled_smiles_dataset))

    sampled_smiles_dataset.to_csv(GLOBAL_CONFIG.sampled_output_path, index=False)


if __name__ == "__main__":
    main()

