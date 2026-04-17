from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.cluster import KMeans

# 聚类抽取正样本，保证样本的多样化，从而保证抽取行为知识规则的多样化以及覆盖度
def get_balanced_samples(df, smiles_col='SMILES', n_clusters=50, samples_per_cluster=20, random_state=42):
    """
    1. 自动识别输入是 DataFrame 还是 List，统一转换为 DataFrame。
    2. 计算指纹并聚类。
    3. 平衡抽样。
    """
    # ==========================================
    # FIX: 增加类型检查，兼容 List 输入
    # ==========================================
    if isinstance(df, list):
        print("检测到输入为 List，正在转换为 DataFrame...")
        df = pd.DataFrame(df)
    
    # 0. 基础检查
    total_target = n_clusters * samples_per_cluster
    if len(df) <= total_target:
        print(f"数据总量 ({len(df)}) 少于或接近目标总数 ({total_target})，直接返回全部。")
        return df

    # 检查列是否存在
    if smiles_col not in df.columns:
        raise ValueError(f"列名 '{smiles_col}' 在数据中不存在，请检查 CSV header 或传参。")

    print(f"正在计算分子指纹 (总数: {len(df)})...")
    
    # 1. 计算指纹
    def compute_fp(smiles):
        try:
            # 确保输入是字符串
            if not isinstance(smiles, str): return None
            mol = Chem.MolFromSmiles(smiles)
            if mol is None: return None
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            arr = np.zeros((0,), dtype=np.int8)
            Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            return arr
        except:
            return None

    # 此时 df 肯定是 DataFrame，可以使用 df[col]
    fps = [compute_fp(s) for s in df[smiles_col]]
    valid_indices = [i for i, fp in enumerate(fps) if fp is not None]
    
    if not valid_indices:
        raise ValueError("没有计算出任何有效的指纹，请检查 SMILES 列数据是否正确。")

    X = np.stack([fps[i] for i in valid_indices])
    df_valid = df.iloc[valid_indices].copy()
    
    print(f"开始聚类 (KMeans): 将数据划分为 {n_clusters} 个化学家族...")
    
    # 2. KMeans 聚类
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, 
                    random_state=random_state, 
                    n_init='auto') 
    
    cluster_labels = kmeans.fit_predict(X)
    df_valid['cluster_label'] = cluster_labels
    
    print(f"正在进行平衡采样 (每个簇抽取 {samples_per_cluster} 条)...")
    
    # 3. 平衡抽样
    sampled_indices = []
    grouped = df_valid.groupby('cluster_label')
    
    for label, group in grouped:
        n_draw = min(len(group), samples_per_cluster)
        sampled_group = group.sample(n=n_draw, random_state=random_state)
        sampled_indices.extend(sampled_group.index.tolist())
    
    # 4. 整理结果
    final_df = df_valid.loc[sampled_indices].drop(columns=['cluster_label']).reset_index(drop=True)
    final_df = final_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    print(f"采样完成。期望: {total_target}, 实际获得: {len(final_df)}")
    # -------------------------------------------------------
    # 5. 【修复点】输出格式转换
    # -------------------------------------------------------
    # 将 DataFrame 转换为 List of Dictionaries
    # 这样你的 for loop (for success in dataset) 拿到的 success 就是字典，可以使用 .get()
    return final_df.to_dict('records')

# 聚类抽取正样本，保证样本的多样化，从而保证抽取行为知识规则的多样化以及覆盖度
def select_representative_molecules(data_input, n_clusters, m_samples, smiles_key='smiles'):
    """
    基于分子指纹进行K-Means聚类，并从每个簇中抽取最具代表性（距离中心最近）的样本。
    
    Args:
        data_input (dict or list): 
            - 形式1 (Dict of Lists): {'smiles': ['C...', ...], 'id': [1, ...], ...}
            - 形式2 (List of Dicts): [{'smiles': 'C...', 'id': 1}, ...]
        n_clusters (int): 希望分成的簇数量 (N)。
        m_samples (int): 每个簇希望抽取的样本数 (M)。
        smiles_key (str): 字典中存储SMILES的键名，默认为 'smiles'。
        
    Returns:
        list: 抽取得出的分子信息列表 (List of Dicts)。
              每个样本会额外包含 '_cluster_id' (所属簇) 和 '_dist_to_center' (离中心距离)。
    """
    
    # 1. 数据格式标准化：统一转换为 List of Dicts 方便处理
    # ---------------------------------------------------------
    samples = []
    if isinstance(data_input, dict):
        # 如果输入是字典 (Dict of Lists)，将其转为 List of Dicts
        # 假设所有列表长度一致
        keys = list(data_input.keys())
        if not keys:
            return []
        num_items = len(data_input[keys[0]])
        for i in range(num_items):
            item = {k: data_input[k][i] for k in keys}
            samples.append(item)
    elif isinstance(data_input, list):
        # 如果输入已经是列表
        samples = data_input
    else:
        raise ValueError("输入数据格式错误：必须是字典或字典列表。")

    # 2. 计算分子指纹 (Morgan Fingerprints)
    # ---------------------------------------------------------
    valid_samples = []
    fingerprints = []
    
    print(f"正在处理 {len(samples)} 个样本的分子指纹...")
    
    for item in samples:
        smi = item.get(smiles_key)
        if not smi:
            continue
            
        mol = Chem.MolFromSmiles(smi)
        if mol:
            # 生成 Morgan Fingerprint (Radius=2, Bits=2048)，对应 ECFP4
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            
            # RDKit 指纹转 Numpy 数组
            arr = np.zeros((0,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            
            fingerprints.append(arr)
            valid_samples.append(item)
            
    if len(valid_samples) < n_clusters:
        print(f"警告: 有效样本数 ({len(valid_samples)}) 少于聚类数 ({n_clusters})，返回所有样本。")
        return valid_samples

    X = np.array(fingerprints)

    # 3. 执行 K-Means 聚类
    # ---------------------------------------------------------
    print(f"正在执行 K-Means 聚类 (N={n_clusters})...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    
    # 4. 筛选代表性样本
    # ---------------------------------------------------------
    # transform 返回样本到所有簇中心的距离矩阵
    dist_matrix = kmeans.transform(X)
    
    # 获取每个样本到其所属簇中心的距离
    # dist_matrix[i, label] 即为第i个样本到它所属簇的距离
    dists_to_own_center = dist_matrix[np.arange(len(valid_samples)), cluster_labels]
    
    # 将信息打包以便排序
    clustered_data = []
    for i, sample in enumerate(valid_samples):
        clustered_data.append({
            'sample': sample,
            'cluster': cluster_labels[i],
            'dist': dists_to_own_center[i]
        })
    
    # 按簇分组并排序
    final_selection = []
    
    # 先按簇ID分组
    groups = {}
    for item in clustered_data:
        c_id = item['cluster']
        if c_id not in groups:
            groups[c_id] = []
        groups[c_id].append(item)
        
    # 对每个簇，按距离从小到大排序（越小越靠近中心，越典型），取前M个
    print(f"正在从每个簇中抽取 {m_samples} 个代表性样本...")
    for c_id in sorted(groups.keys()):
        group_items = groups[c_id]
        # 排序：距离越小越好
        group_items.sort(key=lambda x: x['dist'])
        
        # 截取前 M 个 (如果簇内样本少于 M，则全取)
        top_m = group_items[:m_samples]
        
        for item in top_m:
            # 将原始样本复制一份，注入聚类信息（可选）
            selected_sample = item['sample'].copy()
            selected_sample['_cluster_id'] = int(c_id)
            selected_sample['_dist_to_center'] = float(item['dist'])
            final_selection.append(selected_sample)
            
    print(f"完成！共抽取 {len(final_selection)} 个样本。")
    return final_selection