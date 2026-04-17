from rdkit import Chem

def masked_substructure_smiles(smiles: str, mask_idxs, sanitize=True) -> str:
    """
    给定分子 SMILES 和子结构掩码原子索引，返回带 [*] 占位封口的子结构 SMILES。
    - 支持 0-based 或 1-based 索引；若发现索引超出范围，则自动当作 1-based 并转换为 0-based。
    """
    if isinstance(mask_idxs, (tuple, set)):
        mask_idxs = list(mask_idxs)
    if not mask_idxs:
        raise ValueError("mask_idxs 不能为空")

    mol = Chem.MolFromSmiles(smiles, sanitize=sanitize)
    if mol is None:
        raise ValueError("输入 SMILES 无法解析：%s" % smiles)

    n_atoms = mol.GetNumAtoms()

    # --- 处理 0/1 起始索引 ---
    use_mask = list(mask_idxs)
    if max(use_mask) >= n_atoms:  # 可能是 1-based
        use_mask = [i - 1 for i in use_mask]
    if min(use_mask) < 0 or max(use_mask) >= n_atoms:
        raise IndexError(f"掩码索引越界（0~{n_atoms-1}）：{use_mask}")

    use_mask_set = set(use_mask)

    # --- 记录原子原始索引，便于断裂后定位 ---
    for a in mol.GetAtoms():
        a.SetIntProp("orig_idx", a.GetIdx())

    # --- 找到“跨界键”（一端在掩码内，一端在掩码外） ---
    cut_bond_ids = []
    for b in mol.GetBonds():
        a = b.GetBeginAtomIdx()
        c = b.GetEndAtomIdx()
        inA = (a in use_mask_set)
        inC = (c in use_mask_set)
        if inA ^ inC:  # 仅一端在掩码内 -> 需要断裂并封口
            cut_bond_ids.append(b.GetIdx())

    # --- 在跨界键处断裂并添加 [*] 占位符 ---
    # dummyLabels 设成 (0,0) 仅用于占位标记；RDKit 会生成 [*] 通配原子
    frag_mol = Chem.FragmentOnBonds(
        mol,
        cut_bond_ids,
        addDummies=True,
        dummyLabels=[(0, 0)] * len(cut_bond_ids)
    )

    # --- 将分子分成多个碎片，选择包含掩码原子最多的那个 ---
    frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=sanitize)

    def overlap_with_mask(f):
        cnt = 0
        for a in f.GetAtoms():
            # 只有非占位原子才有 orig_idx
            if a.HasProp("orig_idx"):
                if a.GetIntProp("orig_idx") in use_mask_set:
                    cnt += 1
        return cnt

    # 选与掩码原子重叠最多的碎片（一般即所需子结构）
    best = max(frags, key=overlap_with_mask)

    # --- 生成 SMILES（包含 [*]）---
    # canonical=True 保证规范化；isomericSmiles=True 保留立体信息（如有）
    sub_smiles = Chem.MolToSmiles(best, canonical=True, isomericSmiles=True)
    return sub_smiles

def get_subsmiles_by_mask(smiles, mask_list, contributions):
    """
    修复版本：增加了错误处理和索引检查，同时处理贡献度的对应关系
    返回: (valid_sub_smiles_list, valid_contributions_list, valid_indices)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"无法解析SMILES: {smiles}")
        return None, None, None
    num_atoms = mol.GetNumAtoms()
    
    valid_sub_smiles = []
    valid_contributions = []
    valid_indices = []

    for i, mask in enumerate(mask_list):
        try:
            # 检查mask中的索引是否都在有效范围内
            if any(idx >= num_atoms for idx in mask):
                print(f"跳过mask {i}: 索引超出范围，分子原子数: {num_atoms}")
                continue
            
            # 检查mask是否为空
            if len(mask) == 0:
                print(f"跳过mask {i}: 空的mask")
                continue
            
            # 提取子结构
            sub_smiles = masked_substructure_smiles(smiles=smiles, mask_idxs=mask)
            
            # 只有成功生成sub_smiles时才添加到有效列表中
            valid_sub_smiles.append(sub_smiles)
            valid_contributions.append(contributions[i])
            valid_indices.append(i)
            
        except Exception as e:
            print(f"处理mask {i} 时出错: {e}")
            continue
        
    return valid_sub_smiles, valid_contributions, valid_indices

def get_substructure_contributions(smiles, sub, mask):
    # Step 1: 找到该 SMILES 的所有行
    matched_rows = sub[sub["smiles"] == smiles].reset_index()
    if matched_rows.empty:
        return None, None
    
    # Step 2: 计算原子数
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    n_atoms = mol.GetNumAtoms()
    
    # Step 3: 子结构贡献值（去掉前 n_atoms）
    sub_contrib_rows = matched_rows.iloc[n_atoms:]
    contrib_values = sub_contrib_rows["attribution_normalized"].tolist()
    
    # Step 4: 子结构对应的索引
    sub_indices = sub_contrib_rows["index"].tolist()
    
    # Step 5: 取出对应的 mask
    sub_masks = [mask[i] for i in sub_indices]
    
    return contrib_values, sub_masks
