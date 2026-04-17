# 通过多采样的方法来计算AUC

import os

# 必须写在 import torch 或其他任何库之前！
# 这样程序就彻底“看不见”其他显卡了，它会觉得你只有一张卡（编号永远是 0）
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import concurrent.futures
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
from typing import List, Any
import pandas as pd
import numpy as np
from tqdm.notebook import tqdm
from rdkit import Chem
import concurrent.futures
from typing import List
from openai import OpenAI
import os
import json

import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any
import time
from typing import List, Dict, Any, Union
from FlagEmbedding import BGEM3FlagModel


MODEL_NAME = "multi_task_with_fact_with_know_qwen3_8b_epoch8_v2"
BATCH_SIZE = 32

# 初始化OpenAI客户端
client = OpenAI(
    base_url="http://0.0.0.0:23334/v1",
    api_key="dummy-key"  # vLLM不需要真实的API key
)

# ================= 配置区域 =================
N_SAMPLES = 5          # 采样次数 (Self-Consistency 核心参数，建议 5-10)
SC_TEMPERATURE = 0.8    # 采样温度 (建议 0.7 以激发推理多样性，克制过拟合)

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--data_des", type=str, required=True)
parser.add_argument("--sub_path", type=str, required=True)
parser.add_argument("--mask_path", type=str, required=True)
parser.add_argument("--mol_info_path", type=str, required=True)
parser.add_argument("--knowledge_path", type=str, required=True)
parser.add_argument("--task", type=str)

args = parser.parse_args()

smiles_list = pd.read_csv(args.data_des)
sub = pd.read_csv(args.sub_path)
mask = np.load(args.mask_path, allow_pickle=True)
mol_info = pd.read_json(args.mol_info_path)
knowledge_save_path = args.knowledge_path
TASK_NAME = args.task
model_name = ""
device = torch.device("cuda:0")


def parse_xml_answer(content: str) -> int:
    """
    专门提取 <answer>yes</answer> 或 <answer>no</answer> 中的内容。
    返回: 1 (Yes), 0 (No/Uncertain)
    """
    if not content:
        return 0
    
    # 转换为小写并移除首尾空白
    content_lower = content.lower().strip()
    
    # 使用正则非贪婪匹配提取标签内容，re.DOTALL 允许匹配换行
    match = re.search(r"<answer>(.*?)</answer>", content_lower, re.DOTALL)
    
    if match:
        answer_text = match.group(1).strip()
        if "yes" in answer_text:
            return 1
        elif "no" in answer_text:
            return 0
            
    # 如果没有匹配到标准标签，这里默认判负 (0)，或者您可以添加兜底逻辑
    print("输出格式错误！！！！")
    return 0

def call_openai_batch_api_sc(problems: List[str], n_samples: int, temperature: float) -> List[List[Any]]:
    """
    优化后的 Self-Consistency (多采样) 批量调用函数
    
    :param problems: 问题列表
    :param n_samples: 每个问题采样多少条路径 (Self-Consistency)
    :param temperature: 采样温度，SC 通常需要 > 0 以保证多样性
    :param max_workers: 并发线程数，建议设为 vLLM max_num_seqs
    :return: List[List[Choice]]，每个元素是该问题对应的 N 个 Choice 对象列表
    """
    if not problems:
        return []

    # 1. 预先创建一个结果列表，用 None 占位，保证返回结果的顺序与输入 problems 一致
    results = [None] * len(problems)

    def single_request(index: int, problem: str) -> tuple:
        """
        发送单个请求，返回 (index, choices_list)
        """
        prompt = "You are a helpful assistant."
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"{problem}"}
                ],
                temperature=temperature,
                n=n_samples,            # <--- 核心：一次请求生成 n_samples 条回复
                max_tokens=7540,
                top_p=0.9,              # SC 通常需要一定的 top_p 来保证多样性，保持原设置
                timeout=1800,            # <--- 注意：生成 N 条回复耗时较长，务必增加超时时间
                extra_body={
                    "stop_token_ids": [151644, 151645, 151643],
                    "chat_template_kwargs": {"enable_thinking": True}, 
                },
            )
            # 返回索引和所有的 choices (是一个列表)
            return index, response.choices
        except Exception as e:
            print(e)
            # print(f"API Error at index {index}: {str(e)}")
            return index, None

    # 2. 使用 ThreadPoolExecutor 进行并发
    with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as executor:
        # 提交所有任务，将 (index, problem) 传入
        future_to_index = {
            executor.submit(single_request, i, p): i 
            for i, p in enumerate(problems)
        }

        # 3. 使用 tqdm 显示进度条
        # as_completed 会在任务完成时立即 yield
        for future in tqdm(concurrent.futures.as_completed(future_to_index), total=len(problems), desc="SC推理进度"):
            try:
                idx, res = future.result()
                results[idx] = res
            except Exception as e:
                # 理论上 single_request 内部捕获了异常，这里是双重保险
                idx = future_to_index[future]
                print(f"Critical Error at index {idx}: {e}")
                results[idx] = None

    # results 中的每个元素要么是 None (失败)，要么是 List[Choice] (成功)
    return results

def call_openai_batch_api_sc_bk(problems: List[str], n_samples: int, temperature: float):
    """
    Self-Consistency 版本的批量 API 调用
    返回: List[List[Choice]] - 每个问题对应一个包含 n_samples 个 Choice 的列表
    """
    if not problems:
        return []

    def single_request(problem: str):
        prompt = "You are a helpful assistant."
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"{problem}"}
                ],
                temperature=temperature,
                n=n_samples,            # 核心：一次生成 N 条路径
                max_tokens=8192,
                top_p=0.9,             # 配合 Temperature 控制多样性
                timeout=1000,            # 适当增加超时时间
                # logprobs=False,       # SC 方法主要依赖文本投票，不需要 logprobs
                extra_body={
                    "stop_token_ids": [151644, 151645, 151643],
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            )
            return response.choices
        except Exception as e:
            print(f"[Error] API调用失败: {str(e)}")
            return None

    # 使用 ThreadPoolExecutor 并行调用，但保持结果顺序
    results = [None] * len(problems)
    with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as executor:
        # 提交任务并保留索引以恢复顺序
        future_to_idx = {
            executor.submit(single_request, problem): i 
            for i, problem in enumerate(problems)
        }
        
        for future in tqdm(concurrent.futures.as_completed(future_to_idx), total=len(problems), desc="Generating (SC)"):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                print(f"[Error] 任务 {idx} 执行异常: {e}")
                results[idx] = None


    return results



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

def get_substructure_contributions(smiles):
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


class BgeRetriever:
    def __init__(self, model_name: str = 'BAAI/bge-m3', device: str = None):
        # 自動設備選擇
        if device == 'cpu':
            self.use_fp16 = False
            self.device = 'cpu'
        else:
            # 模型加載可以用 FP16 以節省顯存
            self.use_fp16 = True
            self.device = device 
            
        print(f"Retriever: Loading BGE-M3 (High-Precision Vectorized Mode) on {self.device if self.device else 'auto'}...")
        self.model = BGEM3FlagModel(model_name, use_fp16=self.use_fp16, device=self.device)
        
        self.kb_embeddings = {
            'dense_vecs': None,
            'lexical_weights': None,
            'colbert_vecs': None,    # 原始列表 (備份用)
            'colbert_tensor': None,  # 優化：GPU 上的大張量 (FP32)
            'colbert_mask': None     # 優化：Mask 矩陣
        }
        self.kb_data = []         

    def create_kb_index(self, knowledge_base: List[Dict[str, Any]]):
        print(f"Creating Index for {len(knowledge_base)} rules...")
        if not knowledge_base: return

        self.kb_data = knowledge_base
        rule_texts = [f"Trigger: {r['trigger_condition']}" for r in knowledge_base]

        # 1. 批量編碼 (必須開啟 ColBERT)
        output = self.model.encode(
            rule_texts, 
            batch_size=32, 
            max_length=8192,
            return_dense=True, 
            return_sparse=True,
            return_colbert_vecs=True 
        )
        
        # 2. 存儲 Dense 和 Sparse
        if output['dense_vecs'] is not None:
            self.kb_embeddings['dense_vecs'] = torch.tensor(output['dense_vecs']).to(self.device)
        self.kb_embeddings['lexical_weights'] = output['lexical_weights']
        self.kb_embeddings['colbert_vecs'] = output['colbert_vecs']

        # 3. [核心優化] ColBERT 向量化與精度控制
        # 將 List[Array] 轉為 Padded Tensor
        print("Optimizing ColBERT index (Vectorizing in FP32)...")
        vecs_list = output['colbert_vecs']
        max_len = max([len(v) for v in vecs_list])
        dim = vecs_list[0].shape[1]
        
        # 【關鍵修復 1】強制使用 float32，防止 FP16 累加誤差導致掉點
        dtype = torch.float32 
        
        # 初始化 Tensor (填充 0)
        # Shape: (Num_Docs, Max_Len, Dim)
        tensor_stack = torch.zeros((len(vecs_list), max_len, dim), dtype=dtype)
        # Mask: (Num_Docs, Max_Len), True 表示有效 Token
        mask_stack = torch.zeros((len(vecs_list), max_len), dtype=torch.bool)
        
        for i, v in enumerate(vecs_list):
            v_len = len(v)
            # 複製數據，並轉為 FP32
            tensor_stack[i, :v_len, :] = torch.tensor(v, dtype=dtype)
            mask_stack[i, :v_len] = True
            
        # 移至 GPU 常駐
        self.kb_embeddings['colbert_tensor'] = tensor_stack.to(self.device)
        self.kb_embeddings['colbert_mask'] = mask_stack.to(self.device)
        
        print(f"Index created. ColBERT Tensor Shape: {self.kb_embeddings['colbert_tensor'].shape} (Float32)")

    def calculate_colbert_score_fast(self, q_vecs_list, candidate_indices):
        """
        極速版 ColBERT 計算：使用 Batch 矩陣乘法替代雙重循環，並使用嚴格 Masking
        """
        # 1. 提取候選集的 Tensor 塊 (FP32)
        # Shape: (K_Cand, Max_Doc_Len, Dim)
        cand_tensor = self.kb_embeddings['colbert_tensor'][candidate_indices]
        # Shape: (K_Cand, Max_Doc_Len)
        cand_mask = self.kb_embeddings['colbert_mask'][candidate_indices]
        
        scores = []
        
        # 外層循環 Query (數量很少)，內層並行計算 Doc (數量 50)
        for q_vec in q_vecs_list:
            # 確保 Query 也是 Float32
            if not isinstance(q_vec, torch.Tensor):
                q_vec = torch.tensor(q_vec, dtype=torch.float32)
            elif q_vec.dtype != torch.float32:
                q_vec = q_vec.float() # 轉 FP32
            
            q_vec = q_vec.to(self.device)
            
            # --- 並行計算核心 (FP32) ---
            # cand_tensor: (Batch, D_Len, Dim)
            # q_vec.T:     (Dim, Q_Len)
            # matmul ->    (Batch, D_Len, Q_Len)
            sim_matrix = torch.matmul(cand_tensor, q_vec.T)
            
            # 【關鍵修復 2】防禦性 Masking
            # 將 Padding 部分設為極小值 (-1e9)，防止 0 值干擾 MaxSim 計算
            # cand_mask: (Batch, D_Len) -> 擴展為 (Batch, D_Len, 1) 以廣播
            mask_expanded = cand_mask.unsqueeze(-1) 
            sim_matrix = sim_matrix.masked_fill(~mask_expanded, -1e9)
            
            # ColBERT MaxSim 邏輯:
            # 1. Max over Document Tokens (dim=1) -> 找到每個 Query Token 的最佳匹配
            # Result: (Batch, Q_Len)
            max_sim_values, _ = torch.max(sim_matrix, dim=1)
            
            # 2. Sum over Query Tokens (dim=1) -> 累加總分
            # Result: (Batch,)
            colbert_scores = torch.sum(max_sim_values, dim=1)
            
            scores.append(colbert_scores.cpu().numpy())
            
        return np.array(scores) # Shape: (Num_Queries, K_Cand)

    def retrieve_with_embeddings(self, q_output: Dict, valid_queries: List[str], top_k: int = 10, candidate_top_k: int = 50) -> List[Dict[str, Any]]:
        """
        加速版檢索: 
        Dense 初篩 (Top-50) + Vectorized ColBERT 重排 (Top-10)
        """
        if self.kb_embeddings['dense_vecs'] is None or len(valid_queries) == 0: 
            return []

        # 確保 candidate_k 不越界
        num_docs = len(self.kb_data)
        k_cand = min(candidate_top_k, num_docs)

        # --- 1. 快速初篩 (Dense Only) ---
        q_dense = torch.tensor(q_output['dense_vecs']).to(self.device)
        
        # Dense 計算 (全量)
        dense_scores_all = torch.matmul(q_dense, self.kb_embeddings['dense_vecs'].T)
        
        # 選取候選集 (基於 Dense 的最大分數)
        max_dense_scores, _ = torch.max(dense_scores_all, dim=0) # (Num_Docs,)
        top_candidates = torch.topk(max_dense_scores, k=k_cand)
        candidate_indices = top_candidates.indices # Tensor on GPU

        # --- 2. 準備候選集數據 ---
        # 索引轉回 CPU numpy 以便切片 list (sparse weights)
        cand_indices_np = candidate_indices.cpu().numpy()
        
        # 切片 Dense 分數 (避免重算)
        # dense_scores_all: (Num_Q, Num_Docs) -> (Num_Q, K_Cand)
        candidate_dense_scores = dense_scores_all[:, candidate_indices].cpu().numpy()
        
        # 切片 Sparse 數據
        candidate_lexical_weights = [self.kb_embeddings['lexical_weights'][i] for i in cand_indices_np]

        # --- 3. 精細計算 (Rerank) ---
        
        # B. Sparse (只算候選集)
        sparse_scores = np.array(self.model.compute_lexical_matching_score(
            q_output['lexical_weights'], 
            candidate_lexical_weights
        )) # Shape: (Num_Q, K_Cand)

        # C. ColBERT (只算候選集 - FP32 優化版)
        # 調用新的 fast 方法，傳入 Tensor 索引
        colbert_scores = self.calculate_colbert_score_fast(
            q_output['colbert_vecs'],
            candidate_indices # 傳入 GPU Tensor 索引
        ) # Shape: (Num_Q, K_Cand)
        
        # --- 4. 加權融合 ---
        # 保持你的高精度權重
        weights = {"dense": 1.0, "sparse": 0.4, "colbert": 0.9}
        
        hybrid_scores = (
            candidate_dense_scores * weights["dense"] + 
            sparse_scores * weights["sparse"] + 
            colbert_scores * weights["colbert"]
        )

        # --- 5. 聚合與輸出 ---
        # Max-Pooling over Queries
        final_doc_scores = np.max(hybrid_scores, axis=0) # (K_Cand,)
        best_query_indices = np.argmax(hybrid_scores, axis=0) # (K_Cand,)

        # 候選集內部排序
        sorted_indices_in_candidates = final_doc_scores.argsort()[::-1][:top_k]
        
        results = []
        for idx_in_cand in sorted_indices_in_candidates:
            # 找回原始 KB 中的索引
            original_kb_idx = cand_indices_np[idx_in_cand]
            best_q_idx = best_query_indices[idx_in_cand]
            
            results.append({
                "rule": self.kb_data[original_kb_idx],
                "score": float(final_doc_scores[idx_in_cand]),
                "matched_query": valid_queries[best_q_idx]
            })
            
        return results

    # 兼容舊接口
    def retrieve(self, queries: Union[str, List[str]], top_k: int = 10) -> List[Dict[str, Any]]:
        if isinstance(queries, str): queries = [queries]
        valid_queries = [q for q in queries if q and len(q.strip()) > 0]
        if not valid_queries: return []
        # 確保這裡返回 colbert_vecs
        q_output = self.model.encode(
            valid_queries, batch_size=1, max_length=8192,
            return_dense=True, return_sparse=True, return_colbert_vecs=True
        )
        return self.retrieve_with_embeddings(q_output, valid_queries, top_k)


def build_knowledge_text(knowledge_list):
    knowledge_blocks = []
    for i, item in enumerate(knowledge_list, start=1):
        rule = item["rule"]
        trigger = rule.get("trigger_condition", "").strip()
        statement = rule.get("principle_statement", "").strip()
        expected_decision_effect = rule.get("expected_decision_effect", "").strip()
        adaptive_weighting_guideline = rule.get("adaptive_weighting_guideline", "").strip()

        block = f"knowledge {i}:\ntrigger: {trigger}\nstatement: {statement}\nexpected_decision_effect: {expected_decision_effect}\nadaptive_weighting_guideline: {adaptive_weighting_guideline}"
        knowledge_blocks.append(block)

    return "\n\n".join(knowledge_blocks)

# bge !!!!
# ==========================================
# 2. 初始化与加载知识库
# ==========================================

with open(knowledge_save_path, "r", encoding="utf-8") as f:
    data = json.load(f)
knowledge = data["extracted_knowledge"]

retriever = BgeRetriever(model_name, device)
retriever.create_kb_index(knowledge)

# bge
# ==========================================
# 3. 优化的推理流程 (Map - Batch - Reduce)
# ==========================================

problems = []
answer = []
true_labels = []

# --- 容器初始化 ---
all_queries_flat = []      # 扁平化存储所有待检索的 queries
processed_samples = []     # 存储预处理好的样本对象 (Context Object)
current_query_idx = 0

print("Step 1/3: 预处理推理样本 (Pre-processing)...")

for index, row in tqdm(mol_info.iterrows(), total=len(mol_info), desc="Collection"):
    smiles = row["SMILES"]
    
    # 1. 基础子结构计算 (耗时 CPU 操作，先做完筛选)
    contributions, sub_masks = get_substructure_contributions(smiles)
    if sub_masks is None: continue # 跳过无效样本

    valid_sub_smiles, valid_contributions, valid_indices = get_subsmiles_by_mask(
        smiles, sub_masks, contributions
    )
    if valid_contributions is not None:
        valid_contributions = [f"{x:.2g}" for x in valid_contributions]
    else:
        valid_contributions = [] 
        if valid_sub_smiles is None: valid_sub_smiles = []

    # 2. 准备查询文本 (此处修改：使用 row['queries'])
    raw_queries = row.get("queries", [])
    
    # 处理不同格式：可能是列表，可能是字符串，也可能是 None
    current_queries_list = []
    if isinstance(raw_queries, list):
        current_queries_list = [q for q in raw_queries if q and isinstance(q, str) and len(q.strip()) > 0]
    elif isinstance(raw_queries, str) and len(raw_queries.strip()) > 0:
        current_queries_list = [raw_queries]
    
    # 3. 记录 Query 范围
    q_count = len(current_queries_list)
    query_range = (current_query_idx, current_query_idx + q_count)
    if q_count > 0:
        all_queries_flat.extend(current_queries_list)
        current_query_idx += q_count

    # 4. 获取 Label 和 Property
    # 注意：这里假设 mol_info 和 smiles_list 是一致的，或者直接用 row 里的
    # 你的原代码里又去 smiles_list 查了一遍，这里保持原逻辑
    property_val = smiles_list.loc[smiles_list["SMILES"] == smiles, "Description"]
    if not property_val.empty: property_val = property_val.iloc[0]
    else: property_val = "N/A"

    label_val = smiles_list.loc[smiles_list["SMILES"] == smiles, "label"]
    if not label_val.empty: label_val = label_val.iloc[0]
    else: label_val = -1

    # 5. 打包所有信息 (确保对齐)
    processed_samples.append({
        "smiles": smiles,
        "smiles_desc": row.get("smiles_description", ""),
        "graph_desc": row.get("graph_description", ""),
        "space_desc": row.get("space_description", ""),
        "property": property_val,
        "label": label_val,
        "valid_sub_smiles": valid_sub_smiles,
        "valid_contributions": valid_contributions,
        "query_range": query_range,        # 关键：携带索引范围
        "queries_text": current_queries_list # 携带原始查询文本
    })

print(f"预处理完成。有效样本数: {len(processed_samples)}, 待编码 Queries: {len(all_queries_flat)}")


print("Step 2/3: 批量编码所有 Queries (Batch Encoding)...")
if len(all_queries_flat) > 0:
    all_embeddings_output = retriever.model.encode(
        all_queries_flat, 
        batch_size=32, # 根据显存调整
        max_length=8192,
        return_dense=True, 
        return_sparse=True,
        return_colbert_vecs=True
    )
    print("编码完成。")
else:
    all_embeddings_output = None


print("Step 3/3: 生成 Prompt (Inference Generation)...")
from prompts.tox21.infer import construct_input_prompt

instruction = """
[TASK: TOX21_ENDPOINT_EVALUATION]
You are a medicinal chemistry / toxicology expert analyzing whether a given molecule is active for the TOX21 endpoint: {TASK_NAME}.

Integrate global physicochemical properties, substructure contributions, and masking-derived quantitative contributions, and apply relevant mechanistic/toxicological SAR rules.
"""
# 直接遍历预处理好的列表
for sample in tqdm(processed_samples, desc="Generating"):
    
    # 1. 快速检索
    q_start, q_end = sample['query_range']
    
    if all_embeddings_output and q_end > q_start:
        # 严格切片
        current_q_output = {
            'dense_vecs': all_embeddings_output['dense_vecs'][q_start:q_end],
            'lexical_weights': all_embeddings_output['lexical_weights'][q_start:q_end],
            'colbert_vecs': all_embeddings_output['colbert_vecs'][q_start:q_end]
        }
        result = retriever.retrieve_with_embeddings(
            current_q_output, 
            sample['queries_text'], 
            top_k=10
        )
    else:
        result = []

    # 2. 组建知识文本
    knowledge_text = build_knowledge_text(result)

    # 3. 组装 Prompt
    input_text = f"""
## KNOWLEDGE BASE
{knowledge_text}
----
## INPUT FIELDS
SMILES: {sample['smiles']}
SMILES_DESCRIPTION:
{sample['smiles_desc']}
GRAPH_DESCRIPTION:
{sample['graph_desc']}
SPACE_INFORMATION:
{sample['space_desc']}
PROPERTY_DESCRIPTION:
{sample['property']}
VALID_SUB_SMILES: {sample['valid_sub_smiles']}          # A list of substructures related to the TOX21 endpoint: {TASK_NAME}.
VALID_CONTRIBUTIONS: {sample['valid_contributions']}    # Numerical contribution values aligned with VALID_SUB_SMILES.
"""
    model_input = instruction + "\n" + input_text
    
    problems.append(model_input)
    lbl = sample['label']
    answer.append("yes" if lbl == 1 else "no")
    true_labels.append(int(lbl))

print(f"全部完成，生成 {len(problems)} 条推理数据。")

# ================= 执行预测与计算 =================

# 占用现存！！！！！
import threading
import time
# 定义一个全局停止标志
stop_gpu_heartbeat = False
def gpu_keep_alive(device_id=0):
    print(f"启动 GPU:{device_id} 保活线程 (高强度版)...")
    target_device = torch.device(f"cuda:{device_id}")
    
    while not stop_gpu_heartbeat:
        try:
            if torch.cuda.is_available():
                # 1. 稍微加大一点矩阵尺寸 (2000x2000 约占 16MB 显存，非常安全)
                # 注意：我们在循环外创建，避免反复申请显存导致碎片
                x = torch.randn(2000, 2000, device=target_device)
                
                # 2. 连续计算一小段时间
                # 做 100 次乘法，足以让 GPU 忙碌几百毫秒，从而被 nvidia-smi 捕捉到
                for _ in range(100):
                    y = torch.matmul(x, x)
                
                # 计算完成，释放引用
                del x, y
                
                # 打印一下，让你在终端能确认它确实跑了
                print(f"GPU:{device_id} 心跳包已发送 (Active)") 
        except Exception as e:
            print(f"GPU:{device_id} 保活异常: {e}")
        
        # 休眠 30-60 秒
        time.sleep(120)
    
    print(f"GPU:{device_id} 保活线程停止。")

# ================= 使用方法 =================

# 假设你的代码最开始设置了 os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# 那么这里通常填 0 即可（因为对程序来说只有一张卡，就是 0 号）
# 如果你没设置环境变量，想指定物理卡号，就填对应的数字
target_gpu_index = 0

# 注意 args 必须是一个元组，所以如果只有一个参数，后面要加逗号 (target_gpu_index,)
t = threading.Thread(target=gpu_keep_alive, args=(target_gpu_index,), daemon=True)
t.start()

print(f"开始 Self-Consistency 推理 (Samples={N_SAMPLES})...")
batch_responses = call_openai_batch_api_sc(problems, N_SAMPLES, SC_TEMPERATURE)

y_scores = []  # 预测分数 (Yes 的概率)
y_true = []    # 对应的真实标签

def calculate_knowledge_trigger_rate(inference_outputs):
    """
    计算 LLM 推理输出中行为规则知识的触发率。
    (遇到 None 值直接跳过，不计入总样本数)
    
    Args:
        inference_outputs (list): 包含 LLM 推理文本的列表。
        
    Returns:
        dict: 包含触发率、触发数量、有效样本数的字典。
    """
    if not inference_outputs:
        print("Input list is empty.")
        return {"trigger_rate": 0.0, "triggered_count": 0, "valid_samples": 0}
    
    triggered_count = 0
    valid_samples = 0  # 用于记录非 None 的有效样本数
    
    # 定义关键词
    section_header = "**Knowledge Evaluation**"
    negative_marker = "No retrieved rules were triggered"
    
    for text in inference_outputs:
        # --- 核心修改：遇到 None 直接跳过 loop，不计数 ---
        if text is None:
            continue
            
        # 如果不是 None，但在某些情况下可能是非字符串类型，建议转为 str 或跳过
        if not isinstance(text, str):
            continue

        

        # 1. 检索是否存在 **Knowledge Evaluation** 字段
        if section_header in text:
            # 获取该字段之后的内容
            content_after_header = text.split(section_header, 1)[1]
            # 代码走到这里，说明是有效样本，分母 +1
            valid_samples += 1
            
            # 2. 在其后面找，是否存在 No retrieved knowledge rules
            if negative_marker in content_after_header:
                # 如果存在该负面标记，代表没有触发
                continue
            else:
                # 存在 Header 且没有负面标记，标记为触发
                triggered_count += 1
        else:
            # 连 Knowledge Evaluation 都没有，视为未触发
            continue
            
    # 计算比率，注意防止分母为 0
    if valid_samples > 0:
        trigger_rate = triggered_count / valid_samples
    else:
        trigger_rate = 0.0
    
    print(f"Raw Input Length: {len(inference_outputs)}")
    print(f"Valid Samples (Excluding None): {valid_samples}")
    print(f"Triggered Count: {triggered_count}")
    print(f"Trigger Rate: {trigger_rate:.2%}")
    
    return {
        "trigger_rate": trigger_rate,
        "triggered_count": triggered_count,
        "valid_samples": valid_samples
    }

print("解析结果并计算指标...")
cot_outputs = []
for i, choices in enumerate(batch_responses):
    if choices is None:
        continue
        
    yes_votes = 0
    total_valid = 0
    
    # 遍历该分子的 N 条推理路径
    for choice in choices:
        # 获取回复内容 (兼容 message.content)
        content = choice.message.content if hasattr(choice, 'message') else ""
        cot_outputs.append(choice.message.reasoning_content)
        if not content: 
            continue
            
        # 解析 <answer> 标签
        pred = parse_xml_answer(content)
        yes_votes += pred
        total_valid += 1
    
    if total_valid > 0:
        # 计算一致性分数 (Consistency Score) = P(Yes)
        score = yes_votes / total_valid
        y_scores.append(score)
        y_true.append(true_labels[i])
    else:
        print(f"[Warning] Index {i}: 无有效回复")
    
print("Rule trigger count : ")
calculate_knowledge_trigger_rate(cot_outputs)

# ================= 指标输出 =================
if len(y_scores) > 0:
    # 1. 计算 AUC (基于软分数)
    auc = roc_auc_score(y_true, y_scores)
    
    # 2. 计算准确率 (阈值 0.5)
    y_pred_binary = [1 if s >= 0.5 else 0 for s in y_scores]
    acc = accuracy_score(y_true, y_pred_binary)
    
    print("\n" + "="*30)
    print(f"EVALUATION REPORT (Self-Consistency N={N_SAMPLES})")
    print("="*30)
    print(f"Total Evaluated: {len(y_scores)}")
    print(f"AUC Score:       {auc:.4f}")
    print(f"Accuracy:        {acc:.4f}")
    print("="*30)
    
    # 可选：打印几个样本看看
    print("\nSample Predictions:")
    for k in range(min(5, len(y_scores))):
        print(f"Label: {y_true[k]} | SC Score: {y_scores[k]:.2f} | Pred: {y_pred_binary[k]}")
else:
    print("[Error] 没有生成任何有效预测结果。")