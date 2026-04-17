# 引入知识库，推理所有样本，并存储他们的结果
import os

# 必须写在 import torch 或其他任何库之前！
# 这样程序就彻底“看不见”其他显卡了，它会觉得你只有一张卡（编号永远是 0）
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import pandas as pd
import numpy as np
from tqdm import tqdm
from rdkit import Chem
import concurrent.futures
from typing import List
from openai import OpenAI
import os
import json
from langchain_openai import ChatOpenAI# 用于创建一个LLM大模型对象, .1版本langchain的调用方法
from langchain.schema import HumanMessage, SystemMessage, AIMessage# 用于区别是user发的消息
from langchain.prompts import PromptTemplate
import json
from rdkit import Chem
from scipy.stats import chi2_contingency
import pandas as pd
import time
import random
import string
import re

import torch
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any, Union
from FlagEmbedding import BGEM3FlagModel

MODEL_NAME = "multi_task_with_fact_with_know_qwen3_8b_epoch8_v2"
BATCH_SIZE = 32

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--data_des_path", type=str, required=True)
parser.add_argument("--sub_path", type=str, required=True)
parser.add_argument("--mask_path", type=str, required=True)
parser.add_argument("--mol_info_path", type=str, required=True)
parser.add_argument("--knowledge_path", type=str, required=True)
parser.add_argument("--output", type=str)
parser.add_argument("--task", type=str)

args = parser.parse_args()

# 加载数据
train_datas = pd.read_csv(args.data_des_path)
sub = pd.read_csv(args.sub_path)
mask = np.load(args.mask_path, allow_pickle=True)
mol_info = pd.read_json(args.mol_info_path)
knowledge_save_path = args.knowledge_path
output_filename = args.output
TASK_NAME = args.task


with open(knowledge_save_path, "r", encoding="utf-8") as f:
    data = json.load(f)
knowledge = data["extracted_knowledge"]
model_name = ""
device = torch.device("cuda:0")



# 初始化OpenAI客户端
client = OpenAI(
    base_url="http://0.0.0.0:23334/v1",
    api_key="dummy-key"  # vLLM不需要真实的API key
)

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

def extract_answer(text: str):
    """
    从 LLM 回复中提取 <answer>yes/no</answer> 内容。
    若未找到则返回 None。
    """
    match = re.search(r"<answer>\s*(yes|no)\s*</answer>", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None

def call_openai_batch_api(problems: List[str], temperature: float) -> List[str]:
    """
    优化后的批量调用函数
    :param max_workers: 并发线程数，建议设置为 vLLM max_num_seqs 的 1.2 倍左右，例如 256
    """
    if not problems:
        return []

    # 预先创建一个结果列表，用 None 占位，保证返回结果的顺序与输入 problems 一致
    results = [None] * len(problems)

    def single_request(index: int, problem: str) -> tuple:
        """
        发送单个请求，返回 (index, response_content)
        """
        prompt = "You are a helpful assistant."
        try:
            # 你的自定义逻辑
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"{problem}"}
                ],
                temperature=temperature,
                max_tokens=7540,
                top_p=1,
                timeout=300, # 适当增加超时时间
                extra_body={
                    "stop_token_ids": [151644, 151645, 151643],
                    # 如果你的模型支持 thinking，保留这个；如果不支持，去掉以防报错
                    "chat_template_kwargs": {"enable_thinking": True}, 
                },
            )
            return index, response.choices[0].message
        except Exception as e:
            # 简单的错误打印，实际生产中可以写入日志文件
            # print(f"API Error at index {index}: {str(e)}")
            return index, None

    # 使用 ThreadPoolExecutor 进行并发
    with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as executor:
        # 提交所有任务，携带 index 以便后续还原顺序
        # 注意：这里我们提交的是 (index, problem)
        future_to_index = {
            executor.submit(single_request, i, p): i 
            for i, p in enumerate(problems)
        }

        # 使用 tqdm 显示进度条，total 为问题总数
        # as_completed 会在任务完成时立即 yield，让进度条动起来
        for future in tqdm(concurrent.futures.as_completed(future_to_index), total=len(problems), desc="推理进度"):
            idx, res = future.result()
            results[idx] = res

    # 过滤掉失败的请求（None），或者你可以选择保留 None 以便知道哪些失败了
    # return [r for r in results if r is not None] 
    return results

def call_openai_batch_api_bk(problems: List[str], temperature: float) -> List[str]:
    """使用OpenAI格式批量调用API"""
    if not problems:
        return []
    
    def single_request(problem: str) -> str:# problem: instruction + input
        prompt = "You are a helpful assistant."
        
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"{problem}"}
                ],
                temperature=temperature,
                max_tokens=8192,
                top_p=1,
                timeout=10000,
                extra_body={
                    "stop_token_ids": [151644, 151645, 151643],
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            )
            return response.choices[0].message
        except Exception as e:
            print(f"API调用失败: {str(e)}")
            return None
    
    # 使用线程池并发发送请求
    with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as executor:
        futures = [executor.submit(single_request, problem) for problem in problems]
        responses = []
        # 按照提交顺序收集结果，确保问题和答案对应
        for future in futures:
            res = future.result()
            if res is not None:
                responses.append(res)
    
    return responses


from prompts.tox21.infer import construct_input_prompt

# 批量推理
TOP_K_RETRIEVAL = 10

problems_to_infer = []
sample_metadata = []

retriever = BgeRetriever(model_name, device)
retriever.create_kb_index(knowledge)

# ==========================================
# 第一步：收集所有 Query (Map Phase)
# ==========================================
all_queries_flat = []      # 存储所有的查询文本
sample_query_ranges = []   # 存储每个样本对应的查询在 all_queries_flat 中的 [start, end) 索引

print("Step 1/3: 扫描样本并收集 Query...")
current_idx = 0



# 为了保证顺序对应，我们这里先完整遍历一遍
# 注意：这里我们只收集 Query，不做复杂的子结构计算，速度很快
temp_iter_data = [] # 暂存一下数据行，方便后续使用，避免第二次 iterrows 开销

for index, row in tqdm(train_datas.iterrows(), total=len(train_datas), desc="收集 Queries"):
    smiles = row["SMILES"]
    mol_row = mol_info.loc[mol_info["SMILES"] == smiles]
    
    queries = []
    if not mol_row.empty:
        # 假设 mol_row.iloc[0]["queries"] 是一个列表
        raw_queries = mol_row.iloc[0]["queries"]
        # 过滤空值
        if isinstance(raw_queries, list):
            queries = [q for q in raw_queries if q and isinstance(q, str) and len(q.strip()) > 0]
        elif isinstance(raw_queries, str):
            queries = [raw_queries]
            
    # 记录该样本的 query 数量和位置
    count = len(queries)
    sample_query_ranges.append((current_idx, current_idx + count))
    
    if count > 0:
        all_queries_flat.extend(queries)
        current_idx += count
    
    temp_iter_data.append((index, row))

print(f"共收集到 {len(all_queries_flat)} 条 Query，来自 {len(train_datas)} 个样本。")

# ==========================================
# 第二步：批量编码 (Batch Encode Phase) - 提速核心
# ==========================================
print("Step 2/3: 正在对所有 Query 进行批量编码 (BGE-M3)...")
if len(all_queries_flat) > 0:
    # 增大 batch_size，GPU 显存允许的话可以开到 64 或 128
    all_embeddings_output = retriever.model.encode(
        all_queries_flat, 
        batch_size=32, 
        max_length=8192,
        return_dense=True, 
        return_sparse=True,
        return_colbert_vecs=True
    )
    print("批量编码完成。")
else:
    all_embeddings_output = None
    print("没有收集到 Query，跳过编码。")

# ==========================================
# 第三步：样本组装与快速检索 (Reduce Phase)
# ==========================================
print("Step 3/3: 组装样本与计算相似度...")

# 使用 zip 同时遍历数据行和我们在第一步记录的 range
for (query_start, query_end), (index, row) in tqdm(zip(sample_query_ranges, temp_iter_data), total=len(temp_iter_data), desc="生成 Prompt"):
    
    smiles = row["SMILES"]
    property_desc = row["Description"]
    label = "yes" if row["label"] == 1 else "no"
    
    # 获取描述信息 (这里还是需要获取一次，或者你在第一步暂存起来也可以)
    mol_row = mol_info.loc[mol_info["SMILES"] == smiles]
    if not mol_row.empty:
        smiles_description = mol_row.iloc[0]["smiles_description"]
        graph_description = mol_row.iloc[0]["graph_description"]
        space_description = mol_row.iloc[0]["space_description"]
    else:
        smiles_description, graph_description, space_description = None, None, None
        continue # 如果没有基础信息，跳过
        
    # 计算子结构 (这部分是 CPU 计算，比较快，保留在循环内)
    contributions, sub_masks = get_substructure_contributions(smiles)
    if contributions is None: continue
    
    valid_sub_smiles, valid_contributions, valid_indices = get_subsmiles_by_mask(
        smiles, sub_masks, contributions
    )
    if valid_sub_smiles is None: valid_sub_smiles, valid_contributions = [], []
    if valid_contributions is not None:
        valid_contributions = [f"{x:.2g}" for x in valid_contributions]

    # --- (4. 快速检索知识) ---
    # 利用切片操作获取当前样本对应的 Embeddings
    if all_embeddings_output and query_end > query_start:
        # 切片提取
        current_q_output = {
            'dense_vecs': all_embeddings_output['dense_vecs'][query_start:query_end],
            'lexical_weights': all_embeddings_output['lexical_weights'][query_start:query_end],
            'colbert_vecs': all_embeddings_output['colbert_vecs'][query_start:query_end]
        }
        current_valid_queries = all_queries_flat[query_start:query_end]
        
        # 调用新写的快速检索方法 (只做矩阵乘法，不做 encode)
        result = retriever.retrieve_with_embeddings(
                    current_q_output, 
                    current_valid_queries, 
                    top_k=10, 
                    candidate_top_k=50 
                )
    else:
        result = []

    knowledge_text = build_knowledge_text(result)
        
    input_prompt = construct_input_prompt(
        smiles, smiles_description, graph_description, space_description, 
        property_desc, valid_sub_smiles, valid_contributions, knowledge_text
    )
    problems_to_infer.append(input_prompt)
    sample_metadata.append({
        "smiles": smiles, "label": label, "property_desc": property_desc,
        "smiles_description": smiles_description, "graph_description": graph_description,
        "space_description": space_description, "valid_sub_smiles": valid_sub_smiles,
        "valid_contributions": valid_contributions, "knowledge": knowledge_text
    }) 

print(f"准备完成，共 {len(problems_to_infer)} 个样本。开始批量推理...")

print(f"知识库路径！！！：{knowledge_save_path}")
print(f"存储推理结果路径！！！：{output_filename}")


all_inference_cots = call_openai_batch_api(problems=problems_to_infer, temperature=0)
print("批量推理完成。")

# 阶段 2: 处理所有推理结果并保存到JSON
print("阶段 2: 开始处理并保存所有推理结果...")
all_results = []
error_count = 0

if len(all_inference_cots) != len(sample_metadata):
    print(f"!! 严重错误: 推理结果数量 ({len(all_inference_cots)}) 与元数据数量 ({len(sample_metadata)}) 不匹配。")

# 使用tqdm显示处理进度
for i, cot_result in enumerate(tqdm(all_inference_cots, desc="处理并保存结果")):
    if cot_result is None:
        continue
    meta = sample_metadata[i]
    ground_truth_label = meta["label"]
    
    inference_label = None
    think_content = None
    is_correct = False

    try:
        # 1. 提取 Answer
        inference_label = extract_answer(cot_result.content)
        # 2. 提取 Think
        think_content = cot_result.reasoning_content
        
        # 3. 判断是否正确
        is_correct = (ground_truth_label == inference_label)
        if not is_correct:
            error_count += 1

    except Exception as e:
        print(f"处理样本 {meta['smiles']} 的推理结果时出错: {e}")
        inference_label = f"Error: {e}"
        think_content = cot_result.reasoning_content 
        is_correct = False 
        error_count += 1

    # 4. 构建要存储的字典
    #    创建一个副本，并移除不需要的键
    meta_to_save = meta.copy()
    meta_to_save.pop("valid_sub_smiles", None)  # 移除此字段，None 确保键不存在时不报错
    meta_to_save.pop("valid_contributions", None) # 移除此字段

    # **meta_to_save 会将清理后的字典解包
    result_entry = {
        **meta_to_save,
        "is_correct": is_correct,
        "think_output": think_content,
        "answer_output": inference_label
    }
    
    all_results.append(result_entry)

print(f"结果处理完成。共 {len(all_results)} 个样本，其中 {error_count} 个样本推理错误。")

# 5. 将所有结果保存到 JSON 文件
try:
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=4)
    print(f"全部 {len(all_results)} 条推理结果已成功保存到 {output_filename}")
except Exception as e:
    print(f"!! 严重错误: 保存JSON文件失败: {e}")

if error_count == 0:
    print("所有样本均推理正确，本轮迭代完成。")
else:
    print(f"本轮迭代完成，共 {error_count} 个错误。")