from FlagEmbedding import BGEM3FlagModel
from typing import List, Dict, Any, Union
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] 
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

# bge模型
class BgeRuleRetriever:
    """
    BGE-M3 Rule-to-Rule 检索器
    
    特点：
    1. 使用 BGE-M3 的 Dense + Sparse + ColBERT 混合检索，精度远高于单纯的 BERT embedding。
    2. 保留了显存优化逻辑 (Mini-Batch Indexing)。
    3. 专用于输入一个'规则'，检索库中相似的'规则'。
    """
    def __init__(self, model_name: str = 'BAAI/bge-m3', device: str = None):
        # 1. 自动设备选择逻辑
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.use_fp16 = (self.device != 'cpu')
            
        print(f"检索器: 正在加载 BGE-M3 模型 ({model_name}) 到 {self.device} (FP16={self.use_fp16})...")
        
        # 加载 BGE-M3 模型
        self.model = BGEM3FlagModel(model_name, use_fp16=self.use_fp16, device=self.device)
        
        # 索引数据存储结构
        self.kb_embeddings = {
            'dense_vecs': None,      # numpy array
            'lexical_weights': [],   # list of dicts (sparse)
            'colbert_vecs': []       # list of numpy arrays (variable length)
        }
        self.kb_data = []            # 原始规则数据列表
        
        print("检索器: 初始化完成。")

    def _get_rule_text(self, rule: Dict[str, Any]) -> str:
        """
        辅助函数：决定如何将规则字典转换为文本。
        
        策略：
        对于 Rule-to-Rule 检索，Trigger 和 Principle 都很重要。
        如果是 'Trigger' 相似但 'Principle' 不同，可能意味着冲突或变体。
        因此这里我们保留两者的语义。
        """
        trigger = rule.get('trigger_condition', '')
        # 格式化文本，BGE 对长文本支持较好，可以放心拼接
        return f"Trigger: {trigger}"

    def create_kb_index(self, knowledge_base: List[Dict[str, Any]], batch_size: int = 32):
        """
        (简化版) 为知识库创建索引。
        利用 BGE 内部的 batch_size 参数自动管理显存。
        """
        print(f"检索器: 正在为 {len(knowledge_base)} 条规则创建 BGE 索引 (Internal Batch Size: {batch_size})...")
        
        if not knowledge_base:
            print("检索器: 知识库为空。")
            return

        self.kb_data = knowledge_base
        
        # 1. 准备所有文本
        rule_texts = [self._get_rule_text(rule) for rule in knowledge_base]
        
        # 2. 直接调用 encode，传入 batch_size
        # BGE 内部会自动分批计算，防止 GPU OOM
        output = self.model.encode(
            rule_texts, 
            batch_size=batch_size, 
            max_length=8192,
            return_dense=True, 
            return_sparse=True,
            return_colbert_vecs=True 
        )
        
        # 3. 直接保存结果
        self.kb_embeddings['dense_vecs'] = output['dense_vecs']
        self.kb_embeddings['lexical_weights'] = output['lexical_weights']
        self.kb_embeddings['colbert_vecs'] = output['colbert_vecs']
            
        print(f"检索器: 索引创建完毕。Dense Shape: {self.kb_embeddings['dense_vecs'].shape}")

    def calculate_colbert_score(self, q_vecs_list, d_vecs_list):
        """
        计算 ColBERT (Multi-Vector) 分数。
        这部分逻辑直接沿用，用于处理细粒度交互。
        """
        scores = []
        # 这里 q_vecs_list 通常只有一个 (因为我们一次查一个规则)，但为了兼容性保留循环
        for q_vec in q_vecs_list:
            q_vec = torch.tensor(q_vec).to(self.model.device) if not isinstance(q_vec, torch.Tensor) else q_vec
            doc_scores = []
            for d_vec in d_vecs_list:
                d_vec = torch.tensor(d_vec).to(self.model.device) if not isinstance(d_vec, torch.Tensor) else d_vec
                # ColBERT 核心：MaxSim 操作
                sim_matrix = torch.matmul(q_vec, d_vec.T)
                max_sim_values, _ = torch.max(sim_matrix, dim=1)
                colbert_score = torch.sum(max_sim_values).item()
                doc_scores.append(colbert_score)
            scores.append(doc_scores)
        return np.array(scores)

    def retrieve_similar_rules(self, new_rule: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        执行 Rule-to-Rule 检索 (混合检索版)。
        """
        if self.kb_embeddings['dense_vecs'] is None or not self.kb_data:
            return []

        # 1. 准备新规则的查询文本
        query_text = self._get_rule_text(new_rule)
        
        # 2. 编码 Query (单条)
        q_output = self.model.encode(
            [query_text], 
            batch_size=1, 
            max_length=8192,
            return_dense=True, 
            return_sparse=True,
            return_colbert_vecs=True
        )

        # 3. 计算三路分数
        # A. Dense Score (矩阵乘法)
        # shape: (1, 1024) @ (N, 1024).T -> (1, N)
        dense_scores = q_output['dense_vecs'] @ self.kb_embeddings['dense_vecs'].T
        
        # B. Sparse Score (Lexical matching)
        sparse_scores = np.array(self.model.compute_lexical_matching_score(
            q_output['lexical_weights'], 
            self.kb_embeddings['lexical_weights']
        ))

        # C. ColBERT Score (Multi-vector interaction)
        colbert_scores = self.calculate_colbert_score(
            q_output['colbert_vecs'],
            self.kb_embeddings['colbert_vecs']
        )
        
        # 4. 加权融合 (Weighted Sum)
        # 这里的权重参考了通常 BGE 推荐值，你可以根据 '规则' 的特性微调
        # 如果你发现关键词完全一样的规则排不到前面，增加 sparse 权重
        weights = {"dense": 1.0, "sparse": 0.4, "colbert": 0.8}
        
        hybrid_scores = (
            dense_scores * weights["dense"] + 
            sparse_scores * weights["sparse"] + 
            colbert_scores * weights["colbert"]
        )

        # hybrid_scores 形状是 (1, N)，我们取第一行
        final_scores = hybrid_scores[0]

        # 5. 排序与获取 Top-K
        k = min(top_k, len(final_scores))
        if k == 0:
            return []
            
        top_indices = final_scores.argsort()[::-1][:k]

        # 6. 构造返回结果
        results = []
        for idx in top_indices:
            results.append({
                "rule": self.kb_data[idx],
                "score": float(final_scores[idx]),
                # 调试用：也可以把各分项分数返回看看
                # "debug_scores": {
                #     "dense": float(dense_scores[0][idx]),
                #     "sparse": float(sparse_scores[0][idx]),
                #     "colbert": float(colbert_scores[0][idx])
                # }
            })
            
        return results

class BgeRetriever:
    def __init__(self, model_name: str = 'BAAI/bge-m3', device: str = None):
        # 自动设备选择
        if device == 'cpu':
            self.use_fp16 = False
            self.device = 'cpu'
        else:
            self.use_fp16 = True
            self.device = device 
            
        print(f"Retriever: Loading BGE-M3 on {self.device if self.device else 'auto'}...")
        self.model = BGEM3FlagModel(model_name, use_fp16=self.use_fp16, device=self.device)
        
        self.kb_embeddings = {
            'dense_vecs': None,
            'lexical_weights': None,
            'colbert_vecs': None 
        }
        self.kb_data = []         

    def create_kb_index(self, knowledge_base: List[Dict[str, Any]]):
        print(f"Creating Index for {len(knowledge_base)} rules (Trigger Only)...")
        if not knowledge_base: return

        self.kb_data = knowledge_base
        rule_texts = [f"Trigger: {r['trigger_condition']}" for r in knowledge_base]

        # 批量编码知识库
        output = self.model.encode(
            rule_texts, 
            batch_size=32, 
            max_length=8192,
            return_dense=True, 
            return_sparse=True,
            return_colbert_vecs=True 
        )
        
        # 确保 Dense 向量在 GPU 上，方便快速矩阵乘法
        if output['dense_vecs'] is not None:
            self.kb_embeddings['dense_vecs'] = torch.tensor(output['dense_vecs']).to(self.device)
        
        self.kb_embeddings['lexical_weights'] = output['lexical_weights']
        self.kb_embeddings['colbert_vecs'] = output['colbert_vecs']
        print("Full Index created.")

    def calculate_colbert_score(self, q_vecs_list, d_vecs_list):
        # 优化：显式将 tensor 移到 GPU 避免反复移动
        scores = []
        for q_vec in q_vecs_list:
            # 确保 q_vec 是 tensor 并在 GPU
            if not isinstance(q_vec, torch.Tensor):
                q_vec = torch.tensor(q_vec)
            q_vec = q_vec.to(self.device)
            
            doc_scores = []
            for d_vec in d_vecs_list:
                if not isinstance(d_vec, torch.Tensor):
                    d_vec = torch.tensor(d_vec)
                d_vec = d_vec.to(self.device)
                
                # ColBERT Interaction: MaxSim
                # q_vec: (num_q_tokens, dim)
                # d_vec: (num_d_tokens, dim)
                sim_matrix = torch.matmul(q_vec, d_vec.T) # (num_q, num_d)
                max_sim_values, _ = torch.max(sim_matrix, dim=1)
                colbert_score = torch.sum(max_sim_values).item()
                doc_scores.append(colbert_score)
            scores.append(doc_scores)
        return np.array(scores)

    def retrieve_with_embeddings(self, q_output: Dict, valid_queries: List[str], top_k: int = 10, candidate_top_k: int = 50) -> List[Dict[str, Any]]:
        """
        加速版检索: 
        1. 使用 Dense 向量快速初筛出 candidate_top_k 个候选项
        2. 仅对候选项计算 ColBERT 和 Sparse 分数
        """
        if self.kb_embeddings['dense_vecs'] is None or len(valid_queries) == 0: 
            return []

        # --- 1. 快速初筛 (Dense Only) ---
        # 转换 Query Dense 为 Tensor
        q_dense = torch.tensor(q_output['dense_vecs']).to(self.device)
        
        # 矩阵乘法计算所有 Query 对 所有 Doc 的 Dense 分数
        # Shape: (num_queries, num_docs)
        dense_scores_all = torch.matmul(q_dense, self.kb_embeddings['dense_vecs'].T)
        
        # 获取候选集：我们取所有 Query 分数的最大值作为该文档的得分，以此排序
        # Shape: (num_docs,)
        max_dense_scores, _ = torch.max(dense_scores_all, dim=0)
        
        # 选出 Top-N 的索引 (Candidate Generation)
        # 如果知识库很小 (< candidate_top_k)，则全量计算
        k = min(candidate_top_k, len(self.kb_data))
        top_candidates = torch.topk(max_dense_scores, k=k)
        candidate_indices = top_candidates.indices.cpu().numpy() # 获取索引

        # --- 2. 准备候选集数据 ---
        # 只取出需要计算的 ColBERT 和 Sparse 数据
        candidate_dense_scores = dense_scores_all[:, candidate_indices].cpu().numpy() # (num_queries, k)
        
        candidate_lexical_weights = [self.kb_embeddings['lexical_weights'][i] for i in candidate_indices]
        candidate_colbert_vecs = [self.kb_embeddings['colbert_vecs'][i] for i in candidate_indices]

        # --- 3. 精细计算 (Rerank) ---
        # B. Sparse (只算候选集)
        sparse_scores = np.array(self.model.compute_lexical_matching_score(
            q_output['lexical_weights'], 
            candidate_lexical_weights
        )) # Shape: (num_queries, k)

        # C. ColBERT (只算候选集)
        colbert_scores = self.calculate_colbert_score(
            q_output['colbert_vecs'],
            candidate_colbert_vecs
        ) # Shape: (num_queries, k)
        
        # --- 4. 加权融合 ---
        weights = {"dense": 1.0, "sparse": 0.4, "colbert": 0.9}
        
        hybrid_scores = (
            candidate_dense_scores * weights["dense"] + 
            sparse_scores * weights["sparse"] + 
            colbert_scores * weights["colbert"]
        )

        # --- 5. 聚合与输出 ---
        # 针对这 k 个候选者进行 Max-Pooling
        final_doc_scores = np.max(hybrid_scores, axis=0) # (k,)
        best_query_indices = np.argmax(hybrid_scores, axis=0) # (k,)

        # 在候选集中再次排序取 Top-K
        # 注意：这里是对 "候选集" 的相对排序
        sorted_indices_in_candidates = final_doc_scores.argsort()[::-1][:top_k]
        
        results = []
        for idx_in_cand in sorted_indices_in_candidates:
            # 找回原始 KB 中的索引
            original_kb_idx = candidate_indices[idx_in_cand]
            best_q_idx = best_query_indices[idx_in_cand]
            
            results.append({
                "rule": self.kb_data[original_kb_idx],
                "score": float(final_doc_scores[idx_in_cand]),
                "matched_query": valid_queries[best_q_idx]
            })
            
        return results

    # 兼容旧接口
    def retrieve(self, queries: Union[str, List[str]], top_k: int = 10) -> List[Dict[str, Any]]:
        if isinstance(queries, str): queries = [queries]
        valid_queries = [q for q in queries if q and len(q.strip()) > 0]
        if not valid_queries: return []
        q_output = self.model.encode(
            valid_queries, batch_size=1, max_length=8192,
            return_dense=True, return_sparse=True, return_colbert_vecs=True
        )
        return self.retrieve_with_embeddings(q_output, valid_queries, top_k)
