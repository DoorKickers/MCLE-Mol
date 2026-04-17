from FlagEmbedding import BGEM3FlagModel
from typing import List, Dict, Any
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

# (新) 专用于规则检索的类 (完全符合您的需求)
class RuleRetriever:
    """
    (参考您的 SingleStageRetriever 设计)
    用于 Rule-to-Rule 检索。
    """
    def __init__(self, model_name, device):
        self.device = device
        print(f"检索器: 正在加载模型 {model_name} 到 {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # 索引现在分为两部分 (完全遵循您的 SingleStageRetriever 设计)
        self.kb_embeddings = None # 存储 (N, 768) 的嵌入矩阵
        self.kb_data = []         # 存储 (N) 条原始规则数据 (列表)
        
        print("检索器: 初始化完成。")

    def _get_rule_text(self, rule: Dict[str, Any]) -> str:
        """
        (根据您的要求) 辅助函数：从规则中提取用于嵌入的文本。
        """
        # 仅使用 trigger_condition 和 principle_statement
        trigger = rule.get('trigger_condition', '')
        principle = rule.get('principle_statement', '')
        return f"Trigger: {trigger} Principle: {principle}"

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        辅助函数：对一批文本进行编码。
        """
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, 
            max_length=512, return_tensors='pt'
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        embeddings = mean_pooling(outputs, inputs['attention_mask'])
        return embeddings.cpu().numpy()

    def create_kb_index(self, knowledge_base: List[Dict[str, Any]]):
        """
        (参考您的代码) 为知识库（列表形式）创建索引。
        """
        print(f"检索器: 正在为 {len(knowledge_base)} 条规则创建索引...")
        
        if not knowledge_base:
            self.kb_embeddings = None
            self.kb_data = []
            print("检索器: 知识库为空。")
            return

        # 1. 准备所有要嵌入的文本
        rule_texts = [self._get_rule_text(rule) for rule in knowledge_base]
        
        # 2. 批量计算嵌入
        embeddings = self._embed_texts(rule_texts)
        
        # 3. 存储索引
        self.kb_embeddings = embeddings
        self.kb_data = knowledge_base # 按相同顺序存储原始数据
            
        print("检索器: 知识库索引创建完毕。")

    def retrieve_similar_rules(self, new_rule: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        (修改) 执行 Rule-to-Rule 检索。
        返回 Top-K 个 *完整的规则字典* 列表。
        """
        
        # 1. 准备新规则的查询
        query_text = self._get_rule_text(new_rule)
        query_embedding = self._embed_texts([query_text]) # (1, 768)

        # 2. 检索与排序
        if self.kb_embeddings is None or not self.kb_data:
            return []
            
        # 2.1 计算余弦相似度
        scores = cosine_similarity(query_embedding, self.kb_embeddings)[0] # (N,)
        
        # 2.2 排序和获取 Top-K
        k = min(top_k, len(scores))
        if k == 0:
            return []
            
        top_k_indices = scores.argsort()[::-1][:k]

        # 2.3 准备返回结果 (返回完整的规则字典，如您所愿)
        results = []
        for idx in top_k_indices:
            results.append({
                "rule": self.kb_data[idx], # <-- 完整的规则字典
                "score": float(scores[idx])      # 相似度分数
            })
            
        return results