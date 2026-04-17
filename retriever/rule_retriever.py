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