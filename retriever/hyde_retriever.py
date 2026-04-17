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

class HyDERetriever:
    """
    基于 HyDE (Hypothetical Document Embeddings) 的检索器。
    根据用户自定义的 Prompt 和 LLM API 进行适配。
    """


    def __init__(self, model_name: str, device: str):
        self.device = device
        
        print(f"Retriever: Loading embedding model {model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        self.kb_embeddings = None 
        self.kb_data = []         

    def embed_text(self, text: str):
        inputs = self.tokenizer(text, padding=True, truncation=True, max_length=512, return_tensors='pt').to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return mean_pooling(outputs, inputs['attention_mask']).cpu().numpy()

    # ==========================================================================
    # 2. 关键修改：索引 Trigger + Principle (全文索引)
    # ==========================================================================
    def create_kb_index(self, knowledge_base: List[Dict[str, Any]]):
        print(f"Creating Full-Text Index (Trigger + Principle) for {len(knowledge_base)} rules...")
        
        if not knowledge_base:
            return

        rule_texts = []
        for rule in knowledge_base:
            # [核心修改] 拼接 Trigger 和 Principle
            # 这样 Risk 视角的 "desolvation" 能命中 Principle 中的描述
            # Structural 视角的结构描述能命中 Trigger 中的描述
            combined_text = f"Trigger: {rule['trigger_condition']} Principle: {rule['principle_statement']}"
            rule_texts.append(combined_text)

        # 批量 Embedding
        batch_size = 32
        all_embeddings = []
        for i in range(0, len(rule_texts), batch_size):
            batch_texts = rule_texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch_texts, padding=True, truncation=True, 
                max_length=512, return_tensors='pt'
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            all_embeddings.append(mean_pooling(outputs, inputs['attention_mask']).cpu().numpy())

        self.kb_embeddings = np.vstack(all_embeddings)
        self.kb_data = knowledge_base 
        print("Full-Text Index created.")

    # ==========================================================================
    # 3. 检索逻辑：多视角交错检索 (Interleaved Retrieval)
    # ==========================================================================
    def retrieve(self, molecule_query: Dict[str, Any], top_k: int = 10) -> List[Dict[str, Any]]:
        # --- 2. 调用 LLM 生成假设 ---
        hypotheses_dict = {
            "Risk": molecule_query.get("risk_hypothesis", ""),
            "Rescue": molecule_query.get("rescue_hypothesis", ""),
            "Structural": molecule_query.get("structural_hypothesis", "")
        }

        # --- 3. 分别计算相似度 ---
        if self.kb_embeddings is None: return []
        
        perspective_scores = {} 
        for name, text in hypotheses_dict.items():
            q_emb = self.embed_text(text)
            scores = cosine_similarity(q_emb, self.kb_embeddings)[0] 
            perspective_scores[name] = scores

        # --- 4. 交错合并候选集 (Interleaved Selection) ---
        candidate_indices = set()
        
        # [修改点] 动态设置 selection_depth
        # 如果我们要返回 Top-10，那么我们从每个视角（Risk/Rescue/Structure）都至少取 Top-10。
        # 这样即使某个视角的整体分数偏低，它的最佳匹配也能进入池子。
        selection_depth = top_k 
        
        for name, scores in perspective_scores.items():
            top_indices = scores.argsort()[::-1][:selection_depth]
            candidate_indices.update(top_indices)
            
        unique_indices = list(candidate_indices)
        
        # --- 5. 最终打分 (Max-Scoring) ---
        final_results = []
        for idx in unique_indices:
            best_score = -1.0
            best_source = "Unknown"
            
            # Max-Sim: 这条规则的得分 = 它在所有视角中的最高得分
            for name, scores in perspective_scores.items():
                if scores[idx] > best_score:
                    best_score = scores[idx]
                    best_source = name
            
            final_results.append({
                "rule": self.kb_data[idx],
                "score": float(best_score),
                "matched_by": best_source
            })
            
        # 按最高分降序排列并截取
        final_results.sort(key=lambda x: x['score'], reverse=True)
        return final_results[:top_k]