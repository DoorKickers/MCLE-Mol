# 将推理错误的cot拿出来，然后抽取知识规则更新知识库
# 多线程版

import os

# 必须写在 import torch 或其他任何库之前！
# 这样程序就彻底“看不见”其他显卡了，它会觉得你只有一张卡（编号永远是 0）
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import pandas as pd
import numpy as np
from tqdm import tqdm
from rdkit import Chem
import concurrent.futures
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
import torch
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
import concurrent.futures
from functools import partial
from typing import List, Dict, Any, Union
from FlagEmbedding import BGEM3FlagModel
from rdkit.Chem import AllChem, DataStructs
from sklearn.cluster import MiniBatchKMeans

os.environ['OPENAI_API_KEY'] = ""
os.environ['OPENAI_API_BASE'] = ""

MODEL_NAME = "multi_task_with_fact_with_know_qwen3_8b_epoch8_v2"
BATCH_SIZE = 32

def llm(input, timeout, model_name, system_prompt=None):
    gpt = ChatOpenAI(model_name=model_name)
    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=input))
    
    response = gpt.invoke(messages, timeout=timeout)
    return response.content


# 初始化OpenAI客户端
client = OpenAI(
    base_url="http://0.0.0.0:23334/v1",
    api_key="dummy-key"  # vLLM不需要真实的API key
)

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--infer_data", type=str, required=True)
parser.add_argument("--sub_path", type=str, required=True)
parser.add_argument("--mask_path", type=str, required=True)
parser.add_argument("--knowledge_path", type=str, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--task", type=str)

args = parser.parse_args()

# 加载数据
all_results = pd.read_json(args.infer_data).to_dict('records')
sub = pd.read_csv(args.sub_path)
mask = np.load(args.mask_path, allow_pickle=True)
knowledge_save_path = args.knowledge_path
PUBMEDBERT_MODEL = ""
TASK_NAME = args.task

# tox21
from prompts.tox21.incorrect import extract_know_template

extract_know_prompt = PromptTemplate(
        input_variables = ["task", "knowledge_text", "cot_analysis", "smiles", "ground_truth_label", "predicted_label", "SMILES_description", "SMILES_graph_description", 
                           "SMILES_space_description", "SMILES_property", "valid_sub_smiles", "valid_contributions",],
        template=extract_know_template,)

# iter 1 !!!!!
update_knowledge_template = """
You are a knowledge management expert for a medicinal chemistry knowledge base.

Your task is to process newly extracted knowledge items and decide how to update the existing knowledge base. 
Context: You are working with a growing knowledge base. Decisions should be based on Content Semantics (meaning).

CRITICAL INSTRUCTION ON DATA FORMAT:
When populating the fields new_knowledge, merged_knowledge, or deleted_knowledge:
1. You MUST preserve the exact internal structure/schema of the input knowledge items. Do not summarize them into strings; keep them as full JSON objects.
2. **ABSOLUTELY CRITICAL: DO NOT MODIFY CONTENT.** When populating the fields `new_knowledge`, `merged_knowledge`, or `deleted_knowledge`, you **MUST** use the content of the source knowledge item **verbatim**. **DO NOT** edit, rephrase, refine, or summarize the text within `trigger_condition`, `principle_statement`, `expected_decision_effect`, or `adaptive_weighting_guideline`.
3. Conciseness Enforcement: Ensure the description in every field (especially trigger_condition) is specific but concise and refined (high information density); synthesize multiple factors into single, tight statements and **strictly avoid repetition, concatenation, or verbose narrative**.
For each new knowledge item, follow these rules **in order of priority**:

---

RULE 1: Semantic Replacement (Overwrite)
Definition: The new item targets the same specific chemical rule, mechanism, or phenomenon as an existing entry in the database, where the new item represents an informational enhancement or strengthening of the existing description of the same underlying chemical mechanism or phenomenon, without introducing a distinct or independent concept.

- Trigger: A semantic comparison reveals that the new_knowledge_item describes the same core concept as an entry in the existing_knowledge_base, with the new item providing additional, refined, or more complete information about that same mechanism or phenomenon, even if the wording differs.
- Action: DIRECT REPLACEMENT (OVERWRITE). * Do NOT synthesize, summarize, or mix the old text with the new text.
  - The merged_knowledge MUST be identically equal to the new_knowledge.
  - The Old Knowledge is considered obsolete and is discarded.
- Output Logic:
  - operation: "merge"
  - knowledge_id: The ID of the NEW item.
  - merge_target_id: The ID of the EXISTING (old) item being replaced.
  - merged_knowledge: The FULL content of the NEW item. (Copy exactly, do not edit).
RULE 2: Reject (Strict Redundancy)
- Trigger: The new_knowledge_item is semantically identical to an existing rule with NO additional value .
- Action: Reject the new item.
- Output Logic:
  - operation: "delete"
  - knowledge_id: The ID of the new incoming item.
  - deleted_knowledge: The FULL content object of the rejected item.
RULE 3: Add (Novel Knowledge)
- Trigger: The new item represents a concept not currently present in the database (Rule 1 and Rule 2 did not trigger).
- Action: Add as a completely new entry.
- Output Logic:
  - operation: "add"
  - knowledge_id: The principle_id of the new item.
  - new_knowledge: The FULL content object of the new item.
RULE 4: Delete (Remove Invalid Knowledge)
- Trigger: Explicit logic indicates an existing DB entry is **factually wrong**.
- Action: Delete the old item.
- Output Logic:
  - operation: "delete"
  - knowledge_id: The ID of the existing entry to remove.
  - deleted_knowledge: The FULL content object being removed.
---

Output Format:
Return a JSON object with a single key "operation" mapping to a list of items.
Each item represents one knowledge item and the corresponding action.

Example format:
{{
  "operation": [
    {{
      "knowledge_id": "The ID of the item being operated on (e.g., DT_01, DT_101, DEL_NEW_001)",
      "operation": "add|merge|delete",
      "merge_target_id": "existing_knowledge_id_if_merge_else_null",
      "reason": "short explanation why this operation is chosen",
      "new_knowledge": "The FULL knowledge object if add (preserve schema), else null",
      "merged_knowledge": "The FULL synthesized knowledge object if merge (preserve schema), else null",
      "deleted_knowledge": "The FULL knowledge object if delete/reject (preserve schema), else null"
    }}
  ]
}}


Input:
new_knowledge_items: a list of newly extracted knowledge items (each with id, trigger, principle_statement, expected_decision_effect, adaptive_weighting_guideline).
{new_knowledge}

existing_knowledge_base: a list of existing knowledge items (each with id, trigger, principle_statement, expected_decision_effect, adaptive_weighting_guideline).
{current_knowledge_database}

Output only the JSON object in the above format, with no extra text.
"""

update_knowledge_prompt = PromptTemplate(
        input_variables = ["new_knowledge", "current_knowledge_database"],
        template=update_knowledge_template,)

import json
import re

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
            return index, response.choices[0]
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

def call_openai_batch_api_bk(problems: List[str], temperature: float):
    """使用OpenAI格式批量调用API"""
    if not problems:
        return []
    
    def single_request(problem: str):
        """发送单条请求"""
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

            choice = response.choices[0]
            
            return choice  # 返回有效结果
        except Exception as e:
            print(f"[Error] API调用失败: {str(e)}")
            return None

    responses = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as executor:
        futures = [executor.submit(single_request, problem) for problem in tqdm(problems, total=len(problems), leave=False)]
        for future in futures:
            result = future.result()
            responses.append(result)  # 保持顺序与输入对齐（即使是 None）

    return responses

def update_extracted_knowledge_file_auto_id(kb_file_path, operation_json):
    """
    根据 LLM 返回的操作序列，对知识库文件进行更新。
    支持：
      - add: 添加新知识（自动编号）
      - merge: 合并并更新已有知识
      - delete: 支持两种删除逻辑：
          (a) 删除新知识（仅拒收，不写入知识库）
          (b) 删除已有知识（物理删除知识库中对应条目）

    修改会直接写回到原文件。
    """

    # 1. 读取现有知识库
    with open(kb_file_path, "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    knowledge_list = kb_data.get("extracted_knowledge", [])

    # 2. 提取最大 ID
    def extract_num(pid):
        match = re.search(r"(\d+)", pid)
        return int(match.group(1)) if match else 0

    used_ids = {k.get("principle_id", "") for k in knowledge_list}
    max_id = max((extract_num(k.get("principle_id", "")) for k in knowledge_list), default=0)

    # 3. 执行操作
    for op in operation_json.get("operation", []):
        op_type = op.get("operation")
        reason = op.get("reason", "")
        target_id = op.get("merge_target_id")
        knowledge_id = op.get("knowledge_id")

        # ADD
        if op_type == "add":
            new_entry = op.get("new_knowledge", {})
            if not new_entry:
                print(f"⚠️ Add operation missing 'new_knowledge'. Skipped.")
                continue

            # 自动分配唯一ID
            while True:
                max_id += 1
                new_id = f"DT_{max_id:02d}"
                if new_id not in used_ids:
                    break
            used_ids.add(new_id)

            new_entry["principle_id"] = new_id
            knowledge_list.append(new_entry)
            print(f"✅ Added new knowledge: {knowledge_id} -> {new_id} ({reason})")

        # MERGE
        elif op_type == "merge":
            merged = op.get("merged_knowledge", {})
            if not merged:
                print(f"⚠️ Merge operation missing 'merged_knowledge' for {knowledge_id}. Skipped.")
                continue

            for i, item in enumerate(knowledge_list):
                if item.get("principle_id") == target_id:
                    merged["principle_id"] = target_id
                    knowledge_list[i] = merged
                    print(f"🔄 Merged knowledge: {knowledge_id} -> {target_id} ({reason})")
                    break
            else:
                print(f"⚠️ Merge target {target_id} not found. Skipped.")

        # DELETE
        elif op_type == "delete":
            deleted = op.get("deleted_knowledge", {})
            del_id = deleted.get("principle_id") or knowledge_id
            if not del_id:
                print(f"⚠️ Delete operation missing ID. Skipped.")
                continue

            # 判断是否为知识库已有条目
            if any(k.get("principle_id") == del_id for k in knowledge_list):
                # ✅ Delete-B: 删除旧知识
                before = len(knowledge_list)
                knowledge_list = [k for k in knowledge_list if k.get("principle_id") != del_id]
                after = len(knowledge_list)
                print(f"🗑️ Removed outdated knowledge: {del_id} ({reason}) | Δ={before - after}")
            else:
                # ✅ Delete-A: 拒收新知识
                print(f"🚫 Rejected new knowledge (not added): {del_id} ({reason})")

        else:
            print(f"⚠️ Unknown operation type: {op_type}. Skipped.")

    # 4. 写回文件
    kb_data["extracted_knowledge"] = knowledge_list
    with open(kb_file_path, "w", encoding="utf-8") as f:
        json.dump(kb_data, f, indent=4, ensure_ascii=False)

    print(f"\n✅ Knowledge base updated and saved to: {kb_file_path}")

def extract_json_from_llm_output(llm_output: str) -> dict | None:
    """从可能包含前后噪音文本的LLM输出中，稳健地提取出唯一的JSON对象。"""
    try:
        start_index = llm_output.find('{')
        end_index = llm_output.rfind('}')
        if start_index != -1 and end_index != -1 and end_index > start_index:
            json_string = llm_output[start_index : end_index + 1]
            data = json.loads(json_string)
            return data
        else:
            print("错误：在文本中找不到有效的JSON对象。")
            return None
    except json.JSONDecodeError as e:
        print(f"错误：解析JSON时失败 - {e}")
        return None

def construct_input_prompt(smiles, smiles_description, graph_description, space_description, property, valid_sub_smiles, valid_contributions, retrieved_knowledge=None):
    # tox21
    tox21_instruction = """
[TASK: TOX21_ENDPOINT_EVALUATION]
You are a medicinal chemistry / toxicology expert analyzing whether a given molecule is active for the TOX21 endpoint: {TASK_NAME}.

Integrate global physicochemical properties, substructure contributions, and masking-derived quantitative contributions, and apply relevant mechanistic/toxicological SAR rules.
"""

    # tox21
    tox21_input_template = f"""
## KNOWLEDGE BASE
{retrieved_knowledge}
----
## INPUT FIELDS
SMILES: {smiles}
SMILES_DESCRIPTION:
{smiles_description}
GRAPH_DESCRIPTION:
{graph_description}
SPACE_INFORMATION:
{space_description}
PROPERTY_DESCRIPTION:
{property}
VALID_SUB_SMILES: {valid_sub_smiles}          # A list of substructures related to the TOX21 endpoint: {TASK_NAME}.
VALID_CONTRIBUTIONS: {valid_contributions}    # Numerical contribution values aligned with VALID_SUB_SMILES.
"""
    return tox21_instruction + "\n" + tox21_input_template

def format_rules_for_prompt(rules_list: List[Dict[str, str]]) -> str:
    """
    (新) 辅助函数：将规则列表格式化为人类可读的文本字符串，
    以便注入到 CoT 推理 prompt 的 KNOWLEDGE BASE 部分。
    
    (此函数与您 'build_knowledge_text' 类似，但用于动态列表)
    """
    if not rules_list:
        return "No domain knowledge available."
    
    knowledge_blocks = []
    for i, item in enumerate(rules_list, start=1):
        principle_id = item.get("principle_id", "").strip()
        trigger = item.get("trigger_condition", "").strip()
        statement = item.get("principle_statement", "").strip()
        expected_decision_effect = item.get("expected_decision_effect", "").strip()
        adaptive_weighting_guideline = item.get("adaptive_weighting_guideline", "").strip()

        block = f"({principle_id}) knowledge {i}:\ntrigger: {trigger}\nstatement: {statement}\nexpected_decision_effect: {expected_decision_effect}\nadaptive_weighting_guideline: {adaptive_weighting_guideline}"
        knowledge_blocks.append(block)

    return "\n\n".join(knowledge_blocks)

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

def extract_answer(text: str):
    """
    从 LLM 回复中提取 <answer>yes/no</answer> 内容。
    若未找到则返回 None。
    """
    match = re.search(r"<answer>\s*(yes|no)\s*</answer>", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None

def mean_pooling(model_output, attention_mask):
    # print(f"model_output: {len(model_output)}")
    token_embeddings = model_output[0] # [Batch_Size, Sequence_Length, Hidden_Dim]
    # print(f"token_embeddings: {token_embeddings.shape}")
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

# # (新) 专用于规则检索的类 (完全符合您的需求)
# class RuleRetriever:
#     """
#     Rule-to-Rule 检索器
#     特点：
#     1. 显存优化：create_kb_index 采用 Mini-Batch 循环，防止构建索引时 OOM
#     """
#     def __init__(self, model_name, device):
#         self.device = device
#         print(f"检索器: 正在加载模型 {model_name} 到 {self.device}...")
        
#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
#         self.model = AutoModel.from_pretrained(model_name).to(self.device)
#         self.model.eval()

#         # 索引数据
#         self.kb_embeddings = None # (N, 768)
#         self.kb_data = []         # 原始数据列表
        
#         print("检索器: 初始化完成。")

#     def _get_rule_text(self, rule: Dict[str, Any]) -> str:
#         """
#         辅助函数：从规则中提取用于嵌入的文本。
#         """
#         trigger = rule.get('trigger_condition', '')
#         principle = rule.get('principle_statement', '')
#         return f"Trigger: {trigger} Principle: {principle}"

#     def _embed_texts(self, texts: List[str]) -> np.ndarray:
#         """
#         辅助函数：对一批文本进行编码。
#         ★ 已去除锁：完全并发
#         """
#         inputs = self.tokenizer(
#             texts, padding=True, truncation=True, 
#             max_length=512, return_tensors='pt'
#         ).to(self.device)

#         with torch.no_grad():
#             outputs = self.model(**inputs)

#         # 假设 mean_pooling 是全局定义的函数
#         embeddings = mean_pooling(outputs, inputs['attention_mask'])
        
#         return embeddings.cpu().numpy()

#     def create_kb_index(self, knowledge_base: List[Dict[str, Any]], batch_size: int = 32):
#         """
#         (优化版) 为知识库创建索引。
#         ★ 核心保护：使用 Mini-Batch 循环，防止一次性编码数千条数据导致 OOM。
#         即使没有锁，这里也是必须要分批的，因为数据量本身就很大。
#         """
#         print(f"检索器: 正在为 {len(knowledge_base)} 条规则创建索引 (Batch Size: {batch_size})...")
        
#         if not knowledge_base:
#             self.kb_embeddings = None
#             self.kb_data = []
#             print("检索器: 知识库为空。")
#             return

#         # 保存原始数据引用
#         self.kb_data = knowledge_base
        
#         # 1. 准备所有文本
#         rule_texts = [self._get_rule_text(rule) for rule in knowledge_base]
        
#         all_embeddings_list = []
        
#         # 2. 分批次计算 (Mini-Batch Logic)
#         for i in range(0, len(rule_texts), batch_size):
#             batch_texts = rule_texts[i : i + batch_size]
            
#             # 调用 _embed_texts
#             batch_emb = self._embed_texts(batch_texts)
#             all_embeddings_list.append(batch_emb)
            
#         # 3. 合并所有批次结果
#         if all_embeddings_list:
#             self.kb_embeddings = np.vstack(all_embeddings_list)
#         else:
#             self.kb_embeddings = None
            
#         print(f"检索器: 知识库索引创建完毕。形状: {self.kb_embeddings.shape if self.kb_embeddings is not None else 'None'}")

#     def retrieve_similar_rules(self, new_rule: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
#         """
#         执行 Rule-to-Rule 检索。
#         """
#         # 1. 准备新规则的查询
#         query_text = self._get_rule_text(new_rule)
#         query_embedding = self._embed_texts([query_text]) # (1, 768)

#         # 2. 检索与排序
#         if self.kb_embeddings is None or not self.kb_data:
#             return []
            
#         # 2.1 计算余弦相似度
#         scores = cosine_similarity(query_embedding, self.kb_embeddings)[0] # (N,)
        
#         # 2.2 排序和获取 Top-K
#         k = min(top_k, len(scores))
#         if k == 0:
#             return []
            
#         top_k_indices = scores.argsort()[::-1][:k]

#         # 2.3 准备返回结果
#         results = []
#         for idx in top_k_indices:
#             results.append({
#                 "rule": self.kb_data[idx],
#                 "score": float(scores[idx])
#             })
            
#         return results
 
# bge模型 利用bge模型来进行规则之间的检索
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

def parse_cot_and_answer_from_response(validation_response: Dict[str, str]) -> Dict[str, str]:
    """
    (修改) 辅助函数：
    1. 直接从 'reasoning_content' 获取 'think_output'。
    2. 从 'content' (即 <answer>yes or no</answer>) 解析 'answer_output'。
    """
    try:
        # 1. 'think_output' 已经由 API 分离
        think_output = validation_response.get("reasoning_content", "")
        
        # 2. 'content' 包含 <answer> 标签
        content_str = validation_response.get("content", "")
        
        # 3. 从 'content_str' 中解析 "yes" 或 "no"
        answer_match = re.search(r"<answer>\s*(yes|no)\s*</answer>", content_str, re.IGNORECASE)
        answer_output = answer_match.group(1).lower().strip() if answer_match else ""

        if not think_output or not answer_output:
            print(f"[Warning] 无法从验证响应中解析 'think' 或 'answer'。")
            print(f"    ... Got reasoning: {think_output[:50]}...")
            print(f"    ... Got content: {content_str}")

        return {
            "think_output": think_output,
            "answer_output": answer_output  # 这将是 "yes" 或 "no"
        }
        
    except Exception as e:
        print(f"[Error] 解析验证响应时出错: {e}")
        return {}

def llm_sync_validation(prompt: str) -> Dict[str, str]:
    """
    (修改) 辅助函数：使用您现有的 `call_openai_batch_api` 
    为验证步骤发送单个同步推理请求。
    
    (!!) 关键：返回一个字典，包含分离的 'reasoning_content' 和 'content'。
    """
    try:
        # 验证必须是确定性的，所以 temperature=0.0
        response_choice = call_openai_batch_api([prompt], temperature=0.0)[0]
        
        if response_choice and response_choice.message:
            return {
                "reasoning_content": response_choice.message.reasoning_content,
                "content": response_choice.message.content
            }
        else:
            print("[Error] llm_sync_validation: API call returned None or empty message")
            return {"reasoning_content": "", "content": ""}
            
    except Exception as e:
        print(f"[Error] llm_sync_validation_error: {e}")
        return {"reasoning_content": "", "content": ""}

# -----------------------------------------------------------------------------
# 新增辅助函数：单条文本触发检测
# -----------------------------------------------------------------------------
def check_trigger_logic_single(text: str) -> bool:
    """
    判断单条推理文本是否触发了行为规则。
    逻辑源自 calculate_knowledge_trigger_rate。
    """
    if not text or not isinstance(text, str):
        return False
        
    section_header = "**Knowledge Evaluation**"
    negative_marker = "No retrieved knowledge rules"
    
    # 1. 必须包含 Evaluation 头部
    if section_header in text:
        # 获取该字段之后的内容
        content_after_header = text.split(section_header, 1)[1]
        
        # 2. 检查头部后是否有负面标记
        if negative_marker in content_after_header:
            return False # 有 Header 但被标记为无规则，未触发
        else:
            return True  # 有 Header 且无负面标记，视为触发
            
    return False # 连 Header 都没有，未触发

# ==========================================
# 核心改造 1: 将单个样本的“抽取+验证”逻辑封装成函数
MAX_VALIDATION_ATTEMPTS = 3
# ==========================================
def process_single_sample_logic(error_sample, current_kb_data, retriever_ref):
    """
    输入: 单个错误样本, 当前知识库数据的副本(只读), 检索器引用
    输出: (是否成功, 成功提取的规则对象, 原始样本信息)
    """
    # 1. 恢复子结构信息 (复用你原本的代码逻辑)
    contributions, sub_masks = get_substructure_contributions(error_sample["smiles"]) 
    if contributions is None:
        return False, None, error_sample
    
    valid_sub_smiles, valid_contributions, valid_indices = get_subsmiles_by_mask(
        error_sample["smiles"], sub_masks, contributions
    )
    if valid_sub_smiles is None: valid_sub_smiles, valid_contributions = [], []
    if valid_contributions is not None: valid_contributions = [f"{x:.2g}" for x in valid_contributions]

    # 初始化状态
    current_cot = error_sample["think_output"]
    current_predicted_label = error_sample["answer_output"]
    current_knowledge_text = error_sample["knowledge"]
    
    # 迭代验证循环 (MAX_VALIDATION_ATTEMPTS)
    for attempt in range(MAX_VALIDATION_ATTEMPTS):
        # --- Step 1: Propose (抽取) ---
        extract_know_input = extract_know_prompt.format(
            task=TASK_NAME,
            knowledge_text = current_knowledge_text,
            cot_analysis = current_cot,
            predicted_label = current_predicted_label,
            smiles = error_sample["smiles"],
            ground_truth_label = error_sample["label"],
            SMILES_description = error_sample["smiles_description"],
            SMILES_graph_description = error_sample["graph_description"],
            SMILES_space_description = error_sample["space_description"],
            SMILES_property = error_sample["property_desc"],
            valid_sub_smiles = valid_sub_smiles,
            valid_contributions = valid_contributions,
        )

        print("extract : ", extract_know_input)
        
        # 调用抽取 LLM
        know_result = llm(extract_know_input, 100, "gpt-4.1-mini")
        parsed_json = extract_json_from_llm_output(know_result)
        # print(parsed_json)
        if not parsed_json: break
        
        new_knowledge_items = parsed_json.get("extracted_knowledge", [])
        if not new_knowledge_items: break
        
        proposed_rule = new_knowledge_items[0]

        # --- Step 2: Validate (验证) ---
        # 格式化新规则用于 Prompt
        validation_knowledge_text = format_rules_for_prompt([proposed_rule])
        
        validation_prompt_input = construct_input_prompt(
            smiles=error_sample["smiles"],
            smiles_description=error_sample["smiles_description"],
            graph_description=error_sample["graph_description"],
            space_description=error_sample["space_description"],
            property=error_sample["property_desc"],
            valid_sub_smiles=valid_sub_smiles,
            valid_contributions=valid_contributions,
            retrieved_knowledge=validation_knowledge_text 
        )

        print(validation_prompt_input)
        
        # 同步调用 vLLM 验证 (注意：这里在线程池中运行，实际上实现了并发调用 vLLM)
        validation_result_dict = llm_sync_validation(validation_prompt_input)
        
        if not validation_result_dict or not validation_result_dict.get("content"):
            break

        parsed_validation = parse_cot_and_answer_from_response(validation_result_dict)

        # 获取验证结果的各个部分
        validated_answer_yesno = parsed_validation.get("answer_output")
        validated_cot = parsed_validation.get("think_output", "")

        # --- 核心修改：双重验证逻辑 ---
        # 1. 判断答案是否正确
        is_answer_correct = (validated_answer_yesno == error_sample["label"])
        
        # 2. 判断规则是否被真正触发 (检查 think_output)
        is_rule_triggered = check_trigger_logic_single(validated_cot)

        # 检查是否验证成功 (既要答对，也要触发规则)
        if is_answer_correct and is_rule_triggered:
            print(f"Success: Correct Answer & Triggered Rule for {error_sample['smiles']}")
            # print(validated_cot)
            return True, proposed_rule, error_sample
        else:
            # FAIL - Update state for next attempt
            # 打印失败原因以便调试
            if not is_answer_correct:
                # print(f"Fail: Wrong Answer (Pred: {validated_answer_yesno}, GT: {error_sample['label']})")
                pass
            elif not is_rule_triggered:
                print(f"Fail: Correct Answer but Rule NOT Triggered")

            current_cot = validated_cot
            current_predicted_label = validated_answer_yesno
            current_knowledge_text = validation_knowledge_text
            
    return False, None, error_sample

# --- 您需要调整的参数 ---
TOP_K_RETRIEVAL = 20      # 检索最相似的K条规则
# PUBMEDBERT_MODEL = '/mnt/nvme/home/puzhili/PythonCode/GIT-Mol-main/models/ckpts/PubMedBERT' 


# 聚类抽取正样本，保证样本的多样化，从而保证抽取行为知识规则的多样化以及覆盖度
def get_balanced_samples(df, smiles_col='smiles', n_clusters=50, samples_per_cluster=20, random_state=42):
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
        except Exception as e:
            print(e)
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

# =====================================================================
# 知识抽取与“逐条”更新 (已修改)
# =====================================================================
# =====================================================================
# 主逻辑：替换原有的随机选取部分
# =====================================================================

# ==========================================
# 核心改造 2: 主控制流 (Batch 处理)
# ==========================================

from rdkit.Chem import AllChem, DataStructs
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
# 错误样本 分层 + 聚类
def sample_fixed_amount(error_list, target_n, random_state=42, 
                        smiles_key='smiles', 
                        label_key='label', 
                        pred_key='answer_output'): # <--- 修改默认键名
    """
    分层平衡聚类采样（全字符串匹配版）：
    1. 接口：输入 List[Dict]，输出 List[Dict]。
    2. 逻辑：严格匹配 "no" 字符串。
       - Label="no" & Pred!="no" -> FP (误报)
       - Label!="no" & Pred="no" -> FN (漏报)
    3. 严格配额：target_n 平均分给 FP 和 FN，不补位。
    """
    
    # 0. 基础检查
    if not error_list:
        return []
    
    total_count = len(error_list)
    if total_count <= target_n:
        return error_list

    # 1. 严格检查 Key 是否存在
    first_item = error_list[0]
    if label_key not in first_item or pred_key not in first_item:
        raise ValueError(f"严重错误：输入数据中缺失 '{label_key}' 或 '{pred_key}' 字段。")

    # 2. 严格拆分 FP 和 FN
    fp_list = []
    fn_list = []
    
    for item in error_list:
        # 获取值 (不做任何类型转换，严格按照字符串处理)
        l = item.get(label_key)
        p = item.get(pred_key)
        
        # 逻辑定义：
        # 负样本标志：值为 "no"
        # 正样本标志：值不是 "no" (例如 "yes")
        
        is_label_neg = (l == "no")
        is_pred_neg = (p == "no")
        
        # FP (误报): 实际是 "no"，但预测不是 "no" (预测成了 yes)
        if is_label_neg and (not is_pred_neg):
            fp_list.append(item)
            
        # FN (漏报): 实际不是 "no" (是 yes)，但预测成了 "no"
        elif (not is_label_neg) and is_pred_neg:
            fn_list.append(item)

    # 3. 格式校验
    if len(fp_list) == 0 and len(fn_list) == 0:
        raise ValueError(
            f"数据格式错误：未识别出任何 FP 或 FN。\n"
            f"请检查数据中的值是否严格为 'no' / 'yes'。\n"
            f"第一条数据示例 -> Label: '{first_item.get(label_key)}', Pred: '{first_item.get(pred_key)}'"
        )

    # 4. 严格平均分配配额 (各占一半，不补位)
    quota_fp = target_n // 2
    quota_fn = target_n - quota_fp 
    
    # print(f"⚖️ [严格平衡] 目标: {target_n} | FP配额: {quota_fp} (池中: {len(fp_list)}) | FN配额: {quota_fn} (池中: {len(fn_list)})")
    
    groups = [('FP', fp_list, quota_fp), ('FN', fn_list, quota_fn)]

    # 5. 执行采样
    final_results = []
    
    for group_name, subset, n_quota in groups:
        if n_quota <= 0 or not subset:
            continue
        
        # A. 样本数不足配额 -> 全拿
        if len(subset) <= n_quota:
            final_results.extend(subset)
            continue
            
        # B. 样本数充足 -> 聚类抽取
        valid_items = []
        fps = []
        for item in subset:
            smi = item.get(smiles_key)
            if not smi: continue
            mol = Chem.MolFromSmiles(smi)
            if mol:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
                arr = np.zeros((1,), dtype=np.int8)
                DataStructs.ConvertToNumpyArray(fp, arr)
                fps.append(arr)
                valid_items.append(item)
        
        if not fps:
            continue
            
        X = np.stack(fps).squeeze()
        if X.ndim == 1: X = X.reshape(-1, 1)

        # KMeans 聚类 (标准版)
        kmeans = KMeans(n_clusters=n_quota, random_state=random_state, n_init=10)
        kmeans.fit(X)
        
        # 找中心样本
        closest_indices, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X)
        selected_indices = sorted(list(set(closest_indices)))
        
        # 组内补齐 (仅处理去重损失)
        if len(selected_indices) < n_quota:
            remaining_indices = list(set(range(len(valid_items))) - set(selected_indices))
            n_needed = n_quota - len(selected_indices)
            if remaining_indices:
                random.seed(random_state)
                selected_indices.extend(random.sample(remaining_indices, min(len(remaining_indices), n_needed)))

        final_results.extend([valid_items[i] for i in selected_indices])

    # 6. 打乱顺序
    random.seed(random_state)
    random.shuffle(final_results)
    
    return final_results
# 1. 准备工作
try:
    # 假设 all_results 已经存在
    error_samples_list = [result for result in all_results if not result['is_correct']]
except NameError:
    print("!! Error: all_results not found")
    error_samples_list = []

# 2. 设置聚类参数
TARGET_TOTAL_SAMPLES = 50 # 目标总数

# 逻辑：我们将样本分成 N 个簇，每个簇取 M 个
# 这里设定 50 个簇，每个簇取 4 个，总共 200 个。
# 这样既保证了多样性（50种不同类型），又保证了每种类型有一定数量的代表（4个）。
N_CLUSTERS = 50
SAMPLES_PER_CLUSTER = 1

# 3. 执行选取
if len(error_samples_list) > TARGET_TOTAL_SAMPLES:
    print(f"成功样本充足 ({len(error_samples_list)} > {TARGET_TOTAL_SAMPLES})，使用 K-Means 聚类筛选...")
    
    selected_samples = sample_fixed_amount(
        error_list=error_samples_list,
        target_n=TARGET_TOTAL_SAMPLES,
        random_state=args.seed,
    )
    # selected_samples = get_balanced_samples(
    #     df=error_samples_list,
    #     n_clusters=N_CLUSTERS,
    #     samples_per_cluster=SAMPLES_PER_CLUSTER,
    #     smiles_col='smiles', # 确保你的数据里 key 是 'smiles'
    #     random_state=args.seed
    # )
        
else:
    # 样本不够，全部保留
    selected_samples = error_samples_list
    print(f"成功样本数 ({len(error_samples_list)}) 未超过目标 ({TARGET_TOTAL_SAMPLES})，选取全部。")


# 初始化检索器 (只做一次)
device = torch.device("cuda:0")
retriever = BgeRuleRetriever(model_name=PUBMEDBERT_MODEL, device=device)

# 加载初始知识库
if os.path.exists(knowledge_save_path):
    with open(knowledge_save_path, "r", encoding="utf-8") as f:
        kb_data = json.load(f)
    current_knowledge_database = kb_data.get("extracted_knowledge", [])
else:
    current_knowledge_database = []

retriever.create_kb_index(current_knowledge_database)

# 2. 设置并发参数
MAX_WORKERS = 10  # 建议: 取决于你的 vLLM 服务器承受能力，一般 5-10 比较安全
BATCH_PROCESS_SIZE = 10 # 每处理 N 个样本进行一次批量 Commit，防止数据丢失太久

# error_samples_list = error_samples_list[:260]# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
error_samples_list = selected_samples
print(f"🚀 开始并发处理: {len(error_samples_list)} 个样本, 线程数: {MAX_WORKERS}")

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

# 3. 分批次循环处理
for i in range(0, len(error_samples_list), BATCH_PROCESS_SIZE):
    batch_samples = error_samples_list[i : i + BATCH_PROCESS_SIZE]
    print(f"\nProcessing Batch {i//BATCH_PROCESS_SIZE + 1} ({len(batch_samples)} samples)...")
    
    successful_rules_buffer = []

    # --- Phase A: 并发执行 Propose & Validate ---
    # 注意：我们将当前的 current_knowledge_database 传进去作为只读上下文
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 使用 partial 固定部分参数
        worker_func = partial(process_single_sample_logic, 
                              current_kb_data=current_knowledge_database, 
                              retriever_ref=retriever)
        
        # 提交任务
        future_to_sample = {executor.submit(worker_func, sample): sample for sample in batch_samples}
        
        for future in tqdm(concurrent.futures.as_completed(future_to_sample), total=len(batch_samples), desc="Concurrent Validation"):
            success, rule, sample = future.result()
            if success and rule:
                # print(f"  ✨ [SUCCESS] Rule found for {sample.get('smiles', '')[:15]}...")
                successful_rules_buffer.append(rule)
            # 失败的我们就不管了，或者你可以记录日志

    # --- Phase B: 串行执行 Commit (更新知识库) ---
    # 这一步必须串行，因为要修改文件和重建索引
    if successful_rules_buffer:
        print(f"  💾 Committing {len(successful_rules_buffer)} rules to Knowledge Base...")
        
        for rule in successful_rules_buffer:
            try:
                # 3.1 检索相似规则 (基于当前最新的 Retriever 状态)
                top_k_rules = retriever.retrieve_similar_rules(rule, TOP_K_RETRIEVAL)
                relevant_rules = [item["rule"] for item in top_k_rules]
                
                # 去重逻辑
                seen_ids = set()
                deduped_list = []
                for r in relevant_rules:
                    if r['principle_id'] not in seen_ids:
                        deduped_list.append(r)
                        seen_ids.add(r['principle_id'])
                
                # 3.2 决策 (LLM Decide Update)
                update_input = update_knowledge_prompt.format(
                    new_knowledge=[rule], 
                    current_knowledge_database=deduped_list
                )
                
                update_op_str = llm(update_input, 100, "gpt-4.1-mini")
                operations = extract_json_from_llm_output(update_op_str)
                
                # 3.3 写入文件
                if operations:
                    update_extracted_knowledge_file_auto_id(knowledge_save_path, operations)
                
                # 3.4 刷新内存中的 KB 和 索引 (关键：确保下一条规则能看到这一条)
                with open(knowledge_save_path, "r", encoding="utf-8") as f:
                    updated_kb_data = json.load(f)
                current_knowledge_database = updated_kb_data.get("extracted_knowledge", [])
                
                # 重建索引 (为了保证严谨性，每更新一条都要重建，虽然慢一点，但比全流程串行快多了)
                retriever.create_kb_index(current_knowledge_database)
                
            except Exception as e:
                print(f"!! Commit error for rule: {e}")

print("✅ 所有批次处理完成！")