# 从推理错误的，但不包含在角度1的分子，对其进行知识抽取

import pandas as pd
import numpy as np
from tqdm import tqdm
import concurrent.futures
import os
from langchain.prompts import PromptTemplate
import torch
import json
from functools import partial

from dataclasses import dataclass

from rdkit import RDLogger
import warnings
import argparse

from prompt_v2.extract_knowledge_correct import extract_knowledge_correct_template
from prompt.update_knowledge import update_knowledge_template

from utils.sampler import select_representative_molecules
from utils.api import llm
from utils.knowledge_base import update_extracted_knowledge_file_auto_id
from utils.parser import extract_json_from_llm_output
from utils.substruce import get_subsmiles_by_mask, get_substructure_contributions
from retriever.bge_rule_retriever import BgeRuleRetriever
from utils.parser import extract_answer

@dataclass
class Config:
    all_results_path: str = ""
    sub_path: str = ""
    mask_path: str = ""
    knowledge_save_path: str = ""
    task: str = ""
    PUBMEDBERT_MODEL: str = "" 
    BGE_MODEL: str = ""
    N_CORRECT_SAMPLES: int = 200     # (新) 您希望从正确样本中随机抽取的数量
    TOP_K_RETRIEVAL: int = 10      # 检索最相似的K条规则
    MAX_VALIDATION_ATTEMPTS: int = 3
    TARGET_TOTAL_SAMPLES: int = 200
    N_CLUSTERS: int = 50 
    SAMPLES_PER_CLUSTER: int = 4
    BATCH_SIZE: int = 32
    MAX_WORKERS: int = 32
    OPENAI_API_KEY: str = ""
    OPENAI_API_BASE: str = ""

def get_config_from_args():
    parser = argparse.ArgumentParser(description="Knowledge extraction pipeline configuration")

    # 只解析这四个
    parser.add_argument("--all_results_path", type=str, help="Path to original results .json")
    parser.add_argument("--sub_path", type=str, help="Path to substructure attribution file")
    parser.add_argument("--mask_path", type=str, help="Path to mask .npy file")
    parser.add_argument("--knowledge_save_path", type=str, help="Where to save the knowledge db")
    parser.add_argument("--task", type=str)

    args = parser.parse_args()

    # 只覆盖这四个参数，其余保持默认值
    return Config(
        all_results_path=args.all_results_path or Config.all_results_path,
        sub_path=args.sub_path or Config.sub_path,
        mask_path=args.mask_path or Config.mask_path,
        knowledge_save_path=args.knowledge_save_path or Config.knowledge_save_path,
        task=args.task,
    )

GLOBAL_CONFIG = get_config_from_args()

def disable_warning():
    # -----------------------------------------------------------
    # 屏蔽警告配置 (不修改函数逻辑，仅屏蔽输出)
    # -----------------------------------------------------------

    # 1. 关闭 RDKit 底层的 C++ 日志 (屏蔽 info/warning 等)
    RDLogger.DisableLog('rdApp.*')  

    # 2. 忽略 Python 的弃用警告 (即 "Please use rdFingerprintGenerator instead" 这类提示)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

def setup_openai_config():
    os.environ['OPENAI_API_KEY'] = GLOBAL_CONFIG.OPENAI_API_KEY
    os.environ['OPENAI_API_BASE'] = GLOBAL_CONFIG.OPENAI_API_BASE

def load_datas():
    all_results = pd.read_json(GLOBAL_CONFIG.all_results_path).to_dict('records')
    sub = pd.read_csv(GLOBAL_CONFIG.sub_path)
    mask = np.load(GLOBAL_CONFIG.mask_path, allow_pickle=True)
    return all_results, sub, mask

def get_extract_knowledge_prompt():
    extract_knowledge_prompt = PromptTemplate(
            input_variables = ["task", "smiles", "ground_truth_label", "predicted_label", "SMILES_description", "SMILES_graph_description", 
                            "valid_sub_smiles", "valid_contributions", "SMILES_space_description", "SMILES_property", "cot_analysis"],
            template=extract_knowledge_correct_template,)
    return extract_knowledge_prompt

def get_update_knowledge_prompt():
    update_knowledge_prompt = PromptTemplate(
            input_variables = ["new_knowledge", "current_knowledge_database"],
            template=update_knowledge_template,)
    return update_knowledge_prompt

def try_sample_representative_molecules(all_correct_samples):

    # 逻辑分支：只有当样本数足够时才进行聚类抽取
    if len(all_correct_samples) > GLOBAL_CONFIG.N_CORRECT_SAMPLES:
        # 参数计算：为了凑够 200 个，设 50 个簇，每个簇取 4 个 (50 * 4 = 200)
        # 注意：您的数据中键名是 "SMILES"，必须显式传递给函数，否则函数默认找 "smiles" 会找不到
        n_clusters = 50
        m_samples = 4
        
        print(f"样本充足，执行聚类抽取 (Clusters={n_clusters}, Samples/Cluster={m_samples})...")
        
        samples_to_process = select_representative_molecules(
            data_input=all_correct_samples, 
            n_clusters=n_clusters, 
            m_samples=m_samples, 
            smiles_key='SMILES'  # <--- 关键：您的数据用的是大写 SMILES
        )
        
        # 再次检查数量，确保不超过设定值 (防止聚类函数返回过多)
        if len(samples_to_process) > GLOBAL_CONFIG.N_CORRECT_SAMPLES:
            samples_to_process = samples_to_process[:GLOBAL_CONFIG.N_CORRECT_SAMPLES]
            
    else:
        print(f"样本数不足或刚好 ({len(all_correct_samples)} <= {GLOBAL_CONFIG.N_CORRECT_SAMPLES})，处理所有正确的样本。")
        samples_to_process = all_correct_samples

    print(f"实际将处理 {len(samples_to_process)} 个样本进行处理...")
    return samples_to_process

def find_all_correct_samples(train_datas):
    if 'all_correct_samples' not in locals():
    # 仅作为 fallback，实际应由上一阶段生成
        try:
            all_correct_samples = [result for result in train_datas if result.get('consistent') == "yes"]
        except:
            all_correct_samples = []
        return all_correct_samples
    return None

def get_current_knowledge_database(knowledge_save_path):
    # 3.2 加载 *一次* 知识库
    print(f"阶段 3.2: 加载初始知识库 {knowledge_save_path}...")
    try:
        with open(knowledge_save_path, "r", encoding="utf-8") as f:
            original_knowledge = json.load(f)
        current_knowledge_database = original_knowledge.get("extracted_knowledge", [])
        print(f"成功加载 {len(current_knowledge_database)} 条初始规则。")
        
    except (FileNotFoundError, json.JSONDecodeError):
        print("未找到知识库或文件损坏，将从空知识库开始。")
        current_knowledge_database = []
    
    return current_knowledge_database

extract_knowledge_prompt = None
sub = None
mask = None
def process_single_sample_logic(sample, current_kb_data, retriever_ref):
    global extract_knowledge_template
    """
    输入: 单个错误样本, 当前知识库数据的副本(只读), 检索器引用
    输出: (是否成功, 成功提取的规则对象, 原始样本信息)
    """
    # 1. 恢复子结构信息 (复用你原本的代码逻辑)
    print(sample.keys())
    contributions, sub_masks = get_substructure_contributions(sample["SMILES"], sub, mask)
    if contributions is None:
        return False, None, sample
    
    valid_sub_smiles, valid_contributions, valid_indices = get_subsmiles_by_mask(
        sample["SMILES"], sub_masks, contributions
    )
    if valid_sub_smiles is None: valid_sub_smiles, valid_contributions = [], []
    if valid_contributions is not None: valid_contributions = [f"{x:.2g}" for x in valid_contributions]

    # 初始化状态
    current_cot = sample["cot"]
    current_predicted_label = extract_answer(current_cot)
    
    # 迭代验证循环 (MAX_VALIDATION_ATTEMPTS)
    for attempt in range(GLOBAL_CONFIG.MAX_VALIDATION_ATTEMPTS):
        # --- Step 1: Propose (抽取) ---
        extract_know_input = extract_knowledge_prompt.format(
            task = GLOBAL_CONFIG.task,
            cot_analysis = current_cot,
            predicted_label = current_predicted_label,
            smiles = sample["SMILES"],
            ground_truth_label = sample["label"],
            SMILES_description = sample["smiles_description"],
            SMILES_graph_description = sample["graph_description"],
            SMILES_space_description = sample["space_description"],
            SMILES_property = sample["property"],
            valid_sub_smiles = valid_sub_smiles,
            valid_contributions = valid_contributions,
        )
        
        # 调用抽取 LLM
        know_result = llm(extract_know_input, 100, "gpt-4.1-mini")
        parsed_json = extract_json_from_llm_output(know_result)
        if not parsed_json: break
        
        new_knowledge_items = parsed_json.get("extracted_knowledge", [])
        if not new_knowledge_items: break
        
        proposed_rule = new_knowledge_items[0]
        return True, proposed_rule, sample
            
    return False, None, sample


def extract_knowledge_from_sample_and_update_database(
    selected_samples, 
    knowledge_save_path, 
    extract_knowledge_prompt, 
    update_knowledge_prompt, 
    retriever,
    sub,
    mask,
    current_knowledge_database
):
    # 3. 分批次循环处理
    for i in range(0, len(selected_samples), GLOBAL_CONFIG.BATCH_SIZE):
        batch_samples = selected_samples[i : i + GLOBAL_CONFIG.BATCH_SIZE]
        print(f"\nProcessing Batch {i//GLOBAL_CONFIG.BATCH_SIZE + 1} ({len(batch_samples)} samples)...")
        
        successful_rules_buffer = []

        # --- Phase A: 并发执行 Propose & Validate ---
        # 注意：我们将当前的 current_knowledge_database 传进去作为只读上下文
        with concurrent.futures.ThreadPoolExecutor(max_workers=GLOBAL_CONFIG.MAX_WORKERS) as executor:
            # 使用 partial 固定部分参数
            worker_func = partial(process_single_sample_logic, 
                                current_kb_data=current_knowledge_database, 
                                retriever_ref=retriever)
            
            # 提交任务
            future_to_sample = {executor.submit(worker_func, sample): sample for sample in batch_samples}
            
            for future in tqdm(concurrent.futures.as_completed(future_to_sample), total=len(batch_samples), desc="Concurrent Validation"):
                success, rule, sample = future.result()
                print(success, rule)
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
                    top_k_rules = retriever.retrieve_similar_rules(rule, GLOBAL_CONFIG.TOP_K_RETRIEVAL)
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


def main():
    disable_warning()
    setup_openai_config()
    global sub
    global mask
    global extract_knowledge_prompt

    train_datas, sub, mask = load_datas()


    extract_knowledge_prompt = get_extract_knowledge_prompt()
    update_knowledge_prompt = get_update_knowledge_prompt()

    all_correct_samples = find_all_correct_samples(train_datas)

    samples_to_process = try_sample_representative_molecules(all_correct_samples)

    device = torch.device("cuda")

    retriever = BgeRuleRetriever(model_name=GLOBAL_CONFIG.BGE_MODEL, device=device)

    current_knowledge_database = get_current_knowledge_database(GLOBAL_CONFIG.knowledge_save_path)
    
    # 构建初始的检索索引
    retriever.create_kb_index(current_knowledge_database)

    extract_knowledge_from_sample_and_update_database(
        samples_to_process, GLOBAL_CONFIG.knowledge_save_path, 
        extract_knowledge_prompt, 
        update_knowledge_prompt, 
        retriever,
        sub,
        mask,
        current_knowledge_database
    )

if __name__ == "__main__":
    main()