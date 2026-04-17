import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import json
from langchain.prompts import PromptTemplate
import json
import pandas as pd
import pandas as pd
import argparse
from dataclasses import dataclass
from prompt.refine_cot import refine_cot_template

from utils.api import llm
from utils.knowledge_base import build_knowledge_text
from utils.parser import extract_reasoning_from_cot, extract_answer, extract_think_answer, remove_decision_anchor
from utils.substruce import get_subsmiles_by_mask, get_substructure_contributions
from retriever.bge_rule_retriever import BgeRetriever
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed


@dataclass
class Config:
    train_datas_path: str = ""
    mol_info_path: str = ""
    sub_path: str = ""
    mask_path: str = ""
    output_filename: str = ""
    knowledge_save_path: str = ""
    task: str = ""
    PUBMEDBERT_MODEL: str = ""
    BGE_MODEL: str = ""
    N_CORRECT_SAMPLES: int = 200     # (新) 您希望从正确样本中随机抽取的数量
    TOP_K_RETRIEVAL: int = 10      # 检索最相似的K条规则
    MAX_WORKERS: int = 32 
    BUFFER_SIZE: int = 10 
    OPENAI_API_KEY: str = ""
    OPENAI_API_BASE: str = ""


def get_config_from_args():
    parser = argparse.ArgumentParser(description="Knowledge extraction pipeline configuration")

    # 只解析前 6 个字段
    parser.add_argument("--train_datas_path", type=str, help="Path to training data JSON file")
    parser.add_argument("--mol_info_path", type=str, help="Path to molecule information JSON file")
    parser.add_argument("--sub_path", type=str, help="Path to substructure attribution CSV")
    parser.add_argument("--mask_path", type=str, help="Path to mask NPY file")
    parser.add_argument("--output_filename", type=str, help="Output JSON file path")
    parser.add_argument("--knowledge_save_path", type=str, help="Knowledge DB save path")
    parser.add_argument("--task", type=str)

    args = parser.parse_args()

    return Config(
        train_datas_path=args.train_datas_path or Config.train_datas_path,
        mol_info_path=args.mol_info_path or Config.mol_info_path,
        sub_path=args.sub_path or Config.sub_path,
        mask_path=args.mask_path or Config.mask_path,
        output_filename=args.output_filename or Config.output_filename,
        knowledge_save_path=args.knowledge_save_path or Config.knowledge_save_path,
        task=args.task,
    )


GLOBAL_CONFIG = get_config_from_args()

def setup_openai_config():
    os.environ['OPENAI_API_KEY'] = GLOBAL_CONFIG.OPENAI_API_KEY
    os.environ['OPENAI_API_BASE'] = GLOBAL_CONFIG.OPENAI_API_BASE

def load_datas():
    train_datas = pd.read_json(GLOBAL_CONFIG.train_datas_path)
    mol_info = pd.read_json(GLOBAL_CONFIG.mol_info_path)
    sub = pd.read_csv(GLOBAL_CONFIG.sub_path)
    mask = np.load(GLOBAL_CONFIG.mask_path, allow_pickle=True)
    return train_datas, mol_info, sub, mask

def filter_data():
    # =====================================================================
    # (新) 阶段 1.5: 筛选已处理的数据
    # =====================================================================
    print(f"阶段 1.5: 检查 {GLOBAL_CONFIG.output_cot_path} 以排除已处理的SMILES...")
    processed_smiles = set()
    try:
        with open(GLOBAL_CONFIG.output_cot_path, 'r', encoding='utf-8') as f_existing:
            for line in f_existing:
                try:
                    # 尝试解析每一行 JSON Line
                    data = json.loads(line.strip())
                    if 'smiles' in data:
                        processed_smiles.add(data['smiles'])
                except json.JSONDecodeError:
                    # 忽略无效的json行
                    print(f"警告: 在 {GLOBAL_CONFIG.output_cot_path} 中发现无效的JSON行，已跳过。")
        
        print(f"从 {GLOBAL_CONFIG.output_cot_path} 加载了 {len(processed_smiles)} 个已处理的SMILES。")

        # (新) 执行筛选
        original_count = len(train_datas)
        train_datas = train_datas[~train_datas['SMILES'].isin(processed_smiles)]
        filtered_count = len(train_datas)
        print(f"筛选完成：原始 {original_count} 条，去除 {original_count - filtered_count} 条已处理数据。")
        print(f"剩余 {filtered_count} 条新数据待处理。")
        
    except FileNotFoundError:
        print(f"未找到 {GLOBAL_CONFIG.output_cot_path}。将处理 'train_datas' 中的所有数据 (共 {len(train_datas)} 条)。")
    except Exception as e:
        print(f"!! 读取 {GLOBAL_CONFIG.output_cot_path} 时发生错误: {e}。将处理所有数据。")

def get_refine_prompt():
    refine_cot_prompt = PromptTemplate(
            input_variables = ["task", "smiles", "ground_truth_label", "predicted_label", "SMILES_description", "SMILES_graph_description", 
                            "valid_sub_smiles", "valid_contributions", "SMILES_space_description", "SMILES_property", "cot_analysis"],
            template=refine_cot_template,)
    return refine_cot_prompt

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

def gather_all_query(train_datas, mol_info):
    all_queries_flat = []
    sample_query_ranges = []
    
    # 建立 smiles -> mol_info 的索引以加速查找 (避免在循环中反复 .loc)
    mol_info_dict = mol_info.set_index("SMILES").to_dict('index')

    print("Step 1/3: Scanning samples and collecting Queries...")
    current_idx = 0
    temp_iter_data = []

    for index, row in tqdm(train_datas.iterrows(), total=len(train_datas), desc="Collecting Queries"):
        smiles = row["SMILES"]
        
        # 使用字典查找代替 DataFrame 查询，速度更快
        mol_row = mol_info_dict.get(smiles)
        
        queries = []
        if mol_row:
            raw_queries = mol_row.get("queries")
            if isinstance(raw_queries, list):
                queries = [q for q in raw_queries if q and isinstance(q, str) and len(q.strip()) > 0]
            elif isinstance(raw_queries, str):
                queries = [raw_queries]
                
        count = len(queries)
        sample_query_ranges.append((current_idx, current_idx + count))
        
        if count > 0:
            all_queries_flat.extend(queries)
            current_idx += count
        
        # 将必要的数据打包，避免在线程中传递整个 DataFrame
        # 注意：这里我们提取 mol_row 的具体字段，避免线程竞争或传递过大对象
        mol_data = {
            "smiles_description": mol_row.get("smiles_description") if mol_row else None,
            "graph_description": mol_row.get("graph_description") if mol_row else None,
            "space_description": mol_row.get("space_description") if mol_row else None
        }
        
        temp_iter_data.append((row, mol_data))

    print(f"Collected {len(all_queries_flat)} queries from {len(train_datas)} samples.")    
    return all_queries_flat, sample_query_ranges, temp_iter_data

def batch_encoding(all_queries_flat, retriever):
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
    return all_embeddings_output

# ==============================================================================
#  核心修改：将处理单个样本的逻辑提取为函数
# ==============================================================================
def process_single_sample(
    data_pack, 
    query_range, 
    all_embeddings_output, 
    all_queries_flat, 
    sub, 
    mask, 
    retriever, 
    refine_cot_prompt
):
    """
    处理单个样本的函数，将被多线程调用。
    """
    row, mol_data = data_pack
    query_start, query_end = query_range

    smiles = row["SMILES"]
    ground_truth_label = row["label"]
    full_cot = row["cot"]
    
    # 从预处理的数据中获取描述
    smiles_description = mol_data["smiles_description"]
    graph_description = mol_data["graph_description"]
    space_description = mol_data["space_description"]
    SMILES_property = row["property"] # 假设 property 在 row 中

    if not smiles_description:
        return None  # 跳过没有信息的样本

    cot_analysis = extract_reasoning_from_cot(full_cot)

    # 1. 计算子结构 (CPU Bound, 但会被其他线程的 I/O 掩盖)
    try:
        contributions, sub_masks = get_substructure_contributions(smiles, sub, mask)
        if contributions is None: 
            return None
        
        valid_sub_smiles, valid_contributions, valid_indices = get_subsmiles_by_mask(
            smiles, sub_masks, contributions
        )
        if valid_sub_smiles is None: 
            valid_sub_smiles, valid_contributions = [], []
        if valid_contributions is not None:
            valid_contributions = [f"{x:.2g}" for x in valid_contributions]
    except Exception as e:
        print(f"Error in substructure calculation for {smiles}: {e}")
        return None

    # 2. 快速检索知识 (Matrix Ops, 线程安全只要 all_embeddings_output 只读)
    if all_embeddings_output and query_end > query_start:
        # 切片提取 - 只要不做 inplace 修改，多线程读是安全的
        current_q_output = {
            'dense_vecs': all_embeddings_output['dense_vecs'][query_start:query_end],
            'lexical_weights': all_embeddings_output['lexical_weights'][query_start:query_end],
            'colbert_vecs': all_embeddings_output['colbert_vecs'][query_start:query_end]
        }
        current_valid_queries = all_queries_flat[query_start:query_end]
        
        # Retriever 内部应该是无状态的计算，如果是 PyTorch 计算，多线程通常可行
        result = retriever.retrieve_with_embeddings(
                    current_q_output, 
                    current_valid_queries, 
                    top_k=GLOBAL_CONFIG.TOP_K_RETRIEVAL, 
                    candidate_top_k=50 
                )
    else:
        result = []

    knowledge_text = build_knowledge_text(result)
        
    # 3. 调用 LLM (I/O Bound - 也是多线程收益最大的地方)
    cot_analysis = remove_decision_anchor(cot_analysis)
    model_input = refine_cot_prompt.format(
        task = GLOBAL_CONFIG.task,
        smiles = smiles,
        SMILES_description = smiles_description,
        SMILES_graph_description = graph_description,
        SMILES_space_description = space_description,
        property_description = SMILES_property,
        valid_sub_smiles = valid_sub_smiles,
        valid_contributions = valid_contributions,
        label = ground_truth_label, 
        cot_original = cot_analysis,
        extracted_knowledge = knowledge_text
    )
    
    try:
        new_cot = llm(model_input, 200, "gpt-5-mini") # 这里的 model name 按需修改
    except Exception as e:
        print(f"LLM Call failed for {smiles}: {e}")
        return None

    # 4. 结果验证
    infer_label = extract_answer(new_cot)
    if infer_label != ground_truth_label:
        print(f"Sample {smiles} inconsistent: {infer_label} vs {ground_truth_label}")
        return None

    think_content, answer_content = extract_think_answer(new_cot)
    
    return {
        "think": think_content,
        "knowledge_text": knowledge_text,
        "answer": answer_content,
        "label": ground_truth_label,
        "smiles": smiles,
        "smiles_description": smiles_description,
        "graph_description": graph_description,
        "space_description": space_description,
        "property": SMILES_property,
    }

def run_concurrent(retriever, all_embeddings_output, all_queries_flat, 
                  sample_query_ranges, temp_iter_data, sub, mask, refine_cot_prompt):
    
    print(f"Step 3/3: Starting concurrent processing with {GLOBAL_CONFIG.MAX_WORKERS} workers...")
    
    results = []
    # 使用锁来确保文件写入安全（如果选择在主线程写则不需要锁，但这里为了实时保存选择主线程写）
    
    # 打开文件准备写入（追加模式）
    # 建议：如果不需要实时写，可以收集完一次性写；但为了防止崩溃丢失，通常建议实时写。
    # 这里我们在 as_completed 循环中由主线程写入，这样就不用在 worker 里加锁了。
    
    with ThreadPoolExecutor(max_workers=GLOBAL_CONFIG.MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_smiles = {}
        for (query_range), (row, mol_data) in zip(sample_query_ranges, temp_iter_data):
            future = executor.submit(
                process_single_sample,
                (row, mol_data),
                query_range,
                all_embeddings_output,
                all_queries_flat,
                sub,
                mask,
                retriever,
                refine_cot_prompt
            )
            future_to_smiles[future] = row["SMILES"]

        # 处理结果
        with open(GLOBAL_CONFIG.output_filename, 'a', encoding='utf-8') as f_out:
            for future in tqdm(as_completed(future_to_smiles), total=len(future_to_smiles), desc="Processing"):
                smiles = future_to_smiles[future]
                try:
                    result = future.result()
                    if result:
                        f_out.write(json.dumps(result, ensure_ascii=False) + '\n')
                        f_out.flush() # 确保写入磁盘
                        results.append(result)
                except Exception as e:
                    print(f"Unhandled exception for {smiles}: {e}")

    return results

def main():
    setup_openai_config()

    train_datas, mol_info, sub, mask = load_datas()
    
    # 简单的去重逻辑，如果不需要可以注释掉
    if os.path.exists(GLOBAL_CONFIG.output_filename):
        print(f"Filtering existing data from {GLOBAL_CONFIG.output_filename}...")
        existing_smiles = set()
        with open(GLOBAL_CONFIG.output_filename, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    existing_smiles.add(json.loads(line)['smiles'])
                except: pass
        train_datas = train_datas[~train_datas['SMILES'].isin(existing_smiles)]
        print(f"Remaining samples: {len(train_datas)}")

    refine_cot_prompt = get_refine_prompt()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    current_knowledge_database = get_current_knowledge_database(GLOBAL_CONFIG.knowledge_save_path)

    # 初始化 Retriever
    retriever = BgeRetriever(model_name=GLOBAL_CONFIG.BGE_MODEL, device=device)
    retriever.create_kb_index(current_knowledge_database)

    # 预处理 Queries
    all_queries_flat, sample_query_ranges, temp_iter_data = gather_all_query(train_datas, mol_info)
    
    # 批量 Encoding (必须在主线程/GPU上完成)
    all_embeddings_output = batch_encoding(all_queries_flat, retriever)

    # 并发执行推理和生成
    run_concurrent(retriever, all_embeddings_output, 
                   all_queries_flat, sample_query_ranges, temp_iter_data,
                   sub, mask, refine_cot_prompt)

if __name__ == "__main__":
    main()