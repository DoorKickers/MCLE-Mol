import torch
from typing import Dict, Any, Tuple

import pandas as pd
from tqdm import tqdm
import concurrent.futures
import os
from langchain.prompts import PromptTemplate
import json
import argparse
from dataclasses import dataclass
from prompt.get_anchor import get_anchor_template

from utils.api import llm

@dataclass
class Config:
    mol_info_path: str = ""
    task: str = ""
    MAX_WORKERS: int = 32 
    OPENAI_API_KEY: str = ""
    OPENAI_API_BASE: str = ""

def get_config_from_args():
    parser = argparse.ArgumentParser()

    # 只解析这四个
    parser.add_argument("--mol_info_path", type=str)
    parser.add_argument("--task", type=str)

    args = parser.parse_args()

    # 只覆盖这四个参数，其余保持默认值
    return Config(
        mol_info_path=args.mol_info_path,
        task=args.task,
    )

GLOBAL_CONFIG = get_config_from_args()

def setup_openai_config():
    os.environ['OPENAI_API_KEY'] = GLOBAL_CONFIG.OPENAI_API_KEY
    os.environ['OPENAI_API_BASE'] = GLOBAL_CONFIG.OPENAI_API_BASE

def load_datas():
    train_datas = pd.read_json(GLOBAL_CONFIG.mol_info_path)
    indexed_records = list(train_datas.to_dict('index').items())
    return indexed_records

def get_get_anchor_prompt():
    get_anchor_prompt = PromptTemplate(
        input_variables = ["task", "smiles", "ground_truth_label", "predicted_label", "SMILES_description", "SMILES_graph_description", 
                            "valid_sub_smiles", "valid_contributions", "SMILES_space_description", "SMILES_property", "cot_analysis"],
        template=get_anchor_template,
    )
    return get_anchor_prompt

mol_info_dict = None
retriever = None
get_anchor_prompt = None
def process_row_with_index(args: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
    """
    接收 (index, row) 元组，处理完后返回 (index, updated_row)。
    传入 index 是为了最后能按原始顺序还原数据。
    """
    index, row_data = args
    new_row = row_data.copy() # 复制原始数据，确保不丢失原有字段
    COLUMN_MAPPING = {
        "smiles": "SMILES",                      # 假设 DataFrame 中有一列名为 'smiles'
        "molecular_description": "smiles_description",  # 假设 DataFrame 中有一列名为 'description'
        "graph_desc": "graph_description",                    # 假设 'Graph Topology' 对应 DataFrame 中的 'fact'
        "space_desc": "space_description",               # 假设 'Spatial Conformation' 对应 DataFrame 中的 'substruct'
        "property_desc": "property"            # 假设 'Physicochemical Properties' 对应 DataFrame 中的 'properties'
    }
    
    try:
        # 1. 构造Prompt
        input_vars = {
            "task": GLOBAL_CONFIG.task,
            "smiles": row_data.get(COLUMN_MAPPING["smiles"], ""),
            "molecular_description": row_data.get(COLUMN_MAPPING["molecular_description"], ""),
            "graph_desc": row_data.get(COLUMN_MAPPING["graph_desc"], ""),
            "space_desc": row_data.get(COLUMN_MAPPING["space_desc"], ""),
            "property_desc": str(row_data.get(COLUMN_MAPPING["property_desc"], ""))
        }
        print("DEBUG : ", input_vars["smiles"])
        formatted_prompt = get_anchor_prompt.format(**input_vars)

        # 2. 调用LLM
        response = llm(formatted_prompt, timeout=10000, model_name="gpt-4.1-mini")
        
        if not response:
            raise ValueError("Empty response")

        # 3. 解析JSON
        clean_content = response.strip()
        if clean_content.startswith("```"):
            clean_content = clean_content.strip("`").replace("json", "").strip()
        
        hypotheses = json.loads(clean_content)

        new_row["queries"] = hypotheses.get("queries", "")
        
    except Exception as e:
        new_row["queries"] = "ERROR"
    
    return index, new_row

def get_anchor(indexed_records):
    results_buffer = []
    
    print(f"Processing with {GLOBAL_CONFIG.MAX_WORKERS} threads...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=GLOBAL_CONFIG.MAX_WORKERS) as executor:
        # 提交任务
        futures = [executor.submit(process_row_with_index, record) for record in indexed_records]
        
        # 使用 tqdm 显示进度
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Updating"):
            try:
                idx, updated_row = future.result()
                results_buffer.append((idx, updated_row))
            except Exception as e:
                print(f"Thread Error: {e}")

    # --- 关键步骤：恢复顺序 ---
    print("Sorting results to match original order...")
    # 根据 index 从小到大排序
    results_buffer.sort(key=lambda x: x[0])
    
    # 提取排序后的数据字典
    sorted_data = [item[1] for item in results_buffer]
    
    # 创建 DataFrame
    final_df = pd.DataFrame(sorted_data)
    
    # --- 覆盖保存 ---
    print(f"Overwriting original file: {GLOBAL_CONFIG.mol_info_path}")
    
    # 正式保存
    final_df.to_json(GLOBAL_CONFIG.mol_info_path, orient='records', indent=4)
    
    print("Done. Preview of new fields:")

def main():
    global get_anchor_prompt
    setup_openai_config()

    indexed_records = load_datas()

    get_anchor_prompt = get_get_anchor_prompt()

    device = torch.device("cuda")

    get_anchor(indexed_records)

if __name__ == "__main__":
    main()
