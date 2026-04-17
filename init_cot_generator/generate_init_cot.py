import os
from requests.exceptions import Timeout
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import json
from langchain.prompts import PromptTemplate
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from prompt.generate_cot_v2 import generate_cot_template

from concurrent.futures import ThreadPoolExecutor, as_completed

from utils.api import llm
from utils.parser import extract_answer_gen
from utils.substruce import get_subsmiles_by_mask, get_substructure_contributions

@dataclass
class Config:
    smiles_dataset_path: str = ""
    mol_info_path: str = ""
    sub_path: str = ""
    mask_path: str = ""
    output_file_path: str = ""
    task: str = ""
    OPENAI_API_KEY: str = ""
    OPENAI_API_BASE: str = ""

def get_config_from_args():
    parser = argparse.ArgumentParser(description="Filter SMILES dataset with substructures")

    parser.add_argument("--smiles_dataset_path", type=str,
                        help="Path to SMILES dataset")

    parser.add_argument("--mol_info_path", type=str,
                        help="Path to molecule information JSON")
    parser.add_argument("--sub_path", type=str,
                        help="Path to substructure contribution file")
    parser.add_argument("--mask_path", type=str,
                        help="Path to mask .npy file")
    parser.add_argument("--output_file_path", type=str,
                        help="Output file path")
    parser.add_argument("--task", type=str,
                        help="Task type, e.g., AhR activity")

    args = parser.parse_args()

    return Config(
        smiles_dataset_path=args.smiles_dataset_path,
        mol_info_path=args.mol_info_path,
        sub_path=args.sub_path,
        mask_path=args.mask_path,
        output_file_path=args.output_file_path,
        task=args.task
    )

GLOBAL_CONFIG = get_config_from_args()

def setup_openai_config():
    os.environ['OPENAI_API_KEY'] = GLOBAL_CONFIG.OPENAI_API_KEY
    os.environ['OPENAI_API_BASE'] = GLOBAL_CONFIG.OPENAI_API_BASE

def load_datas():
    smiles_dataset = pd.read_csv(GLOBAL_CONFIG.smiles_dataset_path)
    mol_info = pd.read_json(GLOBAL_CONFIG.mol_info_path)
    sub = pd.read_csv(GLOBAL_CONFIG.sub_path)
    mask = np.load(GLOBAL_CONFIG.mask_path, allow_pickle=True)
    return smiles_dataset, mol_info, sub, mask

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

def get_gen_prompt():
    generate_cot_prompt = PromptTemplate(
        input_variables = ["task", "smiles", "smiles_description", "graph_description", "space_description", "property", "valid_sub_smiles", "valid_contributions", "label"],
        template=generate_cot_template,
    )
    return generate_cot_prompt

def write_json(buffer, output_file):
    # 检查文件是否存在，若不存在则初始化文件为一个空列表
    if not os.path.exists(output_file):
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump([], f, ensure_ascii=False, indent=4)  # 初始化为空的列表

    # 读取现有内容
    with open(output_file, 'r', encoding='utf-8') as f:
        results = json.load(f)

    # 将当前结果追加到列表中
    results.extend(buffer)

    # 重新写回文件，包含缩进
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

mol_info = None
generate_cot_prompt = None
sub = None
mask = None
def worker(record):
    global mol_info
    global generate_cot_prompt
    global sub
    global mask
    # 全局异常捕获：无论发生什么数据错误，都保证只跳过当前样本，不崩溃主程序
    try:
        smiles = record["SMILES"]
        
        # -------------------------------------------------------
        # [新增检查] 1. 检查 mol_info 是否包含该 SMILES
        # -------------------------------------------------------
        # 查找匹配的行
        matched_info_rows = mol_info[mol_info["SMILES"] == smiles]
        
        if matched_info_rows.empty:
            # 如果 mol_info 里没有这个分子，直接跳过
            # 使用 tqdm.write 避免打乱进度条
            # tqdm.write(f"⚠️ 跳过 (Missing Info): {smiles[:15]}... 不在 mol_info 中")
            return None
            
        # 安全提取第一行数据
        row_info = matched_info_rows.iloc[0]
        smiles_description = row_info.get("smiles_description", "No description")
        graph_description = row_info.get("graph_description", "No description")
        space_description = row_info.get("space_description", "No description")
        
        # 获取 property (假设你的 dataset 里有 Description 列)
        property_text = record.get("Description", "") 

        # -------------------------------------------------------
        # 2. 获取子结构贡献值
        # -------------------------------------------------------
        contributions, sub_masks = get_substructure_contributions(smiles, sub, mask)
        if contributions is None:
            return None

        valid_sub_smiles, valid_contributions, valid_indices = get_subsmiles_by_mask(
            smiles, sub_masks, contributions
        )
        
        if valid_sub_smiles is None or len(valid_sub_smiles) == 0:
            # tqdm.write(f"⚠️ 跳过 (No Substruct): {smiles[:15]}...")
            return None
            
        # 格式化数字
        if valid_contributions is not None:
            valid_contributions = [f"{x:.2g}" for x in valid_contributions]

        # 获取标签
        true_label = record["label"]

        # -------------------------------------------------------
        # 3. 组装 Prompt
        # -------------------------------------------------------
        final_prompt = generate_cot_template.format(
            task=GLOBAL_CONFIG.task,
            smiles=smiles, 
            smiles_description=smiles_description, 
            label="yes" if true_label==1 else "no",
            graph_description=graph_description, 
            space_description=space_description, 
            property=property_text,
            valid_sub_smiles = valid_sub_smiles,
            valid_contributions = valid_contributions
        )

        # -------------------------------------------------------
        # 4. 调用 LLM (自带重试逻辑)
        # -------------------------------------------------------
        while True:
            try:
                cot = llm(input=final_prompt, timeout=10000, model_name="gpt-5-mini-high")
                
                answer = extract_answer_gen(cot)
                if answer is None: 
                    continue # 没生成出answer标签，重试
                
                consistent = "yes"
                label_str = "yes" if true_label == 1 else "no"
                
                if label_str != answer.strip():
                    consistent = "no"
                    # 如果你想丢弃不一致的，就在这里 return None

                return {
                    "SMILES": smiles,
                    "label": label_str,
                    "property": property_text,
                    "smiles_description": smiles_description,
                    "graph_description": graph_description,
                    "space_description": space_description,
                    "cot": cot,
                    "consistent": consistent
                }

            except Timeout:
                continue # 超时重试
            except Exception as llm_e:
                tqdm.write(f"LLM Error: {llm_e}, retrying...")
                continue # LLM其他错误重试

    except Exception as e:
        # 捕捉 worker 内部所有非 LLM 的逻辑错误（比如 key error, index error 等）
        # 打印错误并返回 None，这样主循环就会安全地跳过它，而不是崩溃
        tqdm.write(f"❌ 数据处理错误 (SMILES: {record.get('SMILES', 'Unknown')[:10]}): {e}")
        return None

def gen_cot(
    smiles_dataset
):
    # ==============================
    # [新增代码] 断点续传逻辑 START
    # ==============================
    processed_smiles = set()
    if os.path.exists(GLOBAL_CONFIG.output_file_path):
        try:
            print(f"检测到输出文件 {GLOBAL_CONFIG.output_file_path}，正在读取已完成进度...")
            with open(GLOBAL_CONFIG.output_file_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                # 提取已有数据中的 SMILES
                for item in existing_data:
                    if "SMILES" in item:
                        processed_smiles.add(item["SMILES"])
            print(f"✅ 已成功读取 {len(processed_smiles)} 条历史数据，将自动跳过。")
        except json.JSONDecodeError:
            print("⚠️ 输出文件 JSON 格式错误或为空，将从头开始。")
        except Exception as e:
            print(f"⚠️ 读取输出文件时发生错误: {e}，将从头开始。")

    # 在生成 records 之前，先过滤掉 dataframe 中已经存在的 SMILES
    # 注意：这里利用了 Pandas 的 isin 和取反(~) 操作
    initial_count = len(smiles_dataset)
    smiles_dataset = smiles_dataset[~smiles_dataset["SMILES"].isin(processed_smiles)]
    remaining_count = len(smiles_dataset)

    print(f"原始任务总数: {initial_count}")
    print(f"剩余需执行数: {remaining_count}")
    # ==============================
    # [新增代码] 断点续传逻辑 END
    # ==============================

    # ———— 批量写入配置 ————a
    buffer = []             # 暂存若干条记录
    chunk_size = 10       # 每 1000 条写一次
    # processed_index = 3000	# !!!!!	
    # records = smiles_dataset[processed_index:].to_dict("records")# 变成字典列表 待处理的数据!!!

    records = smiles_dataset.to_dict("records")# 变成字典列表 待处理的数据!!!
    max_workers = 32  # 可根据你的环境 & 限速调整 线程池中的最大线程数

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, rec) for rec in records]# 定义任务列表

        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Generating"):# 按照任务完成的顺序返回结果, 哪个任务先完成就立即返回结果
            result = future.result()
            if result is None:
                print("跳过!")
                continue
            buffer.append(result)

            # 满1000条就写入 CSV
            if len(buffer) >= chunk_size:
                print("***写入文件中...***")
                write_json(buffer, GLOBAL_CONFIG.output_file_path)
                buffer = []  # 清空缓冲区
                print("***写入完成***")

    # 写入剩余未满 1000 条的部分
    if buffer:
        print("***剩余数据写入中...***")
        write_json(buffer, GLOBAL_CONFIG.output_file_path)
        print("***剩余数据写入完毕***")

def main():
    global mol_info
    global generate_cot_prompt
    global sub
    global mask
    setup_openai_config()

    smiles_dataset, mol_info, sub, mask = load_datas()

    generate_cot_prompt = get_gen_prompt()

    gen_cot(smiles_dataset)


if __name__ == "__main__":
    main()
