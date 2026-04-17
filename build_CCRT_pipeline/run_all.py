import os
import re
import json
import glob
import shutil
import subprocess
from datetime import datetime

# ----------------------------
# 配置区域
# ----------------------------
DATA_DIR = ""           # 原始数据路径
LOG_DIR = "./logs"            # 日志路径
META_DIR = "./.metadata"      # metadata 保存路径

MAIN_DIR = ""

OUTPUT_DIR = MAIN_DIR + "/outputs"


# pipeline 配置，每一步的具体脚本/参数留空
PIPELINE = [
    {
        "name": "extract smiles and label",
        "script": f"{MAIN_DIR}/tools/extract_smiles_and_label.py",
        "args": ["--input_csv", f"{DATA_DIR}/{{prefix}}_brics_attribution_summary.csv",
                 "--output_csv", f"{OUTPUT_DIR}/{{prefix}}_scaffold_train.csv"]
    },
    {
        "name": "sample_molecule",
        "script": f"{MAIN_DIR}/tools/sample_molecule.py",  # TODO: 填你具体的脚本
        "args": ["--only_des_input_path", f"{OUTPUT_DIR}/{{prefix}}_scaffold_train.csv",
                 "--sampled_output_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train.csv"],
    },
    {
        "name": "filter_substruce_and_clip",
        "script": f"{MAIN_DIR}/tools/filter_substruce.py",  # TODO: 填你具体的脚本
        "args": ["--smiles_dataset_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train.csv",
                 "--sub_path", f"{DATA_DIR}/{{prefix}}_brics_attribution_summary.csv",
                 "--mask_path", f"{DATA_DIR}/{{prefix}}_smask_for_brics.npy",
                 "--output_file_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub.csv"],
    },
    {
        "name": "get_p_des",
        "script": f"{MAIN_DIR}/tools/get_p_desc.py",  # TODO: 填你具体的脚本
        "args": ["--scaffold_input_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub.csv",
                 "--output_file_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub_des.csv"],
    },
    {
        "name": "get_mol_info",
        "script": f"{MAIN_DIR}/tools/get_molecule_information.py",  # TODO: 填你具体的脚本
        "args": ["--only_des_input_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub_des.csv",
                 "--output_file_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub_des_info.json"],
    },
    {
        "name": "gen_cot1",
        "script": f"{MAIN_DIR}/init_cot_generator/generate_init_cot.py",
        "args": ["--smiles_dataset_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub_des.csv",
                 "--mol_info_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub_des_info.json",
                 "--sub_path", f"{DATA_DIR}/{{prefix}}_brics_attribution_summary.csv",
                 "--mask_path", f"{DATA_DIR}/{{prefix}}_smask_for_brics.npy",
                 "--output_file_path", f"{OUTPUT_DIR}/{{prefix}}_cot1.json",
                 "--task", "{prefix}"
                ],
    },
    {
        "name": "extract_rule_correct",
        "script": f"{MAIN_DIR}/rule_extractor/rule_extractor_correct.py",
        "args": ["--all_results_path", f"{OUTPUT_DIR}/{{prefix}}_cot1.json",
                 "--sub_path", f"{DATA_DIR}/{{prefix}}_brics_attribution_summary.csv",
                 "--mask_path", f"{DATA_DIR}/{{prefix}}_smask_for_brics.npy",
                 "--knowledge_save_path", f"{OUTPUT_DIR}/{{prefix}}_knowledge_base.json",
                 "--task", "{prefix}"
                ],
    },
    {
        "name": "extract_rule_incorrect",
        "script": f"{MAIN_DIR}/rule_extractor/rule_extractor_correct.py",
        "args": ["--all_results_path", f"{OUTPUT_DIR}/{{prefix}}_cot1.json",
                 "--sub_path", f"{DATA_DIR}/{{prefix}}_brics_attribution_summary.csv",
                 "--mask_path", f"{DATA_DIR}/{{prefix}}_smask_for_brics.npy",
                 "--knowledge_save_path", f"{OUTPUT_DIR}/{{prefix}}_knowledge_base.json",
                 "--task", "{prefix}"
                ],
    },
    {
        "name": "get_anchor",
        "script": f"{MAIN_DIR}/cot_refiner/get_retrive_anchor.py",
        "args": ["--mol_info_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub_des_info.json",
                 "--task", "{prefix}"
                ],
    },
    {
        "name": "refine_cot",
        "script": f"{MAIN_DIR}/cot_refiner/refine_cot.py",
        "args": ["--train_datas_path", f"{OUTPUT_DIR}/{{prefix}}_cot1.json",
                 "--mol_info_path", f"{OUTPUT_DIR}/{{prefix}}_sampled_scaffold_train_with_sub_des_info.json",
                 "--sub_path", f"{DATA_DIR}/{{prefix}}_brics_attribution_summary.csv",
                 "--mask_path", f"{DATA_DIR}/{{prefix}}_smask_for_brics.npy",
                 "--output_filename", f"{OUTPUT_DIR}/{{prefix}}_cot2.jsonl",
                 "--knowledge_save_path", f"{OUTPUT_DIR}/{{prefix}}_knowledge_base.json",
                 "--task", "{prefix}"
                ],
    }
]

# ----------------------------
# 工具函数
# ----------------------------
def now():
    return datetime.utcnow().isoformat() + "Z"

def ensure_dirs():
    for d in [OUTPUT_DIR, LOG_DIR, META_DIR]:
        os.makedirs(d, exist_ok=True)

def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)

def scan_prefixes(data_dir):
    # 假设三种文件存在才能算有效 prefix
    pattern_summary = os.path.join(data_dir, "*_brics_attribution_summary.csv")
    files = glob.glob(pattern_summary)
    prefixes = [os.path.basename(f).replace("_brics_attribution_summary.csv", "") for f in files]

    # 校验其他两个文件是否存在
    valid_prefixes = []
    for p in prefixes:
        file1 = os.path.join(data_dir, f"{p}_group_for_brics.csv")
        file2 = os.path.join(data_dir, f"{p}_smask_for_brics.npy")
        if os.path.exists(file1) and os.path.exists(file2):
            valid_prefixes.append(p)
    return sorted(valid_prefixes)

def load_or_init_metadata(prefix):
    meta_file = os.path.join(META_DIR, f"{prefix}.json")
    if os.path.exists(meta_file):
        with open(meta_file, "r") as f:
            return json.load(f)
    else:
        meta = {
            "prefix": prefix,
            "pipeline": [{"name": step["name"], "status": "pending", "retries": 0,
                          "log": os.path.join(LOG_DIR, f"{prefix}_{step['name']}.log")}
                         for step in PIPELINE],
            "current_step": 0,
            "overall_status": "pending",
            "last_updated": now()
        }
        atomic_write(meta_file, meta)
        return meta

def update_metadata(prefix, meta):
    meta["last_updated"] = now()
    meta_file = os.path.join(META_DIR, f"{prefix}.json")
    atomic_write(meta_file, meta)

def find_first_incomplete(meta):
    for i, step in enumerate(meta["pipeline"]):
        if step["status"] != "success":
            return i
    return len(meta["pipeline"])

def check_outputs_exist(outputs):
    return all(os.path.exists(o) for o in outputs)

def run_step(step, prefix):
    # 构建输出目录
    out_dir = os.path.join(OUTPUT_DIR, prefix)
    os.makedirs(out_dir, exist_ok=True)

    # 构建命令
    cmd = ["python", "-u", step["script"]] + [arg.format(prefix=prefix) for arg in step["args"]]
    log_path = os.path.join(LOG_DIR, f"{prefix}_{step['name']}.log")
    
    print(f"Running step '{step['name']}' for prefix '{prefix}'")
    with open(log_path, "wb") as logf:
        try:
            ret = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
            success = ret.returncode == 0
            return success
        except subprocess.TimeoutExpired:
            print(f"Step '{step['name']}' for prefix '{prefix}' timed out!")
            return False

# ----------------------------
# 主执行循环
# ----------------------------
def main():
    ensure_dirs()
    prefixes = scan_prefixes(DATA_DIR)
    print(f"Found prefixes: {prefixes}")

    for prefix in prefixes:
        meta = load_or_init_metadata(prefix)
        if meta["overall_status"] == "done":
            print(f"Prefix '{prefix}' already done, skipping.")
            continue
        
        step_idx = find_first_incomplete(meta)
        while step_idx < len(PIPELINE):
            step = PIPELINE[step_idx]
            meta["pipeline"][step_idx]["status"] = "running"
            meta["pipeline"][step_idx]["started_at"] = now()
            update_metadata(prefix, meta)

            success = run_step(step, prefix)

            if success:
                meta["pipeline"][step_idx]["status"] = "success"
                meta["pipeline"][step_idx]["ended_at"] = now()
                step_idx += 1
            else:
                meta["pipeline"][step_idx]["retries"] += 1
                if meta["pipeline"][step_idx]["retries"] > step.get("max_retries", 1):
                    meta["pipeline"][step_idx]["status"] = "failed"
                    meta["overall_status"] = "failed"
                    print(f"Step '{step['name']}' for prefix '{prefix}' failed after max retries.")
                    update_metadata(prefix, meta)
                    break  # go to next prefix
                else:
                    meta["pipeline"][step_idx]["status"] = "pending"
                    print(f"Retrying step '{step['name']}' for prefix '{prefix}' ({meta['pipeline'][step_idx]['retries']} times)")
            update_metadata(prefix, meta)

        # 检查是否全部成功
        if all(s["status"] == "success" for s in meta["pipeline"]):
            meta["overall_status"] = "done"
            update_metadata(prefix, meta)
            print(f"Prefix '{prefix}' pipeline completed successfully.")

if __name__ == "__main__":
    main()
