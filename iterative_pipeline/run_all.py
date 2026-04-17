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
SC_DIR = ""
DATA_DIR = ""           # 原始数据路径
SUB_DIR = ""
KNOWLEDGE_DIR = ""
LOG_DIR = "./logs"            # 日志路径
META_DIR = "./.metadata"      # metadata 保存路径

MAIN_DIR = ""

OUTPUT_DIR = MAIN_DIR + "/outputs"

content = "{}"

PIPELINE = [
    {
        "name": "iter0_infer",
        "script": f"{MAIN_DIR}/infer_all_with_know.py",
        "args": [
            "--data_des_path", f"{SC_DIR}/{{prefix}}_train_500_with_des.csv",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--mol_info_path", f"{SC_DIR}/{{prefix}}_train_500_mol_info.json",
            "--knowledge_path", f"{KNOWLEDGE_DIR}/{{prefix}}_knowledge_base.json",
            "--output", f"{DATA_DIR}/{{prefix}}_iter0_infer.json",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "build_knowledge_iter1",
        "function": "only",
    },
    {
        "name": "extract_rule_correct",
        "script": f"{MAIN_DIR}/ML_extract_rule_with_selection_from_correct.py",
        "args": [
            "--infer_data", f"{DATA_DIR}/{{prefix}}_iter0_infer.json",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter1.json",
            "--seed", "42",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "extract_rule_incorrect",
        "script": f"{MAIN_DIR}/ML_extract_rule_with_selection_from_incorrect.py",
        "args": [
            "--infer_data", f"{DATA_DIR}/{{prefix}}_iter0_infer.json",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter1.json",
            "--seed", "42",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "get_eval_result_iter1",
        "script": f"{MAIN_DIR}/eval_mpp.py",
        "args": [
            "--data_des", f"{DATA_DIR}/{{prefix}}_test_100_with_des.csv",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--mol_info_path", f"{DATA_DIR}/{{prefix}}_test_100_mol_info.json",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter1.json",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "iter1_infer",
        "script": f"{MAIN_DIR}/infer_all_with_know.pywrong",
        "args": [
            "--data_des_path", f"{SC_DIR}/{{prefix}}_train_500_with_des.csv",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--mol_info_path", f"{SC_DIR}/{{prefix}}_train_500_mol_info.json",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter1.json",
            "--output", f"{DATA_DIR}/{{prefix}}_iter1_infer.json",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "copy_iter1_database_to_iter2",
        "command": f"cp {DATA_DIR}/{{prefix}}_knowledge_iter1.json {DATA_DIR}/{{prefix}}_knowledge_iter2.json",
    },
    {
        "name": "extract_rule_correct_2",
        "script": f"{MAIN_DIR}/ML_extract_rule_with_selection_from_correct.py",
        "args": [
            "--infer_data", f"{DATA_DIR}/{{prefix}}_iter1_infer.json",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter2.json",
            "--seed", "52",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "extract_rule_incorrect_2",
        "script": f"{MAIN_DIR}/ML_extract_rule_with_selection_from_incorrect.py",
        "args": [
            "--infer_data", f"{DATA_DIR}/{{prefix}}_iter1_infer.json",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter2.json",
            "--seed", "52",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "get_eval_result_iter2",
        "script": f"{MAIN_DIR}/eval_mpp.py",
        "args": [
            "--data_des", f"{DATA_DIR}/{{prefix}}_test_100_with_des.csv",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--mol_info_path", f"{DATA_DIR}/{{prefix}}_test_100_mol_info.json",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter2.json",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "iter2_infer",
        "script": f"{MAIN_DIR}/infer_all_with_know.pywrong",
        "args": [
            "--data_des_path", f"{SC_DIR}/{{prefix}}_train_500_with_des.csv",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--mol_info_path", f"{SC_DIR}/{{prefix}}_train_500_mol_info.json",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter2.json",
            "--output", f"{DATA_DIR}/{{prefix}}_iter2_infer.json",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "copy_iter2_database_to_iter3",
        "command": f"cp {DATA_DIR}/{{prefix}}_knowledge_iter2.json {DATA_DIR}/{{prefix}}_knowledge_iter3.json",
    },
    {
        "name": "extract_rule_correct_3",
        "script": f"{MAIN_DIR}/ML_extract_rule_with_selection_from_correct.py",
        "args": [
            "--infer_data", f"{DATA_DIR}/{{prefix}}_iter2_infer.json",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter3.json",
            "--seed", "62",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "extract_rule_incorrect_3",
        "script": f"{MAIN_DIR}/ML_extract_rule_with_selection_from_incorrect.py",
        "args": [
            "--infer_data", f"{DATA_DIR}/{{prefix}}_iter2_infer.json",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter3.json",
            "--seed", "62",
            "--task", "{prefix}"
        ],
    },
    {
        "name": "get_eval_result_iter3",
        "script": f"{MAIN_DIR}/eval_mpp.py",
        "args": [
            "--data_des", f"{DATA_DIR}/{{prefix}}_test_100_with_des.csv",
            "--sub_path", f"{SUB_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
            "--mask_path", f"{SUB_DIR}/{{prefix}}_smask_for_brics.npy",
            "--mol_info_path", f"{DATA_DIR}/{{prefix}}_test_100_mol_info.json",
            "--knowledge_path", f"{DATA_DIR}/{{prefix}}_knowledge_iter3.json",
            "--task", "{prefix}"
        ],
    },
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
    pattern_summary = os.path.join(data_dir, "*_restored_brics_attribution_summary.csv")
    files = glob.glob(pattern_summary)
    prefixes = [os.path.basename(f).replace("_restored_brics_attribution_summary.csv", "") for f in files]

    # 校验其他两个文件是否存在
    valid_prefixes = []
    for p in prefixes:
        file1 = os.path.join(data_dir, f"{p}_group_for_brics.csv")
        file2 = os.path.join(data_dir, f"{p}_smask_for_brics.npy")
        # print("file 1 : ", file1)
        # print("file 2 : ", file2)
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

def init_empty_knowledge(prefix):
    path = os.path.join(DATA_DIR, f"{prefix}_knowledge_iter1.json")
    # os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:
        json.dump({}, f, indent=2)

def run_step(step, prefix):
    # 构建输出目录
    out_dir = os.path.join(OUTPUT_DIR, prefix)
    os.makedirs(out_dir, exist_ok=True)

    # 构建命令
    if step.get("function", None) is not None:
        init_empty_knowledge(prefix)
        return True

    if step.get("command", None) is None:
        cmd = ["python", "-u", step["script"]] + [arg.format(prefix=prefix) for arg in step["args"]]
    else :
        command = step["command"].format(
            prefix=prefix
        )

        cmd = command.split(" ")
        # cmd = step["command"].split(" ")
        print(cmd)
    log_path = os.path.join(LOG_DIR, f"{prefix}_{step['name']}.log")
    
    print(f"Running step '{step['name']}' for prefix '{prefix}'")
    with open(log_path, "wb") as logf:
        try:
            ret = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
            print("return code is ", ret.returncode)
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
    prefixes = scan_prefixes(SUB_DIR)
    print(f"Found prefixes: {prefixes}")

    for prefix in prefixes:
        # prefix = "tox21"
        meta = load_or_init_metadata(prefix)
        # meta["overall_status"] = "pending"
        # print(step)
        # continue
        # for idx in range(0, len(PIPELINE) - 1):
            # meta["pipeline"][idx]["status"] = "success"
            # meta["pipeline"].append({"name": step["name"], "status": "pending", "retries": 0,
            #                 "log": os.path.join(LOG_DIR, f"{prefix}_{step['name']}.log")})
        if meta["overall_status"] == "done":
            print(f"Prefix '{prefix}' already done, skipping.")
            continue
        
        # step_idx = len(PIPELINE) - 1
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
                if meta["pipeline"][step_idx]["retries"] > step.get("max_retries", 0):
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
