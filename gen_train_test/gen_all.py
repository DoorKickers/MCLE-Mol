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
# OUTPUT_DIR = "./outputs"      # 输出路径
LOG_DIR = "./logs"            # 日志路径
META_DIR = "./.metadata"      # metadata 保存路径

MAIN_DIR = ""

OUTPUT_DIR = MAIN_DIR + "/outputs_train_new"


# pipeline 配置，每一步的具体脚本/参数留空
PIPELINE = [
    {
        "name": "extract train smiles and label",
        "script": f"{MAIN_DIR}/tools/extract_smiles_and_label.py",
        "args": ["--input_csv", f"{DATA_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
                 "--output_csv", f"{OUTPUT_DIR}/{{prefix}}_train_all.csv",
                 "--split", "training"]
    },
    {

        "name": "sample train molecule",
        "script": f"{MAIN_DIR}/sample_datas_for_train_mini-test.py",
        "args": ["--csv_path", f"{OUTPUT_DIR}/{{prefix}}_train_all.csv",
                 "--output_path", f"{OUTPUT_DIR}/{{prefix}}_train_500.csv",
                 "--n_sample", "500",
                 "--n_minor", "200"]
    },
    {
        "name": "get_p_des train",
        "script": f"{MAIN_DIR}/tools/get_p_desc.py",  # TODO: 填你具体的脚本
        "args": ["--scaffold_input_path", f"{OUTPUT_DIR}/{{prefix}}_train_500.csv",
                 "--output_file_path", f"{OUTPUT_DIR}/{{prefix}}_train_500_with_des.csv"],
    },
    {
        "name": "get_global_info train",
        "script": f"{MAIN_DIR}/tools/get_molecule_information.py",  # TODO: 填你具体的脚本
        "args": ["--only_des_input_path", f"{OUTPUT_DIR}/{{prefix}}_train_500_with_des.csv",
                 "--output_file_path", f"{OUTPUT_DIR}/global_train_all_mol_info.json"],
    },
    {
        "name": "extract_mol_info train",
        "script": f"",  # TODO: 填你具体的脚本
        "args": ["--mol_info_path", f"{OUTPUT_DIR}/global_train_all_mol_info.json",
                 "--csv_path", f"{OUTPUT_DIR}/{{prefix}}_train_500_with_des.csv",
                 "--output_path", f"{OUTPUT_DIR}/{{prefix}}_train_500_mol_info.json"],
    },
    {
        "name": "get_anchor train",
        "script": f"{MAIN_DIR}/cot_refiner/get_retrive_anchor.py",
        "args": ["--mol_info_path", f"{OUTPUT_DIR}/{{prefix}}_train_500_mol_info.json",
                 "--task", "{prefix}"
                ],
    },
    {
        "name": "extract test smiles and label",
        "script": f"{MAIN_DIR}/tools/extract_smiles_and_label.py",
        "args": ["--input_csv", f"{DATA_DIR}/{{prefix}}_restored_brics_attribution_summary.csv",
                 "--output_csv", f"{OUTPUT_DIR}/{{prefix}}_test_all.csv",
                 "--split", "test"]
    },
    {

        "name": "sample test molecule",
        "script": f"{MAIN_DIR}/sample_datas_for_train_mini-test.py",
        "args": ["--csv_path", f"{OUTPUT_DIR}/{{prefix}}_test_all.csv",
                 "--output_path", f"{OUTPUT_DIR}/{{prefix}}_test_100.csv",
                 "--n_sample", "100",
                 "--n_minor", "40"]
    },
    {
        "name": "get_p_des test",
        "script": f"{MAIN_DIR}/tools/get_p_desc.py",  # TODO: 填你具体的脚本
        "args": ["--scaffold_input_path", f"{OUTPUT_DIR}/{{prefix}}_test_100.csv",
                 "--output_file_path", f"{OUTPUT_DIR}/{{prefix}}_test_100_with_des.csv"],
    },
    {
        "name": "extract_mol_info test",
        "script": f"",  # TODO: 填你具体的脚本
        "args": ["--mol_info_path", f"",
                 "--csv_path", f"{OUTPUT_DIR}/{{prefix}}_test_100_with_des.csv",
                 "--output_path", f"{OUTPUT_DIR}/{{prefix}}_test_100_mol_info.json"],
    }
    # TODO: 可以继续增加 pipeline 步骤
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
            print("[CMD] : ", " ".join(cmd))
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
        print("len : ", len(PIPELINE))
        while step_idx < len(PIPELINE):
            print(step_idx)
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
