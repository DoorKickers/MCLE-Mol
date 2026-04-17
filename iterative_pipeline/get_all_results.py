import os
import glob
import re
import json
results_path = ""
log_dir = ""
know_path = ""

def scan_prefixes(data_dir):
    pattern_summary = os.path.join(data_dir, "*_sampled_scaffold_valid.csv")
    files = glob.glob(pattern_summary)
    prefixes = [os.path.basename(f).replace("_sampled_scaffold_valid.csv", "") for f in files]
    return sorted(prefixes)

prefixes = scan_prefixes(results_path)

def parse_report(text: str):
    patterns = {
        "trigger_rate": r"Trigger Rate:\s*([\d.]+)%",
        "total": r"Total Evaluated:\s*(\d+)",
        "auc": r"AUC Score:\s*([\d.]+)",
        "accuracy": r"Accuracy:\s*([\d.]+)",
    }

    result = {}
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            result[key] = float(m.group(1))
        else:
            result[key] = None
    return result

for i in range(1, 4):
    auc = 0
    acc = 0
    rules = 0
    trigger_rate = 0
    cnt = 0
    for prefix in prefixes:
        suffix = f"_get_eval_result_iter{i}.log"
        know = f"_knowledge_iter{i}.json"

        full = os.path.join(log_dir, prefix + suffix)
        full_know = os.path.join(know_path, prefix + know)
        try:
            with open(full, "r", encoding="utf-8") as f:
                text = f.read()
            with open(full_know, "r", encoding="utf-8") as f:
                temp = json.load(f)
        except Exception:
            continue
        cnt += 1
        data = parse_report(text)
        auc += data["auc"]
        acc += data["accuracy"]
        trigger_rate += data["trigger_rate"]
        rules += len(temp["extracted_knowledge"])

    if cnt == 0:
        continue
    print("iter : ", i)
    print("auc : ", auc / cnt)
    print("acc : ", acc / cnt)
    print("rules : ", rules)
    print("trigger rate : ", trigger_rate / cnt)
    print("")



