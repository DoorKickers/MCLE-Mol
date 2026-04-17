import json
import re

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
    try:
        with open(kb_file_path, "r", encoding="utf-8") as f:
            kb_data = json.load(f)
    except Exception as e:
        kb_data = {}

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
            print(f"✅ Added new knowledge: {new_id} ({reason})")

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
                    print(f"🔄 Merged knowledge: {target_id} ({reason})")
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

def build_knowledge_text(knowledge_list):
    knowledge_blocks = []
    for i, item in enumerate(knowledge_list, start=1):
        rule = item["rule"]
        trigger = rule.get("trigger_condition", "").strip()
        statement = rule.get("principle_statement", "").strip()
        expected_decision_effect = rule.get("expected_decision_effect", "").strip()
        adaptive_weighting_guideline = rule.get("adaptive_weighting_guideline", "").strip()

        block = f"knowledge {i}:\ntrigger: {trigger}\nstatement: {statement}\nexpected_decision_effect: {expected_decision_effect}\nadaptive_weighting_guideline: {adaptive_weighting_guideline}"
        knowledge_blocks.append(block)

    return "\n\n".join(knowledge_blocks)