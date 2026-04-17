from typing import List, Dict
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