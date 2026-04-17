import re
import json
from typing import List, Dict, Any
import os

def parse_cot_and_answer_from_response(validation_response: Dict[str, str]) -> Dict[str, str]:
    """
    (修改) 辅助函数：
    1. 直接从 'reasoning_content' 获取 'think_output'。
    2. 从 'content' (即 <answer>yes or no</answer>) 解析 'answer_output'。
    """
    try:
        # 1. 'think_output' 已经由 API 分离
        think_output = validation_response.get("reasoning_content", "")
        
        # 2. 'content' 包含 <answer> 标签
        content_str = validation_response.get("content", "")
        
        # 3. 从 'content_str' 中解析 "yes" 或 "no"
        answer_match = re.search(r"<answer>\s*(yes|no)\s*</answer>", content_str, re.IGNORECASE)
        answer_output = answer_match.group(1).lower().strip() if answer_match else ""

        if not think_output or not answer_output:
            print(f"[Warning] 无法从验证响应中解析 'think' 或 'answer'。")
            print(f"    ... Got reasoning: {think_output[:50]}...")
            print(f"    ... Got content: {content_str}")

        return {
            "think_output": think_output,
            "answer_output": answer_output  # 这将是 "yes" 或 "no"
        }
        
    except Exception as e:
        print(f"[Error] 解析验证响应时出错: {e}")
        return {}

def extract_json_from_llm_output(llm_output: str):
    """从可能包含前后噪音文本的LLM输出中，稳健地提取出唯一的JSON对象。"""
    try:
        start_index = llm_output.find('{')
        end_index = llm_output.rfind('}')
        if start_index != -1 and end_index != -1 and end_index > start_index:
            json_string = llm_output[start_index : end_index + 1]
            data = json.loads(json_string)
            return data
        else:
            print("错误：在文本中找不到有效的JSON对象。")
            return None
    except json.JSONDecodeError as e:
        print(f"错误：解析JSON时失败 - {e}")
        return None

# (新) 辅助函数：用于从 'cot' 字段中提取所需信息
def extract_reasoning_from_cot(cot_string):
    """从完整的 CoT 字符串中提取 <think>...</think> 部分"""
    try:
        match = re.search(r"<think>.*?</think>", cot_string, re.DOTALL)
        if match:
            return match.group(0)
    except Exception:
        pass
    print(f"警告: 未能从 CoT 中提取 <think> 块: {cot_string[:50]}...")
    return cot_string 

def extract_answer_from_cot(cot_string):
    """从完整的 CoT 字符串中提取 <answer>...</answer> 中的答案"""
    try:
        if "<answer>yes</answer>" in cot_string: return "yes"
        if "<answer>no</answer>" in cot_string: return "no"
    except Exception:
        pass
    print(f"警告: 未能从 CoT 中提取 <answer>: {cot_string[:50]}...")
    return "Error"

def extract_answer(text: str):
    """
    从 LLM 回复中提取 <answer>yes/no</answer> 内容。
    若未找到则返回 None。
    """
    match = re.search(r"<answer>\s*(yes|no)\s*</answer>", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None

def remove_decision_anchor(cot_string: str) -> str:
    """
    安全地从 CoT 字符串中删除最后的“Decision:”锚点（不区分大小写）
    及其之后的所有内容。

    此函数会查找最后一次出现的 "decision:" (不区分大小写)，
    并返回该字符串之前的所有内容，同时清除尾部的空白。

    参数:
        cot_string (str): 完整的原始 CoT 字符串。
                          例如: "<think>...Decision: yes</think>"
                          或: "<think>...decision: no</think>"

    返回:
        str: 被截断后的 CoT 字符串，不包含最后的 "Decision:" 部分。
    """
    
    # 1. 创建一个全小写的版本 *仅用于搜索*
    lower_cot_string = cot_string.lower()

    # 2. 搜索最后一次出现的 "\ndecision:"
    #    (rfind() 会返回在 *lower_cot_string* 中的索引)
    decision_index = lower_cot_string.rfind("\ndecision:")

    # 3. 如果没有找到带换行符的, 就查找第一次出现的 "decision:"
    if decision_index == -1:
        decision_index = lower_cot_string.rfind("decision:")

    # 4. 执行截断
    if decision_index != -1:
        # 如果找到了 "decision:"，
        # 我们使用这个索引来 *切片原始的 cot_string* (保留其原始大小写)
        return cot_string[:decision_index].strip()
    else:
        # 5. 如果没有找到 "decision:"，
        # 返回原始字符串
        return cot_string

def extract_think_answer(llm_output_text):
    """
    从LLM的完整回复字符串中安全地提取 <think> 和 <answer> 标签内的内容。

    这个函数被设计为健壮的：
    1. 不区分大小写 (re.IGNORECASE)。
    2. 能处理标签内的多行内容 (re.DOTALL)。
    3. 会自动清除提取内容前后的空白字符 (.strip())。
    4. 如果未找到标签，将为该部分返回 None。

    参数:
        llm_output_text (str): 包含 <think>...</think> 和 <answer>...</answer> 
                               标签的完整LLM回复。

    返回:
        Tuple[Optional[str], Optional[str]]: 
            一个包含两项的元组 (think_content, answer_content)。
            如果未找到相应内容，则该项为 None。
    """
    
    # 初始化返回值为 None
    think_content = None
    answer_content = None

    # [!!] 关键的正则表达式：
    # <think>       - 匹配开始标签 (不区分大小写)
    # (.*?)         - [捕获组 1] 非贪婪地匹配任何字符（包括换行符）
    # </think>      - 匹配结束标签 (不区分大小写)
    #
    # re.IGNORECASE (或 re.I) = 不区分大小写
    # re.DOTALL (或 re.S) = 使 '.' 也能匹配换行符 '\n'
    
    # 编译 <think> 标签的正则表达式
    think_pattern = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
    
    # 编译 <answer> 标签的正则表达式
    answer_pattern = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)

    # --- 提取 <think> 内容 ---
    think_match = think_pattern.search(llm_output_text)
    
    if think_match:
        # group(1) 是第一个捕获组 (即 "...") 部分
        # .strip() 用于删除内容前后的多余空格和换行符
        think_content = think_match.group(1).strip()

    # --- 提取 <answer> 内容 ---
    answer_match = answer_pattern.search(llm_output_text)
    
    if answer_match:
        # .strip() 同样适用
        answer_content = answer_match.group(1).strip()

    # 返回一个包含两项的元组
    return (think_content, answer_content)


def append_dict_to_json_list(new_data: Dict[str, Any], target_filename: str) -> None:
    """
    将一个字典（new_data）追加到一个包含列表的JSON文件（target_filename）中。

    这个函数遵循一个“读取-修改-写入”的循环：
    1. 尝试读取并解析目标JSON文件。
    2. 如果文件不存在、为空或格式损坏，则初始化一个空列表（[]）。
    3. 如果文件内容不是一个列表，则终止操作并报错。
    4. 将新的字典（new_data）追加（.append()）到该列表中。
    5. 将整个更新后的列表（包含新数据）写回（覆盖）原始文件。

    参数:
        new_data (dict): 要追加的新字典数据。
        target_filename (str): 目标JSON文件的路径。
    """
    
    data_list = [] # 默认为一个空列表

    # -------------------------------------------------
    # 1. 读取 (Read) - 并处理边界情况
    # -------------------------------------------------
    try:
        # 尝试以 'r' (只读) 模式打开文件
        # (我们使用 os.path.exists 检查，使逻辑更清晰)
        if os.path.exists(target_filename):
            with open(target_filename, 'r', encoding='utf-8') as f:
                # 尝试加载JSON数据
                data_list = json.load(f)
                
                # [!!] 关键检查：确保加载的数据是一个列表 (list)
                if not isinstance(data_list, list):
                    print(f"错误: 文件 '{target_filename}' 包含的不是一个列表 (list)。")
                    print("无法追加。请检查文件内容。")
                    return # 终止函数

    except json.JSONDecodeError:
        # Case: 文件存在但为空，或格式损坏
        print(f"提示: 文件 '{target_filename}' 为空或格式损坏。将创建一个新列表来覆盖它。")
        data_list = []
    except IOError as e:
        print(f"错误: 无法读取文件 '{target_filename}'. 错误信息: {e}")
        return
    
    # Case: 文件不存在 (os.path.exists(target_filename) 为 False)
    # data_list 保持为 []，这是正确的。
    # 我们将在写入步骤中创建新文件。

    # -------------------------------------------------
    # 2. 修改 (Modify)
    # -------------------------------------------------
    data_list.append(new_data)
    
    # -------------------------------------------------
    # 3. 写入 (Write)
    # -------------------------------------------------
    try:
        # 使用 'w' (写入) 模式打开文件，这将覆盖旧内容（或创建新文件）
        with open(target_filename, 'w', encoding='utf-8') as f:
            # ensure_ascii=False 确保中文字符正确写入（如 “张三”）
            # indent=4 使JSON格式化（漂亮打印，易读）
            json.dump(data_list, f, ensure_ascii=False, indent=4)
        
        print(f"成功: 数据已追加并保存到 '{target_filename}'。")
        
    except IOError as e:
        print(f"错误: 无法写入文件 '{target_filename}'. 错误信息: {e}")
    except Exception as e:
        print(f"发生意外错误: {e}")
    

def parse_eval_output(text: str):
    # print(text)
    reason_match = re.search(r"\[Reasonableness\]\s*(.+)", text)
    score_match = re.search(r"\[Score\]\s*(\d+)", text)
    suggestions_match = re.search(r"\[Revision Suggestions\]\s*([\s\S]+)", text)

    reason = reason_match.group(1).strip() if reason_match else None
    score = int(score_match.group(1)) if score_match else None
    suggestions = suggestions_match.group(1).strip() if suggestions_match else None
    return {"reasonableness": reason, "score": score, "revision_suggestions": suggestions}

def extract_answer_gen(llm_output: str) -> str:
    """
    Extracts the content inside <answer> tags from LLM output.
    Returns the stripped string, or None if not found.
    """
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", llm_output, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None

# -----------------------------------------------------------------------------
# 新增辅助函数：单条文本触发检测
# -----------------------------------------------------------------------------
def check_trigger_logic_single(text: str) -> bool:
    """
    判断单条推理文本是否触发了行为规则。
    逻辑源自 calculate_knowledge_trigger_rate。
    """
    if not text or not isinstance(text, str):
        return False
        
    section_header = "**Knowledge Evaluation**"
    negative_marker = "No retrieved knowledge rules"
    
    # 1. 必须包含 Evaluation 头部
    if section_header in text:
        # 获取该字段之后的内容
        content_after_header = text.split(section_header, 1)[1]
        
        # 2. 检查头部后是否有负面标记
        if negative_marker in content_after_header:
            return False # 有 Header 但被标记为无规则，未触发
        else:
            return True  # 有 Header 且无负面标记，视为触发
            
    return False # 连 Header 都没有，未触发