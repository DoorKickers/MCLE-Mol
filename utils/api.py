from langchain_openai import ChatOpenAI# 用于创建一个LLM大模型对象, .1版本langchain的调用方法
from langchain.schema import HumanMessage, SystemMessage, AIMessage# 用于区别是user发的消息
from langchain.prompts import PromptTemplate
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from tqdm import tqdm

def call_openai_batch_api(problems: List[str], temperature: float):
    """使用OpenAI格式批量调用API"""
    if not problems:
        return []
    
    def single_request(problem: str):
        """发送单条请求"""
        prompt = "You are a helpful assistant."
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"{problem}"}
                ],
                temperature=temperature,
                max_tokens=8192,
                top_p=1,
                timeout=10000,
                extra_body={
                    "stop_token_ids": [151644, 151645, 151643],
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            )

            choice = response.choices[0]
            
            return choice  # 返回有效结果
        except Exception as e:
            print(f"[Error] API调用失败: {str(e)}")
            return None

    responses = []
    with ThreadPoolExecutor(max_workers=BATCH_SIZE) as executor:
        futures = [executor.submit(single_request, problem) for problem in tqdm(problems, total=len(problems), leave=False)]
        for future in futures:
            result = future.result()
            responses.append(result)  # 保持顺序与输入对齐（即使是 None）

    return responses

def llm(input, timeout, model_name, system_prompt=None):
    gpt = ChatOpenAI(model_name=model_name)
    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=input))
    
    response = gpt.invoke(messages, timeout=timeout)
    return response.content

def llm_sync_validation(prompt: str) -> Dict[str, str]:
    """
    (修改) 辅助函数：使用您现有的 `call_openai_batch_api` 
    为验证步骤发送单个同步推理请求。
    
    (!!) 关键：返回一个字典，包含分离的 'reasoning_content' 和 'content'。
    """
    try:
        # 验证必须是确定性的，所以 temperature=0.0
        response_choice = call_openai_batch_api([prompt], temperature=0.0)[0]
        
        if response_choice and response_choice.message:
            return {
                "reasoning_content": response_choice.message.reasoning_content,
                "content": response_choice.message.content
            }
        else:
            print("[Error] llm_sync_validation: API call returned None or empty message")
            return {"reasoning_content": "", "content": ""}
            
    except Exception as e:
        print(f"[Error] llm_sync_validation_error: {e}")
        return {"reasoning_content": "", "content": ""}