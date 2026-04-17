import os
from langchain_openai import ChatOpenAI# 用于创建一个LLM大模型对象, .1版本langchain的调用方法
from langchain.schema import HumanMessage, SystemMessage# 用于区别是user发的消息
from langchain.prompts import PromptTemplate
from requests.exceptions import Timeout
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import json
import re
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import Counter
import itertools
import networkx as nx
import argparse
from dataclasses import dataclass

@dataclass
class Config:
    only_des_input_path: str = ""
    output_file_path: str = ""
    OPENAI_API_KEY: str = ""
    OPENAI_API_BASE: str = ""

def get_config_from_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only_des_input_path",
        type=str,
        required=True,
        help="Path to SMILES dataset",
    )

    parser.add_argument(
        "--output_file_path",
        type=str,
        required=True,
        help="Output JSON file path",
    )

    args = parser.parse_args()

    # 只传前两个字段，key/base 使用默认值
    return Config(
        only_des_input_path=args.only_des_input_path,
        output_file_path=args.output_file_path,
    )

GLOBAL_CONFIG = get_config_from_args()

os.environ['OPENAI_API_KEY'] = GLOBAL_CONFIG.OPENAI_API_KEY
os.environ['OPENAI_API_BASE'] = GLOBAL_CONFIG.OPENAI_API_BASE

model_name="gpt-4.1-mini"
gpt = ChatOpenAI(model_name=model_name)

def llm(input, timeout, system_prompt=None):
    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=input))
    
    response = gpt.invoke(messages, timeout=timeout)
    return response.content

def parse_llm_molecular_response(response_text: str) -> dict:
    """
    从LLM生成的字符串中解析并抽取出关于分子的三种描述。

    该函数期望输入字符串包含三个特定的XML风格标签：
    <SMILES>, <GRAPH>, 和 <SPACE>。它会抽取出这些标签内部的文本内容。

    Args:
        response_text: 来自LLM的完整字符串响应。

    Returns:
        一个包含抽取后内容的字典，键为:
        'smiles_desc', 'graph_desc', 'space_desc'。
        如果输入字符串格式不正确或找不到对应的标签，
        字典中对应的值将为 None。
    """
    # 定义一个正则表达式模式来捕获三个标签内的所有内容。
    # re.DOTALL 参数是关键，它允许 `.` 匹配包括换行符在内的任意字符。
    # \s* 用于匹配标签之间可能存在的任意空白字符（如空格、换行符）。
    pattern = re.compile(
        r"<SMILES>(.*?)</SMILES>\s*<GRAPH>(.*?)</GRAPH>\s*<SPACE>(.*?)</SPACE>",
        re.DOTALL
    )

    # 在输入的文本中搜索该模式
    match = pattern.search(response_text)

    # 如果成功找到匹配项
    if match:
        # match.group(1) 对应第一个括号 (.*?) 捕获的内容
        # .strip() 用于移除内容两端的空白字符
        smiles_desc = match.group(1).strip()
        graph_desc = match.group(2).strip()
        space_desc = match.group(3).strip()
        
        return {
            "smiles_desc": smiles_desc,
            "graph_desc": graph_desc,
            "space_desc": space_desc,
        }
    else:
        # 如果没有找到匹配项，返回一个所有值为None的字典，表示解析失败
        return None
    
def parse_property_text(text_data: str) -> dict:
    properties = {}
    if not text_data: return properties
    parts = text_data.split(',')
    for part in parts:
        if ' is ' in part:
            key, val = part.strip().split(' is ', 1)
            properties[key.strip()] = val.strip()
    return properties

def get_atom_environment_stats(mol) -> str:
    """
    【纯图论算法】提取结构复杂度特征
    完全替代 SMARTS 匹配，通过遍历原子属性判断。
    通用性：100% (适用于任何元素、任何连接方式)
    """
    complexity_features = []
    
    # 1. 季碳中心 (Quaternary Carbon) - 纯算法判断
    # 定义：碳原子，且连接数(Degree)为4
    quat_count = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == 'C' and atom.GetDegree() == 4:
            quat_count += 1
    
    if quat_count > 0:
        complexity_features.append(f"Contains {quat_count} Quaternary Carbon Center(s) (High Steric Bulk)")

    # 2. 螺环原子 (Spiro Atoms) - 使用 RDKit 内置描述符算法
    # 定义：一个原子同时属于两个不同的环
    spiro_count = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    if spiro_count > 0:
        complexity_features.append(f"Contains {spiro_count} Spiro Atom(s) (Twisted Topology)")
    
    # 3. 手性中心 (Chiral Centers) - 使用 RDKit 内置算法
    stereo_count = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    if stereo_count > 0:
        complexity_features.append(f"Contains {stereo_count} Stereocenter(s) (3D Complexity)")

    return " | ".join(complexity_features) if complexity_features else "Standard Connectivity"

def analyze_rings_purely(mol, atom_rings):
    """
    【纯属性分析】动态描述环特征
    不依赖任何预定义的环名称（如 Sulfolane），只描述客观属性。
    """
    descriptions = []
    for ring_indices in atom_rings:
        # A. 尺寸
        size = len(ring_indices)
        
        # B. 芳香性 (基于原子属性)
        is_aromatic = all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring_indices)
        type_str = "Aromatic" if is_aromatic else "Aliphatic"
        
        # C. 杂原子成分 (基于元素符号)
        heteroatoms = set()
        for idx in ring_indices:
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetSymbol() != 'C':
                heteroatoms.add(atom.GetSymbol())
        
        if not heteroatoms:
            comp_str = "Carbocycle"
        else:
            sorted_hetero = sorted(list(heteroatoms))
            comp_str = f"Heterocycle (containing {', '.join(sorted_hetero)})"
            
        descriptions.append(f"{size}-membered {type_str} {comp_str}")
    return descriptions

def get_universal_topology_stats(mol) -> str:
    """
    【通用分子特征提取器 - 纯算法版】
    """
    # --- 1. 环的图论普查 ---
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    total_rings = len(atom_rings)
    
    all_ring_sizes = [len(r) for r in atom_rings]
    all_ring_sizes.sort()
    ring_sizes_str = ", ".join([f"{s}-membered" for s in all_ring_sizes]) if all_ring_sizes else "No rings"
    
    aromatic_count = rdMolDescriptors.CalcNumAromaticRings(mol)
    aliphatic_count = rdMolDescriptors.CalcNumAliphaticRings(mol)
    
    # --- 2. 连接性架构 (NetworkX 图算法) ---
    connectivity_desc = "Acyclic (No Rings)"
    if total_rings > 0:
        if total_rings == 1:
            connectivity_desc = "Monocyclic"
        else:
            # 纯数学方法：构建环的邻接矩阵
            G = nx.Graph()
            G.add_nodes_from(range(total_rings))
            for i, j in itertools.combinations(range(total_rings), 2):
                # 集合交集算法：有交集即为连通
                if not set(atom_rings[i]).isdisjoint(set(atom_rings[j])):
                    G.add_edge(i, j)
            
            clusters = list(nx.connected_components(G))
            max_cluster_size = max([len(c) for c in clusters]) if clusters else 0
            
            if len(clusters) == total_rings:
                connectivity_desc = "Isolated rings connected by linkers"
            elif max_cluster_size == total_rings:
                connectivity_desc = "Fully Fused/Polycyclic System"
            else:
                connectivity_desc = "Mixed Architecture (Fused clusters + Isolated rings)"

    # --- 3. 结构复杂度 (调用上面的纯算法函数) ---
    complexity_str = get_atom_environment_stats(mol)

    # --- 4. 核心骨架动态分析 (Murcko分解 + 动态描述) ---
    core_desc_list = []
    core_scaffold_sizes_str = "No Core Rings"
    try:
        core_mol = MurckoScaffold.GetScaffoldForMol(mol)
        if core_mol and core_mol.GetNumAtoms() > 0:
            c_rings = core_mol.GetRingInfo().AtomRings()
            
            # 记录骨架环大小
            c_sizes = [len(r) for r in c_rings]
            c_sizes.sort()
            if c_sizes:
                core_scaffold_sizes_str = ", ".join([f"{s}-membered" for s in c_sizes])
            
            # 动态生成描述
            core_desc_list = analyze_rings_purely(core_mol, c_rings)
        else:
            core_desc_list.append("Acyclic / Linear Chain")
    except:
        pass
    core_identity_str = " | ".join(core_desc_list)

    # --- 5. 原子成分统计 ---
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
    atom_counts = Counter(atoms)
    heteroatom_str = ", ".join([f"{k}: {v}" for k, v in atom_counts.items() if k not in ['C', 'H']])

    return f"""
[UNIVERSAL STRUCTURAL FACTS] (GROUND TRUTH)
- Total Ring Count: {total_rings}
- All Ring Sizes: {ring_sizes_str}
- Ring Types: {aromatic_count} Aromatic, {aliphatic_count} Aliphatic
- Connectivity Architecture: {connectivity_desc}
- Structural Complexity: {complexity_str}
- Core Scaffold Ring Sizes: {core_scaffold_sizes_str}
- Core Scaffold Analysis: {core_identity_str}
- Heteroatom Composition: {heteroatom_str}
"""

def get_rich_molecular_context(smiles: str, property_text: str) -> str:
    user_props = parse_property_text(property_text)
    mol = Chem.MolFromSmiles(smiles)
    if not mol: return "Error"
    mol_3d = Chem.AddHs(mol)
    
    # 3D 计算 (纯数学计算，天然通用)
    threed_info = []
    try:
        params = AllChem.ETKDGv3()
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, params) == 0:
            AllChem.MMFFOptimizeMolecule(mol_3d)
            pmi1 = rdMolDescriptors.CalcPMI1(mol_3d)
            pmi2 = rdMolDescriptors.CalcPMI2(mol_3d)
            pmi3 = rdMolDescriptors.CalcPMI3(mol_3d)
            npr1 = pmi1 / pmi3 if pmi3!=0 else 0
            npr2 = pmi2 / pmi3 if pmi3!=0 else 0
            shape = "Globular"
            if npr1 + npr2 < 1.1: shape = "Rod-like"
            elif npr1 < 0.5 and npr2 > 0.5: shape = "Disk-like"
            threed_info.append(f"- Calculated Shape Class: {shape}")
            threed_info.append(f"- NPR1/NPR2: {npr1:.2f}, {npr2:.2f}")
        else:
            threed_info.append("- 3D Conformation: Failed")
    except:
        threed_info.append("- 3D Calculation Error")

    universal_facts = get_universal_topology_stats(mol)

    context = []
    context.append("### MOLECULAR FACT SHEET ###")
    context.append(universal_facts)
    context.append(f"\n[Input Data]\n- SMILES: {smiles}")
    context.append("\n[User Provided Properties]")
    for k, v in user_props.items(): context.append(f"- {k}: {v}")
    context.append("\n[Calculated 3D Features]")
    context.extend(threed_info)
    
    return "\n".join(context)

datas = pd.read_csv(GLOBAL_CONFIG.only_des_input_path)
template = """
Role: You are an expert Computational Chemist and Medicinal Chemist.

Task: Analyze the provided [Molecular Fact Sheet] to generate a description focused on **Geometric Topology**, **Electronic Properties**, and **Structural Liabilities**.

**OBJECTIVE**: The output will be used as a structured text feature for AI models predicting:
1. **Bioactivity** (Target binding, Enzyme inhibition).
2. **ADMET** (Permeability, Solubility, Metabolism).
3. **Tox/Safety** (Reactivity, Off-target effects).

**UNIVERSAL ANTI-HALLUCINATION RULES**:
1. **NO SMILES RECONSTRUCTION**: NEVER attempt to generate or "guess" SMILES strings.
2. **Fact Adherence**: The section **[UNIVERSAL STRUCTURAL FACTS]** is the absolute ground truth. Align your description strictly with the listed Ring Counts, Sizes, and Complexity.
3. **Conceptual & Global Description**: 
   - Since specific substituent positions are not listed in the facts, describe functional groups (e.g., Fluorine, Amines) **collectively** or **globally**. 
   - Do NOT guess which specific ring bears which substituent (e.g., avoid saying "Ring A has a Fluorine" unless you are certain; instead say "The scaffold is substituted with Fluorine").

Instructions:
Output ONLY the three XML sections.

Content Requirements:

1. <SMILES>
   **Goal**: Electronic Nature & Physicochemical Drivers
   - **Identity**: Classify the molecule based on [Core Scaffold Analysis] (e.g., "A molecule featuring a [Insert Core Desc] core"). Mention Formula and Charge.
   - **Electronic Profile**: Analyze the **collective** impact of functional groups from [Heteroatom Composition].
     - *Reasoning*: Explain how the presence of electronegative atoms (F, O, N, Cl) **globally** modulates the electronic surface (polarity) or creates **reactive centers** (relevant for Tox), without assigning them to specific rings.
   - **ADMET**: Relate LogP and TPSA to **membrane permeability** and **solubility**.

2. <GRAPH>
   **Goal**: Geometric Skeleton & Pharmacophore
   - **Ring Census**: State Ring Count and Types from facts.
   - **Architecture**: Describe connectivity using [Connectivity Architecture] (Isolated vs. Fused/Mixed).
   - **Complexity**: If [Structural Complexity] lists features like "Quaternary Carbons" or "Spiro Atoms", highlight them.
     - *Reasoning*: Explain how these features introduce **rigidity** (good for binding specificity) or **metabolic stability** (blocking metabolic sites).
   - **Scaffold**: Describe the central framework using [Core Scaffold Analysis]. Mention that side chains extend from this core.

3. <SPACE>
   **Goal**: 3D Shape, Selectivity & Entropy
   - **Shape**: Use 'Calculated Shape Class' to describe the molecular envelope.
   - **Complexity & Selectivity**: Interpret 'Fraction CSP3'.
     - >0.4: "Escapes flatland" -> Higher geometric complexity often improves **target selectivity** (SIDER).
     - <0.3: Planar/Aromatic dominated -> Potential for **promiscuous binding** (stacking).
   - **Dynamics**: Use 'Rotatable Bond Count' to discuss the **entropic cost** of binding vs. induced fit capability.

Input Data:
{molecular_context}
"""

prompt = PromptTemplate(
    input_variables = ["molecular_context"],
    template=template,
)

already_has = []
if os.path.exists(GLOBAL_CONFIG.output_file_path):
    with open(GLOBAL_CONFIG.output_file_path, "r") as f:
        already_has = json.load(f)
vis = {}
for data in already_has:
    vis[data["SMILES"]] = 1

def worker(record):# 每个线程的工作函数
    smiles = record["SMILES"]
    des = record["Description"]
    context = get_rich_molecular_context(smiles, des)
    final_prompt = prompt.format(molecular_context=context)

    if smiles in vis.keys():
        return 0

    # return None
    # print(final_prompt)

    # 调用llm
    while True:
        try:
            # 调用llm
            response = llm(input=final_prompt,timeout=100)
            # print(response)

            # 提取内容
            parsed_data = parse_llm_molecular_response(response_text=response)
            if parsed_data is None:
                return None

            # 2. 从字典中按键名提取值
            smiles_desc = parsed_data["smiles_desc"]
            graph_desc = parsed_data["graph_desc"]
            space_desc = parsed_data["space_desc"]

            # print(response.content)
            return {
                "SMILES":     record["SMILES"],
                "property": record["Description"],
                "smiles_description": smiles_desc,
                "graph_description": graph_desc,
                "space_description": space_desc,
            }  # 如果成功，跳出循环
        except Timeout:
            print("请求超时")
            continue# 继续循环, 重试
        except Exception as e:  # 捕获所有异常
            print(f"调用 LLM 时出错: {e}, 重试中...")
            continue  # 继续循环，重试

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

output_file = GLOBAL_CONFIG.output_file_path# !!!!!!!!!!!!!
# ———— 批量写入配置 ————a
buffer = []             # 暂存若干条记录
chunk_size = 10       # 每 1000 条写一次
processed_index = -1	# !!!!!	
records = datas.to_dict("records")# 变成字典列表 待处理的数据!!!
# records = datas_to_process.to_dict("records")# 变成字典列表 待处理的数据!!!
max_workers = 24  # 可根据你的环境 & 限速调整 线程池中的最大线程数

with ThreadPoolExecutor(max_workers=max_workers) as executor:
    futures = [executor.submit(worker, rec) for rec in records]# 定义任务列表

    for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Generating"):# 按照任务完成的顺序返回结果, 哪个任务先完成就立即返回结果
        result = future.result()
        if result == 0:
            print("已经处理过了, 跳过")
            continue
        if result is None:
            print("为空, 跳过!")
            continue
        buffer.append(result)

        # 满1000条就写入 CSV
        if len(buffer) >= chunk_size:
            print("***写入文件中...***")
            write_json(buffer, output_file)
            buffer = []  # 清空缓冲区
            print("***写入完成***")

# 写入剩余未满 1000 条的部分
if buffer:
    print("***剩余数据写入中...***")
    write_json(buffer, output_file)
    print("***剩余数据写入完毕***")