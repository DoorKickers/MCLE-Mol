# 获取分子的属性描述文本（多线程版）
import pubchempy as pcp
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import time
import argparse
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
from dataclasses import dataclass

@dataclass
class Config:
    scaffold_input_path: str = ""
    output_file_path: str = ""

def get_config_from_args():
    parser = argparse.ArgumentParser()

    # 全部必需参数
    parser.add_argument(
        "--scaffold_input_path",
        type=str,
        required=True,
        help="Path to scaffold CSV input file"
    )

    parser.add_argument(
        "--output_file_path",
        type=str,
        required=True,
        help="Path to output CSV file"
    )

    args = parser.parse_args()

    # 返回 Config 实例，四个参数都必须传
    return Config(
        scaffold_input_path=args.scaffold_input_path,
        output_file_path=args.output_file_path
    )

GLOBAL_CONFIG = get_config_from_args()

def smiles_to_iupac(smiles: str) -> str:
    """
    通过 PubChem REST API，根据 SMILES 查找对应的化合物，
    并返回它的 IUPAC 名称；找不到或发生错误时返回 None。
    """
    try:
        comps = pcp.get_compounds(smiles, namespace='smiles')
        time.sleep(0.2)  # 每次请求后延时
        if comps and comps[0].iupac_name:
            return comps[0].iupac_name
        else:
            # print(comps[0])
            print(f"No IUPAC name found for SMILES: {smiles}")
            return None
    except Exception as e:
        print(f"Error for SMILES {smiles}: {e}")
        return None
 
def generate_rdkit_desc(smiles):
    """
    根据 SMILES 使用 RDKit 生成分子属性描述文本。
    返回类似:
    'Molecular weight is 350.42, LogP is 2.45, HBD is 2, ...'
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"Invalid SMILES: {smiles}")
            return None

        # 计算主要分子性质
        props = {
            "Molecular_Formula": rdMolDescriptors.CalcMolFormula(mol),
            "Molecular_Weight": round(Descriptors.ExactMolWt(mol), 3),
            "LogP": round(Crippen.MolLogP(mol), 3),
            "Hydrogen_Bond_Donor_Count": Lipinski.NumHDonors(mol),
            "Hydrogen_Bond_Acceptor_Count": Lipinski.NumHAcceptors(mol),
            "Rotatable_Bond_Count": Lipinski.NumRotatableBonds(mol),
            "Topological_Polar_Surface_Area": round(rdMolDescriptors.CalcTPSA(mol), 2),
            "Heavy_Atom_Count": mol.GetNumHeavyAtoms(),
            "Formal_Charge": Chem.GetFormalCharge(mol),
            "Fraction_CSP3": round(Descriptors.FractionCSP3(mol), 3)
        }

        # 生成文本描述
        desc = ", ".join(f"{k.replace('_', ' ')} is {v}" for k, v in props.items())
        return desc

    except Exception as e:
        print(f"Error processing {smiles}: {e}")
        return None


def run_multithreaded(func, smiles_list, max_workers=6):
    """
    通用多线程执行函数
    """
    results = [None] * len(smiles_list)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(func, s): i for i, s in enumerate(smiles_list)}

        for future in tqdm(as_completed(future_to_idx), total=len(smiles_list)):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                print(f"error: {e}")
                results[idx] = None
    return results

def main():

    # 读取数据
    datas = pd.read_csv(GLOBAL_CONFIG.scaffold_input_path)

    # 再提取 SMILES 列表
    smiles_list = datas['SMILES'].tolist()

    # 多线程获取 Description
    datas['Description'] = run_multithreaded(generate_rdkit_desc, smiles_list, max_workers=1)

    # 清理无效数据
    datas_cleaned = datas.dropna(subset=['Description'])

    datas_cleaned.to_csv(
        GLOBAL_CONFIG.output_file_path,
        index=False
    )

if __name__ == "__main__":
    main()