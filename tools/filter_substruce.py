import os
import pandas as pd
import numpy as np
import argparse
from dataclasses import dataclass

from utils.substruce import get_substructure_contributions, get_subsmiles_by_mask

@dataclass
class Config:
    smiles_dataset_path: str = ""
    sub_path: str = ""
    mask_path: str = ""
    output_file_path: str = ""

def get_config_from_args():
    parser = argparse.ArgumentParser(description="Filter SMILES dataset with substructures")

    parser.add_argument("--smiles_dataset_path", type=str,
                        help="Path to SMILES dataset")

    parser.add_argument("--sub_path", type=str,
                        help="Path to substructure contribution file")

    parser.add_argument("--mask_path", type=str,
                        help="Path to mask .npy file")

    parser.add_argument("--output_file_path", type=str,
                        help="Output file path")

    args = parser.parse_args()

    return Config(
        smiles_dataset_path=args.smiles_dataset_path,
        sub_path=args.sub_path,
        mask_path=args.mask_path,
        output_file_path=args.output_file_path
    )

GLOBAL_CONFIG = get_config_from_args()

def load_datas():
    smiles_dataset = pd.read_csv(GLOBAL_CONFIG.smiles_dataset_path)
    sub = pd.read_csv(GLOBAL_CONFIG.sub_path)
    mask = np.load(GLOBAL_CONFIG.mask_path, allow_pickle=True)
    return smiles_dataset, sub, mask

def write_csv(df_data):
    df_data.to_csv(GLOBAL_CONFIG.output_file_path, index=False)

sub = None
mask = None
def filter_data_with_sub(smiles_dataset):
    global sub
    global mask
    result = []
    for idx, row in smiles_dataset.iterrows():
        if get_substructure_contributions(row["SMILES"], sub, mask) != (None, None):
            try:
                contributions, sub_masks = get_substructure_contributions(row["SMILES"], sub, mask)
                valid_sub_smiles, valid_contributions, valid_indices = get_subsmiles_by_mask(row["SMILES"], sub_masks, contributions)
                print(valid_sub_smiles)
                print(valid_indices)
                print(valid_contributions)
                print("----------")
                if valid_sub_smiles != []:
                    result.append(row)
            except Exception as e:
                print(e)
                print("HAS SUB, but error too")
        else:
            print("result ", idx, "has no substructure")

    return pd.DataFrame(result)

def main():
    global sub
    global mask

    smiles_dataset, sub, mask = load_datas()
    filtered_smiles_dataset = filter_data_with_sub(smiles_dataset)
    df = filtered_smiles_dataset

    df_label_1 = df[df['label'] == 1].head(50)  # 取前50条
    df_label_0 = df[df['label'] == 0].head(50)  # 取前50条

    df_subset = pd.concat([df_label_1, df_label_0], ignore_index=True)
    df_subset = df_subset.sample(frac=1, random_state=42).reset_index(drop=True)
    write_csv(df_subset)


if __name__ == "__main__":
    main()
