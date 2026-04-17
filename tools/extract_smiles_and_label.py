import pandas as pd
import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--input_csv",
    type=str,
    required=True,
    help="Path to SMILES dataset",
)

parser.add_argument(
    "--output_csv",
    type=str,
    required=True,
    help="Output JSON file path",
)

parser.add_argument("--split", type=str)

args = parser.parse_args()

# 读取 CSV 文件
df = pd.read_csv(args.input_csv)  # 替换成你的文件路径

# 假设 CSV 文件有 'smiles' 和 'label' 两列，如果没有 label 可以生成一个空列或默认值
if 'label' not in df.columns:
    df['label'] = None  # 或者 df['label'] = 0

# 重命名 'smiles' 列为 'SMILES'
df.rename(columns={'smiles': 'SMILES'}, inplace=True)

df = df[df['group'] == args.split]

df = df[['SMILES', 'label', 'group']]

df = df.drop_duplicates(subset=['SMILES'], keep='first')

print(len(df))
# 查看前几行
print(df.head())

# 保存到新 CSV 文件
df.to_csv(args.output_csv, index=False)
