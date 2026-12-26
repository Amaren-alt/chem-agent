"""Day 1 验证 1：确认 RDKit 正常工作。"""

from rdkit import Chem
from rdkit.Chem import Descriptors


def main() -> None:
    smiles = "CCO"  # 乙醇
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"非法 SMILES: {smiles}")

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"SMILES: {smiles}")
    print(f"分子量 (MW): {mw:.2f}")
    print(f"脂水分配系数 (LogP): {logp:.2f}")


if __name__ == "__main__":
    main()
