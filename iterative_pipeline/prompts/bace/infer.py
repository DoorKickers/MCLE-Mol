def construct_input_prompt(smiles, smiles_description, graph_description, space_description, property, valid_sub_smiles, valid_contributions, retrieved_knowledge=None):
    # bace
    bace_instruction = """
[TASK: ENZYME_BINDING_BACE1]
You are a medicinal chemistry expert analyzing whether a given molecule acts as a BACE-1 (β-secretase 1) inhibitor.

Your goal is to generate objective, mechanism-based reasoning that integrates:
- Global molecular physicochemical properties,
- Substructure composition and their contextual interplay,
- Quantitative contribution values derived from masking-based ML computation.

Additionally, use the knowledge base of mechanistic principles and high-impact SAR rules to check for matching trigger conditions, and if any rule applies, integrate its mechanistic insight and weight its influence on the final fragment- and property-based reasoning.
Strictly enforce fundamental mechanistic constraints (e.g., Charge, Rigidity Regime) but allow chemical generalization for marginal numerical deviations (e.g., ±10% boundary overlap or functional equivalence) when supported by structural context.
"""

    # bace
    bace_input_template = f"""
## KNOWLEDGE BASE
{retrieved_knowledge}
----
## INPUT FIELDS
SMILES: {smiles}
SMILES_DESCRIPTION:
{smiles_description}
GRAPH_DESCRIPTION:
{graph_description}
SPACE_INFORMATION:
{space_description}
PROPERTY_DESCRIPTION:
{property}
VALID_SUB_SMILES: {valid_sub_smiles}          # A list of substructures related to BACE-1 inhibition.
VALID_CONTRIBUTIONS: {valid_contributions}    # Numerical contribution values aligned with VALID_SUB_SMILES.
"""
    return bace_instruction + "\n" + bace_input_template