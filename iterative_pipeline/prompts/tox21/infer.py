def construct_input_prompt(smiles, smiles_description, graph_description, space_description, property, valid_sub_smiles, valid_contributions, retrieved_knowledge=None):
    # tox21
    tox21_instruction = """
[TASK: TOX21_ENDPOINT_EVALUATION]
You are a medicinal chemistry / toxicology expert analyzing whether a given molecule is active for the TOX21 endpoint: {TASK_NAME}.

Integrate global physicochemical properties, substructure contributions, and masking-derived quantitative contributions, and apply relevant mechanistic/toxicological SAR rules.
"""

    # tox21
    tox21_input_template = f"""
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
VALID_SUB_SMILES: {valid_sub_smiles}          # A list of substructures related to the TOX21 endpoint: {TASK_NAME}.
VALID_CONTRIBUTIONS: {valid_contributions}    # Numerical contribution values aligned with VALID_SUB_SMILES.
"""
    return tox21_instruction + "\n" + tox21_input_template