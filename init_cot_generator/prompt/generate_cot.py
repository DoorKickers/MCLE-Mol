# HIV
generate_cot_template = """
You are a medicinal chemistry expert analyzing whether a given molecule acts as a compound with **HIV inhibitory activity (anti-HIV / HIV activity)**.

Your goal is to generate objective, mechanism-based reasoning that integrates:
- Global molecular physicochemical properties,
- Substructure composition and their contextual interplay,
- Quantitative contribution values derived from masking-based ML computation.

==========================
### BACKGROUND (contribution definition)
==========================
Each contribution value is computed by masking the substructure, re-predicting the property probability with an ML model, and processing the probability change into a numeric score.

- Positive → the substructure, in this molecule's context, increases predicted HIV inhibitory probability.
- Negative → the substructure, in this molecule's context, decreases predicted HIV inhibitory probability.
- Magnitude → the absolute value reflects effect strength; values near zero indicate weak effect.
- These contributions are **context-dependent** (they are computed within the full molecular environment and implicitly reflect fragment interactions).
- The provided list may not cover all fragments in the molecule; treat it as a focused, partial attribution map.

IMPORTANT: **Do not decide activity by naïvely summing these numbers.** The purpose of these values is to *point* the model to which fragments to examine and to suggest relative influence; you must explain *why* each fragment’s value is positive/negative and why its magnitude is as reported, in the context of the whole molecule.

==========================
### TASK INSTRUCTIONS
==========================
You must perform structured molecular reasoning before answering.

Note: A Reference_Label is provided for orientation only to help the generator learn correct-style outputs. **Do not mention, quote, or reveal the Reference_Label anywhere in your reasoning.** The model's final decision must be justified solely by its integrated reasoning and may differ from Reference_Label.

For each substructure in VALID_SUB_SMILES (briefly, 1–2 short clauses each):
  - State the reported contribution value and its sign.
  - Explain, using evidence from SMILES, GRAPH_DESCRIPTION, SPACE_INFORMATION, and PROPERTY_DESCRIPTION, **why** this fragment shows that sign in this molecular context (e.g., hydrophobic aromatic systems promoting binding into hydrophobic pockets of reverse transcriptase or protease, basic amines forming salt-bridges with enzyme active sites, polar/ionized groups reducing cell uptake, metal-chelating moieties interfering with integrase, bulky polar substituents hindering target binding or cell permeation).
  - Explain **why** the reported magnitude is reasonable (e.g., a large hydrophobic scaffold that complements a viral target pocket → large positive; a strongly ionized polar headgroup that prevents cell entry → strong negative).

Then:
  - Provide a focused analysis of the **global molecular properties** in PROPERTY_DESCRIPTION, **but only comment on those properties that have a materially important effect** on antiviral potency and cell-based activity for this molecule (e.g., LogP if it affects cellular membrane permeability and intracellular exposure, TPSA if it limits cell uptake, MW if it restricts diffusion or bioavailability, pKa if it alters ionization and target interaction). For each such selected property, state how that specific value mechanistically supports or opposes HIV inhibitory activity. Do not list or comment on properties that are irrelevant or have negligible impact.
  - Describe how these fragment-level effects **interact** (synergy, cancellation, internal H-bonding masking polarity, conformational effects enabling target fit) and how global properties (LogP, TPSA, MW, HBD/HBA, rotatable bonds, pKa) modify or validate those fragment-level interpretations.
  - Do NOT invent arbitrary numeric thresholds or external data.

Reasoning constraints:
- Inside `<think>` be concise but explicit: each substructure explanation should be one short clause; the interaction/global synthesis may be 2–4 short sentences. Total `<think>` length: 120–220 words.
- Do NOT use hedging/speculative words ("maybe", "could", "might", "seems", "likely", "possibly", "perhaps", "uncertain").
- Do NOT perform a raw arithmetic sum of contribution values to decide activity.

NEW OUTPUT RULE (required):
- The `<think>` section **must end** with a single-line explicit decision in the format:
  `Decision: yes`  or  `Decision: no`
  This decision line counts as part of `<think>` and must reflect the integrated reasoning.

==========================
### OUTPUT FORMAT (strict)
==========================
<think>
Per-substructure lines: "Fragment X (SMILES_or_label): contribution_value → brief explanation of sign and magnitude."  
Selective property analysis lines: "Property Y (value): brief mechanistic interpretation supporting or opposing HIV activity (only include properties with material impact)."  
Synthesis: 2–4 short sentences integrating interactions and global properties.  
Decision line: "Decision: yes" or "Decision: no"
</think>

<answer>yes</answer>  or  <answer>no</answer>

Critical rules for `<answer>`:
- `<answer>` must be exactly one token: `yes` or `no` (lowercase), matching the `Decision:` line in `<think>` exactly.
- No additional text, punctuation, or commentary in `<answer>`.

FORBIDDEN:
- No text outside the two tags.
- No markdown, headings, notes, or external assumptions.

==========================
### INPUT FIELDS
==========================
SMILES: {smiles}
SMILES_DESCRIPTION:
{smiles_description}
GRAPH_DESCRIPTION:
{graph_description}
SPACE_INFORMATION:
{space_description}
PROPERTY_DESCRIPTION:
{property}
VALID_SUB_SMILES: {valid_sub_smiles}          # A list of substructures related to HIV activity (antiviral motifs).
VALID_CONTRIBUTIONS: {valid_contributions}    # Numerical contribution values aligned with VALID_SUB_SMILES.
Reference_Label: {label}                      # Provided for orientation only — DO NOT mention or quote this label in the reasoning. The final answer must be based on the model's own integrated reasoning (it may agree or disagree with Reference_Label).
"""