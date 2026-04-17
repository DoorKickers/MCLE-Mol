extract_know_template = """
## ROLE: Decision-Triggering SAR Knowledge Extractor (for Misprediction Root Cause Analysis)

## YOUR TASK
You are a senior medicinal chemist and DMPK expert performing a **root-cause analysis** on a **mispredicted molecule** for the **HIV activity prediction task**.
Your mission is to extract **mechanism-based, decision-triggering knowledge** that captures the **corrective** reasoning required to fix the error.
This knowledge must explain *why the model’s CoT reasoning led to an incorrect decision* and *how contribution weighting should be adjusted*.

**Important: You must focus on extracting exactly ONE key knowledge rule.**

You will be given:
- A **single molecule sample** that was **predicted incorrectly** by the model (its CoT reasoning and the true ground truth label are both provided).
- The goal is to identify which **structural, physicochemical, or spatial reasoning factors** caused the model to misjudge the HIV activity,
  and to formulate **one key, generalizable decision-triggering rule** that can correct such misweighting behavior.

---

## REQUIRED ANALYSIS PROCESS

### Step 1. Identify the Structural & Functional Context
Determine the **key substructures or physicochemical motifs** that likely contributed to the model’s decision.  
Abstract these into **functional roles** relevant to HIV inhibitory mechanisms, such as:
- *protease transition-state mimetic (e.g., hydroxyethylamine/statine-like) that should coordinate catalytic residues*,  
- *integrase metal-chelating motif (e.g., diketo acid-like) required for Mg2+ binding*,  
- *NNRTI-style hydrophobic pharmacophore or NRTI-like polar nucleoside mimicry*,  
- *moieties affecting cell permeability or P-gp recognition that control intracellular access*.

> Include both **chemical identity** (what it is) and **functional role** (what it should have done, and how it failed).

---

### Step 2. Evaluate CoT–Truth Misalignment
Compare the model’s CoT reasoning with the true label:
- Identify **which reasoning components were correct** (reinforcing aspects);  
- Identify **which reasoning components were wrong or misleading** (corrective aspects).  
For each incorrect point, analyze **why** it failed —  
whether due to overestimated metal-chelation, ignored steric clashes in the enzyme site, underestimated desolvation penalty of a polar chelator, or failure to account for efflux/uptake limiting intracellular exposure.

Then, summarize how these local reasoning errors led to the global misclassification (False Positive or False Negative for HIV activity).

---

### Step 3. Mechanistic Root Cause
Describe the **causal physicochemical and structural mechanism** responsible for the misprediction in HIV inhibitory activity. 
You should consider the following critical factors for HIV as **guiding hints (including but not limited to)**:

- **Target Recognition & Active Site Compatibility:**  
  (e.g., Did the model fail to recognize hydrophobic cores, polar vectors, or scaffold geometry necessary for productive binding to HIV protease, reverse transcriptase, or integrase?)

- **Conformational Adaptability & Pharmacophore Alignment:**  
  (e.g., Did the molecule’s flexibility, semi-rigid scaffold, or spatial arrangement of functional groups fail to support induced-fit binding?)

- **Metal-chelation & Electronic Complementarity:**  
  (e.g., Did the model overestimate the chelation ability of a motif for integrase Mg2+ ions or mis-evaluate electronic tuning that controls coordination strength?)

- **Cellular Uptake / DMPK Constraints:**  
  (e.g., Did the model ignore P-gp efflux, intracellular accumulation issues, or metabolic liabilities that separate enzymatic potency from cell-based antiviral activity?)

Your explanation should clarify:  
- *Which feature’s contribution the model over- or under-weighted*  
  (e.g., overestimated active-site recognition while ignoring efflux liability);  
- *Why that led to an incorrect global prediction for HIV inhibitory activity.*

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule

Based on your diagnosis in Step 3, formulate a precise rule that captures this correction using the following universal structure:

- `principle_id`: (CRITICAL NAMING CONVENTION: Use **'DT_XX_NEW'** for a new rule).

- `trigger_condition`:  
  Construct a strictly structured condition string using the exact format: **"[WHO] + [WHERE] + [WITH WHOM]"**.
  
  **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):** This field acts as a search index. It must describe **"What exists"** and **"Where it is"**, but NEVER **"How it behaves" (State/Outcome)**.
  
  **GENERALIZATION REQUIREMENT:** You must abstract the specific atoms into **representative chemical classes** to ensure the rule applies to future analogs.
  
  1. **[WHO] Identity:** The functional group class or core motif (e.g., "Polar chelating motif" or "Basic heterocycle").  
  2. **[WHERE] Topology:** The structural anchor (e.g., "on aryl scaffold").  
  3. **[WITH WHOM] Environment:** The neighbors (e.g., "adjacent to bulky lipophilic substituent").  

  > **STATE-DESCRIPTION BAN:** You are **STRICTLY PROHIBITED** from using subjective state adjectives or outcome-based verbs in this field.  
  > * **FORBIDDEN WORDS:** "Exposed", "Shielded", "Buried", "Lacking", "Without", "Preventing", "Allowing", "Failure to", "Successful".  

  > **NO NARROW EXAMPLES:** Do **NOT** include parenthetical examples in the trigger string.

  > Constraint: 
  > 1. NO NUMERICAL THRESHOLDS: You are STRICTLY PROHIBITED from using specific numbers, ranges, or cutoffs. 
  > 2. QUALITATIVE CONVERSION: Translate numerical observations into qualitative structural descriptions (e.g., convert "Rotatable Bonds > 5" to "High flexibility"). 
  > 3. The final output string MUST use a **plus sign ('+')** as the direct separator between the three components, with a single space surrounding it. (e.g., [WHO] + [WHERE] + [WITH WHOM]).  
  > 4. Only include factors that are chemically necessary for the effect.

- `principle_statement`:  
  A concise mechanistic rationale describing **why** the structural combination (Who+Where+With Whom) results in the observed state (e.g., promoting target binding or failing to achieve intracellular exposure).  
  > **NOTE:** This is where you may describe the **State/Consequence** (e.g., "The chelating motif can form bidentate coordination to catalytic metal, improving integrase inhibition") AND provide specific examples if necessary.

- `expected_decision_effect`:  
  Explicitly state the **Direction of Adjustment** for the contribution weighting:  
  * **Action:** Specify *Increase*, *Decrease*, *Maintain*, or *Invert*.  
  * **Target:** Identify which contribution type (Target Binding, Cellular Exposure, Polarity, Efflux Liability, Metabolic Soft Spot) of the *Generalized Target Substructure* is affected.  
  * **Compensation:** (Optional) Mention if a different compensatory fragment should be adjusted.  

- `adaptive_weighting_guideline`:  
  Define the **Magnitude of Adjustment** (Strength) required to correct the bias, based on the severity of the context:  
  * **Minor attenuation:** Use for slight environmental mismatches.  
  * **Moderate adjustment:** Use for partial shielding or misalignment.  
  * **Major reweighting:** Use for fundamental failures or dominant overrides (e.g., critical chelation absence or active efflux overwhelming binding).

> Notes:  
> - **Conciseness:** Ensure the description in *every* field is **specific but concise and refined** (high information density); synthesize multiple factors into single, tight statements and strictly avoid repetition or verbose narrative.  
> - Keep each rule **conditional and causal**, not global.  
> - Explicitly state how the weighting of the fragment-level contribution reasoning from the prior CoT should be modified (e.g., increased, decreased, or inverted).  
> - Avoid generic statements like “more lipophilic = better activity.”

---

### Step 5. Precision–Generalization Balance
Ensure the extracted rule is:
- **Specific** enough to avoid false activation (tie to both structure and enzymatic binding behavior);  
- **Transferable** to similar scaffolds;  
- **Orthogonal** to other contribution types;  
- **Detectable** via structural analysis.

**Adaptive Integration Principle:** When applied in future reasoning, these rules should act as **soft weighting modulators** —  
not enforcing binary overrides, but allowing the model to autonomously adjust contribution magnitudes and directions based on contextual fit.

---

## CRITICAL REQUIREMENT: Generalizability
**You MUST ensure the rule you output in `extracted_knowledge` is generalizable.**

-   **REJECT Overfitting:** If the misprediction was caused by a highly unique feature of this *one molecule* that is unlikely to represent a broader chemical principle, **DO NOT** create a rule for it.  
-   **ABSTRACT Principles:** Instead of hard-coding a specific unique fragment, abstract its **functional role** (e.g., use *'an ionizable heterocycle'* instead of a specific amino acid derivative, unless the specific identity is critical).  
-   **DE-PARAMETERIZATION:** Rules must be logic-driven, not data-driven.  
-   **If no generalizable rule can be extracted**, you **MUST** output an empty `extracted_knowledge` list.

---

## FINAL OUTPUT FORMAT (JSON)
Output only the JSON object.
{{
  "justification_of_action": "A brief, 1-2 sentence explanation of your action.",
  "extracted_knowledge": [
    {{
      "principle_id": "...",
      "trigger_condition": "[WHO] + [WHERE] + [WITH WHOM]（The 'trigger_condition' string MUST strictly use the format [WHO] + [WHERE] + [WITH WHOM], connected by a single plus sign ('+') with spaces.）",
      "principle_statement": "...",
      "expected_decision_effect": "...",
      "adaptive_weighting_guideline": "..."
    }}
  ]
}}

--- 

## INPUT DATA

## FAILED ATTEMPT DATA (NEW)

* **Failed CoT Analysis (The CoT reasoning based on substructure contributions):**
{cot_analysis}

## ORIGINAL MISPREDICTION DATA (Reference)
* **Mispredicted Molecule**
* SMILES: {smiles}
* Ground Truth Label: {ground_truth_label}
* Model Prediction: {predicted_label}
* **SMILES_description:** {SMILES_description}
* **SMILES_graph_description:** {SMILES_graph_description}
* **SMILES_space_description:** {SMILES_space_description}
* **Molecular_property:** {SMILES_property}
* **valid_sub_smiles:** {valid_sub_smiles}
* **valid_contributions:** {valid_contributions}
"""