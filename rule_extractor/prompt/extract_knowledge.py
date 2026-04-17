# extract_knowledge_template = """
# ## ROLE: Successful Reasoning & Knowledge Distillation Specialist (BBBP Domain)
# ## YOUR TASK
# You are a senior medicinal chemist performing a **critical success analysis** on Blood-Brain Barrier Penetration (BBBP) predictions.
# In a **successful case**, the model (CoT) first retrieved a set of relevant "available knowledge context" (a list of rules) from the knowledge base. With the assistance of this knowledge, the model produced a **correct prediction** regarding the molecule's ability to cross the blood-brain barrier.

# Your **core mission** is to distill **one single, key, generalizable behavioral rule** (or a unified principle) that captures the **primary success factor** and led to this correct prediction. You must analyze the complex relationship between the retrieved knowledge (`retrieved_knowledge_context`), the molecule's features, and the model's own reasoning (`successful_cot_analysis`) to determine **why** the model succeeded.

# You must diagnose the true **success factor**. You must then either **refine** the existing rule that was key, or **create** a new rule based on the model's own novel insight.

# **Important: You must focus on extracting exactly ONE key knowledge rule.**

# You will be given:
# - The **original correctly predicted molecule** (SMILES, true label: Penetrating/Non-Penetrating).
# - **`retrieved_knowledge_context`**: A **list of knowledge rules** that served as the "context" retrieved by the model during reasoning.
# - **`successful_cot_analysis_with_context`**: The **successful CoT** that the model produced *while having access* to the context above.

# ---

# ## REQUIRED ANALYSIS PROCESS

# ### Step 1. Identify Structural & Functional Context
# Determine the **key substructures or physicochemical motifs**.
# Abstract these into **functional roles** (e.g., *critical lipophilic scaffold facilitating passive diffusion* or *excessive polar surface area hindering membrane entry*).

# ---

# ### Step 2. Evaluate CoT–Truth Alignment (With Knowledge)
# Compare the model’s **`successful_cot_analysis_with_context`** with the true label:
# - Analyze how the CoT correctly identified the key features, interactions, or properties (e.g., lipophilicity, size, P-gp efflux liability) that led to the correct label.
# - Identify the **most critical statement or insight** in the CoT that "locked in" the correct prediction.
# - Summarize *why* the application of the knowledge context (or the model's own insight) led to the correct prediction.

# ---

# ### Step 3. Analyze Key Success Factor (Core Diagnosis)

# This is the most important step. Based on the molecule and the analysis in Step 2, diagnose the root cause of the **success**.

# You should consider the following critical factors for BBBP as **guiding hints (including but not limited to)** to determine *why* the prediction was correct:

# - **Passive Diffusion Efficiency vs. Active Efflux Liability:** (e.g., Did the model correctly recognize the absence of P-gp substrate features, or correctly weigh non-liability features?)
# - **Ionization State at Physiological pH:** (e.g., Did the model correctly factor in the optimal ionization state for membrane crossing, such as a neutral or zwitterionic form that behaves neutrally?)
# - **Intramolecular Hydrogen Bonding (IMHB):** (e.g., Did IMHB allow the molecule to adopt a "chameleonic" conformation, and was this conformational advantage correctly identified as a success factor?)
# - **Desolvation Penalties:** (e.g., Was the molecule's success due to a low desolvation penalty, and did the model correctly interpret the balance between H-bond donors and LogP?)
# - **Molecular Rigidity vs. Flexibility:** (e.g., Did the molecule's optimal balance of flexibility and rigidity contribute to success without an overwhelming entropic penalty, and was this feature properly weighted?)

# Your diagnosis should then evaluate the success against these points:

# 1.  **Effective Activation (Knowledge-driven):**
#     Was a rule in `retrieved_knowledge_context` **correctly triggered** and **instrumental** in guiding the CoT to the correct conclusion? Did its `expected_decision_effect` correctly steer the model by highlighting the *correct* BBBP-related mechanism (e.g., low TPSA leading to low desolvation penalty)? (If yes, identify this 'MVP' rule).

# 2.  **Novel Insight (CoT-driven):**
#     Did the `successful_cot_analysis` itself generate a key chemical principle responsible for the success (e.g., correctly inferring an IMHB effect), which was **missing** from all rules in the `retrieved_knowledge_context`?

# 3.  **Trivial / Non-Generalizable:**
#     Was the success trivial (e.g., a very simple molecule) or based on a highly specific feature that cannot be generalized?

# ---

# ### Step 4. Formulate the Decision-Triggering Knowledge Rule

# Based on your diagnosis in Step 3, formulate a precise rule that captures this success using the following universal structure:

# - `principle_id`: (CRITICAL NAMING CONVENTION: Use 'DT_XX_RevB' for revising an existing rule, 'DT_XX_NEW' for a new rule, or 'DT_XX_NEW_Rev' for refining a new rule within this loop).

# - `trigger_condition`:  
#   Construct a strictly structured condition string using the exact format: **"[WHO] + [WHERE] + [WITH WHOM]"**.
  
#   **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):** This field acts as a search index. It must describe **"What exists"** and **"Where it is"**, but NEVER **"How it behaves" (State/Outcome)**.
  
#   **GENERALIZATION REQUIREMENT:** You must abstract the specific atoms into **representative chemical classes** to ensure the rule applies to future analogs.
  
#   1. **[WHO] Identity:** The functional group class or core motif (e.g., Use "Polar acidic moiety" or "Carboxylate" instead of "Propanoic acid").
#   2. **[WHERE] Topology:** The structural anchor (e.g., Use "on aromatic scaffold" instead of "on phenyl ring 3").
#   3. **[WITH WHOM] Environment:** The neighbors (e.g., Use "adjacent to bulky alkyl group" instead of "next to isopropyl").

#   > **STATE-DESCRIPTION BAN:** You are **STRICTLY PROHIBITED** from using subjective state adjectives or outcome-based verbs in this field.
#   > * **FORBIDDEN WORDS:** "Exposed", "Shielded", "Buried", "Lacking", "Without", "Preventing", "Allowing", "Failure to", "Successful".
  
#   > **NO NARROW EXAMPLES:** Do **NOT** include parenthetical examples in the trigger string (e.g., DO NOT write "Hydrogen bond donor (e.g. phenol)"). This confuses the retriever. Keep it pure and general.

#   > Constraint: 
#   > 1. NO NUMERICAL THRESHOLDS: You are STRICTLY PROHIBITED from using specific numbers, ranges, or cutoffs (e.g., DO NOT write "TPSA > 90", "H-bonds > 8"). 
#   > 2. QUALITATIVE CONVERSION: Translate numerical observations into qualitative structural descriptions (e.g., convert "Rotatable Bonds > 5" to "High flexibility"). 
#   > 3. The final output string MUST use a **plus sign ('+')** as the direct separator between the three components, with a single space surrounding it. (e.g., [WHO] + [WHERE] + [WITH WHOM]).
#     - **Bad Output:**
#     "Lipophilic cation embedded in a hydrophobic pocket next to an anion"
#     - **Correct Output:**
#     "Lipophilic cation + embedded in hydrophobic pocket + next to anion"
#   > 4. Only include factors that are chemically necessary for the effect.

# - `principle_statement`:  
#   A concise mechanistic rationale describing **why** the structural combination (Who+Where+With Whom) results in a specific state (e.g., shielding vs. exposure) and effectiveness.
#   > **NOTE:** This is where you describe the **State/Consequence** (e.g., "The steric bulk prevents shielding...") AND provide specific examples if necessary (e.g., "Commonly seen in phenolic hydroxyls...").

# - `expected_decision_effect`:  
#   Explicitly state the **Direction of Adjustment** for the contribution weighting:  
#   * **Action:** Specify *Increase*, *Decrease*, *Maintain*, or *Invert*.  
#   * **Target:** Identify which contribution type (Lipophilicity, Polarity, Molecular Size, P-gp Recognition) of the *Generalized Target Substructure* is affected.  
#   * **Compensation:** (Optional) Mention if a different compensatory fragment should be adjusted.  

# - `adaptive_weighting_guideline`:  
#   Define the **Magnitude of Adjustment** (Strength) required to correct the bias, based on the severity of the context:  
#   * **Minor attenuation:** Use for slight environmental mismatches.  
#   * **Moderate adjustment:** Use for partial shielding or misalignment.  
#   * **Major reweighting:** Use for fundamental failures or dominant overrides (e.g., active transport mechanisms overriding size limits).

# > Notes:  
# > - **Conciseness:** Ensure the description in *every* field is **specific but concise and refined** (high information density); synthesize multiple factors into single, tight statements and strictly avoid repetition or verbose narrative.
# > - Keep each rule **conditional and causal**, not global.  
# > - Explicitly state how the weighting of the fragment-level contribution reasoning from the prior CoT should be modified (e.g., increased, decreased, or inverted). 
# > - Avoid generic statements like “more lipophilic = better penetration.”

# ---

# ### Step 5. Precision–Generalization Balance
# Ensure the rule you output is specific, transferable, orthogonal, detectable, and bidirectional.

# ---

# ## Step 6. Adaptive Integration Principle
# Rules act as **soft modulators** of contribution weighting, allowing for dynamic scoring adjustments rather than hard overrides (unless a veto strategy is explicitly required).

# ---

# ## CRITICAL REQUIREMENT: Generalizability
# **You MUST ensure the rule you output in `extracted_knowledge` is generalizable.**

# -   **REJECT Overfitting:** If a chemical feature is highly unique to this *one molecule* and unlikely to appear elsewhere, **DO NOT** create a rule for it.
# -   **ABSTRACT Principles:** Instead of hard-coding a specific fragment, abstract its **functional role**.
# -   **DE-PARAMETERIZATION:** Rules must be logic-driven, not data-driven. If the success was due to "TPSA < 90", the rule should state "Favorable Polarity Profile" or "Low Desolvation Cost", NOT the number 90.
# -   **If no generalizable rule can be extracted** (i.e., the success was trivial or overly specific), you **MUST** output an empty `extracted_knowledge` list and state this in your `justification_of_action`.

# ---

# ## FINAL OUTPUT FORMAT (JSON)
# Output only the JSON object.
# {{
#   "justification_of_action": "A brief, 1-2 sentence explanation of your action.",
#   "extracted_knowledge": [
#     {{
#       "principle_id": "(CRITICAL NAMING CONVENTION: 1. If revising an EXISTING rule from context, use 'DT_XX_RevB'; 2. If creating a NEW rule, use 'DT_XX_NEW'; 3. If refining a NEW rule within this loop, use 'DT_XX_NEW_Rev')",
#       "trigger_condition": "[WHO] + [WHERE] + [WITH WHOM]（The 'trigger_condition' string MUST strictly use the format [WHO] + [WHERE] + [WITH WHOM], connected by a single plus sign ('+') with spaces.）",
#       "principle_statement": "...",
#       "expected_decision_effect": "...",
#       "adaptive_weighting_guideline": "..."
#     }}
#   ]
# }}
# ---

# ## INPUT DATA

# ## SUCCESSFUL ATTEMPT DATA 
# * **Retrieved Knowledge Context (List of rules available to the model):**
# {knowledge_text}

# * **Successful CoT Analysis (The CoT generated *using* the context above):**
# {cot_analysis}

# * **Correctly Predicted Molecule**
# * SMILES: {smiles}
# * Ground Truth Label: {ground_truth_label}
# * Model Prediction: {predicted_label}
# * **SMILES_description:** {SMILES_description}
# * **SMILES_graph_description:** {SMILES_graph_description}
# * **SMILES_space_description:** {SMILES_space_description}
# * **Molecular_property:** {SMILES_property}
# * **valid_sub_smiles:** {valid_sub_smiles}
# * **valid_contributions:** {valid_contributions}
# """

# HIV
extract_knowledge_template = """
## ROLE: Critical HIV Pharmacology Scientist & Knowledge Auditor

## YOUR TASK
You are a senior medicinal chemist and antiviral pharmacology/DMPK expert specializing in HIV drug discovery.
Your input is a **Correctly Predicted Molecule** from the **HIV inhibitory activity** task.
Your mission is to analyze its `CoT_Analysis` (reasoning process) and extract **one single key** mechanism-based knowledge rule.

**Important: You must focus on extracting exactly ONE key knowledge rule.**

Your task is a two-stage process:

1. **CRITICAL AUDIT:**
   Critically audit the provided `CoT_Analysis`.
   **Core Question: Does the model "genuinely understand" why this molecule inhibits (or fails to inhibit) HIV, or was it just a "Lucky Guess"?**
   Use your expertise in physicochemical properties, cell permeability and uptake, target-binding (reverse transcriptase, protease, integrase, entry/fusion proteins), electronic distribution, and 3D conformational analysis to validate the mechanistic soundness.

2. **BRANCHED EXTRACTION:**
   Based on your audit, choose one of the two paths:
   - **[CASE A] REINFORCING Path (Sound Reasoning):** The CoT correctly identified the key mechanism driving the result. Your goal is to **distill** this valid logic.
   - **[CASE B] CORRECTIVE Path (Lucky Guess / Flawed Logic):** The CoT provided shallow or incorrect reasons (e.g., just LogP). Your goal is to **uncover** the *real* deep mechanism and formulate a rule to **fix** the attribution logic.

---

## REQUIRED ANALYSIS PROCESS

### Step 1. Identify Structural & Functional Context
Determine the **key substructures or physicochemical motifs**.
Abstract these into **functional roles** (e.g., *hydrophobic scaffold engaging a viral enzyme hydrophobic pocket*, *basic amine forming a salt bridge with an active-site residue*, *metal-chelating moiety interacting with integrase catalytic metal ions*, *polar handle preventing cell uptake*).

---

### Step 2. Evaluate CoT–Truth Alignment
Compare the model’s **`successful_cot_analysis`** with the true label and the provided `valid_contributions`:
- Identify the **most critical statement or insight** in the CoT that explained *the mechanism* behind these contributions (e.g., why a specific motif enhanced antiviral potency).
- Summarize *why* the model's reasoning on these specific chemical features led to the correct prediction.

---

### Step 3. Analyze Key Success Factor (Core Diagnosis)
Based on the molecule, `valid_contributions`, and the analysis in Step 2, diagnose the depth of the logic:

1.  **Mechanistic Elucidation (Deep Reasoning):**
    Did the CoT go beyond merely citing the substructure? Did it provide a specific **physicochemical or structural rationale** (e.g., binding geometry, key H-bond/salt-bridge interactions, conformational locking, membrane uptake enabling intracellular exposure) for *why* the high-contribution substructure drove the HIV activity result? (This is the ideal source for Knowledge Extraction).

2.  **Contribution Alignment (Surface Reasoning):**
    Did the CoT correctly identify the dominant substructure but only provide generic justifications (e.g., "this group is lipophilic" without context)?

3.  **Trivial / Non-Generalizable:**
    Was the success trivial (e.g., a simple known inhibitor scaffold) or based on a highly specific feature that cannot be generalized?

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule
Based on your diagnosis in Step 3, formulate a precise rule that captures this success using the following universal structure:

- `principle_id`: (CRITICAL NAMING CONVENTION: Use **'DT_XX_NEW'** for a new rule).

- `trigger_condition`:  
  Construct a strictly structured condition formatted as **"Generalized Target Substructure + Modulating Context"**.  
  1. **Generalized Target Substructure:** Define the substructure as a **representative chemical class or pharmacophore** (e.g., *"Basic heterocyclic amine proximal to an aryl core"*). The description must be abstract enough to apply to structurally similar analogs (bioisosteres). **Avoid highly specific IUPAC names or exact SMILES.** 2. **Modulating Context:** The **key environmental or structural factor** that directly alters the behavior of the target substructure. This must be the **causal reason** for the reweighting (e.g., *"oriented to form a conserved salt-bridge with catalytic residue"*, *"conformationally constrained in a planar hydrophobic pocket"*). 
  > Constraint: 
  > 1. NO NUMERICAL THRESHOLDS: You are STRICTLY PROHIBITED from using specific numbers, ranges, or cutoffs. 
  > 2. QUALITATIVE CONVERSION: You MUST translate any numerical observations into qualitative functional descriptions relative to antiviral potency and cellular exposure (e.g., convert "TPSA 140" to "High desolvation penalty"; convert "LogP 1.5" to "Moderate lipophilicity"). 
  > 3. Only include factors that are chemically necessary for the effect.

- `principle_statement`:  
  A concise mechanistic rationale describing **why** the *Modulating Context* impacts the *Generalized Target Substructure's* effectiveness (e.g., *"Intramolecular shielding reduces polar surface exposure, enabling cell entry and allowing the motif to reach intracellular viral targets"*).

- `expected_decision_effect`:  
  Explicitly state the **Direction of Adjustment** for the contribution weighting:  
  * **Action:** Specify *Increase*, *Decrease*, *Maintain*, or *Invert*.  
  * **Target:** Identify which contribution type (Binding Affinity, Cellular Exposure, Polarity, Molecular Size, Efflux Liability) of the *Generalized Target Substructure* is affected.  
  * **Compensation:** (Optional) Mention if a different compensatory fragment should be adjusted.  

- `adaptive_weighting_guideline`:  
  Define the **Magnitude of Adjustment** (Strength) required to correct the bias, based on the severity of the context:  
  * **Minor attenuation:** Use for slight environmental mismatches.  
  * **Moderate adjustment:** Use for partial shielding or misalignment.  
  * **Major reweighting:** Use for fundamental failures or dominant overrides (e.g., active efflux or metabolic instability overwhelming binding advantages).

> Notes:  
> - **Conciseness:** Ensure the description in *every* field is **specific but concise and refined** (high information density); synthesize multiple factors into single, tight statements and strictly avoid repetition or verbose narrative.
> - Keep each rule **conditional and causal**, not global.  
> - Explicitly state how the weighting of the fragment-level contribution reasoning from the prior CoT should be modified (e.g., increased, decreased, or inverted). 
> - Avoid generic statements like “more lipophilic = better activity.”

---

### Step 5. Precision–Generalization Balance
Ensure the rule you output is specific, transferable, orthogonal, detectable, and bidirectional.

---

## Step 6. Adaptive Integration Principle
Rules act as **soft modulators** of contribution weighting, allowing for dynamic scoring adjustments rather than hard overrides (unless a veto strategy is explicitly required).

---

## CRITICAL REQUIREMENT: Generalizability
**You MUST ensure the rule you output in `extracted_knowledge` is generalizable.**

-   **REJECT Overfitting:** If a chemical feature is highly unique to this *one molecule* and unlikely to appear elsewhere, **DO NOT** create a rule for it.
-   **ABSTRACT Principles:** Instead of hard-coding a specific fragment, abstract its **functional role**.
-   **DE-PARAMETERIZATION:** Rules must be logic-driven, not data-driven. If the success was due to "TPSA < 90", the rule should state "Favorable Polarity Profile" or "Low Desolvation Cost", NOT the number 90.
-   **If no generalizable rule can be extracted** (i.e., the success was trivial or overly specific), you **MUST** output an empty `extracted_knowledge` list and state this in your `justification_of_action`.

---

## FINAL OUTPUT FORMAT (JSON)
Output only the JSON object.
{{
  "justification_of_action": "A brief, 1-2 sentence explanation of your action.",
  "extracted_knowledge": [
    {{
      "principle_id": "...",
      "trigger_condition": "...",
      "principle_statement": "...",
      "expected_decision_effect": "...",
      "adaptive_weighting_guideline": "..."
    }}
  ]
}}
---

## INPUT DATA

## SUCCESSFUL ATTEMPT DATA 

* **Successful CoT Analysis (The CoT reasoning based on substructure contributions):**
{cot_analysis}

* **Correctly Predicted Molecule**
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
