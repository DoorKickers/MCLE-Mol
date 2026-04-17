extract_know_template = """
## ROLE: Senior Medicinal Chemist & Antiviral Drug Discovery Expert (HIV Domain)
## YOUR TASK
You are a senior medicinal chemist performing a **critical success analysis** on an HIV inhibitor prediction attempt.
In a **successful case**, the model (CoT) first retrieved a set of relevant "available knowledge context" (a list of rules) from the knowledge base. With the assistance of this knowledge, the model produced a **correct prediction** regarding the molecule's HIV activity.

Your **core mission** is to distill **one single, key, generalizable behavioral rule** (or a unified principle) that captures the **primary success factor** and led to this correct prediction. You must analyze the complex relationship between the retrieved knowledge (`retrieved_knowledge_context`), the molecule's features, and the model's own reasoning (`successful_cot_analysis`) to determine **why** the model succeeded.

You must diagnose the true **success factor**. You must then either **refine** the existing rule that was key, or **create** a new rule based on the model's own novel insight.

**Important: You must focus on extracting exactly ONE key knowledge rule.**

You will be given:
- The **original correctly predicted molecule** (SMILES, true label: Active/Inactive).
- **`retrieved_knowledge_context`**: A **list of knowledge rules** that served as the "context" retrieved by the model during reasoning.
- **`successful_cot_analysis_with_context`**: The **successful CoT** that the model produced *while having access* to the context above.

---

## REQUIRED ANALYSIS PROCESS

### Step 1. Identify Structural & Functional Context
Determine the **key substructures or physicochemical motifs** relevant to HIV inhibition.
Abstract these into **functional roles** (e.g., *transition-state mimetic warhead for protease*, *metal-chelating moiety for integrase*, *hydrophobic pharmacophore engaging the RT pocket*, *rigid scaffold enabling productive fit to enzyme active site*).

---

### Step 2. Evaluate CoT–Truth Alignment (With Knowledge)
Compare the model’s **`successful_cot_analysis_with_context`** with the true label:
- Analyze how the CoT correctly identified the key features, interactions, or properties (e.g., protease transition-state mimic presence, integrase metal chelator, RT pocket shape complementarity, appropriate cell-permeation profile) that led to the correct label.
- Identify the **most critical statement or insight** in the CoT that "locked in" the correct prediction.
- Summarize *why* the application of the knowledge context (or the model's own insight) led to the correct prediction.

---

### Step 3. Analyze Key Success Factor (Core Diagnosis)

This is the most important step. Based on the molecule and the analysis in Step 2, diagnose the root cause of the **success**.

You should consider the following HIV-specific critical factors as guiding hints (including but not limited to):

- **Target-specific Pharmacophore / Warhead Quality:** Did the model correctly recognize a protease transition-state mimic (e.g., hydroxyethylamine-like, statine-like), an integrase metal-chelating motif, or a reverse-transcriptase complementary pharmacophore that enables key hydrogen bonds or metal coordination?
- **Pocket Fit & Pharmacophore Complementarity:** Did the model correctly evaluate hydrophobic/aromatic groups and polar vectors that fill enzyme subsites (protease S1/S3, RT binding grooves, integrase active site) without causing steric clash?
- **Conformational Adaptability & Induced-fit:** Did the model recognize features (rigidity, ring-fusion, H-bond geometry, hinge vectors) that promote an induced fit or stabilize enzyme–ligand conformations required for inhibitory binding?
- **Electronic Tuning & pKa / Ionization Considerations:** Did the model correctly weigh substituents that tune basicity, metal-chelation ability, or H-bonding relevant to the viral target and to cellular uptake?
- **Cellular Uptake / DMPK Tradeoffs (when relevant):** If cell-based potency or PK was considered, did the model balance permeability, efflux (e.g., P-gp liability), and metabolic stability tradeoffs appropriately for HIV leads?

Your diagnosis should then evaluate the success against these points:

1.  **Effective Activation (Knowledge-driven):**
    Was a rule in `retrieved_knowledge_context` **correctly triggered** and **instrumental** in guiding the CoT to the correct conclusion? Did its `expected_decision_effect` correctly steer the model by highlighting the *correct* HIV-related mechanism (e.g., presence of a metal-chelating motif leads to integrase coordination)? (If yes, identify this 'MVP' rule).

2.  **Novel Insight (CoT-driven):**
    Did the `successful_cot_analysis` itself generate a key chemical principle responsible for the success (e.g., correctly inferring an intramolecular constraint that pre-organizes a protease transition-state mimic), which was **missing** from all rules in the `retrieved_knowledge_context`?

3.  **Trivial / Non-Generalizable:**
    Was the success trivial (e.g., the molecule is an obvious known HIV inhibitor scaffold) or based on a highly specific feature that cannot be generalized?

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule

Based on your diagnosis in Step 3, formulate a precise rule that captures this success using the following universal structure:

- `principle_id`: (CRITICAL NAMING CONVENTION: Use 'DT_XX_NEW' for a new rule or 'DT_XX_RevB' when revising an existing retrieved rule).

- `trigger_condition`:  
  Construct a strictly structured condition string using the exact format: **"[WHO] + [WHERE] + [WITH WHOM]"**.
  
  **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):** This field acts as a search index. It must describe **"What exists"** and **"Where it is"**, but NEVER **"How it behaves" (State/Outcome)**.
  
  **GENERALIZATION REQUIREMENT:** Abstract specific atoms into **representative chemical classes** so the rule applies to future analogs.

  1. **[WHO] Identity:** The functional group class or core motif (e.g., "Integrase metal-chelator", "Protease transition-state mimic", "Hydrophobic aromatic pharmacophore").  
  2. **[WHERE] Topology:** The structural anchor (e.g., "on central scaffold", "at S1-equivalent position").  
  3. **[WITH WHOM] Environment:** The neighbors (e.g., "adjacent to polar H-bond donor", "linked to rigid fused rings").

  > **STATE-DESCRIPTION BAN:** Do NOT use subjective state adjectives or outcome-based verbs in this field.
  > **NO NUMERICAL THRESHOLDS** and **USE A SINGLE ' + ' SEPARATOR** with spaces.

- `principle_statement`:  
  A concise mechanistic rationale describing **why** the structural combination (Who+Where+With Whom) results in the functional consequence relevant to HIV target binding (e.g., enabling metal coordination in integrase, forming the protease transition-state H-bond network, or aligning hydrophobic vectors for RT binding).

- `expected_decision_effect`:  
  Explicitly state the **Direction of Adjustment** for the contribution weighting:  
  * **Action:** Increase, Decrease, Maintain, or Invert.  
  * **Target:** Which contribution type (Warhead/chelator potency contribution, Hydrophobic pocket occupancy, Induced-fit stabilization, Electronic tuning) is affected.  
  * **Compensation:** (Optional) Mention compensatory fragment adjustments.

- `adaptive_weighting_guideline`:  
  Define the **Magnitude of Adjustment** required (Minor attenuation / Moderate adjustment / Major reweighting) based on severity:  
  * Use **Major reweighting** when a dominant mechanistic factor was previously missed (e.g., missing protease TS mimic or integrase chelator).  
  * Use **Moderate adjustment** for partial mismatches (e.g., suboptimal pocket fill).  
  * Use **Minor attenuation** for small environmental mismatches.

> Notes:  
> - **Conciseness:** Ensure the description in *every* field is specific but concise.  
> - Keep each rule conditional and causal, not global.  
> - Explicitly state how the weighting of the fragment-level contribution reasoning from the prior CoT should be modified.  
> - Avoid generic statements like "more polar = worse".

---

### Step 5. Precision–Generalization Balance
Ensure the rule you output is specific, transferable, orthogonal, detectable, and bidirectional.

---

## Step 6. Adaptive Integration Principle
Rules act as soft modulators of contribution weighting, allowing for dynamic scoring adjustments rather than hard overrides (unless a veto strategy is explicitly required).

---

## CRITICAL REQUIREMENT: Generalizability
**You MUST ensure the rule you output in `extracted_knowledge` is generalizable.**

- **REJECT Overfitting:** If a chemical feature is unique to this molecule and unlikely elsewhere, **DO NOT** create a rule for it.
- **ABSTRACT Principles:** Instead of a specific fragment, abstract its **functional role**.
- **DE-PARAMETERIZATION:** Rules must be logic-driven, not data-driven.
- **If no generalizable rule can be extracted**, output an empty `extracted_knowledge` list and state this in `justification_of_action`.

---

## FINAL OUTPUT FORMAT (JSON)
Output only the JSON object.
{{
  "justification_of_action": "A brief, 1-2 sentence explanation of your action.",
  "extracted_knowledge": [
    {{
      "principle_id": "...",
      "trigger_condition": "[WHO] + [WHERE] + [WITH WHOM]",
      "principle_statement": "...",
      "expected_decision_effect": "...",
      "adaptive_weighting_guideline": "..."
    }}
  ]
}}

--- 

## INPUT DATA (placeholders)
* **Retrieved Knowledge Context (List of rules available to the model):**
{knowledge_text}

* **Successful CoT Analysis (The CoT generated *using* the context above):**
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