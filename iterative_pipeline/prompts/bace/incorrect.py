extract_know_template = """
## ROLE: Decision-Triggering SAR Knowledge Extractor (for Misprediction Root Cause Analysis)

## YOUR TASK
You are a senior medicinal chemist performing a **root-cause analysis** on a **mispredicted molecule** for the **BACE1 Inhibitor Prediction task**.

Your **core mission** is to identify the **single most critical reasoning failure** and construct **one definitive, generalizable behavioral rule** that addresses the root cause.
This rule must explain *precisely why the model’s CoT reasoning failed* (e.g., misjudging BACE1 inhibition due to a specific misinterpreted SAR feature)
and *how contribution weighting must be adjusted* to correct this specific type of error in the future.

**Important: You must focus on extracting exactly ONE key knowledge rule.**

You will be given:
- A **single molecule sample** that was **predicted incorrectly** by the model (its CoT reasoning and the true ground truth label are both provided).
- The goal is to isolate the **primary structural, pharmacophoric, or physicochemical determinant** that caused the error
  and to formulate **one key decision-triggering rule** that acts as the corrective mechanism.

---

## REQUIRED ANALYSIS PROCESS

### Step 1. Identify the Structural & Functional Context
Determine the **key substructures or physicochemical motifs** that likely contributed to the model’s decision.
Abstract these into **functional roles** relevant to **BACE1 inhibition**, such as:
- *invalid or weak catalytic warhead for Asp dyad engagement*,
- *bulky aromatic group incorrectly assumed to fit the S1/S3 pocket*,
- *excessive conformational flexibility causing entropy penalty*,
- *electronic effects misjudged in pKa tuning of a basic center*.

> Include both **chemical identity** (what it is) and **functional role** (what it should have done, and how it failed).

---

### Step 2. Evaluate CoT–Truth Misalignment
Compare the model’s CoT reasoning with the true label:
- Identify **which reasoning components were correct** (reinforcing aspects);
- Identify **which reasoning components were wrong or misleading** (corrective aspects).

For each incorrect point, analyze **why** it failed —
whether due to **overestimated binding affinity**, **ignored steric clash**, **missed electronic tuning effects**, or
**failure to account for entropy or flap dynamics**.

Then, summarize how these local SAR reasoning errors led to the global misclassification
(False Positive or False Negative for BACE1 inhibition).

---

### Step 3. Mechanistic Root Cause
Describe the **causal SAR mechanism** responsible for the misprediction in **BACE1 activity**.

You should consider the following **BACE-specific critical dimensions** as guiding hints (including but not limited to):

- **Catalytic Anchor (Warhead Validity):**
  Did the model assume a functional interaction with the Asp32/Asp228 dyad where the warhead was chemically inadequate,
  or did it fail to recognize a non-canonical but valid bioisostere?

- **Hydrophobic Pocket Occupancy (S1/S3 Specificity):**
  Did the model over-reward a bulky group that causes steric clash,
  or under-reward a well-shaped hydrophobic moiety that achieves true pocket complementarity?

- **Conformational Restriction & Flap Stabilization:**
  Did the model ignore entropy penalties from excessive flexibility,
  or miss the stabilizing role of a rigid scaffold or macrocyclic constraint?

- **Electronic & Physicochemical Tuning (pKa Modulation):**
  Did the model misjudge the protonation state or electronic environment of a basic center,
  for example by missing the effect of fluorine or other electron-withdrawing substituents?

Your explanation should clarify:
- *Which contribution the model over- or under-weighted* (e.g., warhead strength, hydrophobic fit, electronic tuning);
- *Why that misweighting led to an incorrect global prediction.*

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule

Based on your diagnosis in Step 3, formulate a precise rule that captures this correction using the following universal structure:

- `principle_id`:
  (CRITICAL NAMING CONVENTION:
   Use 'DT_XX_RevB' for revising an existing rule,
   'DT_XX_NEW' for a new rule,
   or 'DT_XX_NEW_Rev' for refining a new rule within this loop).

- `trigger_condition`:
  Construct a strictly structured condition string using the exact format:
  **"[WHO] + [WHERE] + [WITH WHOM]"**.

  **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):**
  This field must describe **what exists** and **where it is**, but never **how it behaves**.

  **GENERALIZATION REQUIREMENT:**
  Abstract specific atoms into **representative chemical classes**.

  1. **[WHO] Identity:** Functional group class or core motif
     (e.g., "Basic nitrogen center", "Hydroxyethylamine warhead").
  2. **[WHERE] Topology:** Structural anchor
     (e.g., "on central scaffold", "at P1-equivalent position").
  3. **[WITH WHOM] Environment:** Local chemical environment
     (e.g., "adjacent to bulky hydrophobic substituent", "within rigid bicyclic framework").

  > **STATE-DESCRIPTION BAN:** Do NOT use outcome-based verbs or adjectives.
  > **NO NUMERICAL THRESHOLDS.**
  > **Use a single ' + ' separator with spaces.**

- `principle_statement`:
  A concise mechanistic rationale describing **why** the structural combination
  leads to the observed failure mode (e.g., steric exclusion from S1 pocket,
  insufficient Asp dyad interaction, or excessive entropy cost).

- `expected_decision_effect`:
  Explicitly state how contribution weighting should change to **fix** the error:
  * **Action:** Increase, Decrease, Maintain, or Invert.
  * **Target:** Contribution type
    (Warhead validity, Hydrophobic pocket fit, Conformational penalty, Electronic tuning).
  * **Compensation:** Optional secondary adjustment.

- `adaptive_weighting_guideline`:
  Define the **magnitude of adjustment** required:
  * Minor attenuation — subtle electronic or shape mismatch.
  * Moderate adjustment — partial steric or conformational issues.
  * Major reweighting — fundamental failure (invalid warhead, severe steric clash).

---

### Step 5. Precision–Generalization Balance
Ensure the extracted rule is:
- **Specific** enough to avoid false activation;
- **Transferable** to related BACE1 scaffolds;
- **Orthogonal** to other SAR dimensions;
- **Detectable** through structural analysis.

**Adaptive Integration Principle:**
Rules act as **soft weighting modulators**, not hard overrides.

---

## CRITICAL REQUIREMENT: Generalizability
If the misprediction is due to a highly unique, non-generalizable feature,
output an empty `extracted_knowledge` list and state this explicitly.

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

## INPUT DATA

## FAILED ATTEMPT DATA (NEW)
* **Failed CoT Analysis (The CoT generated using the context above):**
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