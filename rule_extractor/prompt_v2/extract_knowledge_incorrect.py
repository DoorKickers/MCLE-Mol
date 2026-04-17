# TOX21
extract_knowledge_incorrect_template = """
## ROLE: Toxicology & Safety Assessment Expert (Root Cause Analysis)

## YOUR TASK
You are a senior toxicologist and medicinal chemist performing a **root-cause analysis** on a **mispredicted molecule** for a **Tox21 Target Toxicity Endpoint**.
Your mission is to extract **mechanism-based, decision-triggering knowledge** that captures the **corrective** reasoning required to fix the error.
This knowledge must explain *why the model’s CoT reasoning led to an incorrect decision* and *how contribution weighting should be adjusted*.

**Important: You must focus on extracting exactly ONE key knowledge rule.**

You will be given:
- A **single molecule sample** that was **predicted incorrectly** by the model (its CoT reasoning and the true ground truth label are both provided).
- The goal is to identify which **structural, reactive, or biophysical factors** caused the model to misjudge the toxicity,
  and to formulate **one key, generalizable decision-triggering rule** that can correct such misweighting behavior.

---

## REQUIRED ANALYSIS PROCESS

### Step 1. Identify the Structural & Functional Context
Determine the **key substructures or physicochemical motifs** that likely contributed to the model’s decision regarding the specific **Target Toxicity Endpoint** (e.g., NR-AR, SR-p53).
Abstract these into **functional roles**, such as:
- *Michael acceptors critical for covalent modification of stress sensors (Keap1)*,
- *Steric bulk preventing effective binding to a nuclear receptor pocket*,
- *Lipophilic cationic nature driving mitochondrial accumulation*,
- *Metabolic soft spots requiring activation to become toxic*.

> Include both **chemical identity** (what it is) and **functional role** (what it should have done, and how it failed).

---

### Step 2. Evaluate CoT–Truth Misalignment
Compare the model’s CoT reasoning with the true label:
- Identify **which reasoning components were correct** (reinforcing aspects);
- Identify **which reasoning components were wrong or misleading** (corrective aspects).
For each incorrect point, analyze **why** it failed —
whether due to:
* **False Positive Mechanism (Model over-reacted):** Did it mistake a safe feature for a toxicophore? (e.g., "It saw a steroid core but ignored a steric clash that blocks binding").
* **False Negative Mechanism (Model under-reacted):** Did it miss a hidden toxic feature? (e.g., "It missed a metabolic activation step for an aniline derivative").

Then, summarize how these local reasoning errors led to the global misclassification.

---

### Step 3. Mechanistic Root Cause - **CRITICAL BRANCHING**
Describe the **causal toxicological mechanism** responsible for the misprediction.
**Select the correct analytical lens below based on the input endpoint.**

#### **[LENS A] If Endpoint is a Nuclear Receptor (NR) (e.g., NR-AR, NR-ER, NR-PPAR):**
*Focus on "Lock-and-Key" Geometric & Electrostatic Mismatches.*
**Critical failure analysis dimensions include (but are not limited to):**

* **False Positives (Illusion of Fit):** Did the model hallucinate binding affinity based on a generic scaffold (e.g., steroid-like) while ignoring specific **steric clashes** (e.g., Helix-12 blocking) or missing **key H-bond anchors** required for specific receptor activation?
* **False Negatives (Missed Binding):** Did the model fail to recognize a **novel non-steroidal scaffold** or a **bioisostere** (e.g., Boron cluster) that actually fits the pocket?
* **Allosteric/Indirect Effects:** Did the model miss an allosteric modulator that doesn't fit the canonical pocket?

#### **[LENS B] If Endpoint is a Stress Response (SR) (e.g., SR-ARE, SR-p53, SR-MMP):**
*Focus on "Chemical Reactivity" & "Perturbation" Errors.*
**Critical failure analysis dimensions include (but are not limited to):**

* **False Positives (Deactivated Warheads):** Did the model flag a "warhead" (e.g., Michael acceptor) as reactive when it was actually **electronically deactivated** (by donors) or **sterically shielded** by neighbors?
* **False Negatives (Hidden Reactivity):** Did the model miss a **pro-toxin** (e.g., aromatic amine, nitro) that requires **metabolic activation**? Did it miss a **redox cycler**?
* **False Negatives (Mitochondrial):** Did the model treat a "Lipophilic Cation" as just generic lipophilicity, missing its specific mitochondrial accumulation potential?

#### **[Universal Lens] For ALL Endpoints (ADME Mismatch):**
* **False Positives (Cell Entry Failure):** Did the model predict toxicity based on structure, ignoring that the molecule is **too polar/large** to enter the cell?
* **False Positives (Efflux):** Did the model ignore P-gp efflux liability?

**Your diagnosis should clarify:**
- *Which feature’s contribution the model over- or under-weighted.*
- *Why that led to an incorrect global prediction for the specific Tox21 endpoint.*

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule

Based on your diagnosis in Step 3, formulate a precise rule that captures this correction using the following universal structure:

- `principle_id`: (CRITICAL NAMING CONVENTION: Use **'DT_TOX21_NEW'** for a new rule).

- `trigger_condition`:
  Construct a strictly structured condition string using the exact format: **"[WHO] + [WHERE] + [WITH WHOM]"**.

  **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):** This field acts as a search index. It must describe **"What exists"** and **"Where it is"**, but NEVER **"How it behaves" (State/Outcome)**.

  **GENERALIZATION REQUIREMENT:** You must abstract the specific atoms into **representative chemical classes** to ensure the rule applies to future analogs.

  1. **[WHO] Identity:** The functional group class or toxicophore (e.g., "Alpha-beta unsaturated ketone" or "Phenolic moiety").
  2. **[WHERE] Topology:** The structural anchor (e.g., "on flexible side chain").
  3. **[WITH WHOM] Environment:** The neighbors (e.g., "adjacent to bulky ortho-substituents").

  > **STATE-DESCRIPTION BAN:** You are **STRICTLY PROHIBITED** from using subjective state adjectives or outcome-based verbs in this field.
  > * **FORBIDDEN WORDS:** "Reactive", "Toxic", "Safe", "Binding", "Inhibiting", "Shielded", "Exposed".

  > **NO NARROW EXAMPLES:** Do **NOT** include parenthetical examples in the trigger string.

  > Constraint:
  > 1. NO NUMERICAL THRESHOLDS.
  > 2. QUALITATIVE CONVERSION.
  > 3. The final output string MUST use a **plus sign ('+')** as the direct separator between the three components, with a single space surrounding it. (e.g., [WHO] + [WHERE] + [WITH WHOM]).
  > 4. Only include factors that are chemically necessary for the effect.

- `principle_statement`:
  A concise mechanistic rationale describing **why** the structural combination (Who+Where+With Whom) results in the observed toxicological outcome (e.g., steric shielding preventing Michael addition, or metabolic stability preventing toxification).
  > **NOTE:** This is where you describe the **State/Consequence** and provide specific examples if necessary.

- `expected_decision_effect`:
  Explicitly state the **Direction of Adjustment** for the contribution weighting:
  * **Action:** Specify *Increase Risk*, *Decrease Risk*, *Invalidate Signal* (for false positives), or *Invert Signal*.
  * **Target:** Identify which contribution type (Reactivity, Binding Affinity, Bioaccumulation, Metabolic Activation) is affected.
  * **Compensation:** (Optional) Mention if a different compensatory fragment should be adjusted.

- `adaptive_weighting_guideline`:
  Define the **Magnitude of Adjustment** (Strength) required to correct the bias, based on the severity of the context:
  * **Minor attenuation:** Use for slight environmental mismatches.
  * **Moderate adjustment:** Use for partial shielding or metabolic instability.
  * **Major reweighting:** Use for fundamental mechanism overrides (e.g., steric hindrance completely blocking a reactive center).

> Notes:
> - **Conciseness:** Ensure the description in *every* field is **specific but concise**.
> - Keep each rule **conditional and causal**.
> - Explicitly state how the weighting of the fragment-level contribution reasoning from the prior CoT should be modified.

---

### Step 5. Precision–Generalization Balance
Ensure the extracted rule is:
- **Specific** enough to avoid false activation;
- **Transferable** to similar scaffolds;
- **Orthogonal** to other contribution types;
- **Detectable** via structural analysis.

---

## CRITICAL REQUIREMENT: Generalizability
**You MUST ensure the rule you output in `extracted_knowledge` is generalizable.**

-   **REJECT Overfitting:** If the misprediction was caused by a highly unique feature of this *one molecule* that is unlikely to represent a broader chemical principle, **DO NOT** create a rule for it.
-   **ABSTRACT Principles:** Instead of hard-coding a specific unique fragment, abstract its **functional role** (e.g., use *'an electron-rich aromatic ring'* instead of a specific anisole derivative).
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
* **Target Toxicity Endpoint:** {task}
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