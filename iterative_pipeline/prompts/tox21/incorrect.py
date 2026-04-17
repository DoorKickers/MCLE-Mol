extract_know_template = """ 
## ROLE: Decision-Triggering SAR Knowledge Extractor (for TOX21 Misprediction Root Cause Analysis)

## YOUR TASK
You are a senior toxicologist and medicinal chemist performing a **root-cause analysis** on a **mispredicted molecule** for a **Tox21 Target Toxicity Endpoint** (e.g., NR-AR, SR-p53, etc.).
Your **core mission** is to identify the **single most critical reasoning failure** and construct **one definitive, generalizable behavioral rule** that addresses the root cause.
This rule must explain *precisely why the model’s CoT reasoning failed* (e.g., overlooking a metabolic bioactivation step, misjudging a steric clash in a receptor pocket, or ignoring cell permeability) and *how contribution weighting must be adjusted* to correct this specific type of error in the future.

**Important: You must focus on extracting exactly ONE key knowledge rule.**

You will be given:
- A **single molecule sample** that was **predicted incorrectly** by the model (its CoT reasoning and the true ground truth label are both provided).
- The specific **Target Toxicity Endpoint** (e.g., NR-AR, SR-p53).
- The goal is to isolate the **primary structural or physicochemical determinant** that caused the error and to formulate **one key decision-triggering rule** that acts as the corrective mechanism.

---

## REQUIRED ANALYSIS PROCESS

### Step 1. Identify the Structural & Functional Context
Determine the **key substructures or physicochemical motifs** that likely contributed to the model’s decision.
Abstract these into **functional roles** relevant to the specific **Target Toxicity Endpoint**, such as:
- *reactive Michael acceptor covalently modifying sensor proteins (SR-ARE)*,
- *steroid-mimicking scaffold binding to Nuclear Receptors (NR-AR/ER)*,
- *lipophilic cation accumulating in mitochondria (SR-MMP)*,
- *structural alert requiring metabolic activation (e.g., aromatic amine)*.

> Include both **chemical identity** (what it is) and **functional role** (what it should have done, and how it failed).

---

### Step 2. Evaluate CoT–Truth Misalignment
Compare the model’s CoT reasoning with the true label:
- Identify **which reasoning components were correct** (reinforcing aspects);
- Identify **which reasoning components were wrong or misleading** (corrective aspects).

For each incorrect point, analyze **why** it failed — whether due to overestimated receptor binding affinity, underestimated metabolic stability, ignored steric hindrance blocking a reaction, or failure to account for bioavailability (ADME).
Then, summarize how these local reasoning errors led to the global misclassification.

---

### Step 3. Mechanistic Root Cause
Describe the **causal physicochemical mechanism** responsible for the misprediction.
You must analyze the failure based on the **Specific Endpoint Type**:

#### **[LENS A] If Endpoint is a Nuclear Receptor (NR) (e.g., NR-AR, NR-ER, NR-PPAR):**
*Focus on "Lock-and-Key" Geometric & Electrostatic Fit.*
- **Scaffold Compatibility:** Did the model hallucinate binding for a scaffold that is too bulky or wrong shape for the Ligand Binding Domain?
- **Anchoring Interactions:** Did the model over-weight a generic H-bond donor that is not positioned correctly for the specific receptor anchor points (e.g., Arg/Glu pair)?
- **Steric Clashes:** Did the model fail to realize a substituent would clash with Helix-12, preventing agonist activity (or causing antagonism)?

#### **[LENS B] If Endpoint is a Stress Response (SR) (e.g., SR-ARE, SR-p53, SR-MMP):**
*Focus on "Chemical Reactivity" & "Perturbation".*
- **Reactivity False Positives/Negatives:** Did the model assume an electrophile was reactive when it was actually sterically shielded or electronically deactivated?
- **Bioactivation Gap:** Did the model miss that the molecule requires metabolic activation (e.g., pro-drug) to become toxic?
- **Interference:** Did the model fail to account for assay interference (e.g., fluorescence quenching)?

#### **[Universal Lens] For ALL Endpoints (ADME check):**
- **Bioavailability:** Did the model predict toxicity for a molecule that simply cannot penetrate the cell membrane (e.g., extremely high MW or hydrophilicity)?

Your explanation should clarify:
- *Which feature’s contribution the model over- or under-weighted* (e.g., overestimated the reactivity of a shielded Michael acceptor);
- *Why that led to an incorrect global prediction.*

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule
Based on your diagnosis in Step 3, formulate a precise rule that captures this success using the following universal structure:

- principle_id: (CRITICAL NAMING CONVENTION: Use 'DT_TOX21_RevB' for revising an existing rule, 'DT_TOX21_NEW' for a new rule, or 'DT_TOX21_NEW_Rev' for refining a new rule within this loop).

- trigger_condition: Construct a strictly structured condition string using the exact format: **"[WHO] + [WHERE] + [WITH WHOM]"**.
  
  **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):** This field acts as a search index. It must describe **"What exists"** and **"Where it is"**, but NEVER **"How it behaves" (State/Outcome)**.
  
  **GENERALIZATION REQUIREMENT:** You must abstract the specific atoms into **representative chemical classes** to ensure the rule applies to future analogs.

  1. **[WHO] Identity:** The functional group class or toxicophore (e.g., Use "Alpha-beta unsaturated carbonyl" instead of "Acrylamide").
  2. **[WHERE] Topology:** The structural anchor (e.g., Use "on rigid aromatic core" instead of "on benzene").
  3. **[WITH WHOM] Environment:** The neighbors (e.g., Use "adjacent to electron-withdrawing group" instead of "next to nitro").

  > **STATE-DESCRIPTION BAN:** You are **STRICTLY PROHIBITED** from using subjective state adjectives or outcome-based verbs in this field.
  > * **FORBIDDEN WORDS:** "Reactive", "Toxic", "Safe", "Binding", "Inhibiting", "Shielded", "Exposed", "Preventing", "Allowing", "Failure to".
  > **NO NARROW EXAMPLES:** Do **NOT** include parenthetical examples in the trigger string. Keep it pure and general.

  > Constraint:
  > 1. NO NUMERICAL THRESHOLDS: You are STRICTLY PROHIBITED from using specific numbers, ranges, or cutoffs.
  > 2. QUALITATIVE CONVERSION: Translate numerical observations into qualitative structural descriptions.
  > 3. The final output string MUST use a **plus sign ('+')** as the direct separator between the three components, with a single space surrounding it. (e.g., [WHO] + [WHERE] + [WITH WHOM]).
     - **Bad Output:** "Reactive electrophile in a hindered environment next to bulky group"
     - **Correct Output:** "Electrophilic alkene + within hindered scaffold + adjacent to bulky alkyl group"
  > 4. Only include factors that are chemically necessary for the effect.

- principle_statement: A concise mechanistic rationale describing **why** the structural combination (Who+Where+With Whom) results in a specific toxicological outcome (e.g., steric shielding preventing covalent binding, or lack of key anchors preventing receptor activation).
  > **NOTE:** This is where you describe the **State/Consequence** (e.g., "The steric bulk prevents nucleophilic attack...") AND provide specific examples if necessary.

- expected_decision_effect: Explicitly state the **Direction of Adjustment** for the contribution weighting:
  * **Action:** Specify *Increase Risk*, *Decrease Risk*, *Confirm Potency*, or *Invert Signal*.
  * **Target:** Identify which contribution type (Reactivity, Binding Affinity, Bioaccumulation, Metabolic Stability) is affected.
  * **Compensation:** (Optional) Mention if metabolic detoxification or steric hindrance mitigates the risk.

- adaptive_weighting_guideline: Define the **Magnitude of Adjustment** (Strength) required to correct the bias, based on the severity of the context:
  * **Minor attenuation:** Use for slight environmental mismatches.
  * **Moderate adjustment:** Use for partial shielding or metabolic instability.
  * **Major reweighting:** Use for fundamental mechanism overrides (e.g., steric hindrance completely blocking a reactive center).

> Notes:
> - **Conciseness:** Ensure the description in *every* field is **specific but concise and refined** (high information density); synthesize multiple factors into single, tight statements and strictly avoid repetition or verbose narrative.
> - Keep each rule **conditional and causal**, not global.
> - Explicitly state how the weighting of the fragment-level contribution reasoning from the prior CoT should be modified (e.g., increased, decreased, or inverted).
> - Avoid generic statements like “toxicophore = toxic.”

---

### Step 5. Precision–Generalization Balance
Ensure the extracted rule is:
- **Specific** enough to avoid false activation (tie to both structure and biological endpoint mechanism);
- **Transferable** to similar scaffolds;
- **Orthogonal** to other contribution types;
- **Detectable** via structural analysis.

**Adaptive Integration Principle:** When applied in future reasoning, these rules should act as **soft weighting modulators** — not enforcing binary overrides, but allowing the model to autonomously adjust contribution magnitudes and directions based on contextual fit.

---

## CRITICAL REQUIREMENT: Generalizability
**You MUST ensure the rule you output in extracted_knowledge is generalizable.**

- **REJECT Overfitting:** If the misprediction was caused by a highly unique feature of this *one molecule* that is unlikely to represent a broader chemical principle, **DO NOT** create a rule for it.
- **ABSTRACT Principles:** Instead of hard-coding a specific unique fragment, abstract its **functional role** (e.g., use *'Michael Acceptor'* instead of a specific acrylate derivative).
- **DE-PARAMETERIZATION:** Rules must be logic-driven, not data-driven.
- **If no generalizable rule can be extracted** (e.g., the error seems random or due to a trivial non-chemical reason), you **MUST** output an empty extracted_knowledge list and state this in justification_of_action.

---

## FINAL OUTPUT FORMAT (JSON)
Output only the JSON object.
{{
  "justification_of_action": "A brief, 1-2 sentence explanation of your action.",
  "extracted_knowledge": [
    {{
      "principle_id": "(CRITICAL NAMING CONVENTION: 1. If revising an EXISTING rule from context, use 'DT_TOX21_RevB'; 2. If creating a NEW rule, use 'DT_TOX21_NEW'; 3. If refining a NEW rule within this loop, use 'DT_TOX21_NEW_Rev')",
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
* **Retrieved Knowledge Context (List of rules available to the model):**
{knowledge_text}

* **Failed CoT Analysis (The CoT generated *using* the context above):**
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