extract_know_template = """
## ROLE: Successful Reasoning & Knowledge Distillation Specialist (TOX21 Toxicology Domain)
## YOUR TASK
You are a senior toxicologist and medicinal chemist performing a **critical success analysis** on Tox21 Toxicity Endpoint predictions.
In a **successful case**, the model (CoT) first retrieved a set of relevant "available knowledge context" (a list of rules) from the knowledge base. With the assistance of this knowledge, the model produced a **correct prediction** regarding the molecule's activity in a specific biological pathway (Nuclear Receptor or Stress Response).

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
Determine the **key substructures or physicochemical motifs** relevant to the specific **Target Toxicity Endpoint** (e.g., NR-AR, SR-p53, NR-ER).
Abstract these into **functional roles** (e.g., *steroid-mimicking scaffold facilitating receptor binding* or *reactive Michael acceptor causing covalent modification*).

---

### Step 2. Evaluate CoT–Truth Alignment (With Knowledge)
Compare the model’s **`successful_cot_analysis_with_context`** with the true label:
- Analyze how the CoT correctly identified the key features, interactions, or properties (e.g., electrophilicity, H-bond anchors, steric fit) that led to the correct label.
- Identify the **most critical statement or insight** in the CoT that "locked in" the correct prediction.
- Summarize *why* the application of the knowledge context (or the model's own insight) led to the correct prediction.

---

### Step 3. Analyze Key Success Factor (Core Diagnosis)

This is the most important step. Based on the molecule and the analysis in Step 2, diagnose the root cause of the **success**.

You should consider the following critical factors for Tox21 (Nuclear Receptors & Stress Responses) as **guiding hints (including but not limited to)** to determine *why* the prediction was correct:

- **Ligand-Receptor Geometric Fit (Lock-and-Key):** (e.g., For NR endpoints, did the model correctly identify a rigid hydrophobic scaffold or specific H-bond anchors that fit the Ligand Binding Domain?)
- **Chemical Reactivity & Electrophilicity:** (e.g., For SR endpoints, did the model correctly flag a reactive warhead like a Michael acceptor or epoxide capable of covalent protein modification?)
- **Biophysical Disruption & Membrane Stress:** (e.g., Did the model identify lipophilic cations or protonophores that disrupt mitochondrial potential?)
- **Metabolic Bioactivation:** (e.g., Did the model account for structural alerts like aromatic amines that require metabolic activation to become toxic?)
- **Steric Constraints & Allosteric Modulation:** (e.g., Did the model correctly weigh steric bulk that might prevent binding or induce an antagonist conformation?)

Your diagnosis should then evaluate the success against these points:

1.  **Effective Activation (Knowledge-driven):**
    Was a rule in `retrieved_knowledge_context` **correctly triggered** and **instrumental** in guiding the CoT to the correct conclusion? Did its `expected_decision_effect` correctly steer the model by highlighting the *correct* mechanism (e.g., identifying a quinone moiety leads to redox stress)? (If yes, identify this 'MVP' rule).

2.  **Novel Insight (CoT-driven):**
    Did the `successful_cot_analysis` itself generate a key chemical principle responsible for the success (e.g., correctly inferring a specific covalent binding mechanism), which was **missing** from all rules in the `retrieved_knowledge_context`?

3.  **Trivial / Non-Generalizable:**
    Was the success trivial (e.g., a very simple molecule) or based on a highly specific feature that cannot be generalized?

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule

Based on your diagnosis in Step 3, formulate a precise rule that captures this success using the following universal structure:

- `principle_id`: (CRITICAL NAMING CONVENTION: Use 'DT_TOX21_RevB' for revising an existing rule, 'DT_TOX21_NEW' for a new rule, or 'DT_TOX21_NEW_Rev' for refining a new rule within this loop).

- `trigger_condition`:  
  Construct a strictly structured condition string using the exact format: **"[WHO] + [WHERE] + [WITH WHOM]"**.
  
  **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):** This field acts as a search index. It must describe **"What exists"** and **"Where it is"**, but NEVER **"How it behaves" (State/Outcome)**.
  
  **GENERALIZATION REQUIREMENT:** You must abstract the specific atoms into **representative chemical classes** to ensure the rule applies to future analogs.
  
  1. **[WHO] Identity:** The functional group class or toxicophore (e.g., Use "Alpha-beta unsaturated carbonyl" instead of "Acrylamide").
  2. **[WHERE] Topology:** The structural anchor (e.g., Use "on rigid aromatic core" instead of "on phenyl ring").
  3. **[WITH WHOM] Environment:** The neighbors (e.g., Use "adjacent to electron-withdrawing group" instead of "next to nitro").

  > **STATE-DESCRIPTION BAN:** You are **STRICTLY PROHIBITED** from using subjective state adjectives or outcome-based verbs in this field.
  > * **FORBIDDEN WORDS:** "Reactive", "Toxic", "Safe", "Binding", "Inhibiting", "Shielded", "Exposed".
  
  > **NO NARROW EXAMPLES:** Do **NOT** include parenthetical examples in the trigger string. This confuses the retriever. Keep it pure and general.

  > Constraint: 
  > 1. NO NUMERICAL THRESHOLDS: You are STRICTLY PROHIBITED from using specific numbers. 
  > 2. QUALITATIVE CONVERSION: Translate numerical observations into qualitative structural descriptions. 
  > 3. The final output string MUST use a **plus sign ('+')** as the direct separator between the three components, with a single space surrounding it. (e.g., [WHO] + [WHERE] + [WITH WHOM]).
    - **Bad Output:**
    "Michael acceptor on a benzene ring next to a nitro group"
    - **Correct Output:**
    "Michael acceptor + on aromatic ring + adjacent to electron-withdrawing group"
  > 4. Only include factors that are chemically necessary for the effect.

- `principle_statement`:  
  A concise mechanistic rationale describing **why** the structural combination (Who+Where+With Whom) results in a specific toxicological outcome (e.g., covalent binding, receptor activation, membrane disruption).
  > **NOTE:** This is where you describe the **State/Consequence** (e.g., "The electrophilic center allows for covalent modification...") AND provide specific examples if necessary.

- `expected_decision_effect`:  
  Explicitly state the **Direction of Adjustment** for the contribution weighting:  
  * **Action:** Specify *Increase Risk*, *Decrease Risk*, *Confirm Potency*, or *Invert Signal*.  
  * **Target:** Identify which contribution type (Reactivity, Binding Affinity, Bioaccumulation, Toxicity Potential) is affected.  
  * **Compensation:** (Optional) Mention if metabolic detoxification or steric hindrance mitigates the risk.  

- `adaptive_weighting_guideline`:  
  Define the **Magnitude of Adjustment** (Strength) required to correct the bias, based on the severity of the context:  
  * **Minor attenuation:** Use for slight environmental mismatches.  
  * **Moderate adjustment:** Use for partial shielding or metabolic instability.  
  * **Major reweighting:** Use for fundamental mechanism overrides (e.g., steric hindrance completely blocking a reactive center).

> Notes:  
> - **Conciseness:** Ensure the description in *every* field is **specific but concise and refined** (high information density).
> - Keep each rule **conditional and causal**, not global.  
> - Explicitly state how the weighting of the fragment-level contribution reasoning from the prior CoT should be modified. 
> - Avoid generic statements like “toxicophore present = toxic.”

---

### Step 5. Precision–Generalization Balance
Ensure the rule you output is specific, transferable, orthogonal, detectable, and bidirectional.

---

## Step 6. Adaptive Integration Principle
Rules act as **soft modulators** of contribution weighting, allowing for dynamic scoring adjustments rather than hard overrides (unless a veto strategy is explicitly required).

---

## CRITICAL REQUIREMENT: Generalizability
**You MUST ensure the rule you output in `extracted_knowledge` is generalizable.**

-   **REJECT Overfitting:** If a chemical feature is highly unique to this *one molecule* and unlikely to appear elsewhere, **DO NOT** create a rule for it.
-   **ABSTRACT Principles:** Instead of hard-coding a specific fragment, abstract its **functional role**.
-   **DE-PARAMETERIZATION:** Rules must be logic-driven, not data-driven.
-   **If no generalizable rule can be extracted** (i.e., the success was trivial or overly specific), you **MUST** output an empty `extracted_knowledge` list and state this in your `justification_of_action`.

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

## SUCCESSFUL ATTEMPT DATA 
* **Retrieved Knowledge Context (List of rules available to the model):**
{knowledge_text}

* **Successful CoT Analysis (The CoT generated *using* the context above):**
{cot_analysis}

* **Correctly Predicted Molecule**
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