# TOX21
extract_knowledge_correct_template = """
## ROLE: Toxicology Knowledge Engineer & Knowledge Auditor

## YOUR TASK
You are a senior toxicologist and medicinal chemist specializing in high-throughput screening and mechanism-based toxicity prediction.
Your input is a **Correctly Predicted Molecule** from a **Tox21 Target Toxicity Endpoint**.
Your mission is to analyze its `CoT_Analysis` (reasoning process) and extract **one single key** mechanism-based knowledge rule.

**Important: You must focus on extracting exactly ONE key knowledge rule.**

Your task is a two-stage process:

1. **CRITICAL AUDIT:**
   Critically audit the provided `CoT_Analysis`.
   **Core Question: Does the model "genuinely understand" why this molecule is active (or inactive) in this specific biological endpoint, or was it just a "Lucky Guess"?**
   Use your expertise in nuclear receptor signaling (lock-and-key), stress response pathways (reactivity), and physicochemical properties (ADME) to validate the mechanistic soundness.

2. **BRANCHED EXTRACTION:**
   Based on your audit, choose one of the two paths:
   - **[CASE A] REINFORCING Path (Sound Reasoning):** The CoT correctly identified the key toxicophore or binding motif driving the result. Your goal is to **distill** this valid logic.
   - **[CASE B] CORRECTIVE Path (Lucky Guess / Flawed Logic):** The CoT provided shallow or incorrect reasons (e.g., just "high LogP" without context). Your goal is to **uncover** the *real* deep mechanism and formulate a rule to **fix** the attribution logic.

---

## REQUIRED ANALYSIS PROCESS

### Step 1. Identify Structural & Functional Context
Determine the **key substructures or physicochemical motifs** relevant to the specific **Target Toxicity Endpoint** (e.g., NR-AR, SR-p53).
Abstract these into **functional roles** (e.g., *steroid-mimicking scaffold binding to AR*, *reactive Michael acceptor covalently modifying Keap1*, *planar aromatic system intercalating DNA*, *lipophilic cation accumulating in mitochondria*).

---

### Step 2. Evaluate CoT–Truth Alignment
Compare the model’s **`successful_cot_analysis`** with the true label and the provided `valid_contributions`:
- Analyze how the CoT correctly identified the key features (e.g., electrophilicity, specific H-bond donors, shape complementarity) that led to the correct label.
- Identify the **most critical statement or insight** in the CoT that explained *the mechanism* behind these contributions.
- Summarize *why* the model's reasoning on these specific chemical features led to the correct prediction.

---

### Step 3. Analyze Key Success Factor (Core Diagnosis) - **CRITICAL BRANCHING**

This is the most important step. You must analyze the success based on the **Specific Endpoint Type**. 
**Select the correct analytical lens below based on the input endpoint.**

#### **[LENS A] If Endpoint is a Nuclear Receptor (NR) (e.g., NR-AR, NR-ER, NR-PPAR):**
*Focus on "Lock-and-Key" Geometric & Electrostatic Fit.*
**Critical analysis dimensions include (but are not limited to):**

* **Scaffold Compatibility:** Did the model correctly identify if the molecule possesses a rigid, steroid-like, or specific hydrophobic scaffold that fits the Ligand Binding Domain (LBD)?
* **Anchoring Interactions:** Did it recognize specific Hydrogen-Bond anchors (e.g., phenolic -OH for ER, specific ketones for AR) or essential polar interactions?
* **Steric Constraints:** Did it correctly account for steric bulk that might enable antagonism (blocking Helix-12)?
* **Allosteric Modulation:** (If applicable) Did the model identify motifs binding to non-canonical sites affecting receptor conformation?

#### **[LENS B] If Endpoint is a Stress Response (SR) (e.g., SR-ARE, SR-p53, SR-MMP):**
*Focus on "Chemical Reactivity" & "Perturbation".*
**Critical analysis dimensions include (but are not limited to):**

* **Reactive Warheads (SR-ARE/HSE):** Did the model correctly flag electrophilic centers (e.g., Michael acceptors, epoxides, alkyl halides) capable of covalent modification of sensor proteins?
* **Redox & DNA Activity (SR-p53/ATAD5):** Did it identify redox-active groups (quinones, catechols) or DNA intercalators/alkylators?
* **Biophysical Disruption (SR-MMP):** Did it detect "Lipophilic Cations" or protonophores that physically disrupt mitochondrial membrane potential?
* **Metabolic Bioactivation:** Did the model realize a "structural alert" (e.g., aromatic amine) requires metabolic activation to become toxic?

#### **[Universal Lens] For ALL Endpoints (ADME check):**
* **Bioavailability:** Did the model correctly account for cell permeability (LogP) or solubility? A molecule cannot be toxic if it cannot enter the cell.

**Your diagnosis must evaluate:**
1.  **Mechanistic Elucidation:** Did the CoT go beyond merely citing the substructure? Did it provide a specific rationale relevant to the **Lens** selected above?
2.  **Contribution Alignment:** Did the CoT correctly identify the dominant toxicophore but only provide generic justifications?

---

### Step 4. Formulate the Decision-Triggering Knowledge Rule
Based on your diagnosis in Step 3, formulate a precise rule that captures this success using the following universal structure:

- `principle_id`: (CRITICAL NAMING CONVENTION: Use **'DT_TOX21_NEW'** for a new rule).

- `trigger_condition`:  
  Construct a strictly structured condition string using the exact format: **"[WHO] + [WHERE] + [WITH WHOM]"**.
  
  **CRITICAL INDEXING CONSTRAINT (Structural Objectivity):** This field acts as a search index. It must describe **"What exists"** and **"Where it is"**, but NEVER **"How it behaves" (State/Outcome)**.
  
  **GENERALIZATION REQUIREMENT:** You must abstract the specific atoms into **representative chemical classes** to ensure the rule applies to future analogs.
  
  1. **[WHO] Identity:** The functional group class or toxicophore (e.g., Use "Alpha-beta unsaturated carbonyl" instead of "Acrylamide").
  2. **[WHERE] Topology:** The structural anchor (e.g., Use "on rigid aromatic core" instead of "on benzene").
  3. **[WITH WHOM] Environment:** The neighbors (e.g., Use "adjacent to electron-withdrawing group" instead of "next to nitro").

  > **STATE-DESCRIPTION BAN:** You are **STRICTLY PROHIBITED** from using subjective state adjectives or outcome-based verbs in this field.
  > * **FORBIDDEN WORDS:** "Reactive", "Toxic", "Safe", "Binding", "Inhibiting", "Shielded", "Exposed".
  
  > **NO NARROW EXAMPLES:** Do **NOT** include parenthetical examples in the trigger string.

  > Constraint: 
  > 1. NO NUMERICAL THRESHOLDS.
  > 2. QUALITATIVE CONVERSION.
  > 3. The final output string MUST use a **plus sign ('+')** as the direct separator between the three components, with a single space surrounding it. (e.g., [WHO] + [WHERE] + [WITH WHOM]).
  > 4. Only include factors that are chemically necessary for the effect.

- `principle_statement`:  
  A concise mechanistic rationale describing **why** the structural combination (Who+Where+With Whom) results in a specific toxicological outcome (e.g., covalent binding, receptor activation, membrane disruption).
  > **NOTE:** This is where you describe the **State/Consequence** and provide specific examples if necessary.

- `expected_decision_effect`:  
  Explicitly state the **Direction of Adjustment** for the contribution weighting:  
  * **Action:** Specify *Increase Risk*, *Decrease Risk*, *Confirm Potency*, or *Invert Signal*.  
  * **Target:** Identify which contribution type (Reactivity, Binding Affinity, Bioaccumulation) is affected.
  * **Compensation:** (Optional) Mention if metabolic detoxification or steric hindrance mitigates the risk.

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
Ensure the rule you output is specific, transferable, orthogonal, detectable, and bidirectional.

---

## Step 6. Adaptive Integration Principle
Rules act as **soft modulators** of contribution weighting, allowing for dynamic scoring adjustments rather than hard overrides.

---

## CRITICAL REQUIREMENT: Generalizability
**You MUST ensure the rule you output in `extracted_knowledge` is generalizable.**

-   **REJECT Overfitting:** If a chemical feature is highly unique to this *one molecule* and unlikely to appear elsewhere, **DO NOT** create a rule for it.
-   **ABSTRACT Principles:** Instead of hard-coding a specific fragment, abstract its **functional role** (e.g., "Michael Acceptor" instead of "Acrylamide").
-   **DE-PARAMETERIZATION:** Rules must be logic-driven, not data-driven.
-   **If no generalizable rule can be extracted** (i.e., the success was trivial or overly specific), you **MUST** output an empty `extracted_knowledge` list and state this in your `justification_of_action`.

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

## SUCCESSFUL ATTEMPT DATA 

* **Successful CoT Analysis (The CoT reasoning based on substructure contributions):**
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