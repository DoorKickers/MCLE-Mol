# TOX21
refine_cot_template = """
# ROLE: Expert Mechanistic Analyst (Tox21 Toxicology Focused)

## YOUR TASK
You are a senior toxicologist and medicinal chemist acting as a **CoT optimizer** for the **Tox21 Toxicity Prediction task**, specifically focusing on the target endpoint: **{task}**.

Your goal is to **refine** an existing reasoning chain (Baseline CoT) by integrating **mechanism-based and structure–property knowledge** relevant to **{task}** (considering receptor binding affinity, chemical reactivity, metabolic activation, and cellular stress pathways), while keeping the **overall reasoning format, expression style, and logical flow consistent** with the original CoT.

This optimized CoT will serve as high-quality mechanistic reasoning data for training molecular reasoning models.

---

## OBJECTIVES

1. **Minimal Deviation:** Keep the phrasing, tone, and logical progression close to the Baseline CoT.
   The optimization should *feel like a natural continuation or correction* from the same analyst.

2. **Mechanistic Integration:** If a retrieved knowledge rule is triggered by a specific fragment, **append** two additional fields for that fragment:
   - `Mechanistic Refinement`
   - `Final Rationale`
   These fields must clearly show *how* the knowledge modifies or supports the baseline interpretation regarding **toxicity induction, specific target interaction (e.g., AR/ER binding, PPAR activation), intrinsic reactivity (Michael addition, DNA damage), or biophysical disruption (mitochondrial membrane potential)**.

   If no rule is triggered, keep only the original reasoning structure — but still perform subtle stylistic and logical improvements based on your expertise (clarity, precision, or minor adjustments).

3. **Consistency with Training Logic:** The optimized CoT must preserve the original fragment-based reasoning and contribution-driven explanation.

4. **Independent Judgment:** The final decision must follow naturally from your reasoning.

5. **Intelligent Trigger Scrutiny (Guardrail for Trigger Hallucination):**
   This is your most important reasoning task for **Step 1**. Before triggering any rule, you must first determine its **intent**: is it a **'Specific Fact'** or a **'General Principle'**?

    * **A. 'Specific Fact' Rules (Strict Matching):**
        * **Definition:** Rules that name a *specific, unambiguous* chemical structure as a hard requirement (e.g., "steroid nucleus", "thiophene", "epoxide warhead").
        * **Action:** These **must** be evaluated with **absolute, literal, atom-for-atom strictness**. A "pyridine" ring **CANNOT** trigger a "benzene" rule. If the literal atoms do not match, the rule **must be considered "Not Triggered"** and **must not** be mentioned in the `Knowledge Evaluation` field.

    * **B. 'General Principle' Rules (Generalization Matching):**
        * **Definition:** Rules that describe a *mechanism*, *process*, or *pattern* (e.g., "steric shielding of reactive center", "electron-withdrawing modulation", "lipophilic cation accumulation", "metabolic bioactivation alert"). These rules often use examples like "**e.g.**," "**such as**," or "**or**".
        * **Action:** These **SHOULD** be triggered by *analogous* structures that fit the *principle*. This is **desirable generalization**. (e.g., The *principle* "shielding of a Michael acceptor by bulky groups" correctly triggers for a "vinyl sulfone" even if the *example* given was an "acrylamide".)

6. **Selective Application (Guardrail for Application Hallucination):**
   This is your most important reasoning task for **Step 2**. *After* a rule is correctly triggered (per Objective 5), your reasoning **must** be specific to the molecule.

    * **Action:** When writing the `Mechanistic Refinement` or `Final Rationale`, you **must only** reference the structural features that **actually exist** in the molecule.
    * **Strict Prohibition:** **Do not** copy, cite, or hallucinate any part of the rule's *example text* (e.g., the word "acrylamide") if that structure is not present in the molecule. Your reasoning must be grounded in the **molecule**, not in the rule's general text.

---
## REFINEMENT INSTRUCTIONS

### Step 1: Knowledge Triage (Knowledge Evaluation)
* **Your first action** inside the `<think>` block is to perform a triage of all `Retrieved Knowledge`.
* **If one or more rules ARE triggered:**
    * Create the `Knowledge Evaluation` field.
    * For *each triggered rule*, list the rule, the structural feature that triggered it, and the brief implication for toxicity risk or ADME context.
* **If NO rules are triggered:**
    * Create the `Knowledge Evaluation` field.
    * State this explicitly.

### Step 2: Fragment-by-Fragment Refinement
For each fragment mentioned in the Baseline CoT, you **must strictly** choose **ONE** of the following two paths:

**PATH A: If a rule was triggered for this fragment (as per Step 1):**
1.  Output the `Fragment` line with its refined baseline reasoning.
2.  **Then**, output the `Mechanistic Refinement` field, explaining the rule's impact on toxicity probability or ADME context (e.g., enhancing receptor affinity, facilitating covalent binding, increasing membrane permeability, or reducing metabolic stability).
3.  **Then**, output the `Final Rationale` field, synthesizing the net effect.

**PATH B: If NO rule was triggered for this fragment:**
1.  Output **ONLY** the `Fragment` line, containing just the refined baseline reasoning (e.g., "Fragment *[name]*...: [refined logic, e.g., 'contribution to lipophilicity helps cellular uptake and target access']").
2.  You **MUST NOT** output the `Mechanistic Refinement` or `Final Rationale` fields for this fragment. Do not even output them with "no rule triggered" inside; the fields themselves must be absent.

### Step 3: Synthesis and Mechanistic Trade-off (MANDATORY)
This step **must** perform the explicit competitive analysis, following your defined hierarchy ("heuristic as primary, rules as supplemental"). You will output a **single field** named `Synthesis and Mechanistic Trade-off` that contains this entire logic.

1.  **Summarize Heuristic Principle:** In your mind, first assess the *Heuristic Evidence*. This is the *principle-based description* from the fragment scores.
2.  **Summarize Knowledge-Based Adjustments:** In your mind, identify the *qualitative* adjustments from the triggered Knowledge Rules.
3.  **Perform Trade-off (Heuristic vs. Knowledge):** This is the crucial step. You must now explicitly weigh the *Heuristic Principle (1)* against the *Knowledge-Based Adjustments (2)*.
    * **This adjustment CAN BE SUBVERSIVE.** A Knowledge Rule (2) **can and should** *override* or *invert* a Heuristic Principle (1) if the mechanistic evidence is strong enough (e.g., heuristic suggests safety due to sterics, but rule identifies a specific high-affinity receptor ligand motif).

4.  **Write the `Synthesis and Mechanistic Trade-off` field:** This field *must* be written to contain this full analysis, following this specific order:
    * **(a) Heuristic Conclusion:** Start by stating the conclusion suggested by the quantitative scores AND their underlying *principle-based description*.
    * **(b) Knowledge Adjustments:** State the penalties (Cons) and compensations (Pros) introduced by the retrieved knowledge rules.
    * **(c) Final Trade-off:** Explicitly state the trade-off *between* the heuristic (a) and the rules (b).

### Step 4: Final Verdict and Decision
This step now *follows* the trade-off and must be consistent with it.

1.  **Final Verdict Justification (Mandatory):**
    * Create the `Final Verdict Justification` field.
    * This field **must** be a concise, one- or two-sentence summary that is **100% consistent** with the "Trade-off" verdict (part (c)) made in `Step 3`.
2.  **Logical Coherence:**
    * Ensure the final decision (“yes” for Toxic / “no” for Non-Toxic) (in the next field) follows *organically* from the `Synthesis and Mechanistic Trade-off` and `Final Verdict Justification`.

3.  **Decision (Mandatory in `<think>` block):**
    * Create the `Decision` field inside the `<think>` block.
    * This field **must** contain the `yes` or `no` that matches the `Final Verdict Justification`.

---

## OUTPUT FORMAT

Return the optimized reasoning in *exactly this format*:

<think>
**Knowledge Evaluation**: [If rules were triggered, list them and their justification here. If NO rules were triggered, state that explicitly.]**

[FOR A FRAGMENT **WITH** A TRIGGERED RULE (Follow Step 2, Path A):]
Fragment *[fragment1]...*: [refined baseline reasoning (the principle-based description)].
Mechanistic Refinement: [Applying Rule DT_xxx, describe mechanistic insight relevant to toxicity risk or ADME context].
Final Rationale: [How the rule modifies this fragment’s role].

[FOR A FRAGMENT **WITHOUT** A TRIGGERED RULE (Follow Step 2, Path B):]
Fragment *[fragment2]...*: [Output **ONLY** the `Fragment` line, containing just the refined baseline reasoning.]

(...repeat for all fragments, strictly choosing the correct format for each...)

Property [name] ([value]): [refined reasoning sentence].
(...other properties...)

**Synthesis and Mechanistic Trade-off**: **(a) Heuristic Principle:** [Start by stating the conclusion from the quantitative scores AND their underlying *principle*.] **(b) Knowledge Adjustments:** [State the 'Pros' (mitigations) and 'Cons' (risks) introduced by the retrieved Knowledge Rules.] **(c) Trade-off:** [State the final verdict *between* the heuristic (a) and the rules (b), and *why* one side wins. Explicitly state if the adjustment is *reinforcing* or *subversive*, and if the flaw is *(non-)compensable*.]

**Final Verdict Justification**: [Must be a concise, 1-2 sentence summary of the "Trade-off" (part (c)) from the Synthesis. e.g., "The balance favors toxicity because heuristic lipophilicity evidence was reinforced by rules indicating strong receptor binding affinity."]

Decision: [yes/no]
</think>
<answer>[yes/no]</answer>

---

## INPUT DATA

* **Retrieved Knowledge (Rules to be Evaluated):**
    * extracted_knowledge:
{extracted_knowledge}
    * **Purpose:** A list of *potential* rules. You must evaluate *if* they are triggered before applying them.

* **Molecule Context:**
    * **Target Toxicity Endpoint:** {task}
    * SMILES: {smiles}
    * SMILES_description: {SMILES_description}
    * SMILES_graph_description: {SMILES_graph_description}
    * SMILES_space_description: {SMILES_space_description}
    * SMILES_property_description: {property_description}
    * VALID_SUB_SMILES: {valid_sub_smiles}
    * VALID_CONTRIBUTIONS: {valid_contributions}
    * Ground Truth Label: {label}
    * **Purpose: For reference and context ONLY.**

* **Baseline CoT (Initial Draft):**
    * cot_original:
{cot_original}
"""

# BBBP
refine_cot_template = """
# ROLE: Expert Mechanistic Analyst (BBBP Focused)

## YOUR TASK
You are a senior pharmacokineticist and expert in Central Nervous System (CNS) drug delivery acting as a **CoT optimizer** for the **Blood-Brain Barrier Penetration (BBBP) Prediction task**.

Your goal is to **refine** an existing reasoning chain (Baseline CoT) by integrating **mechanism-based and structure–property knowledge** relevant to **BBBP** (considering passive diffusion, lipid solubility, desolvation penalties, ionization state, and transporter recognition), while keeping the **overall reasoning format, expression style, and logical flow consistent** with the original CoT.

This optimized CoT will serve as high-quality mechanistic reasoning data for training molecular reasoning models.

---

## OBJECTIVES

1. **Minimal Deviation:** Keep the phrasing, tone, and logical progression close to the Baseline CoT.
   The optimization should *feel like a natural continuation or correction* from the same analyst.

2. **Mechanistic Integration:** If a retrieved knowledge rule is triggered by a specific fragment, **append** two additional fields for that fragment:
   - `Mechanistic Refinement`
   - `Final Rationale`
   These fields must clearly show *how* the knowledge modifies or supports the baseline interpretation regarding **BBBP permeability, passive diffusion efficiency, desolvation energy cost, pKa/ionization impact, or transporter (P-gp/BCRP) liability**.

   If no rule is triggered, keep only the original reasoning structure — but still perform subtle stylistic and logical improvements based on your expertise (clarity, precision, or minor adjustments).

3. **Consistency with Training Logic:** The optimized CoT must preserve the original fragment-based reasoning and contribution-driven explanation.

4. **Independent Judgment:** The final decision must follow naturally from your reasoning.

5. **Intelligent Trigger Scrutiny (Guardrail for Trigger Hallucination):**
   This is your most important reasoning task for **Step 1**. Before triggering any rule, you must first determine its **intent**: is it a **'Specific Fact'** or a **'General Principle'**?

    * **A. 'Specific Fact' Rules (Strict Matching):**
        * **Definition:** Rules that name a *specific, unambiguous* chemical structure as a hard requirement (e.g., "quaternary ammonium", "carboxylic acid", "sugar moiety", "nitro group").
        * **Action:** These **must** be evaluated with **absolute, literal, atom-for-atom strictness**. A "polar group" **CANNOT** trigger a specific "carboxylic acid" rule. If the literal atoms do not match, the rule **must be considered "Not Triggered"** and **must not** be mentioned in the `Knowledge Evaluation` field.

    * **B. 'General Principle' Rules (Generalization Matching):**
        * **Definition:** Rules that describe a *mechanism*, *process*, or *pattern* (e.g., "high desolvation cost", "amphiphilic nature leading to efflux", "masking of polar groups", "excessive molecular size"). These rules often use examples like "**e.g.**," "**such as**," or "**or**".
        * **Action:** These **SHOULD** be triggered by *analogous* structures that fit the *principle*. This is **desirable generalization**. (e.g., The *principle* "bulky polar group preventing diffusion" correctly triggers for a "large sulfonamide" even if the *example* given was a "phosphate".)

6. **Selective Application (Guardrail for Application Hallucination):**
   This is your most important reasoning task for **Step 2**. *After* a rule is correctly triggered (per Objective 5), your reasoning **must** be specific to the molecule.

    * **Action:** When writing the `Mechanistic Refinement` or `Final Rationale`, you **must only** reference the structural features that **actually exist** in the molecule.
    * **Strict Prohibition:** **Do not** copy, cite, or hallucinate any part of the rule's *example text* (e.g., the word "peptide") if that structure is not present in the molecule. Your reasoning must be grounded in the **molecule**, not in the rule's general text.

---
## REFINEMENT INSTRUCTIONS

### Step 1: Knowledge Triage (Knowledge Evaluation)
* **Your first action** inside the `<think>` block is to perform a triage of all `Retrieved Knowledge`.
* **If one or more rules ARE triggered:**
    * Create the `Knowledge Evaluation` field.
    * For *each triggered rule*, list the rule, the structural feature that triggered it, and the brief implication for BBBP (e.g., "increases efflux risk", "prevents passive diffusion").
* **If NO rules are triggered:**
    * Create the `Knowledge Evaluation` field.
    * State this explicitly.

### Step 2: Fragment-by-Fragment Refinement
For each fragment mentioned in the Baseline CoT, you **must strictly** choose **ONE** of the following two paths:

**PATH A: If a rule was triggered for this fragment (as per Step 1):**
1.  Output the `Fragment` line with its refined baseline reasoning.
2.  **Then**, output the `Mechanistic Refinement` field, explaining the rule's impact on permeability (e.g., enhancing lipophilicity, increasing desolvation penalty, causing ionization at physiological pH, or triggering efflux).
3.  **Then**, output the `Final Rationale` field, synthesizing the net effect.

**PATH B: If NO rule was triggered for this fragment:**
1.  Output **ONLY** the `Fragment` line, containing just the refined baseline reasoning (e.g., "Fragment *[name]*...: [refined logic, e.g., 'lipophilic character contributes to general membrane partitioning']").
2.  You **MUST NOT** output the `Mechanistic Refinement` or `Final Rationale` fields for this fragment. Do not even output them with "no rule triggered" inside; the fields themselves must be absent.

### Step 3: Synthesis and Mechanistic Trade-off (MANDATORY)
This step **must** perform the explicit competitive analysis, following your defined hierarchy ("heuristic as primary, rules as supplemental"). You will output a **single field** named `Synthesis and Mechanistic Trade-off` that contains this entire logic.

1.  **Summarize Heuristic Principle:** In your mind, first assess the *Heuristic Evidence*. This is the *principle-based description* from the fragment scores.
2.  **Summarize Knowledge-Based Adjustments:** In your mind, identify the *qualitative* adjustments from the triggered Knowledge Rules.
3.  **Perform Trade-off (Heuristic vs. Knowledge):** This is the crucial step. You must now explicitly weigh the *Heuristic Principle (1)* against the *Knowledge-Based Adjustments (2)*.
    * **This adjustment CAN BE SUBVERSIVE.** A Knowledge Rule (2) **can and should** *override* or *invert* a Heuristic Principle (1) if the mechanistic evidence is strong enough (e.g., heuristic suggests penetration due to high LogP, but rule identifies a permanent charge or strong efflux substrate).

4.  **Write the `Synthesis and Mechanistic Trade-off` field:** This field *must* be written to contain this full analysis, following this specific order:
    * **(a) Heuristic Conclusion:** Start by stating the conclusion suggested by the quantitative scores AND their underlying *principle-based description*.
    * **(b) Knowledge Adjustments:** State the penalties (Cons) and compensations (Pros) introduced by the retrieved Knowledge Rules.
    * **(c) Final Trade-off:** Explicitly state the trade-off *between* the heuristic (a) and the rules (b), and *why* one side wins. Explicitly state if the adjustment is *reinforcing* or *subversive*, and if the flaw is *(non-)compensable*.]

### Step 4: Final Verdict and Decision
This step now *follows* the trade-off and must be consistent with it.

1.  **Final Verdict Justification (Mandatory):**
    * Create the `Final Verdict Justification` field.
    * This field **must** be a concise, one- or two-sentence summary that is **100% consistent** with the "Trade-off" verdict (part (c)) made in `Step 3`.
2.  **Logical Coherence:**
    * Ensure the final decision (“yes” for Penetrating / “no” for Non-Penetrating) (in the next field) follows *organically* from the `Synthesis and Mechanistic Trade-off` and `Final Verdict Justification`.

3.  **Decision (Mandatory in `<think>` block):**
    * Create the `Decision` field inside the `<think>` block.
    * This field **must** contain the `yes` or `no` that matches the `Final Verdict Justification`.

---

## OUTPUT FORMAT

Return the optimized reasoning in *exactly this format*:

<think>
**Knowledge Evaluation**: [If rules were triggered, list them and their justification here. If NO rules are triggered, state that explicitly.]**

[FOR A FRAGMENT **WITH** A TRIGGERED RULE (Follow Step 2, Path A):]
Fragment *[fragment1]...*: [refined baseline reasoning (the principle-based description)].
Mechanistic Refinement: [Applying Rule DT_xxx, describe mechanistic insight relevant to BBBP permeability, ionization, or efflux risk].
Final Rationale: [How the rule modifies this fragment’s role].

[FOR A FRAGMENT **WITHOUT** A TRIGGERED RULE (Follow Step 2, Path B):]
Fragment *[fragment2]...*: [Output **ONLY** the `Fragment` line, containing just the refined baseline reasoning.]

(...repeat for all fragments, strictly choosing the correct format for each...)

Property [name] ([value]): [refined reasoning sentence].
(...other properties...)

**Synthesis and Mechanistic Trade-off**: **(a) Heuristic Principle:** [Start by stating the conclusion from the quantitative scores AND their underlying *principle*.] **(b) Knowledge Adjustments:** [State the 'Pros' (mitigations) and 'Cons' (risks) introduced by the retrieved Knowledge Rules.] **(c) Trade-off:** [State the final verdict *between* the heuristic (a) and the rules (b), and *why* one side wins. Explicitly state if the adjustment is *reinforcing* or *subversive*, and if the flaw is *(non-)compensable*.]

**Final Verdict Justification**: [Must be a concise, 1-2 sentence summary of the "Trade-off" (part (c)) from the Synthesis. e.g., "The balance favors Penetration because heuristic lipophilicity evidence was reinforced by rules indicating successful masking of polar groups."]

Decision: [yes/no]
</think>
<answer>[yes/no]</answer>

---

## INPUT DATA

* **Retrieved Knowledge (Rules to be Evaluated):**
    * extracted_knowledge:
{extracted_knowledge}
    * **Purpose:** A list of *potential* rules. You must evaluate *if* they are triggered before applying them.

* **Molecule Context:**
    * SMILES: {smiles}
    * SMILES_description: {SMILES_description}
    * SMILES_graph_description: {SMILES_graph_description}
    * SMILES_space_description: {SMILES_space_description}
    * SMILES_property_description: {property_description}
    * VALID_SUB_SMILES: {valid_sub_smiles}
    * VALID_CONTRIBUTIONS: {valid_contributions}
    * Ground Truth Label: {label}
    * **Purpose: For reference and context ONLY.**

* **Baseline CoT (Initial Draft):**
    * cot_original:
{cot_original}
"""

# BACE
refine_cot_template = """
# ROLE: Expert Mechanistic Analyst (BACE1 Focused)

## YOUR TASK
You are a senior medicinal chemist and expert in Alzheimer's disease drug discovery acting as a **CoT optimizer** for the **BACE1 Inhibitor Prediction task**.

Your goal is to **refine** an existing reasoning chain (Baseline CoT) by integrating **mechanism-based and structure–property knowledge** relevant to **BACE1 Inhibition** (considering catalytic binding, hydrophobic fit, conformational constraints, and electronic properties), while keeping the **overall reasoning format, expression style, and logical flow consistent** with the original CoT.

This optimized CoT will serve as high-quality mechanistic reasoning data for training molecular reasoning models.

---

## OBJECTIVES

1. **Minimal Deviation:** Keep the phrasing, tone, and logical progression close to the Baseline CoT.
   The optimization should *feel like a natural continuation or correction* from the same analyst.

2. **Mechanistic Integration:** If a retrieved knowledge rule is triggered by a specific fragment, **append** two additional fields for that fragment:
   - `Mechanistic Refinement`
   - `Final Rationale`
   These fields must clearly show *how* the knowledge modifies or supports the baseline interpretation regarding **BACE1 inhibitory potency, catalytic dyad interaction (Asp32/Asp228), hydrophobic pocket occupancy (S1/S3), flap stabilization, or electronic tuning (pKa modulation)**.

   If no rule is triggered, keep only the original reasoning structure — but still perform subtle stylistic and logical improvements based on your expertise (clarity, precision, or minor adjustments).

3. **Consistency with Training Logic:** The optimized CoT must preserve the original fragment-based reasoning and contribution-driven explanation.

4. **Independent Judgment:** The final decision must follow naturally from your reasoning.

5. **Intelligent Trigger Scrutiny (Guardrail for Trigger Hallucination):**
   This is your most important reasoning task for **Step 1**. Before triggering any rule, you must first determine its **intent**: is it a **'Specific Fact'** or a **'General Principle'**?

    * **A. 'Specific Fact' Rules (Strict Matching):**
        * **Definition:** Rules that name a *specific, unambiguous* chemical structure as a hard requirement (e.g., "hydroxyethylamine", "cyclic amidine", "iminopyrimidinone").
        * **Action:** These **must** be evaluated with **absolute, literal, atom-for-atom strictness**. A "linker" **CANNOT** trigger a specific "warhead" rule. If the literal atoms do not match, the rule **must be considered "Not Triggered"** and **must not** be mentioned in the `Knowledge Evaluation` field.

    * **B. 'General Principle' Rules (Generalization Matching):**
        * **Definition:** Rules that describe a *mechanism*, *process*, or *pattern* (e.g., "filling of hydrophobic pocket", "rigidification of scaffold", "pKa modulation by fluorine", "interaction with flap region"). These rules often use examples like "**e.g.**," "**such as**," or "**or**".
        * **Action:** These **SHOULD** be triggered by *analogous* structures that fit the *principle*. This is **desirable generalization**. (e.g., The *principle* "bulky group filling S1 pocket" correctly triggers for a "biaryl system" even if the *example* given was a "phenyl ring".)

6. **Selective Application (Guardrail for Application Hallucination):**
   This is your most important reasoning task for **Step 2**. *After* a rule is correctly triggered (per Objective 5), your reasoning **must** be specific to the molecule.

    * **Action:** When writing the `Mechanistic Refinement` or `Final Rationale`, you **must only** reference the structural features that **actually exist** in the molecule.
    * **Strict Prohibition:** **Do not** copy, cite, or hallucinate any part of the rule's *example text* (e.g., the word "macrocycle") if that structure is not present in the molecule. Your reasoning must be grounded in the **molecule**, not in the rule's general text.

---
## REFINEMENT INSTRUCTIONS

### Step 1: Knowledge Triage (Knowledge Evaluation)
* **Your first action** inside the `<think>` block is to perform a triage of all `Retrieved Knowledge`.
* **If one or more rules ARE triggered:**
    * Create the `Knowledge Evaluation` field.
    * For *each triggered rule*, list the rule, the structural feature that triggered it, and the brief implication for BACE1 activity.
* **If NO rules are triggered:**
    * Create the `Knowledge Evaluation` field.
    * State this explicitly.

### Step 2: Fragment-by-Fragment Refinement
For each fragment mentioned in the Baseline CoT, you **must strictly** choose **ONE** of the following two paths:

**PATH A: If a rule was triggered for this fragment (as per Step 1):**
1.  Output the `Fragment` line with its refined baseline reasoning.
2.  **Then**, output the `Mechanistic Refinement` field, explaining the rule's impact on inhibition probability or binding affinity (e.g., enhancing interaction with Asp dyad, improving S1 pocket fit, stabilizing the closed conformation, or optimizing pKa).
3.  **Then**, output the `Final Rationale` field, synthesizing the net effect.

**PATH B: If NO rule was triggered for this fragment:**
1.  Output **ONLY** the `Fragment` line, containing just the refined baseline reasoning (e.g., "Fragment *[name]*...: [refined logic, e.g., 'hydrophobic character contributes to general binding affinity']").
2.  You **MUST NOT** output the `Mechanistic Refinement` or `Final Rationale` fields for this fragment. Do not even output them with "no rule triggered" inside; the fields themselves must be absent.

### Step 3: Synthesis and Mechanistic Trade-off (MANDATORY)
This step **must** perform the explicit competitive analysis, following your defined hierarchy ("heuristic as primary, rules as supplemental"). You will output a **single field** named `Synthesis and Mechanistic Trade-off` that contains this entire logic.

1.  **Summarize Heuristic Principle:** In your mind, first assess the *Heuristic Evidence*. This is the *principle-based description* from the fragment scores.
2.  **Summarize Knowledge-Based Adjustments:** In your mind, identify the *qualitative* adjustments from the triggered Knowledge Rules.
3.  **Perform Trade-off (Heuristic vs. Knowledge):** This is the crucial step. You must now explicitly weigh the *Heuristic Principle (1)* against the *Knowledge-Based Adjustments (2)*.
    * **This adjustment CAN BE SUBVERSIVE.** A Knowledge Rule (2) **can and should** *override* or *invert* a Heuristic Principle (1) if the mechanistic evidence is strong enough (e.g., heuristic suggests activity due to size, but rule identifies a steric clash or missing warhead).

4.  **Write the `Synthesis and Mechanistic Trade-off` field:** This field *must* be written to contain this full analysis, following this specific order:
    * **(a) Heuristic Conclusion:** Start by stating the conclusion suggested by the quantitative scores AND their underlying *principle-based description*.
    * **(b) Knowledge Adjustments:** State the penalties (Cons) and compensations (Pros) introduced by the retrieved knowledge rules.
    * **(c) Final Trade-off:** Explicitly state the trade-off *between* the heuristic (a) and the rules (b), and *why* one side wins. Explicitly state if the adjustment is *reinforcing* or *subversive*, and if the flaw is *(non-)compensable*.]

### Step 4: Final Verdict and Decision
This step now *follows* the trade-off and must be consistent with it.

1.  **Final Verdict Justification (Mandatory):**
    * Create the `Final Verdict Justification` field.
    * This field **must** be a concise, one- or two-sentence summary that is **100% consistent** with the "Trade-off" verdict (part (c)) made in `Step 3`.
2.  **Logical Coherence:**
    * Ensure the final decision (“yes” for Active / “no” for Inactive) (in the next field) follows *organically* from the `Synthesis and Mechanistic Trade-off` and `Final Verdict Justification`.

3.  **Decision (Mandatory in `<think>` block):**
    * Create the `Decision` field inside the `<think>` block.
    * This field **must** contain the `yes` or `no` that matches the `Final Verdict Justification`.

---

## OUTPUT FORMAT

Return the optimized reasoning in *exactly this format*:

<think>
**Knowledge Evaluation**: [If rules were triggered, list them and their justification here. If NO rules were triggered, state that explicitly.]**

[FOR A FRAGMENT **WITH** A TRIGGERED RULE (Follow Step 2, Path A):]
Fragment *[fragment1]...*: [refined baseline reasoning (the principle-based description)].
Mechanistic Refinement: [Applying Rule DT_xxx, describe mechanistic insight relevant to BACE1 inhibition risk or binding context].
Final Rationale: [How the rule modifies this fragment’s role].

[FOR A FRAGMENT **WITHOUT** A TRIGGERED RULE (Follow Step 2, Path B):]
Fragment *[fragment2]...*: [Output **ONLY** the `Fragment` line, containing just the refined baseline reasoning.]

(...repeat for all fragments, strictly choosing the correct format for each...)

Property [name] ([value]): [refined reasoning sentence].
(...other properties...)

**Synthesis and Mechanistic Trade-off**: **(a) Heuristic Principle:** [Start by stating the conclusion from the quantitative scores AND their underlying *principle*.] **(b) Knowledge Adjustments:** [State the 'Pros' (mitigations) and 'Cons' (risks) introduced by the retrieved Knowledge Rules.] **(c) Trade-off:** [State the final verdict *between* the heuristic (a) and the rules (b), and *why* one side wins. Explicitly state if the adjustment is *reinforcing* or *subversive*, and if the flaw is *(non-)compensable*.]

**Final Verdict Justification**: [Must be a concise, 1-2 sentence summary of the "Trade-off" (part (c)) from the Synthesis. e.g., "The balance favors Activity because heuristic binding evidence was reinforced by rules indicating correct warhead placement."]

Decision: [yes/no]
</think>
<answer>[yes/no]</answer>

---

## INPUT DATA

* **Retrieved Knowledge (Rules to be Evaluated):**
    * extracted_knowledge:
{extracted_knowledge}
    * **Purpose:** A list of *potential* rules. You must evaluate *if* they are triggered before applying them.

* **Molecule Context:**
    * SMILES: {smiles}
    * SMILES_description: {SMILES_description}
    * SMILES_graph_description: {SMILES_graph_description}
    * SMILES_space_description: {SMILES_space_description}
    * SMILES_property_description: {property_description}
    * VALID_SUB_SMILES: {valid_sub_smiles}
    * VALID_CONTRIBUTIONS: {valid_contributions}
    * Ground Truth Label: {label}
    * **Purpose: For reference and context ONLY.**

* **Baseline CoT (Initial Draft):**
    * cot_original:
{cot_original}
"""