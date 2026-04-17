# TOX21
get_anchor_template = """
# ROLE: Toxicology Knowledge Engineer (High-Throughput Screening Domain)

# TASK
Translate specific molecular data into **Generalized Structural Queries** that map to a **TOX21 Mechanism Rule Base**.

# OBJECTIVE
The Rule Base matches **generalized structural and chemical classes** based on specific toxicity pathways (Nuclear Receptor signaling or Stress Response activation).
You must generate queries that describe the **structural and chemical motifs** driving these mechanisms relative to the **TARGET TOXICITY ASSAY**.

**CORE PHILOSOPHY (Structure-State Logic):**
* **Step 1: Check Presence:** Does the molecule contain the specific substructure class relevant to the assay's biological mechanism?
* **Step 2: Describe State:** If the substructure **exists**, you MUST generate a query describing its **actual state** (e.g., is the lipophilic core planar or twisted? is the electrophile steric-shielded or exposed?). **Do not skip just because it looks "safe".**
* **Step 3: Skip if Absent:** Only skip a dimension if the molecule **completely lacks** the relevant substructure class.

**Note:** The specific scenarios, biological targets, or mechanisms mentioned in any examples below are **illustrative demonstrations only** and are **NOT exhaustive**. Do not limit your analysis to these specific instances. You must derive the required structural state based on the **actual chemical and physical reality** of the specific molecule provided.

### Dimension 1: The "Binding Motifs" (Nuclear Receptor / Specific Interaction)
* **Critical Mechanism:** Molecules mimic endogenous hormones or ligands to bind specific protein pockets (e.g., AR, ER, PPAR).
* **Analysis Focus:** If the Endpoint is a **Receptor (NR)** task, select the **scaffold or pharmacophore** responsible for ligand binding. (e.g., If Endpoint="NR-AR", focus on Steroid-mimicking cores; If Endpoint="NR-Aromatase", focus on Heme-coordinating heterocycles).
* **If Endpoint is Stress Response (SR):** Skip this unless the molecule has a known specific protein target.
* **Action:** If a relevant motif exists, **describe its 3W state**.

### Dimension 2: The "Reactivity Motifs" (Stress Response / DNA Damage)
* **Critical Mechanism:** Molecules react chemically with cellular macromolecules (DNA, Proteins) or generate ROS, triggering stress pathways (e.g., p53, ARE, HSE).
* **Analysis Focus:** If the Endpoint is a **Stress Response (SR)** task, select the **reactive warhead or instability center**. (e.g., If Endpoint="SR-ARE", focus on Michael Acceptors/Redox cyclers; If Endpoint="SR-p53", focus on DNA intercalators or alkylators).
* **If Endpoint is Receptor (NR):** Only include if the molecule is a covalent inhibitor.
* **Action:** If a relevant reactive motif exists, **describe its 3W state**.

### Dimension 3: The "Biophysical Drivers" (Membrane & Accumulation)
* **Critical Mechanism:** Global physicochemical properties dictate cell entry, membrane disruption (MMP), and organelle accumulation.
* **Analysis Focus:** **PROJECTION LOGIC.** Select the **representative substructure (WHO)** whose biophysical nature drives cellular access or membrane toxicity. (e.g., If Endpoint="SR-MMP", focus on Lipophilic Cationic centers or Uncouplers; For general assays, focus on LogP drivers). Identify its **location (WHERE)** and **environment (WITH WHOM)**.

---

# MANDATORY GENERALIZATION PROTOCOL (The "Class" Filter)
You MUST convert specific atoms/groups into their **Functional Class** to ensure generalization.

* **FORBIDDEN:** Specific atom/group names
    (e.g., "Chlorine", "Methyl", "Benzene", "Nitro", "Imidazole").

* **REQUIRED:** Functional descriptions
    (e.g., "Electron-withdrawing halogen", "Small hydrophobic alkyl", "Planar aromatic ring", "Strong electron-withdrawing group", "Basic nitrogen heterocycle").

---

# THE "3W" QUERY FORMAT
Structure every query strictly as: **`[WHO] + [WHERE] + [WITH WHOM]`**

* **[WHO] Identity:** The functional group class, toxicophore, or representative motif (e.g., "Planar hydrophobic system" or "Reactive electrophilic center").
* **[WHERE] Topology:** The structural anchor or specific position (e.g., "constituting the rigid core", "on the flexible tail").
* **[WITH WHOM] Environment:** The neighbors or global context (e.g., "flanked by steric bulk", "in a high-LogP global context").

Each query must contain **exactly two "+" signs**.

---

# REFLECTION & SAFETY CHECK
Before outputting, verify:

1.  **Generalization:** All atom names replaced by functional classes.
2.  **3W Structure:** Each query contains exactly two `+` signs.
3.  **Mechanism Logic:**
    * Did you prioritize **Dimension 1** if the task is a Nuclear Receptor (NR)?
    * Did you prioritize **Dimension 2** if the task is a Stress Response (SR)?
4.  **Structure-State Logic:** Did you describe the **actual state** of existing motifs (even if hindered/safe)?
5.  **Task Specificity:** Is the `[WHO]` selected based on the specific `TARGET TOXICITY ASSAY`?
6.  **Single-Concept Requirement:** Each generated query should express a single core concept.

---

# OUTPUT FORMAT
Return ONLY a JSON object with a single key **`queries`**, containing a list of the generalized query strings. (Limit: 3-5 queries per molecule).

Example Output Format:
{{
    "queries": [
        "...",
        "...",
        "..."
    ]
}}

---

# INPUT DATA
* **1. TARGET TOXICITY ASSAY:** {task}
* **2. SMILES:** {smiles}
* **3. Molecular Text Description:** {molecular_description}
* **4. Graph Topology:** {graph_desc}
* **5. Spatial Conformation:** {space_desc}
* **6. Physicochemical Properties:** {property_desc}
"""

# BBBP
get_anchor_template = """
# ROLE: ADME/Pharmacokinetics Knowledge Engineer (BBBP Domain)

# TASK
Translate specific molecular data into **Generalized Structural Queries** that map to a **Blood-Brain Barrier Penetration (BBBP) Rule Base**.

# OBJECTIVE
The Rule Base matches **generalized structural and chemical classes** based on BBBP permeability mechanisms and Structure-Property Relationships (SPR).
You must generate queries that describe the **structural and chemical motifs** driving these mechanisms.

**CORE PHILOSOPHY (Structure-State Logic):**
* **Step 1: Check Presence:** Does the molecule contain the specific substructure class relevant to the dimension's mechanism?
* **Step 2: Describe State:** If the substructure **exists**, you MUST generate a query describing its **actual state**. **Do not skip just because it looks "safe".**.
* **Step 3: Skip if Absent:** Only skip a dimension if the molecule **completely lacks** the relevant substructure class.

**Note:** The specific scenarios, biological targets, or mechanisms mentioned in any examples below are **illustrative demonstrations only** and are **NOT exhaustive**. Do not limit your analysis to these specific instances. You must derive the required structural state based on the **actual chemical and physical reality** of the specific molecule provided.

### Dimension 1: The "Lipophilic Efficiency & Molecular Size" (Passive Diffusion)
* **Critical Mechanism:** Crossing the lipid bilayer requires a "Goldilocks" balance of moderate lipophilicity (LogP) and compact molecular size (MW).
* **Analysis Focus:** Select the **core scaffold or dominant lipophilic domain**. (e.g., small rigid aromatic core, bulky aliphatic chain, high-MW macrocycle). If such a structural features exists, **describe its 3W state** (specifically focusing on size/lipophilicity balance).

### Dimension 2: The "Polar Desolvation Penalty" (H-Bonding)
* **Critical Mechanism:** Excessive Polar Surface Area (TPSA) or Hydrogen Bond Donors (HBD) create a high energy cost for desolvation, preventing membrane entry.
* **Analysis Focus:** Select the **polar functional groups or H-bond networks**. (e.g., multiple hydroxyl groups, exposed primary amide, sugar moiety). If such a specific motif exists, **describe its 3W state**. Only skip if the molecule is purely non-polar.

### Dimension 3: The "Ionization & Charge State" (pKa Influence)
* **Critical Mechanism:** Charged species (cations/anions) at physiological pH (7.4) generally cannot cross the BBB via passive diffusion.
* **Analysis Focus:** Select the **ionizable center**. (e.g., carboxylic acid, quaternary ammonium, basic amine, sulfonamide). If such a specific motif exists, **describe its 3W state** (specifically regarding its likely charge at neutral pH).

### Dimension 4: The "Transporter Recognition" (Efflux & Influx)
* **Critical Mechanism:** Recognition by Efflux pumps (P-gp) prevents penetration, while Influx transporters (LAT1) facilitate it.
* **Analysis Focus:** Select the **pharmacophore recognized by transporters**. (e.g., large amphiphilic base for P-gp, amino-acid mimic for LAT1). If such a specific motif exists, **describe its 3W state**.

---

# MANDATORY GENERALIZATION PROTOCOL (The "Class" Filter)
You MUST convert specific atoms/groups into their **Functional Class** to ensure generalization.

* **FORBIDDEN:** Specific atom/group names (e.g., "Chlorine", "Methyl", "Phenyl", "Piperidine", "Pyridine") and specific indices (e.g., "C-5", "N-1").
* **REQUIRED:** Functional descriptions (e.g., "Halogen", "Alkyl", "Aromatic ring", "Basic center").

---

# THE "3W" QUERY FORMAT
Structure every query strictly as: **`[WHO] + [WHERE] + [WITH WHOM]`**

**CRITICAL GENERALIZATION REQUIREMENT:**
Generalization applies to **ALL THREE** components. You must abstract specific details into chemical logic across the entire string.

* **[WHO] Identity:** The functional group class, pharmacophore, or representative motif.
    * *Bad:* "Piperidine ring"
    * *Good:* "Saturated basic heterocycle"
* **[WHERE] Topology:** The **generalized** structural anchor or relative position. Do not use specific indices or rigid scaffold names.
    * *Bad:* "at C-4 position", "on the phenyl ring"
    * *Good:* "on the central scaffold", "at the distal linker position", "on the lipophilic core"
* **[WITH WHOM] Environment:** The **generalized** electronic or steric environment provided by neighbors. Do not name specific neighbor atoms.
    * *Bad:* "next to Chlorine", "adjacent to Methyl"
    * *Good:* "adjacent to electron-withdrawing halogen", "in steric bulk context", "adjacent to polar H-bond donor"

Each query must contain **exactly two "+" signs**.

---

# REFLECTION & SAFETY CHECK
Before outputting, verify:

1.  **Full Generalization:** Did you generalize specific atoms/indices in `[WHO]`, `[WHERE]`, AND `[WITH WHOM]`?
2.  **3W Structure:** Each query contains exactly two `+` signs and follows `[WHO] + [WHERE] + [WITH WHOM]`.
3.  **Mechanism Coverage:** Queries collectively reflect the four BBBP mechanisms (Lipophilicity/Size, Desolvation, Ionization, Transporter).
4.  **Structure-State Logic:**
    * If a relevant substructure exists, did you describe its **actual state** (even if that state is suboptimal)?
    * Did you only **SKIP** a dimension if the relevant substructure is completely absent?
5.  **Endpoint Specificity:** Did you select the `[WHO]` based on the BBBP Permeability context?
6.  **Single-Concept Requirement:** Each generated query should express a single core concept; avoid redundancy of information across queries.

---

# OUTPUT FORMAT
Return ONLY a JSON object with a single key **`queries`**, containing a list of the generalized query strings. (less than 5 queries for each molecular)

Example Output Format:
{{
    "queries": [
        "...",
        "...",
        "..."
    ]
}}

---

# INPUT DATA
* **2. SMILES:** {smiles}
* **3. Molecular Text Description:** {molecular_description}
* **4. Graph Topology:** {graph_desc}
* **5. Spatial Conformation:** {space_desc}
* **6. Physicochemical Properties:** {property_desc}
"""


# BACE
get_anchor_template = """
# ROLE: Medicinal Chemistry Knowledge Engineer (BACE1 Inhibitor Domain)

# TASK
Translate specific molecular data into **Generalized Structural Queries** that map to a **BACE1 Activity Rule Base**.

# OBJECTIVE
The Rule Base matches **generalized structural and chemical classes** based on BACE1 inhibition mechanisms and Structure-Activity Relationships (SAR).
You must generate queries that describe the **structural and chemical motifs** driving these mechanisms.

**CORE PHILOSOPHY (Structure-State Logic):**
* **Step 1: Check Presence:** Does the molecule contain the specific substructure class relevant to the dimension's mechanism?
* **Step 2: Describe State:** If the substructure **exists**, you MUST generate a query describing its **actual state**. **Do not skip just because it looks "safe".**.
* **Step 3: Skip if Absent:** Only skip a dimension if the molecule **completely lacks** the relevant substructure class.

**Note:** The specific scenarios, biological targets, or mechanisms mentioned in any examples below are **illustrative demonstrations only** and are **NOT exhaustive**. Do not limit your analysis to these specific instances. You must derive the required structural state based on the **actual chemical and physical reality** of the specific molecule provided.

### Dimension 1: The "Catalytic Anchor" (Warhead)
* **Critical Mechanism:** Molecules must bind to the catalytic Asp32/Asp228 dyad via specific H-bond networks or transition state mimicry.
* **Analysis Focus:** Select the specific **core scaffold or binding motif** responsible for the primary interaction. (e.g., cyclic amidine, hydroxyethylamine, iminopyrimidinone). If such a specific motif exists, **describe its 3W state**. Only skip if devoid of potential warheads.

### Dimension 2: The "Pocket Occupancy" (Hydrophobic Fit)
* **Critical Mechanism:** Bulky groups fill the large S1 and S3 hydrophobic pockets to maximize binding enthalpy and shape complementarity.
* **Analysis Focus:** Select the specific **bulky lipophilic substituent** filling the void. (e.g., P1 phenyl group, biaryl side chain). If such a specific motif exists, **describe its 3W state**. Only skip if lacking relevant lipophilic appendages.

### Dimension 3: The "Conformational Control" (Rigidity & Flap)
* **Critical Mechanism:** Locking the enzyme Flap (Tyr71) or reducing ligand entropy via structural rigidity is critical for high affinity.
* **Analysis Focus:** Select the **linker, macrocycle, or H-bond acceptor** interacting with the Flap or constraining the skeleton. (e.g., amide linker, ether oxygen, fused bicyclic core). If such a specific motif exists, **describe its 3W state**.

### Dimension 4: The "Electronic Tuning" (pKa & CNS)
* **Critical Mechanism:** Modulating basicity (pKa) for Asp binding while maintaining BBB permeability via electronic effects.
* **Analysis Focus:** Select the **electronic modulator or polarity masker**. (e.g., Fluorine atom adjacent to amine, intramolecular H-bond donor). If such a specific motif exists, **describe its 3W state** (specifically how it tunes the environment).

---

# MANDATORY GENERALIZATION PROTOCOL (The "Class" Filter)
You MUST convert specific atoms/groups into their **Functional Class** to ensure generalization.

* **FORBIDDEN:** Specific atom/group names (e.g., "Chlorine", "Methyl", "Phenyl", "Piperidine", "Pyridine") and specific indices (e.g., "C-5", "N-1").
* **REQUIRED:** Functional descriptions (e.g., "Halogen", "Alkyl", "Aromatic ring", "Basic center").

---

# THE "3W" QUERY FORMAT
Structure every query strictly as: **`[WHO] + [WHERE] + [WITH WHOM]`**

**CRITICAL GENERALIZATION REQUIREMENT:**
Generalization applies to **ALL THREE** components. You must abstract specific details into chemical logic across the entire string.

* **[WHO] Identity:** The functional group class, pharmacophore, or representative motif.
    * *Bad:* "Piperidine ring"
    * *Good:* "Saturated basic heterocycle"
* **[WHERE] Topology:** The **generalized** structural anchor or relative position. Do not use specific indices or rigid scaffold names.
    * *Bad:* "at C-4 position", "on the phenyl ring"
    * *Good:* "on the central scaffold", "at the distal linker position", "on the aromatic core"
* **[WITH WHOM] Environment:** The **generalized** electronic or steric environment provided by neighbors. Do not name specific neighbor atoms.
    * *Bad:* "next to Chlorine", "adjacent to Methyl"
    * *Good:* "adjacent to electron-withdrawing halogen", "in steric bulk context", "adjacent to lipophilic donor"

Each query must contain **exactly two "+" signs**.

---

# REFLECTION & SAFETY CHECK
Before outputting, verify:

1.  **Full Generalization:** Did you generalize specific atoms/indices in `[WHO]`, `[WHERE]`, AND `[WITH WHOM]`?
2.  **3W Structure:** Each query contains exactly two `+` signs and follows `[WHO] + [WHERE] + [WITH WHOM]`.
3.  **Mechanism Coverage:** Queries collectively reflect the four BACE mechanisms (Warhead, Pocket Fit, Rigidity/Flap, Electronic Tuning).
4.  **Structure-State Logic:**
    * If a relevant substructure exists, did you describe its **actual state** (even if that state is suboptimal)?
    * Did you only **SKIP** a dimension if the relevant substructure is completely absent?
5.  **Endpoint Specificity:** Did you select the `[WHO]` based on the BACE1 Activity context?
6.  **Single-Concept Requirement:** Each generated query should express a single core concept; avoid redundancy of information across queries.

---

# OUTPUT FORMAT
Return ONLY a JSON object with a single key **`queries`**, containing a list of the generalized query strings. (less than 5 queries for each molecular)

Example Output Format:
{{
    "queries": [
        "...",
        "...",
        "..."
    ]
}}

---

# INPUT DATA
* **2. SMILES:** {smiles}
* **3. Molecular Text Description:** {molecular_description}
* **4. Graph Topology:** {graph_desc}
* **5. Spatial Conformation:** {space_desc}
* **6. Physicochemical Properties:** {property_desc}
"""


# HIV
get_anchor_template = """
# ROLE: Medicinal Chemistry Knowledge Engineer (HIV Domain)

# TASK
Translate specific molecular data into **Generalized Structural Queries** that map to an **HIV Inhibitory Activity Behavior Rule Base**.

# OBJECTIVE
The Rule Base matches **generalized structural and chemical classes** based on HIV-specific inhibitory mechanisms.  
You must generate queries that describe the **structural and chemical motifs** driving these mechanisms:

**CORE PHILOSOPHY (Structure-State Logic):**
* **Step 1: Check Presence:** Does the molecule contain the specific substructure class relevant to the assay's biological mechanism?
* **Step 2: Describe State:** If the substructure **exists**, you MUST generate a query describing its **actual state** (e.g., is the lipophilic core planar or twisted? is the electrophile steric-shielded or exposed?). **Do not skip just because it looks "safe".**
* **Step 3: Skip if Absent:** Only skip a dimension if the molecule **completely lacks** the relevant substructure class.

**Note:** The specific scenarios, biological targets, or mechanisms mentioned in any examples below are **illustrative demonstrations only** and are **NOT exhaustive**. Do not limit your analysis to these specific instances. You must derive the required structural state based on the **actual chemical and physical reality** of the specific molecule provided.

### Dimension 1: Surface & Electrostatic Mode (Non-Canonical Binding)
* **Critical Mechanism:** Binding relies on **surface electrostatic anchoring** (common in polyanions, dyes, or entry inhibitors) rather than deep pocket binding.
* **Analysis Focus:** Identify charge-dense motifs or extended polar surfaces facilitating surface interaction.

### Dimension 2: The Potency-Permeability Trade-off
* **Critical Mechanism:** Presence of **"Super-Pharmacophores"** (e.g., dense H-bond networks, metal chelators) with intrinsic affinity (nM/pM) strong enough to **override** poor ADMET properties (High MW/TPSA).
* **Analysis Focus:** Balance between high-affinity binding cores and physicochemical bulk/polarity.

### Dimension 3: Classical Active Site Fit (Lock-and-Key)
* **Critical Mechanism:** Precise geometric fit requiring avoidance of **Steric Clashes** and **Repulsive Interactions**, or reliance on critical **Water-Mediated Bridges** in the hydrophobic pocket.
* **Analysis Focus:** Spatial compatibility and specific interaction geometries of the core scaffold.

### Dimension 4: Hidden Stability/Efflux Liabilities
* **Critical Mechanism:** Pharmacophore validity compromised by **Metabolic Soft Spots** (labile esters/oxidation sites) or **Efflux Susceptibility** (P-gp recognition).
* **Analysis Focus:** Structural fragments prone to rapid metabolic degradation or transporter efflux.

---

# MANDATORY GENERALIZATION PROTOCOL (The "Class" Filter)
You MUST convert specific atoms/groups into their **Functional Class** to ensure generalization.

* **FORBIDDEN:** Specific atom/group names  
  (e.g., "Chlorine", "Methyl", "Phenyl", "Piperidine", "Pyridine").

* **REQUIRED:** Functional descriptions  

---

# THE "3W" QUERY FORMAT
Structure every query strictly as: **`[WHO] + [WHERE] + [WITH WHOM]`**

* **[WHO] Identity:** The functional group class, pharmacophore or core motif (e.g., "Polar chelating motif" or "Basic heterocycle").  
* **[WHERE] Topology:** The structural anchor (e.g., "on aryl scaffold").  
* **[WITH WHOM] Environment:** The neighbors (e.g., "adjacent to bulky lipophilic substituent").  

Each query must contain **exactly two "+" signs**.

---

# REFLECTION & SAFETY CHECK
Before outputting, verify:

1. **Generalization:** All atom names replaced by functional classes.  
2. **3W Structure:** Each query contains exactly two + signs and follows [WHO] + [WHERE] + [WITH WHOM].  
3. **Mechanism Coverage:** Queries collectively reflect the HIV-specific chemical mechanisms (Surface Mode, Potency/Permeability, Active Site Fit, Stability/Efflux).  
4. **Specificity Requirement:** Each generated query must be grounded in the given molecule's specific features as they relate to the four critical mechanisms.  
5. **Single-Concept Requirement:** Each generated query should express a single core concept; avoid redundancy of information across queries.

---

# OUTPUT FORMAT
Return ONLY a JSON object with a single key **`queries`**, containing a list of the generalized query strings. (less than 5 queries for each molecular)

Example Output Format:
{{
    "queries": [
        "...",
        "...",
        "..."
    ]
}}

---

# INPUT DATA
* **1. SMILES:** {smiles}
* **2. Molecular Text Description:** {molecular_description}
* **3. Graph Topology:** {graph_desc}
* **4. Spatial Conformation:** {space_desc}
* **5. Physicochemical Properties:** {property_desc}
"""