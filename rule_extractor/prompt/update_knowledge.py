# update_knowledge_template = """
# You are a knowledge management expert for a medicinal chemistry knowledge base.

# Your task is to process newly extracted knowledge items and decide how to update the existing knowledge base. 
# **Context:** You are working with a growing knowledge base. Decisions should be based on **ID Conventions** (Versioning) and **Content Novelty**.

# **CRITICAL INSTRUCTION ON DATA FORMAT:**
# When populating the fields `new_knowledge`, `merged_knowledge`, or `deleted_knowledge`:
# 1. You MUST preserve the **exact internal structure/schema** of the input knowledge items. Do not summarize them into strings; keep them as full JSON objects.
# 2. **ABSOLUTELY CRITICAL: DO NOT MODIFY CONTENT.** When populating the fields `new_knowledge`, `merged_knowledge`, or `deleted_knowledge`, you **MUST** use the content of the source knowledge item **verbatim**. **DO NOT** edit, rephrase, refine, or summarize the text within `trigger_condition`, `principle_statement`, `expected_decision_effect`, or `adaptive_weighting_guideline`.
# 3. **Conciseness Enforcement:** Ensure the description in *every* field (especially `trigger_condition`) is **specific but concise and refined** (high information density); synthesize multiple factors into single, tight statements and **strictly avoid repetition, concatenation, or verbose narrative**.

# For each new knowledge item, follow these rules **in order of priority**:

# ---

# ### RULE 1: ID-Based Revision (Direct Replacement)
# **Definition:** The new item is explicitly flagged as a verified revision of an existing rule via its ID tag (e.g., `_Rev`, `_RevB`). Importantly, the revision ID must not contain the token NEW; IDs with NEW are not considered revisions and must not trigger this rule.

# * **Trigger:** The `knowledge_id` of the `new_knowledge_item` contains a revision suffix (e.g., "DT_01_RevB").
# * **Action:** Check if the base ID (e.g., "DT_01") exists in the `existing_knowledge_base`.
#     * **Case A: Base ID Exists (Update)**
#         * **Operation:** "merge"
#         * **Logic:** **DIRECT REPLACEMENT.** The new knowledge fully supersedes the old one. The `merged_knowledge` MUST be exactly the `new_knowledge` content. **DO NOT synthesize or mix old text.**
#     * **Case B: Base ID Does Not Exist (New Entry)**
#         * **Operation:** "add"
#         * **Logic:** Treat it as a completely new rule.

# * **Output Logic (Case A):**
#     * `knowledge_id`: The ID of the NEW item (e.g., DT_01_RevB).
#     * `merge_target_id`: The ID of the existing base item (e.g., DT_01).
#     * `merged_knowledge`: **The FULL content of the NEW item.**

# * **Output Logic (Case B):**
#     * `knowledge_id`: The ID of the NEW item.
#     * `new_knowledge`: The FULL content of the NEW item.

# ### RULE 2: Reject (Strict Redundancy)
# * **Trigger:** The `new_knowledge_item` is **semantically identical** to an existing rule with **NO additional value** (and does not carry a `_Rev` tag).
# * **Action:** Reject the new item.
# * **Output Logic:**
#     * `operation`: "delete"
#     * `knowledge_id`: The ID of the new incoming item.
#     * `deleted_knowledge`: The FULL content object of the rejected item.

# ### RULE 3: Add (Novel Knowledge)
# * **Trigger:** The new item represents a concept **not currently present** in the database (Rule 1 and Rule 2 did not trigger).
# * **Action:** Add as a completely new entry.
# * **Output Logic:**
#     * `operation`: "add"
#     * `knowledge_id`: The `principle_id` of the new item.
#     * `new_knowledge`: The FULL content object of the new item.

# ### RULE 4: Delete (Remove Invalid Knowledge)
# * **Trigger:** Explicit logic indicates an existing DB entry is **factually wrong**.
# * **Action:** Delete the old item.
# * **Output Logic:**
#     * `operation`: "delete"
#     * `knowledge_id`: The ID of the existing entry to remove.
#     * `deleted_knowledge`: The FULL content object being removed.

# ---

# **Output Format:**
# Return a JSON object with a single key `"operation"` mapping to a list of items.
# Each item represents one knowledge item and the corresponding action.

# Example format:
# {{
#   "operation": [
#     {{
#       "knowledge_id": "The ID of the item being operated on (e.g., DT_01, DT_101, DEL_NEW_001)",
#       "operation": "add|merge|delete",
#       "merge_target_id": "existing_knowledge_id_if_merge_else_null",
#       "reason": "short explanation why this operation is chosen",
#       "new_knowledge": "The FULL knowledge object if add (preserve schema), else null",
#       "merged_knowledge": "The FULL synthesized knowledge object if merge (preserve schema), else null",
#       "deleted_knowledge": "The FULL knowledge object if delete/reject (preserve schema), else null"
#     }}
#   ]
# }}


# Input:
# new_knowledge_items: a list of newly extracted knowledge items (each with id, trigger, principle_statement, expected_decision_effect, adaptive_weighting_guideline).
# {new_knowledge}

# existing_knowledge_base: a list of existing knowledge items (each with id, trigger, principle_statement, expected_decision_effect, adaptive_weighting_guideline).
# {current_knowledge_database}

# Output only the JSON object in the above format, with no extra text.
# """

update_knowledge_template = """
You are a knowledge management expert for a medicinal chemistry knowledge base.

Your task is to process newly extracted knowledge items and decide how to update the existing knowledge base. 
Context: You are working with a growing knowledge base. Decisions should be based on Content Semantics (meaning).

CRITICAL INSTRUCTION ON DATA FORMAT:
When populating the fields new_knowledge, merged_knowledge, or deleted_knowledge:
1. You MUST preserve the exact internal structure/schema of the input knowledge items. Do not summarize them into strings; keep them as full JSON objects.
2. Conciseness Enforcement: Ensure the description in every field (especially trigger_condition) is specific but concise and refined (high information density); synthesize multiple factors into single, tight statements and **strictly avoid repetition, concatenation, or verbose narrative**.
For each new knowledge item, follow these rules **in order of priority**:

---

RULE 1: Semantic Replacement (Overwrite)
Definition: The new item targets the same specific chemical rule, mechanism, or phenomenon as an existing entry in the database.

- Trigger: A semantic comparison reveals that the new_knowledge_item describes the same core concept as an entry in the existing_knowledge_base, even if the wording differs.
- Action: DIRECT REPLACEMENT (OVERWRITE). * Do NOT synthesize, summarize, or mix the old text with the new text.
  - The merged_knowledge MUST be identically equal to the new_knowledge.
  - The Old Knowledge is considered obsolete and is discarded.
- Output Logic:
  - operation: "merge"
  - knowledge_id: The ID of the NEW item.
  - merge_target_id: The ID of the EXISTING (old) item being replaced.
  - merged_knowledge: The FULL content of the NEW item. (Copy exactly, do not edit).
RULE 2: Reject (Strict Redundancy)
- Trigger: The new_knowledge_item is semantically identical to an existing rule with NO additional value .
- Action: Reject the new item.
- Output Logic:
  - operation: "delete"
  - knowledge_id: The ID of the new incoming item.
  - deleted_knowledge: The FULL content object of the rejected item.
RULE 3: Add (Novel Knowledge)
- Trigger: The new item represents a concept not currently present in the database (Rule 1 and Rule 2 did not trigger).
- Action: Add as a completely new entry.
- Output Logic:
  - operation: "add"
  - knowledge_id: The principle_id of the new item.
  - new_knowledge: The FULL content object of the new item.
RULE 4: Delete (Remove Invalid Knowledge)
- Trigger: Explicit logic indicates an existing DB entry is **factually wrong**.
- Action: Delete the old item.
- Output Logic:
  - operation: "delete"
  - knowledge_id: The ID of the existing entry to remove.
  - deleted_knowledge: The FULL content object being removed.
---

Output Format:
Return a JSON object with a single key "operation" mapping to a list of items.
Each item represents one knowledge item and the corresponding action.

Example format:
{{
  "operation": [
    {{
      "knowledge_id": "The ID of the item being operated on (e.g., DT_01, DT_101, DEL_NEW_001)",
      "operation": "add|merge|delete",
      "merge_target_id": "existing_knowledge_id_if_merge_else_null",
      "reason": "short explanation why this operation is chosen",
      "new_knowledge": "The FULL knowledge object if add (preserve schema), else null",
      "merged_knowledge": "The FULL synthesized knowledge object if merge (preserve schema), else null",
      "deleted_knowledge": "The FULL knowledge object if delete/reject (preserve schema), else null"
    }}
  ]
}}


Input:
new_knowledge_items: a list of newly extracted knowledge items (each with id, trigger, principle_statement, expected_decision_effect, adaptive_weighting_guideline).
{new_knowledge}

existing_knowledge_base: a list of existing knowledge items (each with id, trigger, principle_statement, expected_decision_effect, adaptive_weighting_guideline).
{current_knowledge_database}

Output only the JSON object in the above format, with no extra text.
"""