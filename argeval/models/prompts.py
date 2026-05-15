import json
from typing import override

from argeval.extraction import Chunk
from argeval.utils import PromptBuilder
from .types import PatientParameterSchema


def _format_background_knowledge(
    background_knowledge: dict[str, list[Chunk]],
) -> str:
    """Format background knowledge chunks into readable text.

    Args:
        background_knowledge: Dictionary mapping source IDs to lists of chunks.

    Returns:
        Formatted string with all background knowledge.
    """
    if not background_knowledge:
        return "No specific guideline information available for this treatment."

    formatted_sections: list[str] = []
    for source_id, chunks in background_knowledge.items():
        if not chunks:
            continue

        formatted_sections.append(f"## {source_id}\n")
        for chunk in chunks:
            formatted_sections.append(
                f"### Chunk ID={chunk.id} (Source ID={source_id})\n"
            )
            # Include context preamble if available
            if chunk.context_preamble:
                formatted_sections.append(f"Chunk context: {chunk.context_preamble}\n")
            formatted_sections.append(f"{chunk.text}\n")

    return (
        "\n".join(formatted_sections)
        if formatted_sections
        else "No specific guideline information is available for this treatment."
    )


def _format_parameter_schema(schema: PatientParameterSchema) -> str:
    """Format the patient parameter schema for inclusion in prompts.

    Args:
        schema: Patient parameter JSON Schema.

    Returns:
        Human-readable JSON representation of the schema, or a note if empty.
    """
    properties = schema.get("properties", {})
    if not properties:
        return "No patient parameters have been identified yet."

    return f"```json\n{json.dumps(schema, indent=2)}\n```"


class LlmPromptBuilder(PromptBuilder):
    """Builds prompts for LLM-based treatment recommendation."""

    @override
    def build(
        self,
        treatment: str,
        patient_information: str,
        background_knowledge: dict[str, list[Chunk]],
    ) -> str:
        """
        Create a prompt for generating a treatment recommendation.

        Args:
            treatment: The treatment for which to generate a recommendation.
            patient_information: A string containing relevant patient information
                (e.g., symptoms, diagnosis, medical history).
            background_knowledge: A dictionary mapping source IDs to lists of chunks
                containing relevant background knowledge for the treatment.

        Returns:
            Formatted prompt string
        """
        # Format background knowledge
        knowledge_text = _format_background_knowledge(background_knowledge)

        prompt = f"""You are an expert clinical decision support AI. Your task is to determine whether a specific treatment is recommended as one of the suitable options for a given patient, using the provided patient information and evidence from clinical guidelines.

# Instructions

1. **Review the available information**: Carefully analyze the patient's clinical details and identify which sections of the provided guidelines are relevant to the treatment under evaluation. Record each relevant guideline excerpt in the `references` field of your output (see below). Each reference entry must include:
   - The source ID (guideline name)
   - The chunk ID from the guidelines
   - The specific text span that supports your point

   Note that the text spans in reference entries should be as specific as possible, so a single chunk may be associated with multiple reference entries pointing to different spans of text.

2. **Determine treatment suitability**: Assess how appropriate the treatment is for this patient, based solely on:
   - Patient-specific factors
   - Evidence from the guidelines

3. **Provide explanation**: Provide a comprehensive, clinically grounded explanation why the given treatment is or isn't suitable for this patient. The explanation should exhaustively cover all the relevant evidence from the guidelines without any duplication. Focus on the key patient's characteristics and how they interact with the guidelines. For verifiability and transparency, you should use reference numbers (e.g., [1], [2]) in your explanation to point to the specific reference entries providing the evidence for your statements.

4. **Assign recommendation score**: Provide a recommendation score between 0.0 and 1.0, where:
   - A score of 1.0 should indicate that the treatment is fully recommended.
   - A score of 0.0 should indicate that the treatment is clearly not recommended.
   - Scores between 0.0 and 1.0 indicate various degrees to which a specific treatment is recommended, with higher scores indicating stronger recommendations. The recommendation scores should reflect the strength and diversity of evidence from the clinical guidelines, so you should output moderate scores if the evidence is mixed, inconclusive or if you are generally uncertain.

# Patient Information

{patient_information}

# Treatment to Evaluate

{treatment}

# Relevant Clinical Guidelines

{knowledge_text}
# Output Format

Respond ONLY with a valid JSON object following this structure. Use the `reasoning` field to think through your analysis step-by-step.

```json
{{
  "reasoning": "Your detailed step-by-step reasoning here",
  "references": {{
    "1": {{
      "source_id": "Guideline source ID",
      "chunk_id": 1,
      "text_span": "Specific text from the guideline that supports this point"
    }},
    "2": {{
      "source_id": "Guideline source ID",
      "chunk_id": 2,
      "text_span": "Another specific text span"
    }}
  }},
  "explanation": "Your clear explanation with references ([1], [2], etc.) pointing to entries in the `references` field",
  "recommendation_score": 0.0
}}
```"""

        return prompt


class ArgLlmsAmPromptBuilder(PromptBuilder):
    """Builds prompts for ArgLLM-style argument mining."""

    @override
    def build(
        self,
        claim: str,
        patient_information: str,
        background_knowledge: dict[str, list[Chunk]],
        use_scheme: bool = False,
    ) -> str:
        """
        Create a prompt for mining arguments for a treatment claim.

        Args:
            claim: The claim for which to generate arguments.
            patient_information: A string containing relevant patient information
                (e.g., symptoms, diagnosis, medical history).
            background_knowledge: A dictionary mapping source IDs to lists of chunks
                containing relevant background knowledge for the claim.
            use_scheme: Whether to include the argument scheme and critical questions
                in the prompt to guide the argument mining process.

        Returns:
            Formatted prompt string
        """
        knowledge_text = _format_background_knowledge(background_knowledge)

        scheme_prompt = ""
        if use_scheme:
            scheme_prompt = """
# Argument Scheme and Critical Questions

You should structure your reasoning and arguments based on the following argument scheme:

**Argument Scheme**:
1. **Major Premise**: Generally, if a clinical intervention provides a net medical benefit and is comparatively suitable among its mutually exclusive alternatives for a given patient, then it is recommended.
2. **Minor Premise 1 (Net Benefit)**: The clinical intervention provides a positive benefit-risk balance for the considered patient.
3. **Minor Premise 2 (Comparative Superiority)**: The clinical intervention is superior or equivalent to its incompatible alternatives for the considered patient.

**Critical Questions**:
Use these questions to inform potential arguments or counterarguments:
- **CQ1 (Contraindications)**: Are the clinical features of the patient free of any contraindications against the considered intervention?
- **CQ2 (Net Benefit)**: Does the available evidence from clinical guidelines establish that the intervention provides a net benefit to the given patient?
- **CQ3 (Better Alternatives)**: Is there no alternative intervention that offers a better benefit-risk profile for the given patient and is incompatible with the currently considered intervention?
"""

        prompt = f"""You are an expert clinical decision support AI. Your task is to produce a comprehensive set of arguments that either support or attack a specific clinical claim about treatment recommendations.

# Instructions

1. **Review the available information**: Carefully analyze the patient's clinical details and the provided medical guidelines.

2. **Identify supporting and attacking arguments**: Extract arguments that either support or attack the claim. Each argument should:
   - Be concise, self-contained and grounded in the provided clinical guidelines
   - Clearly relate to the patient's specific situation
   - Include references to specific guideline texts that support it
   - Provide unique information not already captured in the claim or other arguments
  
   The arguments should exhaustively cover all relevant evidence from the guidelines without any duplication and accurately represent any conflicting or contradictory information. It is not necessary to balance the number of supporting and attacking arguments or to produce any arguments at all if there is no novel information to add. If there are no arguments on one side, simply output an empty list.

3. **Format argument sources**: For each argument, record relevant guideline excerpts in the `sources` field as a list. Each source entry must include:
   - The source ID (guideline name)
   - The chunk ID from the guidelines
   - A list of specific text spans from that chunk that support the argument
   
   Note that text spans should be as specific as possible. Multiple text spans from the same chunk should be grouped together under one source entry.
{scheme_prompt}
# Patient Information

{patient_information}

# Claim to Evaluate

{claim}

# Relevant Clinical Guidelines

{knowledge_text}
# Output Format

Respond ONLY with a valid JSON object following this structure. Use the `reasoning` field to think through your analysis step-by-step.

```json
{{
  "reasoning": "Your detailed step-by-step reasoning here",
  "supporting_arguments": [
    {{
      "text": "Supporting argument text",
      "sources": [
        {{
          "source_id": "Guideline source ID",
          "chunk_id": 1,
          "text_spans": ["Specific text from the guideline that supports this argument", "Another relevant span from the same chunk"]
        }},
        {{
          "source_id": "Guideline source ID",
          "chunk_id": 2,
          "text_spans": ["Text from a different source"]
        }}
      ]
    }}
  ],
  "attacking_arguments": [
    {{
      "text": "Attacking argument text",
      "sources": [
        {{
          "source_id": "Guideline source ID",
          "chunk_id": 3,
          "text_spans": ["Relevant text from the guideline"]
        }}
      ]
    }}
  ]
}}
```"""

        return prompt


class ArgLlmsUePromptBuilder(PromptBuilder):
    """Builds prompts for ArgLLM-style uncertainty estimation."""

    @override
    def build(
        self,
        argument: str,
        patient_information: str,
        *,
        target_claim: str | None = None,
        is_support: bool | None = None,
        background_knowledge: dict[str, list[Chunk]],
    ) -> str:
        """
        Create a prompt for estimating uncertainty of an argument.

        Args:
            argument: The argument for which to estimate uncertainty.
            patient_information: A string containing relevant patient information
                (e.g., symptoms, diagnosis, medical history).
            target_claim: The claim that the argument is supporting or opposing (if applicable).
            is_support: Whether the argument is a supporting argument (True) or an opposing argument (False).
            background_knowledge: A dictionary mapping source IDs to lists of chunks
                containing relevant background knowledge for the argument.

        Returns:
            Formatted prompt string
        """
        # Format background knowledge
        knowledge_text = _format_background_knowledge(background_knowledge)

        # Determine the relation type text
        if target_claim is not None:
            assert is_support is not None, (
                "is_support must be provided when target_claim is set"
            )

            eval_goal = f"""validity and relevance of an argument {"supporting" if is_support else "attacking"} a specific claim about patient care"""
            eval_target = "argument"
            target_relation = " and its relation to the target claim"

            confidence_target = f"""that the argument provides a compelling case {"in favour of" if is_support else "against"} the target claim. Your assessment should be based on how well the argument {"supports" if is_support else "attacks"} the claim as well as its general validity and grounding in the available evidence"""

            eval_context = f"""

# Target Claim

The considered argument is meant to {"support" if is_support else "attack"} the following claim:

> {target_claim}"""
        else:
            eval_goal = """validity of a claim relating to a certain treatment option"""
            eval_target = "claim"
            target_relation = ""

            confidence_target = "that the claim is valid, relevant and well-supported by the available evidence"

            eval_context = ""

        prompt = f"""You are an expert clinical decision support AI. Your task is to evaluate the {eval_goal}, reflecting this evaluation in a numerical confidence score.

# Instructions

1. **Understand the {eval_target}**: Carefully consider the provided {eval_target}{target_relation}.

2. **Assess {eval_target} strength**: Assess the general strength of the {eval_target} based on:
   - The evidence in the provided clinical guidelines
   - How well the {eval_target} applies to this specific patient's situation
   - The certainty and clarity of the relevant evidence in the guidelines
   - The clinical relevance and importance of the {eval_target}

3. **Assign confidence score**: Provide a confidence score between 0.0 and 1.0 reflecting your confidence {confidence_target}. The confidence score should be between 0.0 and 1.0, with 0.0 indicating that the considered {eval_target} is definitely invalid, 1.0 indicating that it is definitely valid and values in between indicating various levels of uncertainty. The recommendation scores should reflect the strength and diversity of evidence from the clinical guidelines, so you should output moderate scores if the evidence is mixed, inconclusive or if you are generally uncertain.

# Patient Information

{patient_information}

# {eval_target.capitalize()} to Evaluate

{argument}{eval_context}

# Relevant Clinical Guidelines

{knowledge_text}
# Output Format

Respond ONLY with a valid JSON object following this structure:

```json
{{
  "reasoning": "Your detailed step-by-step reasoning about the {eval_target}'s confidence score...",
  "confidence_score": 0.5
}}
```"""

        return prompt


class ArgEvalAmPromptBuilder(PromptBuilder):
    """Builds prompts for ArgEval general argument mining."""

    @override
    def build(
        self,
        claim: str,
        background_knowledge: dict[str, list[Chunk]],
        use_scheme: bool = False,
    ) -> str:
        """Create a prompt for mining general arguments about a treatment claim.

        Args:
            claim: The claim for which to generate arguments.
            background_knowledge: A dictionary mapping source IDs to lists of chunks
                containing relevant background knowledge for the claim.
            use_scheme: Whether to include the argument scheme and critical questions
                in the prompt to guide the argument mining process.

        Returns:
            Formatted prompt string.
        """
        knowledge_text = _format_background_knowledge(background_knowledge)

        scheme_prompt = ""
        if use_scheme:
            scheme_prompt = """
# Argument Scheme and Critical Questions

You should structure your reasoning and arguments based on the following argument scheme:

**Argument Scheme**:
1. **Major Premise**: Generally, if a clinical intervention provides a net medical benefit and is comparatively suitable among its mutually exclusive alternatives for a given patient subgroup, then it is recommended.
2. **Minor Premise 1 (Net Benefit)**: The clinical intervention provides a positive benefit-risk balance for the considered patient subgroup.
3. **Minor Premise 2 (Comparative Superiority)**: The clinical intervention is superior or equivalent to its incompatible alternatives for the considered patient subgroup.

**Critical Questions**:
Use these questions to inform potential arguments or counterarguments:
- **CQ1 (Contraindications)**: Are the clinical features of the patient subgroup free of any contraindications against the considered intervention?
- **CQ2 (Net Benefit)**: Does the available evidence from clinical guidelines establish that the intervention provides a net benefit to the given patient subgroup?
- **CQ3 (Better Alternatives)**: Is there no alternative intervention that offers a better benefit-risk profile for the given patient subgroup and is incompatible with the currently considered intervention?
"""

        prompt = f"""You are an expert clinical decision support AI. Your task is to produce a comprehensive set of general arguments that either support or attack a specific clinical claim about treatment reommendations. These arguments should be general (informed only by the guidelines without reference to specific patient characteristics) but should describe the patient conditions under which they apply. The high-level goal is to construct a general argumentation framework that can provide explainable treatment recommendations when instantiated with specific patient parameters, only considering the arguments whose conditions are satisfied for the given patient.

# Instructions

1. **Review the available information**: Carefully analyze the provided clinical medical guidelines.

2. **Identify supporting and attacking arguments**: Extract arguments that either support or attack the claim. Each argument should:
   - Be concise, self-contained and grounded in the provided clinical guidelines
   - Be applicable to a particular patient subgroup or all patients according to the guidelines
   - Include references to specific guideline texts that support it
   - Provide unique information not already captured in the claim or other arguments

   The arguments should exhaustively cover all relevant evidence from the guidelines without any duplication and accurately represent any conflicting or contradictory information. It is not necessary to balance the number of supporting and attacking arguments or to produce any arguments at all if there is no novel information to add. If there are no arguments on one side, simply output an empty list.

3. **Describe applicability conditions**: For each argument, describe in natural, but unambiguous language the patient characteristics that determine whether the argument is applicable. These characteristics should refer to intrinsic patient factors or disease features (e.g., "Applies to patients aged 70 or older with a Karnofsky Performance Status below 60"). Do not formulate applicability conditions in terms of treatment intentions: avoid circular definitions that restate the treatment decision itself. 

   Be as precise as possible. When applicable, include explicit numerical thresholds, defined categories, contraindications, staging criteria, or clinically recognized cut-offs. Include not only explicitly stated conditions, but also any implicit patient characteristics that must be present for the argument to be valid, provided that they can be reasonably inferred from the guideline context.

   If an argument applies irrespective of patient chracteristics, state "Always applicable." The arguments along with the applicability conditions should collectively cover all the relevant patient subgroups and treatment recommendation scenarios described in the guidelines.

4. **Format argument sources**: For each argument, record relevant guideline excerpts in the `sources` field as a list. Each source entry must include:
   - The source ID (guideline name)
   - The chunk ID from the guidelines
   - A list of specific text spans from that chunk that support the argument
   
   Note that text spans should be as specific as possible. Multiple text spans from the same chunk should be grouped together under one source entry.
{scheme_prompt}
# Claim to Evaluate

{claim}

# Relevant Clinical Guidelines

{knowledge_text}
# Output Format

Respond ONLY with a valid JSON object following this structure. Use the `reasoning` field to think through your analysis step-by-step.

```json
{{
  "reasoning": "Your detailed step-by-step reasoning here",
  "supporting_arguments": [
    {{
      "text": "Supporting argument text",
      "condition_description": "Description of when this argument applies (e.g., 'Applies to patients aged 70 or older' or 'Always applicable')",
      "sources": [
        {{
          "source_id": "Guideline source ID",
          "chunk_id": 1,
          "text_spans": ["Specific text from the guideline that supports this argument", "Another relevant span from the same chunk"]
        }},
        {{
          "source_id": "Guideline source ID",
          "chunk_id": 2,
          "text_spans": ["Text from a different source"]
        }}
      ]
    }}
  ],
  "attacking_arguments": [
    {{
      "text": "Attacking argument text",
      "condition_description": "Description of when this argument applies",
      "sources": [
        {{
          "source_id": "Guideline source ID",
          "chunk_id": 3,
          "text_spans": ["Relevant text from the guideline"]
        }}
      ]
    }}
  ]
}}
```"""

        return prompt


class ArgEvalUePromptBuilder(PromptBuilder):
    """Builds prompts for estimating the confidence score of an argument."""

    @override
    def build(
        self,
        argument: str,
        *,
        condition_description: str | None = None,
        target_claim: str | None = None,
        is_support: bool | None = None,
        background_knowledge: dict[str, list[Chunk]],
    ) -> str:
        """Create a prompt for estimating an argument's confidence score.

        Args:
            argument: The argument text.
            condition_description: Natural language description of the argument's applicability condition.
            target_claim: The claim this argument targets (`None` for root).
            is_support: Whether this is a supporting argument.
            background_knowledge: Relevant guideline chunks.

        Returns:
            Formatted prompt string.
        """
        knowledge_text = _format_background_knowledge(background_knowledge)

        if target_claim is not None:
            assert is_support is not None, (
                "is_support must be provided when target_claim is set"
            )
            assert condition_description is not None, (
                "condition_description must be provided when target_claim is set"
            )

            eval_goal = f"""validity and relevance of an argument {"supporting" if is_support else "attacking"} a specific claim about patient care"""
            eval_target = "argument"
            target_relation = " and its relation to the target claim"

            applicability_condition_criterion = """
   - How well the argument applies to the patient group described in its applicability condition"""

            confidence_target = f"""that the argument provides a compelling case {"in favour of" if is_support else "against"} the target claim. Your assessment should be based on how well the argument {"supports" if is_support else "attacks"} the claim as well as its general validity and grounding in the available evidence"""

            eval_context = f"""

# Argument Applicability Condition

{condition_description}

# Target Claim

The considered argument is meant to {"support" if is_support else "attack"} the following claim:

> {target_claim}"""
        else:
            eval_goal = """validity of a claim relating to a certain treatment option"""
            eval_target = "claim"
            target_relation = ""

            applicability_condition_criterion = ""

            confidence_target = "that the claim is valid, relevant and well-supported by the available evidence"

            eval_context = ""

        prompt = f"""You are an expert clinical decision support AI. Your task is to evaluate the {eval_goal}, reflecting this evaluation in a numerical confidence score.

# Instructions

1. **Understand the {eval_target}**: Carefully consider the provided {eval_target}{target_relation}.

2. **Assess {eval_target} strength**: Assess the general strength of the {eval_target} based on:
   - The evidence in the provided clinical guidelines{applicability_condition_criterion}
   - The certainty and clarity of the relevant evidence in the guidelines
   - The clinical relevance and importance of the {eval_target}

3. **Assign confidence score**: Provide a confidence score between 0.0 and 1.0 reflecting your confidence {confidence_target}. The confidence score should be between 0.0 and 1.0, with 0.0 indicating that the considered {eval_target} is definitely invalid, 1.0 indicating that it is definitely valid and values in between indicating various levels of uncertainty. The recommendation scores should reflect the strength and diversity of evidence from the clinical guidelines, so you should output moderate scores if the evidence is mixed, inconclusive or if you are generally uncertain.

# {eval_target.capitalize()} to Evaluate

{argument}{eval_context}

# Relevant Clinical Guidelines

{knowledge_text}
# Output Format

Respond ONLY with a valid JSON object following this structure:

```json
{{
  "reasoning": "Your detailed step-by-step reasoning about the {eval_target}'s confidence score...",
  "confidence_score": 0.5
}}
```"""

        return prompt


class ArgEvalConditionPromptBuilder(PromptBuilder):
    """Builds prompts for extracting argument conditions and refining the schema."""

    @override
    def build(
        self,
        argument: str,
        condition_description: str,
        current_schema: PatientParameterSchema,
    ) -> str:
        """Create a prompt for formalising a condition and refining the schema.

        Args:
            argument: The argument text.
            condition_description: Natural language condition for the argument.
            current_schema: Current patient parameter JSON Schema.

        Returns:
            Formatted prompt string.
        """
        schema_text = _format_parameter_schema(current_schema)

        prompt = f"""You are an expert clinical decision support AI. Your task is to formalise the applicability condition for a clinical argument in the form of a JSON sub-schema and to refine the general patient parameter schema when necessary. The high-level goal is to enable automatic determination of whether this argument applies to a specific patient described by parameters from the general schema.

# Instructions

## Task 1: Generate Condition Schema

Formalise the described applicability condition as a JSON sub-schema that can be used to determine whether this argument applies to a specific patient. This sub-schema should aim to use properties from the current patient parameter schema provided below, but may also introduce new parameters if the condition references patient characteristics not already captured in the current schema.

**Condition description:** "{condition_description}"

**Associated argument:** "{argument}"

The condition schema must:
- Be a valid JSON Schema (Draft 2020-12)
- Use `"type": "object"` at the top level
- Only reference properties defined (or to be defined) in the patient parameter schema
- Only use properties that refer to intrinsic patient characteristics or disease features, not treatment intentions or recommendations (any circular references to treatment intentions from the condition description should be ignored and not reflected in the schema)
- Use property-level constraints (`minimum`, `maximum`, `const`, `enum`, etc.) to express the condition
- Include the `type` for each property referenced
- **NOT** include a `"required"` array (all properties must be optional so the condition passes when information is missing — this is because in a medical setting, we prefer to include potentially relevant arguments rather than exclude them due to missing information)
- **NOT** set `"additionalProperties"` to false (note that this only applies to the condition schema, not the general patient parameter schema)

**Condition Schema Examples:**

Note that these are just illustrative examples. The parameters used in the example schemas below may not exist in the current patient parameter schema, so you may need to add them if they are relevant to the condition description.

Example 1 — Applies to elderly patients (age ≥ 70):
```json
{{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {{
    "age": {{
      "type": "integer",
      "minimum": 70
    }}
  }}
}}
```

Example 2 — Applies to patients with MGMT promoter methylation or unknown MGMT status:
```json
{{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {{
    "mgmt_methylated": {{
      "type": "string",
      "enum": ["methylated", "unknown"]
    }}
  }}
}}
```

Example 3 — Applies to patients below the age of 60 with a KPS of at least 70:
```json
{{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {{
    "age": {{
      "type": "integer",
      "maximum": 59
    }},
    "kps": {{
      "type": "integer",
      "minimum": 70
    }}
  }}
}}
```

Example 4 — Applies to patients >= 70 years old or patients with a poor Karnofsky Performance Status (KPS < 50):
```json
{{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "anyOf": [
    {{
      "properties": {{
        "age": {{
          "type": "integer",
          "minimum": 70
        }}
      }}
    }},
    {{
      "properties": {{
        "kps": {{
          "type": "integer",
          "maximum": 49
        }}
      }}
    }}
  ]
}}
```

Example 5 — Always applicable:
```json
{{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object"
}}
```

## Task 2: Update the Patient Parameter Schema

Before proceeding, carefully review the current patient parameter schema provided below. Your primary goal is to **reuse existing parameters whenever possible** to avoid duplicates.

When formalising the condition, you should:

1. **First, check if suitable parameters already exist** in the current schema that can represent the concepts in the condition description. Reuse these parameters wherever possible, even if they need minor adjustments.

2. **Only add new parameters if absolutely necessary**, specifically when:
   - The condition references a patient characteristic that cannot be reasonably expressed using any existing parameter
   - The new parameter represents a clinically distinct concept not captured by the current schema
   - The parameter relates to intrinsic patient factors or disease features (treatment intentions or recommendations should not be included as parameters)

   Any new parameters you add must be machine-readable (boolean, integer, number, or string with defined enum values) and include a clear description of their meaning and unit/scale if applicable.

3. **You may refine existing parameters** by:
   - Adding new enum values if the condition references categories not yet listed in an existing enum parameter
   - Clarifying or extending descriptions to better reflect usage

4. **Return the COMPLETE updated schema** including ALL existing, new, and refined parameters, even those that are left unchanged or are not directly relevant to the current condition.

**Schema update constraints:**
- All existing properties MUST be preserved — never remove parameters
- All existing enum values MUST be preserved — you may add new values but never remove existing ones
- All properties must remain optional (no `"required"` array)
- Each property must have `"type"` and `"description"`
- Set `"additionalProperties"` to false (note that this only applies to the general patient parameter schema, not the condition schema)

**If no refinements are needed, return the current schema unchanged.**

# Current Patient Parameter Schema

{schema_text}

# JSON Schema Format Examples

When adding new parameters (only if necessary), use these formats:

**Integer parameter:**
```json
"parameter_name": {{
  "type": "integer",
  "description": "Clear description including units and clinical relevance",
  "minimum": 0,
  "maximum": 100
}}
```

**Number (float) parameter:**
```json
"parameter_name": {{
  "type": "number",
  "description": "Clear description including units",
  "minimum": 0.0
}}
```

**Enum parameter (categorical):**
```json
"parameter_name": {{
  "type": "string",
  "enum": ["option1", "option2", "option3"],
  "description": "Clear description of what each option means"
}}
```

**Boolean parameter:**
```json
"parameter_name": {{
  "type": "boolean",
  "description": "Clear description (true means X, false means Y)"
}}
```

# Output Format

Respond ONLY with a valid JSON object following this structure:

```json
{{
  "reasoning": "Step-by-step analysis on how to formalise the condition and whether schema refinements are needed...",
  "condition_schema": {{
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {{
      "parameter_name": {{
        "type": "integer",
        "minimum": 70
      }}
    }}
  }},
  "updated_schema": {{
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {{
      "parameter_name": {{
        "type": "number",
        "description": "Description of the parameter and its clinical relevance..."
      }},
      "another_parameter": {{
        "type": "string",
        "enum": ["option_1", "option_2", "option_3"],
        "description": "Another parameter description..."
      }}
    }},
    "additionalProperties": false
  }}
}}
```"""

        return prompt


class ArgEvalExtractionPromptBuilder(PromptBuilder):
    """Builds prompts for extracting patient parameters from case descriptions."""

    @override
    def build(
        self,
        patient_information: str,
        schema: PatientParameterSchema,
    ) -> str:
        """Create a prompt for extracting patient parameters.

        Args:
            patient_information: Free-text patient case description.
            schema: Patient parameter JSON Schema.

        Returns:
            Formatted prompt string.
        """
        schema_text = _format_parameter_schema(schema)

        prompt = f"""You are an expert medical information extraction analyst. Your task is to extract structured patient parameters from a clinical case description.

# Instructions

1. **Read the patient case description** carefully.

2. **Extract parameter values** that match the defined parameter schema. For each parameter:
   - Only include it if the value is stated in the description or can be reasonably derived from the information provided
   - Use the exact type specified in the schema (integer, number, boolean, or string for enums)
   - For enum parameters, use one of the defined possible values exactly as written
   - **Do NOT include parameters whose values are unknown and cannot be inferred** (unless the schema explicitly allows for an "unknown" value in an enum or similar)

   Go over the parameters in the schema one by one to make sure no relevant information is missed. Consider carefully whether the information in the case description implies any of the parameter values, even indirectly.

3. **Output the extracted parameters** as a JSON object with property names as keys and extracted values as values.

# Patient Case Description

{patient_information}

# Full Parameter Schema

Your output must strictly adhere to the parameter schema provided below. ONLY use the property names explicitly defined in the schema and adhere to the specified types and constraints.

{schema_text}

# Output Format

Respond ONLY with a valid JSON object following this structure:

```json
{{
  "reasoning": "Step-by-step extraction of patient parameters from the case description...",
  "parameters": {{
    "relevant_parameter_from_schema": "extracted_value",
    "another_relevant_parameter": 42
  }}
}}
```"""

        return prompt
