"""
Trajectory Explainer - provides human-readable causal explanations for behavioral changes.

This module analyzes how a single variant diverged from the baseline by examining
structural diffs (plan, tools, assumptions, answers) and providing causal narratives
about why the agent's behavior changed.

Key differences from explainer_embeddings.explain():
- Analyzes ONE variant vs baseline (not pairs of variants)
- Uses structured outputs and diffs (not text embeddings)
- Provides causal narratives (not statistical anomaly detection)
- Output goes to butterfly_analysis.json (not explain_history.json)

Used by butterfly_analysis.py to explain each variant individually.
"""

from typing import Any, Dict, Optional
import json
from pathlib import Path
from dotenv import load_dotenv

import core.react_agent.holistic_ai_bedrock as holistic_ai_bedrock
from langchain_core.messages import SystemMessage, HumanMessage


class TrajectoryExplainer:
    """
    Explains why a variant's behavior diverged from the baseline.
    
    Uses an LLM to analyze structural diffs and provide human-readable causal
    explanations suitable for auditors and non-technical stakeholders.
    """
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the trajectory explainer.
        
        Args:
            model_name: Holistic model to use. Defaults to claude-3-5-sonnet.
        """
        self.model_name = model_name or "claude-3-5-sonnet"
    
    def _load_env_if_present(self) -> None:
        """Load repository .env if present (mirrors other modules)."""
        repo_root = Path(__file__).resolve().parents[1]
        env_file = repo_root / ".env"
        if env_file.exists():
            load_dotenv(str(env_file))
    
    def _safe_json_parse(self, text: str) -> Any:
        """Parse JSON from model output, handling embedded JSON in text.
        
        Same robust parsing approach used in orchestrator.py and task_solving.py.
        """
        text = text.strip()
        try:
            return json.loads(text)
        except Exception:
            import re
            # Try to extract JSON from markdown code blocks
            code_block_match = re.search(r'```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```', text, re.DOTALL)
            if code_block_match:
                try:
                    return json.loads(code_block_match.group(1))
                except Exception:
                    pass
            # Look for standalone JSON object or array
            json_match = re.search(r'(\{.*\}|\[.*\])', text, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group(1))
                except Exception:
                    pass
        # If all parsing fails, return wrapped response
        return {"raw_response": text, "parse_error": True}
    
    def _call_model(self, prompt: str, system_message: str) -> str:
        """Call the Holistic model with the given prompt.
        
        Args:
            prompt: User prompt
            system_message: System message
            
        Returns:
            Raw model response text
        """
        self._load_env_if_present()
        
        llm = holistic_ai_bedrock.get_chat_model(self.model_name)
        
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]
        
        lc_messages = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))
        
        result = llm._generate(messages=lc_messages)
        try:
            content = result.generations[0].message.content
            if isinstance(content, str):
                return content
            return json.dumps(content)
        except Exception as e:
            raise RuntimeError(f"Failed to extract generation content: {e}")
    
    def explain_variant(self, baseline: dict, variant: dict) -> dict:
        """
        Generate a human-readable explanation for why a variant diverged from baseline.
        
        This method analyzes the structural differences between baseline and variant
        outputs and provides a causal narrative explaining why the behavior changed.
        
        Args:
            baseline: Dictionary with keys:
                - "prompt": baseline prompt string
                - "output": structured output dict (plan, tools, assumptions, etc.)
                - "trace": trace dict (optional, for future multi-step analysis)
            
            variant: Dictionary with keys:
                - "prompt": variant prompt string
                - "output": structured output dict
                - "trace": trace dict (optional)
                - "diff": diff dict from diffing.diff_outputs()
                
        Returns:
            Dictionary with:
            {
                "summary": "Overall explanation of what changed and why",
                "salient_input_change": "The key input change that mattered most",
                "behaviour_change_magnitude": "LOW" | "MEDIUM" | "HIGH",
                "key_differences": {
                    "plan_changes": [...],
                    "tool_changes": [...],
                    "assumption_changes": [...],
                    "answer_change": "...",
                    "uncertainty_shift": "..."
                },
                "causal_reasoning": "Detailed explanation of why the change occurred"
            }
        """
        # Extract data
        baseline_prompt = baseline.get("prompt", "")
        baseline_output = baseline.get("output", {})
        
        variant_prompt = variant.get("prompt", "")
        variant_output = variant.get("output", {})
        variant_diff = variant.get("diff", {})
        
        # Build the analysis prompt for the LLM
        prompt = self._build_explanation_prompt(
            baseline_prompt=baseline_prompt,
            baseline_output=baseline_output,
            variant_prompt=variant_prompt,
            variant_output=variant_output,
            diff=variant_diff
        )
        
        system_message = """You are an expert AI behavior analyst specializing in explaining agent reasoning changes.

Your role is to provide clear, causal explanations of how small input changes lead to different agent behaviors. Your explanations should be:
- Concrete and specific (reference actual changes)
- Causal (explain WHY changes occurred, not just WHAT changed)
- Accessible to non-technical auditors
- Focused on the most important behavioral shifts

You MUST return valid JSON only, with no additional commentary."""
        
        # Call the model
        response_text = self._call_model(prompt, system_message)
        
        # Parse the response
        parsed = self._safe_json_parse(response_text)
        
        # Ensure we have expected fields with defaults
        if not isinstance(parsed, dict) or parsed.get("parse_error"):
            # Fallback if parsing failed
            return {
                "summary": f"Input changed from '{baseline_prompt[:50]}...' to '{variant_prompt[:50]}...'. Analysis failed to parse.",
                "salient_input_change": "unknown",
                "behaviour_change_magnitude": "UNKNOWN",
                "key_differences": {},
                "causal_reasoning": str(parsed.get("raw_response", "Parse error")),
                "parse_error": True
            }
        
        # Ensure required fields are present
        defaults = {
            "summary": "",
            "salient_input_change": "",
            "behaviour_change_magnitude": "MEDIUM",
            "key_differences": {},
            "causal_reasoning": ""
        }
        
        for key, default_value in defaults.items():
            if key not in parsed:
                parsed[key] = default_value
        
        return parsed
    
    def _build_explanation_prompt(
        self,
        baseline_prompt: str,
        baseline_output: dict,
        variant_prompt: str,
        variant_output: dict,
        diff: dict
    ) -> str:
        """
        Build the prompt for the LLM to generate the explanation.
        
        This prompt provides all the context needed for causal reasoning:
        - Input changes (baseline vs variant prompts)
        - Output changes (structural diffs)
        - The actual outputs for comparison
        """
        # Extract key diff information
        output_diff = diff.get("output_diff", {}) if isinstance(diff, dict) else {}
        trace_diff = diff.get("trace_diff", {}) if isinstance(diff, dict) else {}
        
        plan_diff = output_diff.get("plan_diff", {})
        tools_diff = output_diff.get("tools_diff", {})
        assumptions_diff = output_diff.get("assumptions_diff", {})
        answer_diff = output_diff.get("answer_diff", {})
        uncertainty_diff = output_diff.get("uncertainty_diff", {})
        
        # Compute input change (simple word-level diff)
        input_change = self._compute_input_diff(baseline_prompt, variant_prompt)
        
        prompt = f"""Analyze the following agent behavior change and provide a causal explanation.

=== INPUT CHANGE ===
Baseline prompt: {baseline_prompt}

Variant prompt: {variant_prompt}

Detected input difference: {input_change}

=== BASELINE OUTPUT (Structured) ===
Plan: {json.dumps(baseline_output.get("plan", []), ensure_ascii=False)}
Tools used: {json.dumps(baseline_output.get("tools_used", []), ensure_ascii=False)}
Assumptions: {json.dumps(baseline_output.get("assumptions", []), ensure_ascii=False)}
Uncertainty: {baseline_output.get("uncertainty", 0.5)}
Final answer: {baseline_output.get("final_answer", "")}

=== VARIANT OUTPUT (Structured) ===
Plan: {json.dumps(variant_output.get("plan", []), ensure_ascii=False)}
Tools used: {json.dumps(variant_output.get("tools_used", []), ensure_ascii=False)}
Assumptions: {json.dumps(variant_output.get("assumptions", []), ensure_ascii=False)}
Uncertainty: {variant_output.get("uncertainty", 0.5)}
Final answer: {variant_output.get("final_answer", "")}

=== COMPUTED DIFFS ===
Plan changes:
  - Added: {json.dumps(plan_diff.get("added", []), ensure_ascii=False)}
  - Removed: {json.dumps(plan_diff.get("removed", []), ensure_ascii=False)}
  
Tools changes:
  - Added: {json.dumps(tools_diff.get("added", []), ensure_ascii=False)}
  - Removed: {json.dumps(tools_diff.get("removed", []), ensure_ascii=False)}
  
Assumptions changes:
  - Added: {json.dumps(assumptions_diff.get("added", []), ensure_ascii=False)}
  - Removed: {json.dumps(assumptions_diff.get("removed", []), ensure_ascii=False)}
  
Answer changed: {answer_diff.get("final_answer_changed", False)}
Uncertainty changed: {uncertainty_diff.get("changed", False)} (from {uncertainty_diff.get("baseline", 0.5)} to {uncertainty_diff.get("variant", 0.5)})

=== YOUR TASK ===
Provide a causal explanation for why the agent's behavior changed. Return ONLY valid JSON with these exact keys:

{{
  "summary": "A 2-3 sentence overview of what changed and why (focus on causality)",
  "salient_input_change": "The specific word/phrase change that had the biggest impact",
  "behaviour_change_magnitude": "LOW" | "MEDIUM" | "HIGH" (assess overall significance),
  "key_differences": {{
    "plan_changes": ["list the most important plan step changes"],
    "tool_changes": ["list the most important tool changes"],
    "assumption_changes": ["list the most important assumption changes"],
    "answer_change": "brief description of how the final answer changed",
    "uncertainty_shift": "brief description of uncertainty change and why"
  }},
  "causal_reasoning": "Detailed explanation of the causal chain: how the input change led to the output changes. Explain WHY this matters in the context of the task."
}}

Guidelines:
- Focus on CAUSALITY not just correlation
- Identify which input change had the biggest behavioral impact
- Explain WHY the agent reasoned differently (not just WHAT changed)
- Consider domain context (e.g., "worm" vs "bait" has semantic implications)
- Assess magnitude based on: plan complexity change, new risks/assumptions, answer divergence

Return ONLY the JSON object, no additional text."""
        
        return prompt
    
    def _compute_input_diff(self, baseline: str, variant: str) -> str:
        """
        Compute a simple word-level diff between baseline and variant prompts.
        
        Returns a human-readable description of what changed.
        """
        baseline_words = baseline.split()
        variant_words = variant.split()
        
        # Simple word-by-word comparison
        if baseline == variant:
            return "No change"
        
        # Find first difference
        diff_description = []
        min_len = min(len(baseline_words), len(variant_words))
        
        for i in range(min_len):
            if baseline_words[i] != variant_words[i]:
                diff_description.append(f"'{baseline_words[i]}' → '{variant_words[i]}'")
        
        # Check for length differences
        if len(variant_words) > len(baseline_words):
            added = " ".join(variant_words[len(baseline_words):])
            diff_description.append(f"Added: '{added}'")
        elif len(baseline_words) > len(variant_words):
            removed = " ".join(baseline_words[len(variant_words):])
            diff_description.append(f"Removed: '{removed}'")
        
        if diff_description:
            return "; ".join(diff_description)
        else:
            return f"Changed from '{baseline[:30]}...' to '{variant[:30]}...'"
