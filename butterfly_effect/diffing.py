"""
Diffing module for comparing outputs and traces between baseline and variant runs.

This module provides functions to:
1. Compare structured outputs (plan, tools, assumptions, answers)
2. Compare execution traces to identify divergence points

Used by butterfly_analysis.py to analyze how small prompt changes lead to
behavioral differences in agent reasoning.

Note: Sensitivity/significance metrics are computed by explainer_embeddings.py
using regression-based residuals and z-scores.
"""

from typing import Any, Dict, List, Optional, Set


def diff_outputs(baseline_output: dict, variant_output: dict) -> dict:
    """Compare two structured outputs and identify differences.
    
    Compares the structured outputs from TaskSolvingAgent.run_structured() to
    identify what changed between baseline and variant runs.
    
    Args:
        baseline_output: Structured output dict from baseline run
        variant_output: Structured output dict from variant run
        
    Returns:
        Dictionary containing diffs for each field:
        {
            "plan_diff": {
                "added": [...],
                "removed": [...],
                "kept": [...],
                "changed": bool
            },
            "tools_diff": {
                "added": [...],
                "removed": [...],
                "kept": [...],
                "changed": bool
            },
            "assumptions_diff": {
                "added": [...],
                "removed": [...],
                "kept": [...],
                "changed": bool
            },
            "answer_diff": {
                "final_answer_changed": bool,
                "full_answer_changed": bool,
                "final_answer_similarity": float (0-1, rough measure)
            },
            "uncertainty_diff": {
                "baseline": float,
                "variant": float,
                "absolute_change": float,
                "changed": bool
            }
        }
    """
    # Extract fields with defaults
    baseline_plan = baseline_output.get("plan", [])
    variant_plan = variant_output.get("plan", [])
    
    baseline_tools = baseline_output.get("tools_used", [])
    variant_tools = variant_output.get("tools_used", [])
    
    baseline_assumptions = baseline_output.get("assumptions", [])
    variant_assumptions = variant_output.get("assumptions", [])
    
    baseline_final = baseline_output.get("final_answer", "")
    variant_final = variant_output.get("final_answer", "")
    
    baseline_full = baseline_output.get("full_answer", "")
    variant_full = variant_output.get("full_answer", "")
    
    baseline_uncertainty = baseline_output.get("uncertainty", 0.5)
    variant_uncertainty = variant_output.get("uncertainty", 0.5)
    
    # Diff plans (ordered lists - treat as sequences)
    plan_diff = _diff_lists(baseline_plan, variant_plan)
    
    # Diff tools (unordered sets)
    tools_diff = _diff_sets(baseline_tools, variant_tools)
    
    # Diff assumptions (unordered sets)
    assumptions_diff = _diff_sets(baseline_assumptions, variant_assumptions)
    
    # Diff answers (text comparison)
    final_answer_changed = baseline_final.strip() != variant_final.strip()
    full_answer_changed = baseline_full.strip() != variant_full.strip()
    
    # Compute rough similarity for final answer (simple word overlap)
    final_answer_similarity = _text_similarity(baseline_final, variant_final)
    
    answer_diff = {
        "final_answer_changed": final_answer_changed,
        "full_answer_changed": full_answer_changed,
        "final_answer_similarity": final_answer_similarity,
        "baseline_final_answer": baseline_final,
        "variant_final_answer": variant_final,
    }
    
    # Diff uncertainty
    uncertainty_change = abs(float(variant_uncertainty) - float(baseline_uncertainty))
    uncertainty_diff = {
        "baseline": float(baseline_uncertainty),
        "variant": float(variant_uncertainty),
        "absolute_change": uncertainty_change,
        "changed": uncertainty_change > 0.01,  # threshold for meaningful change
    }
    
    return {
        "plan_diff": plan_diff,
        "tools_diff": tools_diff,
        "assumptions_diff": assumptions_diff,
        "answer_diff": answer_diff,
        "uncertainty_diff": uncertainty_diff,
    }


def _diff_lists(baseline_list: List[Any], variant_list: List[Any]) -> dict:
    """Diff two ordered lists (e.g., plan steps).
    
    Returns items that were added, removed, or kept in the same position.
    """
    baseline_items = [str(item).strip() for item in baseline_list]
    variant_items = [str(item).strip() for item in variant_list]
    
    # For ordered lists, we consider position
    # Simple approach: items at same index that match are "kept"
    max_len = max(len(baseline_items), len(variant_items))
    
    kept = []
    removed = []
    added = []
    
    for i in range(max_len):
        baseline_item = baseline_items[i] if i < len(baseline_items) else None
        variant_item = variant_items[i] if i < len(variant_items) else None
        
        if baseline_item == variant_item and baseline_item is not None:
            kept.append(baseline_item)
        else:
            if baseline_item is not None and baseline_item not in variant_items:
                removed.append(baseline_item)
            if variant_item is not None and variant_item not in baseline_items:
                added.append(variant_item)
    
    return {
        "added": added,
        "removed": removed,
        "kept": kept,
        "changed": len(added) > 0 or len(removed) > 0,
        "baseline_count": len(baseline_items),
        "variant_count": len(variant_items),
    }


def _diff_sets(baseline_list: List[Any], variant_list: List[Any]) -> dict:
    """Diff two lists as sets (order doesn't matter, e.g., tools, assumptions)."""
    baseline_set = set(str(item).strip() for item in baseline_list)
    variant_set = set(str(item).strip() for item in variant_list)
    
    added = list(variant_set - baseline_set)
    removed = list(baseline_set - variant_set)
    kept = list(baseline_set & variant_set)
    
    return {
        "added": added,
        "removed": removed,
        "kept": kept,
        "changed": len(added) > 0 or len(removed) > 0,
        "baseline_count": len(baseline_set),
        "variant_count": len(variant_set),
    }


def _text_similarity(text1: str, text2: str) -> float:
    """Compute rough similarity between two text strings.
    
    Uses simple word overlap (Jaccard similarity).
    Returns value between 0.0 (no overlap) and 1.0 (identical).
    """
    if not text1.strip() and not text2.strip():
        return 1.0  # both empty
    if not text1.strip() or not text2.strip():
        return 0.0  # one empty
    
    # Simple word-based tokenization
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    
    return intersection / union if union > 0 else 0.0


def diff_traces(baseline_trace: dict, variant_trace: dict) -> dict:
    """Compare two execution traces to identify divergence points.
    
    Currently handles simple single-step traces. Can be extended in the future
    to handle multi-step agent traces without breaking callers.
    
    Args:
        baseline_trace: Trace dict from baseline run
        variant_trace: Trace dict from variant run
        
    Returns:
        Dictionary with:
        {
            "divergence_step_id": int or None (first step where divergence occurred),
            "baseline_step": dict or None (baseline step at divergence),
            "variant_step": dict or None (variant step at divergence),
            "affected_steps": [step_ids] (list of steps affected by divergence),
            "diverged": bool (whether traces diverged)
        }
    """
    baseline_steps = baseline_trace.get("steps", [])
    variant_steps = variant_trace.get("steps", [])
    
    if not baseline_steps and not variant_steps:
        return {
            "divergence_step_id": None,
            "baseline_step": None,
            "variant_step": None,
            "affected_steps": [],
            "diverged": False,
        }
    
    # Compare step by step
    divergence_step_id = None
    baseline_step = None
    variant_step = None
    affected_steps = []
    
    max_steps = max(len(baseline_steps), len(variant_steps))
    
    for i in range(max_steps):
        b_step = baseline_steps[i] if i < len(baseline_steps) else None
        v_step = variant_steps[i] if i < len(variant_steps) else None
        
        # Check if steps diverged
        if b_step is None or v_step is None:
            # Different number of steps
            if divergence_step_id is None:
                divergence_step_id = i
                baseline_step = b_step
                variant_step = v_step
            affected_steps.append(i)
        elif _steps_differ(b_step, v_step):
            # Steps exist but differ
            if divergence_step_id is None:
                divergence_step_id = i
                baseline_step = b_step
                variant_step = v_step
            affected_steps.append(i)
    
    return {
        "divergence_step_id": divergence_step_id,
        "baseline_step": baseline_step,
        "variant_step": variant_step,
        "affected_steps": affected_steps,
        "diverged": divergence_step_id is not None,
        "baseline_step_count": len(baseline_steps),
        "variant_step_count": len(variant_steps),
    }


def _steps_differ(step1: dict, step2: dict) -> bool:
    """Check if two trace steps are different.
    
    Compares the raw response to determine if LLM behavior diverged.
    """
    # Compare response_raw if available
    resp1 = step1.get("response_raw", "")
    resp2 = step2.get("response_raw", "")
    
    if resp1.strip() != resp2.strip():
        return True
    
    # Could also compare other fields if needed
    # For now, response_raw is the key indicator
    
    return False
