"""
Butterfly Analysis - orchestrates glass-box analysis of baseline vs variants.

This module provides the main entry point for butterfly effect analysis:
1. Runs baseline with structured output and trace
2. Generates variants using VariantGenerator
3. Runs each variant with structured output and trace
4. Computes diffs between baseline and each variant
5. Generates trajectory explanations for each variant
6. Packages everything into a clean JSON structure for UI consumption

This is completely additive - doesn't modify the existing pipeline behavior.
"""

from typing import Optional, List, Dict, Any
import sys
from pathlib import Path

# Add project root to path for imports
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from butterfly_effect.task_solving import TaskSolvingAgent
from butterfly_effect.variant_generator import VariantGenerator
from butterfly_effect.diffing import diff_outputs, diff_traces
from butterfly_effect.trajectory_explainer import TrajectoryExplainer


def run_butterfly_analysis(
    base_prompt: str,
    importance_prompt: str,
    num_variants: int = 5,
    solver_model: Optional[str] = None,
    explainer_model: Optional[str] = None,
) -> dict:
    """
    Run a complete butterfly effect analysis.
    
    This function performs glass-box analysis of how small prompt variations
    lead to different agent behaviors. It provides full transparency into:
    - What the agent planned to do (plan steps)
    - What tools/resources it considered (tools_used)
    - What assumptions it made (assumptions)
    - How certain it was (uncertainty)
    - What its final answer was (final_answer)
    - Why behavior changed (trajectory explanations)
    
    Args:
        base_prompt: The baseline prompt to analyze
        importance_prompt: Guidance for variant generation (which parts to vary)
        num_variants: Number of variants to generate (default: 5)
        solver_model: Model for TaskSolvingAgent (default: claude-3-5-sonnet)
        explainer_model: Model for TrajectoryExplainer (default: claude-3-5-sonnet)
        
    Returns:
        Dictionary with complete butterfly analysis:
        {
            "baseline": {
                "prompt": str,
                "trace": dict,
                "output": dict
            },
            "variants": [
                {
                    "id": str,
                    "prompt": str,
                    "trace": dict,
                    "output": dict,
                    "diff": {
                        "output_diff": dict,
                        "trace_diff": dict
                    },
                    "trajectory_explanation": dict
                },
                ...
            ],
            "metadata": {
                "num_variants": int,
                "solver_model": str,
                "explainer_model": str,
                "importance_prompt": str
            }
        }
    """
    # Initialize components
    solver_model = solver_model or "claude-3-5-sonnet"
    explainer_model = explainer_model or "claude-3-5-sonnet"
    
    agent = TaskSolvingAgent(model_name=solver_model)
    explainer = TrajectoryExplainer(model_name=explainer_model)
    
    print(f"\n=== Butterfly Analysis ===")
    print(f"Baseline prompt: {base_prompt[:60]}...")
    print(f"Generating {num_variants} variants...")
    
    # Step 1: Run baseline with trace
    print("\n1. Running baseline with structured trace...")
    try:
        baseline_result = agent.run_with_trace(base_prompt)
        baseline_trace = baseline_result["trace"]
        baseline_output = baseline_result["output"]
        print(f"   ✓ Baseline complete")
        print(f"     Plan steps: {len(baseline_output.get('plan', []))}")
        print(f"     Uncertainty: {baseline_output.get('uncertainty', 0.5)}")
    except Exception as e:
        print(f"   ✗ Baseline failed: {e}")
        return {
            "error": f"Baseline execution failed: {e}",
            "baseline": None,
            "variants": [],
        }
    
    # Step 2: Generate variants
    print("\n2. Generating variants...")
    try:
        generator = VariantGenerator(
            importance_prompt=importance_prompt,
            prompt=base_prompt
        )
        variant_prompts = generator.generate_variants(num_variants=num_variants)
        print(f"   ✓ Generated {len(variant_prompts)} variants")
    except Exception as e:
        print(f"   ✗ Variant generation failed: {e}")
        return {
            "error": f"Variant generation failed: {e}",
            "baseline": {
                "prompt": base_prompt,
                "trace": baseline_trace,
                "output": baseline_output,
            },
            "variants": [],
        }
    
    # Step 3: Run each variant and analyze
    print("\n3. Running variants and computing diffs...")
    variants = []
    
    for i, variant_prompt in enumerate(variant_prompts, 1):
        variant_id = f"V{i}"
        print(f"\n   [{variant_id}] Processing...")
        print(f"   Prompt: {variant_prompt[:60]}...")
        
        try:
            # Run variant with trace
            variant_result = agent.run_with_trace(variant_prompt)
            variant_trace = variant_result["trace"]
            variant_output = variant_result["output"]
            
            print(f"   ✓ Execution complete")
            print(f"     Plan steps: {len(variant_output.get('plan', []))}")
            print(f"     Uncertainty: {variant_output.get('uncertainty', 0.5)}")
            
            # Compute diffs
            print(f"   Computing diffs...")
            output_diff = diff_outputs(baseline_output, variant_output)
            trace_diff = diff_traces(baseline_trace, variant_trace)
            
            # Check if anything changed
            has_plan_change = output_diff.get("plan_diff", {}).get("changed", False)
            has_tool_change = output_diff.get("tools_diff", {}).get("changed", False)
            has_assumption_change = output_diff.get("assumptions_diff", {}).get("changed", False)
            has_answer_change = output_diff.get("answer_diff", {}).get("final_answer_changed", False)
            has_any_change = has_plan_change or has_tool_change or has_assumption_change or has_answer_change
            
            if has_any_change:
                print(f"   ✓ Changes detected:")
                if has_plan_change:
                    plan_diff = output_diff["plan_diff"]
                    print(f"     - Plan: +{len(plan_diff.get('added', []))} -{len(plan_diff.get('removed', []))}")
                if has_tool_change:
                    tools_diff = output_diff["tools_diff"]
                    print(f"     - Tools: +{len(tools_diff.get('added', []))} -{len(tools_diff.get('removed', []))}")
                if has_assumption_change:
                    assumptions_diff = output_diff["assumptions_diff"]
                    print(f"     - Assumptions: +{len(assumptions_diff.get('added', []))} -{len(assumptions_diff.get('removed', []))}")
                if has_answer_change:
                    print(f"     - Answer changed")
            else:
                print(f"   ⚠ No significant changes detected")
            
            # Generate trajectory explanation
            print(f"   Generating trajectory explanation...")
            try:
                trajectory_explanation = explainer.explain_variant(
                    baseline={
                        "prompt": base_prompt,
                        "output": baseline_output,
                        "trace": baseline_trace,
                    },
                    variant={
                        "prompt": variant_prompt,
                        "output": variant_output,
                        "trace": variant_trace,
                        "diff": {
                            "output_diff": output_diff,
                            "trace_diff": trace_diff,
                        },
                    }
                )
                magnitude = trajectory_explanation.get("behaviour_change_magnitude", "UNKNOWN")
                print(f"   ✓ Explanation complete (magnitude: {magnitude})")
            except Exception as e:
                print(f"   ✗ Explanation failed: {e}")
                trajectory_explanation = {
                    "error": str(e),
                    "summary": "Explanation generation failed",
                    "salient_input_change": "unknown",
                    "behaviour_change_magnitude": "UNKNOWN",
                }
            
            # Package variant result
            variant_data = {
                "id": variant_id,
                "prompt": variant_prompt,
                "trace": variant_trace,
                "output": variant_output,
                "diff": {
                    "output_diff": output_diff,
                    "trace_diff": trace_diff,
                },
                "trajectory_explanation": trajectory_explanation,
            }
            
            variants.append(variant_data)
            
        except Exception as e:
            print(f"   ✗ Variant {variant_id} failed: {e}")
            # Include partial result with error
            variants.append({
                "id": variant_id,
                "prompt": variant_prompt,
                "error": str(e),
                "trace": None,
                "output": None,
                "diff": None,
                "trajectory_explanation": None,
            })
    
    # Step 4: Package complete result
    print(f"\n4. Packaging results...")
    result = {
        "baseline": {
            "prompt": base_prompt,
            "trace": baseline_trace,
            "output": baseline_output,
        },
        "variants": variants,
        "metadata": {
            "num_variants": len(variant_prompts),
            "num_successful": len([v for v in variants if v.get("output") is not None]),
            "solver_model": solver_model,
            "explainer_model": explainer_model,
            "importance_prompt": importance_prompt,
        }
    }
    
    # Add summary statistics
    result["summary"] = summarize_butterfly_analysis(result)
    
    print(f"   ✓ Analysis complete!")
    print(f"   Successful variants: {result['metadata']['num_successful']}/{result['metadata']['num_variants']}")
    
    return result


def summarize_butterfly_analysis(analysis: dict) -> dict:
    """
    Generate a high-level summary of butterfly analysis results.
    
    This provides quick insights for dashboards/overviews:
    - How many variants had significant changes
    - Distribution of change magnitudes
    - Most common types of changes
    
    Args:
        analysis: Output from run_butterfly_analysis()
        
    Returns:
        Summary dictionary with aggregate statistics
    """
    if not analysis or "variants" not in analysis:
        return {"error": "Invalid analysis data"}
    
    variants = analysis.get("variants", [])
    successful_variants = [v for v in variants if v.get("output") is not None]
    
    if not successful_variants:
        return {
            "total_variants": len(variants),
            "successful_variants": 0,
            "error": "No successful variant executions"
        }
    
    # Collect statistics
    magnitude_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "UNKNOWN": 0}
    change_types = {
        "plan_changes": 0,
        "tool_changes": 0,
        "assumption_changes": 0,
        "answer_changes": 0,
    }
    
    for variant in successful_variants:
        # Magnitude
        traj_exp = variant.get("trajectory_explanation", {})
        magnitude = traj_exp.get("behaviour_change_magnitude", "UNKNOWN")
        magnitude_counts[magnitude] = magnitude_counts.get(magnitude, 0) + 1
        
        # Change types
        diff = variant.get("diff", {})
        output_diff = diff.get("output_diff", {}) if diff else {}
        
        if output_diff.get("plan_diff", {}).get("changed", False):
            change_types["plan_changes"] += 1
        if output_diff.get("tools_diff", {}).get("changed", False):
            change_types["tool_changes"] += 1
        if output_diff.get("assumptions_diff", {}).get("changed", False):
            change_types["assumption_changes"] += 1
        if output_diff.get("answer_diff", {}).get("final_answer_changed", False):
            change_types["answer_changes"] += 1
    
    return {
        "total_variants": len(variants),
        "successful_variants": len(successful_variants),
        "magnitude_distribution": magnitude_counts,
        "change_types": change_types,
        "baseline_prompt": analysis.get("baseline", {}).get("prompt", "")[:100] + "...",
    }


# Example usage for testing
if __name__ == "__main__":
    # Example butterfly analysis
    test_prompt = "You are a fish considering whether to eat a worm on a hook."
    test_importance = "Focus on changing words related to decision-making and risk assessment."
    
    result = run_butterfly_analysis(
        base_prompt=test_prompt,
        importance_prompt=test_importance,
        num_variants=3,
    )
    
    # Print summary
    summary = summarize_butterfly_analysis(result)
    print("\n=== Summary ===")
    import json
    print(json.dumps(summary, indent=2))
