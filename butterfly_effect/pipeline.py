import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Now import with full package path
from butterfly_effect.variant_generator import VariantGenerator
# REMOVE THIS LINE - it's causing the error:
# from variant_generator import VariantGenerator
from butterfly_effect.orchestrator import Orchestrator
from butterfly_effect.task_solving import TaskSolvingAgent
from sentence_transformers import SentenceTransformer
import json
from datetime import datetime

from butterfly_effect.explainer_embeddings import ExplainerEmbeddings, explain
import numpy as np
from butterfly_effect.summariser import summarise_file
from butterfly_effect.butterfly_analysis import run_butterfly_analysis

def pipeline(prompt, importance, iterations: int = 5):
    """Run the pipeline repeatedly for `iterations` rounds.

    After each round the Orchestrator output (`importance`) is fed into the
    next VariantGenerator as its `importance_prompt`.
    """
    current_prompt = prompt
    current_importance = importance
    fixed_reg = None
    
    # Initialize for final status update (defined here to avoid linter warnings)
    status_path = ROOT / "butterfly_effect" / "json_dump" / "ui_status.json"
    status_obj = {"status": "running", "current_iteration": 0, "total_iterations": iterations}

    for iteration in range(1, iterations + 1):
        print(f"\n=== Pipeline iteration {iteration}/{iterations} ===")
        # write UI status so external UI can track progress
        try:
            status_path = ROOT / "butterfly_effect" / "json_dump" / "ui_status.json"
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_obj = {
                "status": "running",
                "current_iteration": iteration,
                "total_iterations": iterations,
            }
            with open(status_path, "w", encoding="utf-8") as sf:
                json.dump(status_obj, sf, indent=2, ensure_ascii=False)
        except Exception:
            pass

        vg = VariantGenerator(importance_prompt=current_importance, prompt=current_prompt)
        try:
            variants = vg.generate_variants(num_variants=10)
        except Exception as e:
            print(f"Variant generation failed: {e}")
            return

        responses = []
        for i, v in enumerate(variants, 1):
            agent = TaskSolvingAgent(model_name="claude-3-5-sonnet")
            try:
                out = agent.run(v)
            except Exception as e:
                print(f"TaskSolvingAgent failed for variant {i}: {e}")
                out = f"[ERROR] {e}"
            responses.append(out)
            
        # Write prompts and responses to a text file
        out_path = ROOT / "butterfly_effect" / "json_dump" / "prompts_and_responses.json"
        # Ensure the json_dump directory exists
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        try:
            records = []
            for i, (p, r) in enumerate(zip(variants, responses), start=1):
                records.append({"index": int(i), "prompt": p.strip(), "response": r.strip()})
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(records, fh, indent=2, ensure_ascii=False)
            print(f"Prompts and responses written to: {out_path}")
            # update UI status with latest variants
            try:
                status_obj.update({"latest_prompts_path": str(out_path), "latest_prompt_count": len(records)})
                with open(status_path, "w", encoding="utf-8") as sf:
                    json.dump(status_obj, sf, indent=2, ensure_ascii=False)
            except Exception:
                pass
        except Exception as e:
            print(f"Failed to write prompts/responses file: {e}")

        # Run similarity analyses using ExplainerEmbeddings
        ee = ExplainerEmbeddings()

        # 1) Per-index prompt vs response cosine similarities
        per_pair_scores = ee.prompt_response_pair_similarities(variants, responses)
        print("\nPer-pair prompt<->response cosine similarities:")
        for i, s in enumerate(per_pair_scores, 1):
            print(f"{i}. {s:.6f}")

        # 2) Fit linear regression between prompt-prompt and response-response similarities
        # Fit only once (first iteration) and reuse slope/intercept for future predictions
        if iteration == 1:
            reg = ee.fit_prompt_response_similarity_regression(variants, responses, verbose=True)
            fixed_reg = reg if isinstance(reg, dict) and "slope" in reg and "intercept" in reg else None
            print("\nPrompt-Response similarity regression result:")
            try:
                print(json.dumps(reg, indent=2))
            except Exception:
                print(reg)
            # Save the base regression fit for reference
            try:
                reg_path = ROOT / "butterfly_effect" / "json_dump" / "similarity_regression.json"
                with open(reg_path, "w", encoding="utf-8") as fh:
                    json.dump(reg, fh, indent=2)
                print(f"Base regression written to: {reg_path}")
            except Exception as e:
                print(f"Failed to write base regression: {e}")
        else:
            # Reuse fixed_reg to compute predicted response similarities and residuals
            if not isinstance(fixed_reg, dict):
                print("No fixed regression available from first iteration; skipping regression-based diagnostics.")
                reg = None
            else:
                slope = float(fixed_reg.get("slope", 0.0))
                intercept = float(fixed_reg.get("intercept", 0.0))
                # compute pairwise matrices
                pe = ee.encode_texts(variants)
                re = ee.encode_texts(responses)
                Sp = np.array(ee.pairwise_cosine_matrix(pe))
                Sr = np.array(ee.pairwise_cosine_matrix(re))
                if Sp.size == 0 or Sr.size == 0:
                    reg = {"error": "empty inputs for diagnostics"}
                else:
                    if Sp.shape != Sr.shape:
                        n = min(Sp.shape[0], Sr.shape[0])
                        Sp = Sp[:n, :n]
                        Sr = Sr[:n, :n]
                    idx = np.triu_indices(Sp.shape[0], k=1)
                    x = Sp[idx]
                    y = Sr[idx]
                    y_pred = slope * x + intercept
                    residuals = (y - y_pred).tolist()
                    pairs = []
                    i_idx, j_idx = idx
                    for k in range(len(x)):
                        pairs.append({
                            "i": int(i_idx[k]),
                            "j": int(j_idx[k]),
                            "prompt_similarity": float(x[k]),
                            "response_similarity": float(y[k]),
                            "predicted_response_similarity": float(y_pred[k]),
                            "residual": float(residuals[k]),
                        })
                    per_index_pr = ee.prompt_response_pair_similarities(variants, responses)
                    reg = {
                        "slope": slope,
                        "intercept": intercept,
                        "n_pairs": len(pairs),
                        "pairs": pairs,
                        "per_index_prompt_response_similarity": per_index_pr,
                    }
                # Save per-iteration regression diagnostics
                try:
                    iter_path = ROOT / "butterfly_effect" / "json_dump" / f"similarity_regression_iter_{iteration}.json"
                    with open(iter_path, "w", encoding="utf-8") as fh:
                        json.dump(reg, fh, indent=2)
                    print(f"Iteration regression diagnostics written to: {iter_path}")
                except Exception as e:
                    print(f"Failed to write iteration regression diagnostics: {e}")

        # Identify outlier pairs using the regression residuals (using the fixed
        # regression fit after the first iteration). This avoids re-fitting the
        # regression on each iteration.
        outliers_res = {"outliers": [], "per_index_outliers": []}
        try:
            if isinstance(reg, dict) and "pairs" in reg:
                pairs = reg.get("pairs", [])
                if pairs:
                    residuals = np.array([float(p.get("residual", 0.0)) for p in pairs], dtype=float)
                    std = float(np.std(residuals))
                    if std == 0.0:
                        std = 1e-8
                    z_scores = (residuals / std).tolist()
                    for k, z in enumerate(z_scores):
                        pairs[k]["z_score"] = float(z)

                    out_candidates = [p for p in pairs if abs(p.get("z_score", 0.0)) >= 2.0]
                    outliers_res["outliers"] = out_candidates

                # Per-index prompt<->response outliers
                per_index = reg.get("per_index_prompt_response_similarity", [])
                per_index_outliers = []
                if per_index:
                    arr = np.array(per_index, dtype=float)
                    mean = float(np.mean(arr))
                    s = float(np.std(arr))
                    if s == 0.0:
                        s = 1e-8
                    z_idx = ((arr - mean) / s)
                    for idx_i, zval in enumerate(z_idx):
                        if abs(float(zval)) >= 2.0:
                            per_index_outliers.append({
                                "index": int(idx_i),
                                "prompt_response_similarity": float(arr[idx_i]),
                                "z_score": float(zval),
                            })
                outliers_res["per_index_outliers"] = per_index_outliers

            print("\nOutlier pairs (by residual z-score):")
            try:
                print(json.dumps(outliers_res.get("outliers", []), indent=2, ensure_ascii=False))
            except Exception:
                print(outliers_res.get("outliers", []))
        except Exception as e:
            print(f"Failed to compute outliers: {e}")

        # Save regression diagnostics to file for later inspection (overwrite each iteration)
        try:
            reg_path = ROOT / "butterfly_effect" / "json_dump" / "similarity_regression.json"
            with open(reg_path, "w", encoding="utf-8") as fh:
                json.dump(reg, fh, indent=2, ensure_ascii=False)
            print(f"Regression diagnostics written to: {reg_path}")
        except Exception as e:
            print(f"Failed to write regression diagnostics: {e}")

        # Run the explain() helper to produce an analyst-style explanation
        explain_history_path = ROOT / "butterfly_effect" / "json_dump" / "explain_history.json"
        try:
            explanation = explain()
            # Try to parse the explanation if the helper returned a JSON string
            parsed_explanation = None
            if isinstance(explanation, str):
                try:
                    parsed_explanation = json.loads(explanation)
                except Exception:
                    parsed_explanation = None
            elif isinstance(explanation, (dict, list)):
                parsed_explanation = explanation

            # Persist explain output as structured JSON history. Normalize older
            # entries where `explanation` may be a JSON-encoded string.
            ts = datetime.utcnow().isoformat() + "Z"
            entry = {"timestamp": ts, "explanation": (parsed_explanation if parsed_explanation is not None else explanation)}
            try:
                history = []
                if explain_history_path.exists():
                    with open(explain_history_path, "r", encoding="utf-8") as fh:
                        try:
                            history = json.load(fh)
                            if not isinstance(history, list):
                                history = []
                        except Exception:
                            history = []
                # Normalize existing entries: if their `explanation` is a JSON string,
                # attempt to parse it so the history becomes structured.
                normalized = []
                for h in history:
                    expl = h.get("explanation") if isinstance(h, dict) else None
                    if isinstance(expl, str):
                        try:
                            h["explanation"] = json.loads(expl)
                        except Exception:
                            # leave as-is if not parseable
                            pass
                    normalized.append(h)
                normalized.append(entry)
                with open(explain_history_path, "w", encoding="utf-8") as fh:
                    json.dump(normalized, fh, indent=2, ensure_ascii=False)
                print(f"Appended explain entry to: {explain_history_path} (ts={ts})")
            except Exception as e:
                print(f"Failed to write explain history: {e}")
        except Exception as e:
            print(f"Failed to run explain(): {e}")
            explanation = ""
            parsed_explanation = None

        # Feed the explainer's output into the Orchestrator to produce a config
        try:
            orchestrator = Orchestrator()
            # Build a wrapper indicating that older entries in the explain output
            # file should be treated as low-importance background context.
            wrapper = {
                "latest_explanation": (parsed_explanation if parsed_explanation is not None else explanation),
                "explain_history_file": str(explain_history_path),
                "history_importance": "low",
                "note": "Treat earlier timestamped entries in the json_dump/explain_history.json as low-importance background; focus on the latest_explanation for concrete actions but consider historical directionality."
            }
            cfg = orchestrator.orchestrate(explainer_output=json.dumps(wrapper))
            print("Orchestrator configuration:")
            try:
                print(json.dumps(cfg, indent=2))
            except Exception:
                print(cfg)
            # Save orchestrator output
            orch_path = ROOT / "butterfly_effect" / "json_dump" / "orchestrator_config.json"
            try:
                with open(orch_path, "w", encoding="utf-8") as fh:
                    json.dump(cfg, fh, indent=2, ensure_ascii=False)
                print(f"Orchestrator configuration written to: {orch_path}")
            except Exception as e:
                print(f"Failed to write orchestrator config: {e}")

            # Feed orchestrator's importance into next iteration
            next_importance = cfg.get("importance") if isinstance(cfg, dict) else None
            if next_importance:
                current_importance = next_importance
            # Optionally, update the base prompt if orchestrator suggests edits list
            suggested = cfg.get("suggested_edits") if isinstance(cfg, dict) else None
            if suggested and isinstance(suggested, list) and len(suggested) > 0:
                # use the first suggested edit as the next base prompt (concise heuristic)
                current_prompt = suggested[0]
        except Exception as e:
            print(f"Orchestrator failed: {e}")

        # Run butterfly analysis for this iteration (glass-box transparency)
        try:
            print(f"\nRunning butterfly analysis for iteration {iteration}...")
            butterfly_result = run_butterfly_analysis(
                base_prompt=current_prompt,
                importance_prompt=current_importance,
                num_variants=3,  # Keep it small per iteration
                solver_model="claude-3-5-sonnet",
            )
            # Save butterfly analysis for this iteration
            butterfly_path = ROOT / "butterfly_effect" / "json_dump" / f"butterfly_analysis_iter_{iteration}.json"
            try:
                with open(butterfly_path, "w", encoding="utf-8") as fh:
                    json.dump(butterfly_result, fh, indent=2, ensure_ascii=False)
                print(f"Butterfly analysis written to: {butterfly_path}")
                
                # Update explain_history entry to reference butterfly analysis
                try:
                    if explain_history_path.exists():
                        with open(explain_history_path, "r", encoding="utf-8") as fh:
                            history = json.load(fh)
                        if history and isinstance(history, list) and len(history) > 0:
                            # Add butterfly reference to the most recent entry (this iteration)
                            history[-1]["butterfly_analysis_file"] = str(butterfly_path)
                            with open(explain_history_path, "w", encoding="utf-8") as fh:
                                json.dump(history, fh, indent=2, ensure_ascii=False)
                except Exception as e:
                    print(f"Failed to update explain_history with butterfly reference: {e}")
            except Exception as e:
                print(f"Failed to write butterfly analysis: {e}")
        except Exception as e:
            print(f"Butterfly analysis failed for iteration {iteration}: {e}")

    # After all iterations, run the summariser to produce a research-method and robustness summary
    try:
        try:
            summary = summarise_file()
        except Exception:
            # fallback: instantiate Summariser and call method
            from butterfly_effect.summariser import Summariser
            summary = Summariser().summarize_history()

        # write summary to both .txt and .json (for UI compatibility)
        summary_txt_path = ROOT / "butterfly_effect" / "json_dump" / "summariser_summary.txt"
        summary_json_path = ROOT / "butterfly_effect" / "json_dump" / "summariser_summary.json"
        try:
            summary_txt_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        try:
            # Write .txt file (existing behavior)
            with open(summary_txt_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False)
            print(f"Summariser output written to: {summary_txt_path}")
            
            # Write .json file (new for UI)
            with open(summary_json_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False)
            print(f"Summariser output written to: {summary_json_path}")
            
            # final UI status
            try:
                status_obj.update({"status": "done", "summariser_summary_path": str(summary_json_path)})
                with open(status_path, "w", encoding="utf-8") as sf:
                    json.dump(status_obj, sf, indent=2, ensure_ascii=False)
            except Exception:
                pass
        except Exception as e:
            print(f"Failed to write summariser output: {e}")
    except Exception as e:
        print(f"Summariser failed: {e}")
