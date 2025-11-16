import sys
import pathlib

# ensure repo root is on sys.path so `import core` works (mirrors main.py)
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from variant_generator import VariantGenerator
from butterfly_effect.orchestrator import Orchestrator
from butterfly_effect.task_solving import TaskSolvingAgent
from sentence_transformers import SentenceTransformer
import json
from datetime import datetime
from pathlib import Path

# make a repo-root `ROOT` similar to other scripts
ROOT = Path(__file__).resolve().parent.parent

from butterfly_effect.explainer_embeddings import ExplainerEmbeddings, explain

def pipeline(prompt, importance, iterations: int = 5):
    """Run the pipeline repeatedly for `iterations` rounds.

    After each round the Orchestrator output (`importance`) is fed into the
    next VariantGenerator as its `importance_prompt`.
    """
    current_prompt = prompt
    current_importance = importance

    for iteration in range(1, iterations + 1):
        print(f"\n=== Pipeline iteration {iteration}/{iterations} ===")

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
        out_path = ROOT / "butterfly_effect" / "prompts_and_responses.json"
        try:
            records = []
            for i, (p, r) in enumerate(zip(variants, responses), start=1):
                records.append({"index": int(i), "prompt": p.strip(), "response": r.strip()})
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(records, fh, indent=2, ensure_ascii=False)
            print(f"Prompts and responses written to: {out_path}")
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
        reg = ee.fit_prompt_response_similarity_regression(variants, responses, verbose=True)
        print("\nPrompt-Response similarity regression result:")
        try:
            print(json.dumps(reg, indent=2))
        except Exception:
            print(reg)

        # Identify outlier pairs using residual-based detection and print them
        try:
            outliers_res = ee.identify_outlier_pairs(variants, responses, z_threshold=2.0, verbose=False)
            print("\nOutlier pairs (by residual z-score):")
            try:
                print(json.dumps(outliers_res.get("outliers", []), indent=2))
            except Exception:
                print(outliers_res.get("outliers", []))
        except Exception as e:
            print(f"Failed to compute outliers: {e}")

        # Save regression diagnostics to file for later inspection (overwrite each iteration)
        try:
            reg_path = ROOT / "butterfly_effect" / "similarity_regression.json"
            with open(reg_path, "w", encoding="utf-8") as fh:
                json.dump(reg, fh, indent=2)
            print(f"Regression diagnostics written to: {reg_path}")
        except Exception as e:
            print(f"Failed to write regression diagnostics: {e}")

        # Run the explain() helper to produce an analyst-style explanation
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
            explain_history_path = ROOT / "butterfly_effect" / "explain_history.json"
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
            explain_history_path = ROOT / "butterfly_effect" / "explain_history.json"
            wrapper = {
                "latest_explanation": (parsed_explanation if parsed_explanation is not None else explanation),
                "explain_history_file": str(explain_history_path),
                "history_importance": "low",
                "note": "Treat earlier timestamped entries in the explain_history.json as low-importance background; focus on the latest_explanation for concrete actions but consider historical directionality."
            }
            cfg = orchestrator.orchestrate(explainer_output=json.dumps(wrapper))
            print("Orchestrator configuration:")
            try:
                print(json.dumps(cfg, indent=2))
            except Exception:
                print(cfg)
            # Save orchestrator output
            orch_path = ROOT / "butterfly_effect" / "orchestrator_config.json"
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
