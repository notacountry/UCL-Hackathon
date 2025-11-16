from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import numpy as np
import os
from pathlib import Path
from dotenv import load_dotenv
import json

# Holistic chat wrapper (used by VariantGenerator and Orchestrator)
import core.react_agent.holistic_ai_bedrock as holistic_ai_bedrock
from langchain_core.messages import SystemMessage, HumanMessage

class ExplainerEmbeddings:
    """Compute raw embeddings for prompts and LLM responses using a local encoder.

    This class uses `sentence-transformers` locally (no provider calls). It returns
    plain Python lists of floats for each embedding so they are easy to serialize.

    Example:
        ee = ExplainerEmbeddings()
        out = ee.encode_prompts_and_responses(prompts, responses)
        # out["prompt_embeddings"][0] -> list[float]
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(self.model_name)

    def encode_texts(self, texts: List[str]) -> List[List[float]]:
        """Encode a list of strings and return list of embedding vectors.

        Args:
            texts: List of strings to encode.

        Returns:
            A list of embedding vectors (plain Python lists of floats).
        """
        if not texts:
            return []

        embs = self._model.encode(texts, show_progress_bar=False)

        # Convert embeddings to Python lists (handles numpy arrays)
        out: List[List[float]] = []
        for e in embs:
            try:
                out.append(e.tolist())
            except Exception:
                # Fallback if e is already a list-like
                out.append(list(e))
        return out

    def encode_prompts_and_responses(
        self, prompts: List[str], responses: List[str]
    ) -> Dict[str, Any]:
        """Encode both prompts and responses and return raw embeddings.

        Args:
            prompts: List of prompt strings.
            responses: List of LLM response strings.
            batch_size: Batch size for encoder.

        Returns:
            Dict with keys `prompt_embeddings` and `response_embeddings`, each a
            list of vectors. Also includes counts for convenience.
        """
        prompt_embeddings = self.encode_texts(prompts)
        response_embeddings = self.encode_texts(responses)

        return {
            "prompt_count": len(prompts),
            "response_count": len(responses),
            "prompt_embeddings": prompt_embeddings,
            "response_embeddings": response_embeddings,
        }

    def _cosine_sim(self, a: List[float], b: List[float]) -> float:
        """Safe cosine similarity between two vectors."""
        va = np.array(a, dtype=float)
        vb = np.array(b, dtype=float)
        na = np.linalg.norm(va)
        nb = np.linalg.norm(vb)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def pairwise_cosine_matrix(self, embeddings: List[List[float]]) -> List[List[float]]:
        """Compute dense pairwise cosine similarity matrix for a list of embeddings."""
        if not embeddings:
            return []
        mat = np.vstack([np.array(v, dtype=float) for v in embeddings])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat_norm = mat / norms
        sim = mat_norm @ mat_norm.T
        return sim.tolist()

    def prompt_pairwise_similarity(self, prompts: List[str]) -> List[List[float]]:
        """Return pairwise cosine similarity matrix for the prompt embeddings."""
        pe = self.encode_texts(prompts)
        return self.pairwise_cosine_matrix(pe)

    def response_pairwise_similarity(self, responses: List[str]) -> List[List[float]]:
        """Return pairwise cosine similarity matrix for the response embeddings."""
        re = self.encode_texts(responses)
        return self.pairwise_cosine_matrix(re)

    def prompt_response_pair_similarities(self, prompts: List[str], responses: List[str]) -> List[float]:
        """Return cosine similarity between each prompt and its paired response (per-index)."""
        n = min(len(prompts), len(responses))
        if n == 0:
            return []
        pe = self.encode_texts(prompts[:n])
        re = self.encode_texts(responses[:n])
        scores: List[float] = []
        for i in range(n):
            scores.append(self._cosine_sim(pe[i], re[i]))
        return scores

    def pairwise_prompt_response_embeddings_similarity(self, prompts: List[str], responses: List[str]) -> List[List[float]]:
        """Compute pairwise cosine similarity among concatenated prompt||response embeddings.

        Creates concatenated vectors [P||R] for each pair and returns their pairwise
        cosine similarity matrix. Useful to compare similarity between prompt-response
        pairs as whole units.
        """
        n = min(len(prompts), len(responses))
        if n == 0:
            return []
        pe = self.encode_texts(prompts[:n])
        re = self.encode_texts(responses[:n])
        concat = [list(np.concatenate([np.array(pe[i], dtype=float), np.array(re[i], dtype=float)])) for i in range(n)]
        return self.pairwise_cosine_matrix(concat)

    def fit_prompt_response_similarity_regression(self, prompts: List[str], responses: List[str], verbose: bool = True) -> Dict[str, Any]:
        """Fit a linear relationship between prompt-prompt similarity and response-response similarity.

        Procedure:
        - Compute pairwise cosine similarity matrices for prompts (S_p) and responses (S_r).
        - Extract upper-triangular entries (i<j) as vectors x (prompt similarities) and y (response similarities).
        - Fit y = slope * x + intercept using least-squares (np.polyfit).
        - Return regression parameters and basic diagnostics (R, R^2, RMSE, n).

        Returns:
            dict with keys: slope, intercept, r, r2, rmse, n_pairs, x_mean, y_mean
        """
        # Compute pairwise matrices
        pe = self.encode_texts(prompts)
        re = self.encode_texts(responses)
        Sp = np.array(self.pairwise_cosine_matrix(pe))
        Sr = np.array(self.pairwise_cosine_matrix(re))

        if Sp.size == 0 or Sr.size == 0:
            return {"error": "empty inputs"}

        if Sp.shape != Sr.shape:
            # If lengths differ, align to min length
            n = min(Sp.shape[0], Sr.shape[0])
            Sp = Sp[:n, :n]
            Sr = Sr[:n, :n]

        # extract upper triangular (i<j)
        idx = np.triu_indices(Sp.shape[0], k=1)
        x = Sp[idx]
        y = Sr[idx]

        n_pairs = x.shape[0]
        if n_pairs < 2:
            return {"error": "not enough pairs to fit regression", "n_pairs": int(n_pairs)}

        # Fit linear model y = a*x + b
        a, b = np.polyfit(x, y, 1)
        y_pred = a * x + b

        # Pearson correlation
        r = float(np.corrcoef(x, y)[0, 1])
        r2 = r * r
        rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))

        # Prepare per-pair diagnostics
        pairs = []
        # idx contains two arrays (i_idx, j_idx)
        i_idx, j_idx = idx
        residuals = (y - y_pred).tolist()
        for k in range(len(x)):
            pairs.append({
                "i": int(i_idx[k]),
                "j": int(j_idx[k]),
                "prompt_similarity": float(x[k]),
                "response_similarity": float(y[k]),
                "predicted_response_similarity": float(y_pred[k]),
                "residual": float(residuals[k]),
            })

        # Per-index prompt<->response similarity (paired P vs R for same index)
        per_index_pr = self.prompt_response_pair_similarities(prompts, responses)

        if verbose:
            print("\nPairwise similarities and residuals (i < j):")
            for p in pairs:
                print(f"pair ({p['i']},{p['j']}): prompt_sim={p['prompt_similarity']:.6f}, response_sim={p['response_similarity']:.6f}, pred={p['predicted_response_similarity']:.6f}, residual={p['residual']:.6f}")
            print("\nPer-index prompt<->response similarities:")
            for idx_p, val in enumerate(per_index_pr):
                print(f"index {idx_p}: prompt_response_sim={val:.6f}")

        return {
            "slope": float(a),
            "intercept": float(b),
            "r": r,
            "r2": r2,
            "rmse": rmse,
            "n_pairs": int(n_pairs),
            "x_mean": float(np.mean(x)),
            "y_mean": float(np.mean(y)),
            "pairs": pairs,
            "per_index_prompt_response_similarity": per_index_pr,
        }

    def identify_outlier_pairs(
        self,
        prompts: List[str],
        responses: List[str],
        method: str = "residual",
        z_threshold: float = 2.0,
        top_k: Optional[int] = None,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Identify outlier pairwise entries (i,j) based on regression residuals.

        By default this uses the residuals from the linear regression fitted by
        `fit_prompt_response_similarity_regression` and flags pairs whose
        standardized residual (z-score) exceeds `z_threshold`.

        Args:
            prompts: list of prompt strings.
            responses: list of response strings.
            method: currently only supports 'residual'. Reserved for future methods.
            z_threshold: z-score threshold to declare an outlier (default 2.0).
            top_k: if provided, return only the top_k most extreme pairs by |z|.
            verbose: print diagnostic lines when True.

        Returns:
            Dict with keys: 'outliers' (list of pair dicts), 'per_index_outliers'
            (list of index dicts), 'n_pairs_total', 'n_outliers', 'std_residual',
            'threshold'.
        """
        # Use the regression helper to compute pairs and residuals
        reg = self.fit_prompt_response_similarity_regression(prompts, responses, verbose=False)
        if not isinstance(reg, dict) or "pairs" not in reg:
            return {"error": "could not compute regression/pairs", "regression_result": reg}

        pairs = reg.get("pairs", [])
        n_pairs = len(pairs)
        if n_pairs == 0:
            return {"outliers": [], "per_index_outliers": [], "n_pairs_total": 0, "n_outliers": 0}

        # collect residuals and compute z-scores
        residuals = np.array([float(p["residual"]) for p in pairs], dtype=float)
        std = float(np.std(residuals))
        if std == 0.0:
            std = 1e-8
        z_scores = (residuals / std).tolist()

        # attach z to pairs
        for k, z in enumerate(z_scores):
            pairs[k]["z_score"] = float(z)

        # Select outliers by |z| >= threshold
        out_candidates = [p for p in pairs if abs(p.get("z_score", 0.0)) >= float(z_threshold)]

        # Optionally return only top_k by absolute z-score
        if top_k is not None and top_k > 0:
            out_candidates = sorted(out_candidates, key=lambda x: abs(x.get("z_score", 0.0)), reverse=True)[:top_k]

        # Per-index prompt<->response similarity outliers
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
                if abs(float(zval)) >= float(z_threshold):
                    per_index_outliers.append({
                        "index": int(idx_i),
                        "prompt_response_similarity": float(arr[idx_i]),
                        "z_score": float(zval),
                    })

        result = {
            "outliers": out_candidates,
            "per_index_outliers": per_index_outliers,
            "n_pairs_total": n_pairs,
            "n_outliers": len(out_candidates),
            "std_residual": std,
            "threshold": float(z_threshold),
        }

        if verbose:
            print(f"Identified {result['n_outliers']} outlier pairs (threshold={z_threshold}, n_pairs={n_pairs}).")
            for o in result["outliers"]:
                print(f"pair ({o['i']},{o['j']}): residual={o['residual']:.6f}, z={o['z_score']:.3f}")
            if result["per_index_outliers"]:
                print("Per-index prompt-response outliers:")
                for pi in result["per_index_outliers"]:
                    print(f"index {pi['index']}: sim={pi['prompt_response_similarity']:.6f}, z={pi['z_score']:.3f}")

        return result


def explain() -> str:
    # Load .env from repo root if present (same behaviour as VariantGenerator/Orchestrator)
    repo_root = Path(__file__).resolve().parents[1]
    env_file = repo_root / ".env"
    if env_file.exists():
        load_dotenv(str(env_file))

    # prefer explicit model_name, then env, then sensible default
    model_name = os.getenv("HOLISTIC_AI_MODEL") or "claude-3-5-sonnet"

    # Attempt to load prompts/responses and regression/outliers JSON files from disk
    prompts_file = repo_root / "butterfly_effect" / "json_dump" / "prompts_and_responses.json"
    reg_file = repo_root / "butterfly_effect" / "json_dump" / "similarity_regression.json"

    prompts_and_responses: Any = None
    regression: Any = None
    outliers: Any = None

    if prompts_file.exists():
        try:
            with open(prompts_file, "r", encoding="utf-8") as fh:
                prompts_and_responses = json.load(fh)
        except Exception:
            prompts_and_responses = None

    if reg_file.exists():
        try:
            with open(reg_file, "r", encoding="utf-8") as fh:
                regression = json.load(fh)
                # If regression already contains 'pairs' and possibly outliers, use it
                outliers = regression.get("outliers") if isinstance(regression, dict) else None
        except Exception:
            regression = None

    # If regression/outliers not present but prompts exist, compute them locally
    if prompts_and_responses is not None and regression is None:
        try:
            ee = ExplainerEmbeddings()
            prompts = [r.get("prompt", "") for r in prompts_and_responses]
            responses = [r.get("response", "") for r in prompts_and_responses]
            regression = ee.fit_prompt_response_similarity_regression(prompts, responses, verbose=False)
            outliers = ee.identify_outlier_pairs(prompts, responses, z_threshold=2.0, verbose=False)
        except Exception:
            regression = None
            outliers = None

    # Build the instructive prompt for the AI
    prompt_parts: List[str] = []
    prompt_parts.append("You are an analyst. Examine the prompts/responses and identified outliers below and explain why outliers occurred. Be concise and specific.")

    prompt_parts.append("\nSECTION A: Prompts and Responses JSON:\n")
    if prompts_and_responses is not None:
        prompt_parts.append(json.dumps(prompts_and_responses, indent=2, ensure_ascii=False))
    else:
        prompt_parts.append("<NO prompts_and_responses.json file found in butterfly_effect/json_dump>")

    prompt_parts.append("\nSECTION B: Detected Outliers:\n")
    if outliers is not None:
        try:
            prompt_parts.append(json.dumps(outliers, indent=2, ensure_ascii=False))
        except Exception:
            prompt_parts.append(str(outliers))
    else:
        prompt_parts.append("<NO regression or outliers data available>")

    prompt_parts.append("\nSECTION C: Regression Diagnostics:\n")
    if regression is not None:
        try:
            prompt_parts.append(json.dumps(regression, indent=2, ensure_ascii=False))
        except Exception:
            prompt_parts.append(str(regression))
    else:
        prompt_parts.append("<NO regression or outliers data available>")

    # Instructions for the AI to follow
    prompt_parts.append(
        '''
TASK INSTRUCTIONS:
1) For each outlier pair (i,j), propose plausible reasons why the response similarity deviates from the prompt similarity.
2) For each outlier pair, compute the exact textual differences between Prompt i and Prompt j (show the minimal word/phrase substitutions).
3) Highlight any general prompt alteration categories that were NOT tried by the variant generator but could help diagnose the effect (e.g., tense, perspective, domain-specific terms, numeric ranges, negation, formality).
4) For each outlier pair, propose 2-3 specific prompt edits to apply (concrete replacement strings) that would help determine if the outlier is reproducible or a fluke.
5) Return a JSON object with keys: "outlier_explanations" (list per pair with fields i,j,reason,diff,suggested_edits), "explorations" (list), and "confidence" (short note on uncertainty).
'''
    )

    full_prompt = "\n".join(prompt_parts)

    llm = holistic_ai_bedrock.get_chat_model(model_name)

    messages = [
        {"role": "system", "content": "You are an expert data analyst and prompt engineer. Provide structured JSON output as requested."},
        {"role": "user", "content": full_prompt},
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
        return str(content)
    except Exception as e:
        raise RuntimeError(f"Failed to extract generation content: {e}")

