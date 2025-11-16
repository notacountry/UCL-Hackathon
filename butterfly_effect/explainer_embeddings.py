from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import numpy as np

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

