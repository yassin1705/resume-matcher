"""Encodage normalisé par lot, préfixes par rôle et cache LRU par instance."""
from collections import OrderedDict

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: str | None = None
    batch_size: int = 32
    cache_size: int = 8192
    query_prefix: str | None = None
    passage_prefix: str | None = None


class EmbeddingService:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.model = None
        self.cache = OrderedDict()

    def _encode_missing(self, keys, prefix):
        """Découper les longs textes en fenêtres de tokens, puis normaliser leur moyenne."""
        tokenizer = self.model.tokenizer
        limit = self.model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
        budget = limit - len(tokenizer.encode(prefix, add_special_tokens=False))
        if budget < 1:
            raise ValueError("Le préfixe dépasse la fenêtre du modèle")
        chunks, slices = [], []
        tokenized = tokenizer([k[len(prefix):] for k in keys], add_special_tokens=False, truncation=False,
                              verbose=False)["input_ids"]
        for key, ids in zip(keys, tokenized, strict=True):
            start = len(chunks)
            if len(ids) <= budget:
                chunks.append(key)
                weights = [max(1, len(ids))]
            else:
                windows = [ids[i:i + budget] for i in range(0, len(ids), budget)]
                chunks.extend(prefix + t for t in tokenizer.batch_decode(windows, skip_special_tokens=True))
                weights = [len(window) for window in windows]
            slices.append((start, len(chunks), weights))
        embeddings = self.model.encode(chunks, batch_size=self.config.batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False, prompt="")
        for start, end, weights in slices:
            if end == start + 1:
                yield embeddings[start]
            else:
                mean = np.average(embeddings[start:end], axis=0, weights=weights)
                yield (mean / max(np.linalg.norm(mean), 1e-12)).astype(np.float32)

    def encode(self, texts: list[str], role="query") -> np.ndarray:
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            try:
                self.model = SentenceTransformer(self.config.model, device=self.config.device)
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(f"Chargement impossible du modèle {self.config.model!r} "
                                   f"(device={self.config.device or 'auto'}). Vérifier le cache, "
                                   "la connexion initiale et le périphérique configuré.") from exc
        prefix = self.config.query_prefix if role == "query" else self.config.passage_prefix
        if prefix is None:
            prefix = role + ": " if "e5" in self.config.model.lower() else ""
        keys = [prefix + t.strip() if t and t.strip() else "" for t in texts]
        vectors = {k: self.cache[k] for k in dict.fromkeys(keys) if k in self.cache}
        for key in vectors:
            self.cache.move_to_end(key)
        missing = [k for k in dict.fromkeys(keys) if k and k not in vectors]
        if missing:
            encoded = self._encode_missing(missing, prefix)
            for key, vector in zip(missing, encoded, strict=True):
                self.cache[key] = vectors[key] = vector
            while len(self.cache) > self.config.cache_size:
                self.cache.popitem(last=False)
        dim = self.model.get_embedding_dimension()
        zero = np.zeros(dim, dtype=np.float32)
        return np.stack([vectors.get(k, zero) for k in keys]) if keys else np.empty((0, dim), dtype=np.float32)

    def similarity_matrix(self, texts_a, texts_b):
        return np.clip(self.encode(texts_a, "query") @ self.encode(texts_b, "passage").T, -1, 1)

    def similarity(self, text_a, text_b) -> float:
        return float(self.similarity_matrix([text_a], [text_b])[0, 0])
