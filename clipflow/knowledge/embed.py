"""Text → vector, on this machine. The model gateway has no embedding model, so the knowledge base
runs multilingual-e5-large (Microsoft, MIT licence, 1024 dims) on the local GPU.

e5 wants a role prefix: "passage: " for what is stored, "query: " for what is searched with. Vectors
are normalized, so cosine distance (pgvector `<=>`) is the right measure.

The model loads on first use (5-20 s, 1.1 GB of GPU memory in fp16; much longer while the GPU is
busy transcribing) and stays loaded for the life of the process. Workers load it when they start
(`warm`), so the first clip doesn't wait for it.
"""
import hashlib
import math
import os
import threading
from typing import Literal, Protocol

Kind = Literal["passage", "query"]
DIMS = 1024
E5_MODEL = "intfloat/multilingual-e5-large"


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], kind: Kind) -> list[list[float]]: ...


class E5Embedder:
    name = E5_MODEL

    def __init__(self, device: str | None = None, batch: int = 64):
        self.device, self.batch = device, batch
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
                model_source = os.environ.get("CLIPFLOW_E5_MODEL_DIR") or E5_MODEL
                try:  # from the local copy, without asking Hugging Face for updates (5 s, not 10-60 s)
                    model = SentenceTransformer(model_source, device=device, local_files_only=True)
                except OSError:  # not downloaded yet
                    if model_source != E5_MODEL:
                        raise
                    model = SentenceTransformer(model_source, device=device)
                if device == "cuda":
                    model = model.half()
                self._model = model
        return self._model

    def warm(self) -> None:
        self._load()

    def embed(self, texts: list[str], kind: Kind) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode([f"{kind}: {t}" for t in texts], batch_size=self.batch, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
        return [v.astype("float32").tolist() for v in vectors]


class HashEmbedder:
    """For tests: character bigrams hashed into 1024 dims. Texts that share wording come out close,
    which is enough to test the plumbing; it knows nothing about meaning."""

    name = "hash-bigrams"

    def embed(self, texts: list[str], kind: Kind) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * DIMS
            chars = [c for c in t if not c.isspace()]
            for a, b in zip(chars, chars[1:] + [""], strict=True):
                v[int(hashlib.md5((a + b).encode()).hexdigest(), 16) % DIMS] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def to_pg(v: list[float]) -> str:
    """A vector as pgvector's text form."""
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"
