"""Pipeline A models: RoBERTa sentiment classifier and Qwen3 embedding model.

Model cards (verified 2026-12-03):
- cardiffnlp/twitter-roberta-base-sentiment-latest: RoBERTa-base trained on ~124M tweets and
  fine-tuned on TweetEval sentiment. config.id2label = {0: negative, 1: neutral, 2: positive}.
  Trained on social-media text, so app-review domain shift is expected.
- Qwen/Qwen3-Embedding-0.6B: 0.6B-parameter text embedding model (up to 1024 dims, 32k context,
  Apache-2.0). Requires transformers>=4.51 and sentence-transformers>=2.7. Instruction-aware:
  an "Instruct: ...\nQuery:" prompt is recommended for task-specific embeddings.
"""
from __future__ import annotations

import time

import numpy as np

from src.config import EMBEDDING_MODEL, SENTIMENT_MODEL

EMBED_INSTRUCTION = ("Instruct: Identify the main topic or customer problem discussed in this app review\n"
                     "Query:")


def pick_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def sync(device: str) -> None:
    """Synchronize GPU work so perf_counter measures completed work."""
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


class SentimentClassifier:
    def __init__(self, model_id: str = SENTIMENT_MODEL, device: str | None = None, batch_size: int = 32,
                 max_length: int = 512):
        self.model_id = model_id
        self.device = device or pick_device()
        self.batch_size = batch_size
        self.max_length = max_length
        self.model = self.tokenizer = None
        self.id2label: dict[int, str] = {}
        self.load_seconds = 0.0

    def load(self) -> float:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id).to(self.device).eval()
        self.id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        sync(self.device)
        self.load_seconds = time.perf_counter() - t0
        return self.load_seconds

    def predict(self, texts: list[str]) -> tuple[list[str], list[float], list[list[float]]]:
        """Returns labels, top-class softmax score, full score vectors (neg, neu, pos order of id2label)."""
        import torch

        if self.model is None:
            self.load()
        labels, confs, all_scores = [], [], []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = [t if t.strip() else "." for t in texts[i:i + self.batch_size]]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length,
                                     return_tensors="pt").to(self.device)
                probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
                for p in probs:
                    k = int(np.argmax(p))
                    labels.append(map_label(self.id2label[k]))
                    confs.append(float(p[k]))
                    all_scores.append([float(x) for x in p])
        sync(self.device)
        return labels, confs, all_scores


def map_label(raw: str) -> str:
    """Map model-specific label strings onto the shared three-label scheme."""
    r = raw.strip().lower()
    table = {"label_0": "negative", "label_1": "neutral", "label_2": "positive", "neg": "negative",
             "neu": "neutral", "pos": "positive", "negative": "negative", "neutral": "neutral",
             "positive": "positive"}
    if r not in table:
        raise ValueError(f"Unknown sentiment label {raw!r}")
    return table[r]


class Embedder:
    def __init__(self, model_id: str = EMBEDDING_MODEL, device: str | None = None, batch_size: int = 32,
                 max_seq_length: int = 512):
        self.model_id = model_id
        self.device = device or pick_device()
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.model = None
        self.load_seconds = 0.0

    def load(self) -> float:
        from sentence_transformers import SentenceTransformer

        t0 = time.perf_counter()
        kwargs = {}
        if self.device == "cuda":
            import torch

            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        self.model = SentenceTransformer(self.model_id, device=self.device, **kwargs)
        self.model.max_seq_length = self.max_seq_length
        sync(self.device)
        self.load_seconds = time.perf_counter() - t0
        return self.load_seconds

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.model is None:
            self.load()
        emb = self.model.encode(texts, batch_size=self.batch_size, prompt=EMBED_INSTRUCTION,
                                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        sync(self.device)
        return emb.astype(np.float32)
