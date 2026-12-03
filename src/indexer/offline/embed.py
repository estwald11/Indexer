"""Local embeddings with ONNX Runtime, optional (``--vettori``). No text leaves the machine.

Ported from archivio-core (``archivio.embed``): tokenizer + ONNX model + mean pooling + L2 normalisation, the default
being paraphrase-multilingual-MiniLM-L12-v2 in fp32 (the int8 variant was 5x slower on CPUs without VNNI). The model
is downloaded once from Hugging Face into the local cache; after that everything runs offline. Any
sentence-transformers model with an ONNX export works the same way (e5 models get their query/passage prefixes).
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from .settings import Settings, get_settings

log = logging.getLogger("indexer.offline.embed")


def _is_e5(model: str) -> bool:
    return "e5" in model.lower()


def _providers(provider: str) -> list[str]:
    return {"cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "dml": ["DmlExecutionProvider", "CPUExecutionProvider"]}.get(provider.lower(), ["CPUExecutionProvider"])


class Embedder:
    def __init__(self, s: Settings) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.model = s.embed_model
        def fetch(name: str) -> str:
            # cached copy first: once downloaded, the model never needs the network again
            try:
                return hf_hub_download(s.embed_model, name, local_files_only=True)
            except Exception:
                return hf_hub_download(s.embed_model, name)

        model_path = fetch(s.embed_onnx_file)
        tok_path = fetch("tokenizer.json")
        self.tok = Tokenizer.from_file(tok_path)
        self.tok.enable_truncation(s.embed_max_tokens)
        pad_id = self.tok.token_to_id("<pad>")
        if pad_id is None:
            pad_id = self.tok.token_to_id("[PAD]") or 0
        pad_kw = {"length": s.embed_max_tokens} if s.embed_provider == "dml" else {}
        self.tok.enable_padding(pad_id=pad_id, pad_token=self.tok.id_to_token(pad_id) or "<pad>", **pad_kw)
        so = ort.SessionOptions()
        so.intra_op_num_threads = s.embed_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if s.embed_provider == "dml":
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(model_path, so, providers=_providers(s.embed_provider))
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.batch = s.embed_batch
        self.lock = threading.Lock()
        log.info("embedding: %s, provider %s", s.embed_model, self.sess.get_providers()[0])

    def _run(self, texts: list[str]) -> np.ndarray:
        out: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch):
            with self.lock:
                enc = self.tok.encode_batch(texts[i:i + self.batch])
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
                feed = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self.inputs:
                    feed["token_type_ids"] = np.zeros_like(ids)
                hidden = self.sess.run(None, feed)[0]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            out.append(pooled.astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 0), dtype=np.float32)

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._run([("passage: " + t) if _is_e5(self.model) else t for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self._run([("query: " + text) if _is_e5(self.model) else text])[0]


_lock = threading.Lock()
_cache: dict[str, Embedder] = {}


def get_embedder(model: str | None = None) -> Embedder:
    s = get_settings()
    if model and model != s.embed_model:
        from dataclasses import replace

        s = replace(s, embed_model=model)
    with _lock:
        if s.embed_model not in _cache:
            _cache[s.embed_model] = Embedder(s)
        return _cache[s.embed_model]


def to_blob(v: np.ndarray) -> bytes:
    return v.astype(np.float16).tobytes()


def from_blobs(blobs: list[bytes], dim: int) -> np.ndarray:
    if not blobs:
        return np.zeros((0, dim), dtype=np.float32)
    return np.frombuffer(b"".join(blobs), dtype=np.float16).reshape(len(blobs), dim).astype(np.float32)
