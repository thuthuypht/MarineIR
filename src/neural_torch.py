"""PyTorch/Transformers backend for GPU runs (Kaggle). Same interface as neural.Neural.

Profiles live in config/models.json -> torch_profiles:
  pinned : the two checkpoints of the CPU pipeline (BGE-small, MiniLM-L6) at the same revisions
  strong : a stronger text baseline (BGE-base + bge-reranker-v2-m3) for a robustness check
The resolved commit of every model is written to the run manifest.
"""
from common import CONFIG, digest, open_cache, read_json


class TorchEncoder:
    def __init__(self, name, spec, device, fp16):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        self.name, self.spec, self.device = name, spec, device
        kw = {"revision": spec.get("revision", "main")}
        self.tokenizer = AutoTokenizer.from_pretrained(spec["repo"], **kw)
        cls = AutoModelForSequenceClassification if name == "cross" else AutoModel
        self.model = cls.from_pretrained(spec["repo"], **kw).to(device).eval()
        if fp16 and device.startswith("cuda"):
            self.model = self.model.half()
        self.max_length = int(spec.get("max_length", 256))
        self.torch = torch
        try:
            from huggingface_hub import HfApi
            self.commit = HfApi().model_info(spec["repo"], revision=kw["revision"]).sha
        except Exception as err:  # offline or rate-limited: keep the requested revision
            self.commit = f"unresolved ({type(err).__name__})"
        self.hash = digest([spec, self.commit, self.max_length, name, fp16, "torch"])

    def predict(self, texts):
        torch = self.torch
        with torch.inference_mode():
            if self.name == "cross":
                q = [a for a, _ in texts]
                p = [b for _, b in texts]
                enc = self.tokenizer(q, p, padding=True, truncation="only_second", max_length=self.max_length, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                if logits.shape[-1] != 1:
                    raise ValueError(f"Expected one relevance logit per pair, got {tuple(logits.shape)}")
                return torch.sigmoid(logits[:, 0]).cpu().numpy().astype("float32")
            enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            out = self.model(**enc).last_hidden_state[:, 0].float()      # BGE uses the [CLS] vector
            out = torch.nn.functional.normalize(out, dim=-1)
            return out.cpu().numpy().astype("float32")


class TorchNeural:
    def __init__(self, batch=64, profile="pinned", fp16=False, device=None):
        import numpy as np
        import torch
        import transformers
        self.np = np
        self.batch = max(batch, 8)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        spec = read_json(CONFIG / "models.json")["torch_profiles"][profile]
        self.dense = TorchEncoder("dense", spec["dense"], device, fp16)
        self.cross = TorchEncoder("cross", spec["cross"], device, fp16)
        self.info = {"profile": profile, "device": device, "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                     "torch": torch.__version__, "transformers": transformers.__version__, "fp16": fp16,
                     "dense": {**spec["dense"], "commit": self.dense.commit},
                     "cross": {**spec["cross"], "commit": self.cross.commit}, "batch": self.batch}
        self.db = open_cache("predictions_torch.sqlite")

    def compute(self, model, inputs):
        """Per-item cache (FP32 GPU inference does not depend on batch composition in practice)."""
        np = self.np
        keys = [digest([model.hash, x]) for x in inputs]
        found = {}
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            q = "SELECT id, value FROM predictions WHERE id IN (%s)" % ",".join("?" * len(chunk))
            found.update(dict(self.db.execute(q, chunk).fetchall()))
        first = {}
        for i, k in enumerate(keys):
            if k not in found:
                first.setdefault(k, i)
        todo = sorted(first.values())
        for start in range(0, len(todo), self.batch):
            idx = todo[start:start + self.batch]
            pred = np.asarray(model.predict([inputs[i] for i in idx]), dtype="float32").reshape(len(idx), -1)
            with self.db:
                self.db.executemany("INSERT OR IGNORE INTO predictions VALUES (?,?)",
                                    [(keys[i], pred[n].tobytes()) for n, i in enumerate(idx)])
            for n, i in enumerate(idx):
                found[keys[i]] = pred[n].tobytes()
        rows = [np.frombuffer(found[k], dtype="float32") for k in keys]
        return np.vstack(rows) if rows else np.empty((0, 0))

    def close(self):
        self.db.close()
