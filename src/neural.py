"""Pinned BGE and MS MARCO inference on CPU, with resumable per-document caches."""
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
from urllib.request import Request, urlopen

from common import CACHE, CONFIG, digest, filehash, read_json

PREFIX = "Represent this sentence for searching relevant passages: "


def asset(model, remote, checksum=None):
    root = CACHE / "models" / model["revision"]
    root.mkdir(parents=True, exist_ok=True)
    path = root / Path(remote).name
    if path.exists() and (not checksum or filehash(path) == checksum):
        return path
    url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{remote}"
    fd, tmp = tempfile.mkstemp(dir=root, prefix=".download-")
    os.close(fd)
    try:
        for attempt in range(3):
            try:
                req = Request(url + "?download=true", headers={"User-Agent":"MarineIR research"})
                with urlopen(req, timeout=65) as response, open(tmp, "wb") as f:
                    shutil.copyfileobj(response, f, 1024 * 1024)
                if checksum and filehash(tmp) != checksum:
                    raise ValueError("Incomplete model or SHA-256 mismatch")
                os.replace(tmp, path)
                return path
            except (OSError, ValueError) as err:
                if attempt == 2:
                    raise RuntimeError(f"Download failed: {model['repo']} / {remote}: {err}") from err
                time.sleep(2 ** attempt)
    finally:
        Path(tmp).unlink(missing_ok=True)


class Encoder:
    def __init__(self, name, spec, threads):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.name = name
        self.spec = spec
        weights = asset(spec, spec["file"], spec["sha256"])
        tok_path = asset(spec, "tokenizer.json", spec.get("tokenizer_sha256"))
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = threads
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), settings, providers=["CPUExecutionProvider"])
        self.inputs = {n.name for n in self.session.get_inputs()}
        self.token_sha = filehash(tok_path)
        import tokenizers
        self.hash = digest([spec, self.token_sha, 256, name, filehash(__file__), ort.__version__,
                            tokenizers.__version__, threads])

    def predict(self, texts):
        import numpy as np
        enc = self.tokenizer.encode_batch(texts)
        arrays = {"input_ids": [e.ids for e in enc], "attention_mask":[e.attention_mask for e in enc],
                  "token_type_ids":[e.type_ids for e in enc]}
        feed = {k: np.array(arrays[k], dtype=np.int64) for k in self.inputs}
        y = self.session.run(None, feed)[0]
        if self.name == "cross":
            logits = y.reshape(len(texts), -1)
            if logits.shape[1] != 1:
                raise ValueError(f"Expected one relevance logit per pair, got {y.shape}")
            return (1 / (1 + np.exp(-np.clip(logits[:, 0], -40, 40)))).astype("float32")
        vectors = y[:, 0, :] if y.ndim == 3 else y
        return (vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)).astype("float32")


class Neural:
    def __init__(self, threads, batch):
        import numpy as np
        import onnxruntime as ort
        import tokenizers
        self.np = np
        self.batch = batch
        spec = read_json(CONFIG / "models.json")
        self.dense = Encoder("dense", spec["dense"], threads)
        self.cross = Encoder("cross", spec["cross"], threads)
        self.info = {"models": spec, "tokenizers_sha256":[self.dense.token_sha,self.cross.token_sha],
                     "onnxruntime": ort.__version__, "tokenizers":tokenizers.__version__,
                     "numpy":np.__version__, "max_tokens":256, "threads":threads,"batch":batch}
        self.db = sqlite3.connect(CACHE / "predictions.sqlite", timeout=45)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, value BLOB NOT NULL)")

    def compute(self, model, inputs):
        # Dynamic INT8 inference can depend on the other inputs in a batch.
        # Cache each ordered batch exactly as evaluated, including its last short batch.
        chunks = []
        for start in range(0, len(inputs), self.batch):
            batch = inputs[start:start + self.batch]
            key = digest([model.hash, batch])
            row = self.db.execute("SELECT value FROM predictions WHERE id=?", (key,)).fetchone()
            if row:
                matrix = self.np.frombuffer(row[0], dtype="float32").reshape(len(batch), -1)
            else:
                matrix = self.np.asarray(model.predict(batch), dtype="float32").reshape(len(batch), -1)
                with self.db:
                    self.db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?)", (key, matrix.tobytes()))
            chunks.append(matrix)
        return self.np.vstack(chunks) if chunks else self.np.empty((0, 0))

    def close(self):
        self.db.close()
