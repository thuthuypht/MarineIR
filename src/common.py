"""Shared files, identifiers and reproducibility utilities."""
import csv
import hashlib
import json
import os
import platform
import re
import tempfile
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ["MARINEIR_RESULTS"]) if os.environ.get("MARINEIR_RESULTS") else ROOT / "results"
CACHE = ROOT / "cache"
CONFIG = ROOT / "config"
DATA = ROOT / "data"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def open_cache(name):
    """SQLite prediction cache under cache/ (the folder is not shipped in the archive)."""
    import sqlite3
    CACHE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CACHE / name, timeout=45)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, value BLOB NOT NULL)")
    return db


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, obj):
    atomic(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_lines(path, items):
    atomic(path, "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def table(path):
    import io
    raw=Path(path).read_bytes()
    text=raw.decode("utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig")
    header=text.splitlines()[0] if text else ""
    delimiter=max(("\t",",",";"),key=header.count)
    return list(csv.DictReader(io.StringIO(text,newline=""), delimiter=delimiter))


def write_table(path, columns, rows):
    import io
    buf = io.StringIO(newline="")
    delim = "\t" if Path(path).suffix.lower() == ".tsv" else ","
    writer = csv.DictWriter(buf, fieldnames=columns, delimiter=delim, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def fold_aligned(s):
    """Lower-case, accent-free text with exactly one output character per input character,
    so that match offsets can be used directly on the original string."""
    out = []
    for c in s:
        d = "".join(x for x in unicodedata.normalize("NFKD", c.lower()) if not unicodedata.combining(x))
        out.append(d[0] if d else " ")
    return "".join(out)


def words(s):
    return re.findall(r"[a-z0-9]+", fold(s))


def code_manifest():
    paths = [ROOT / "run.py", ROOT / "bootstrap.py", ROOT / "requirements-cpu.txt",
             *sorted((ROOT / "src").glob("*.py")), *sorted(CONFIG.glob("*.json"))]
    return {p.relative_to(ROOT).as_posix(): filehash(p) for p in paths}


def new_run(kind):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}_{kind}_{uuid.uuid4().hex[:8]}"
    stage = RESULTS / ("." + name)
    stage.mkdir(parents=True)
    return stage, RESULTS / name


def platform_record():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "time": now()}


def locate(root, value):
    p = Path(value)
    return p if p.is_dir() else root / value
