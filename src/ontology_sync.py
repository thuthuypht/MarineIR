"""Check ontology taxa and edges against WoRMS, and look up Marine Regions identifiers (needs Internet).

  python run.py ontology-sync            # writes config/ontology_lock.json + a report run; ontology unchanged
  python run.py ontology-sync --write    # also fills AphiaIDs/MRGIDs and marks confirmed edges 'verified'

A taxon edge child -> parent is confirmed when the parent's accepted name occurs in the WoRMS
classification of the child's valid record. Marine Regions 'isPartOf' is NOT treated as containment,
so 'within' edges are never verified automatically; MRGIDs are recorded for curators.
"""
import json
import os
import time
from datetime import date
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from common import CONFIG, new_run, read_json, save_json, write_table

WORMS = "https://www.marinespecies.org/rest/"
MR = "https://marineregions.org/rest/"


BUDGET_SECONDS = 360          # the whole sync stops querying after 6 minutes (WoRMS can be slow or down)
DEADLINE = {"t": None}


class OutOfTime(Exception):
    pass


def get(url, tries=2):
    if DEADLINE["t"] is not None and time.time() > DEADLINE["t"]:
        raise OutOfTime(url)
    for attempt in range(tries):
        try:
            with urlopen(Request(url, headers={"User-Agent": "MarineIR-ontology-sync/2.0", "Accept": "application/json"}), timeout=15) as r:
                body = r.read()
                return json.loads(body) if body.strip() else None
        except HTTPError as e:
            if e.code in (204, 404):
                return None
            if attempt == tries - 1:
                raise
        except (URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(1.5 * (attempt + 1))


def optional(url):
    """Synonyms and vernaculars are informative only: a server error there must not stop the sync."""
    try:
        return get(url, tries=1) or []
    except (HTTPError, URLError, TimeoutError, OutOfTime) as err:
        print(f"  skipped (server error): {url.rsplit('/', 2)[-2]} {err}", flush=True)
        return []


def flatten(node):
    out = []
    while node:
        out.append({"rank": node.get("rank"), "name": node.get("scientificname"), "aphia_id": node.get("AphiaID")})
        node = node.get("child")
    return out


def worms_record(name):
    q = urlencode([("scientificnames[]", name), ("marine_only", "false")])
    res = get(WORMS + "AphiaRecordsByMatchNames?" + q) or []
    recs = [r for group in res if group for r in group]
    # Only exact name matches count; phonetic/near matches (e.g. "Thunnini" -> Theninae) need a curator.
    exact = [r for r in recs if r.get("match_type") == "exact"]
    if not exact:
        return {"_inexact": [(r.get("scientificname"), r.get("match_type"), r.get("AphiaID")) for r in recs[:3]]}
    exact.sort(key=lambda r: r.get("status") != "accepted")
    return exact[0]


def sync(path=None, write=False):
    path = path or CONFIG / "ontology.json"
    raw = read_json(path)
    if raw.get("schema") != 2:
        raise ValueError("ontology-sync needs a schema-2 ontology.")
    today = date.today().isoformat()
    DEADLINE["t"] = time.time() + BUDGET_SECONDS
    lock, report = {"retrieved": today, "taxa": {}, "regions": {}}, []
    for key, t in raw["taxa"].items():
        try:
            rec = worms_record(t["accepted"])
        except (HTTPError, URLError, TimeoutError, OutOfTime) as err:
            lock["taxa"][key] = {"query": t["accepted"], "status": "not checked", "note": f"{type(err).__name__}"}
            report.append({"kind": "taxon", "key": key, "query": t["accepted"], "result": "not checked (WoRMS unavailable or time budget)"})
            continue
        if not rec or "_inexact" in rec:
            note = f"inexact matches only: {rec['_inexact']}" if rec else ""
            lock["taxa"][key] = {"query": t["accepted"], "status": "not found (exact)", "note": note}
            report.append({"kind": "taxon", "key": key, "query": t["accepted"], "result": "not found (exact match)", "note": note})
            continue
        valid = rec.get("valid_AphiaID") or rec["AphiaID"]
        try:
            cls = flatten(get(WORMS + f"AphiaClassificationByAphiaID/{valid}"))
        except (HTTPError, URLError, TimeoutError, OutOfTime):
            cls = []
        syn = [s.get("scientificname") for s in optional(WORMS + f"AphiaSynonymsByAphiaID/{valid}")]
        vern = [v.get("vernacular") for v in optional(WORMS + f"AphiaVernacularsByAphiaID/{valid}") if v.get("language_code") == "eng"]
        lock["taxa"][key] = {"query": t["accepted"], "aphia_id": rec["AphiaID"], "valid_aphia_id": valid,
                             "valid_name": rec.get("valid_name"), "status": rec.get("status"), "rank": rec.get("rank"),
                             "match_type": rec.get("match_type"), "classification": cls, "synonyms": syn[:50],
                             "english_vernaculars": vern[:30], "lsid": rec.get("lsid")}
        note = "" if rec.get("valid_name") == t["accepted"] else f"WoRMS valid name: {rec.get('valid_name')}"
        report.append({"kind": "taxon", "key": key, "query": t["accepted"], "result": f"AphiaID {valid} ({rec.get('status')})", "note": note})
        time.sleep(.2)
    for e in raw["edges"]:
        if e["relation"] != "taxon_parent":
            continue
        child = lock["taxa"].get(e["child"], {})
        parent_name = raw["taxa"][e["parent"]]["accepted"]
        names = {c["name"] for c in child.get("classification", [])}
        ok = parent_name in names
        e["_check"] = "confirmed" if ok else ("child not found" if not names else "parent not in WoRMS classification")
        report.append({"kind": "edge", "key": f"{e['child']} -> {e['parent']}", "query": parent_name, "result": e["_check"]})
    for key, r in raw["regions"].items():
        name = r["names"][0]
        try:
            recs = get(MR + "getGazetteerRecordsByName.json/" + quote(name) + "/?like=false&fuzzy=false", tries=1) or []
        except (HTTPError, URLError, TimeoutError, OutOfTime):
            recs = []
        cands = [{"mrgid": x.get("MRGID"), "name": x.get("preferredGazetteerName"), "type": x.get("placeType")} for x in recs[:5]]
        lock["regions"][key] = {"query": name, "candidates": cands}
        report.append({"kind": "region", "key": key, "query": name,
                       "result": "; ".join(f"{c['mrgid']} {c['type']}" for c in cands) or "not found"})
        time.sleep(.2)
    save_json(CONFIG / "ontology_lock.json", lock)
    stage, dest = new_run("ontology_sync")
    write_table(stage / "ontology_sync.tsv", ["kind", "key", "query", "result", "note"], report)
    confirmed = sum(1 for e in raw["edges"] if e.get("_check") == "confirmed")
    summary = {"retrieved": today, "taxa": len(raw["taxa"]), "taxa_found": sum(1 for v in lock["taxa"].values() if "aphia_id" in v),
               "taxa_not_checked": sum(1 for v in lock["taxa"].values() if v.get("status") == "not checked"),
               "taxon_edges": sum(1 for e in raw["edges"] if e["relation"] == "taxon_parent"), "taxon_edges_confirmed": confirmed,
               "mismatches": [r for r in report if r["kind"] == "edge" and r["result"] != "confirmed"]}
    save_json(stage / "summary.json", summary)
    os.replace(stage, dest)
    print(json.dumps({k: v for k, v in summary.items() if k != "mismatches"}, indent=1))
    for m in summary["mismatches"]:
        print("  CHECK:", m["key"], "-", m["result"])
    if write:
        for key, t in raw["taxa"].items():
            info = lock["taxa"].get(key, {})
            if info.get("valid_aphia_id"):
                t["aphia_id"] = info["valid_aphia_id"]
        for key, r in raw["regions"].items():
            c = lock["regions"][key]["candidates"]
            if len(c) == 1:
                r["mrgid"] = c[0]["mrgid"]
        for e in raw["edges"]:
            check = e.pop("_check", None)
            if check == "confirmed":
                e.update(status="verified", source="worms", retrieved=today)
            elif check:
                e["note"] = (e.get("note", "") + f"; WoRMS check {today}: {check}").strip("; ")
        base = raw["version"].split("+")[0]
        raw["version"] = f"{base}+worms{today}"
        path.write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Updated", path, "->", raw["version"])
    print("Report:", dest)
    return dest
