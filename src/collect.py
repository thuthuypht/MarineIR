"""Collect reusable JATS research articles with a methods section from Europe PMC (needs Internet).

v2: every rejected candidate is logged with a reason (excluded.tsv); near-duplicates are removed by DOI,
normalised title and MinHash similarity of the body text; the dataset ID encodes the collection
protocol (queries, filters, parser version) and the content, so a changed filter yields a new ID.
"""
import html
import itertools
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

from common import CACHE, DATA, atomic, digest, filehash, fold, lines, now, save_json, save_lines, words, write_table

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
FILTER_VERSION = "2026-12-v2.1"
STRATA = {
    "salmon": '(TITLE_ABS:"Atlantic salmon" AND (TITLE_ABS:aquaculture OR TITLE_ABS:"sea cage" OR TITLE_ABS:salmonid))',
    "tuna": '((TITLE_ABS:tuna OR TITLE_ABS:albacore) AND (TITLE_ABS:fisheries OR TITLE_ABS:fishing OR TITLE_ABS:longline))',
    "shrimp": '((TITLE_ABS:shrimp OR TITLE_ABS:prawn) AND (TITLE_ABS:aquaculture OR TITLE_ABS:farming OR TITLE_ABS:pond))',
    "capture": '((TITLE_ABS:"marine fisheries" OR TITLE_ABS:"fishery landings") AND (TITLE_ABS:catch OR TITLE_ABS:gear OR TITLE_ABS:survey))',
}
COMMON = ' AND OPEN_ACCESS:y AND IN_EPMC:y AND (LICENSE:"cc by" OR LICENSE:"cc0") AND FIRST_PDATE:[2020-01-01 TO 2025-12-31]'
# Fallback when the Europe PMC search service is unavailable: the same PMC Open Access articles via NCBI
# E-utilities. Licence and article type are enforced from the JATS XML exactly as for Europe PMC.
NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def _ta(*terms):
    return "(" + " OR ".join(f"{t}[tiab]" for t in terms) + ")"


# Fallback search (v2.0.6): PubMed's [tiab] field is restricted to title/abstract (+ author keywords), which the
# PMC [Title]/[Abstract] tags were not in practice (most PMC hits failed the local title/abstract check).
PUBMED_STRATA = {
    "salmon": _ta('"atlantic salmon"') + " AND " + _ta("aquaculture", '"sea cage"', '"sea cages"', "salmonid", "salmonids"),
    "tuna": _ta("tuna", "tunas", "albacore", "albacores") + " AND " + _ta("fisheries", "fishing", "longline", "longlines", '"long-line"'),
    "shrimp": _ta("shrimp", "shrimps", "prawn", "prawns") + " AND " + _ta("aquaculture", "farming", "pond", "ponds"),
    "capture": _ta('"marine fisheries"', '"fishery landings"') + " AND " + _ta("catch", "catches", "gear", "gears", "survey", "surveys"),
}
PUBMED_DATES = ' AND ("2020/01/01"[dp] : "2025/12/31"[dp])'
PUBMED_PMC = ' AND "pubmed pmc"[sb]'          # records with full text in PMC
SAMPLE_SEED = 2026                             # seeded random order of the PubMed candidates (no recency bias)
# PMC licence filter, applied to each batch of 200 candidates before any download; if NCBI does not recognise
# it, the licence is enforced from the JATS XML only (it is always re-checked there).
NCBI_LICENCE = ' AND ("cc by license"[filter] OR "cc0 license"[filter])'


def _pmc_field(*terms):
    return "(" + " OR ".join(f"{t}[Title] OR {t}[Abstract]" for t in terms) + ")"


# Second NCBI route, for completeness (v2.0.8): PMC's own search with the same terms. Its [Title]/[Abstract]
# tags also match body text, so these candidates are screened with the PubMed title/abstract before any
# download; the union with the PubMed [tiab] route approximates the full set of eligible PMC articles.
PMC_STRATA = {
    "salmon": _pmc_field('"Atlantic salmon"') + " AND " + _pmc_field("aquaculture", '"sea cage"', "salmonid"),
    "tuna": _pmc_field("tuna", "albacore") + " AND " + _pmc_field("fisheries", "fishing", "longline"),
    "shrimp": _pmc_field("shrimp", "prawn") + " AND " + _pmc_field("aquaculture", "farming", "pond"),
    "capture": _pmc_field('"marine fisheries"', '"fishery landings"') + " AND " + _pmc_field("catch", "gear", "survey"),
}
PMC_COMMON = ' AND "open access"[filter] AND ("2020/01/01"[pdat] : "2025/12/31"[pdat])'
SEARCH_RETRY = (10, 30, 60)   # Europe PMC search: give up after ~2 min and switch to NCBI
SOURCE = {"used": set(), "ncbi_licence_filter": None, "pubmed_prefilter": 0, "accepted_by_route": Counter(), "considered_by_route": Counter()}
# Local equivalent of the TITLE_ABS conditions, applied to every candidate from either source, so that
# the corpus does not depend on how a search engine interprets field tags.
STRATUM_TERMS = {
    "salmon": (r"\batlantic salmon\b", r"\baquaculture\b|\bsea[- ]cages?\b|\bsalmonids?\b"),
    "tuna": (r"\btunas?\b|\balbacores?\b", r"\bfisheries\b|\bfishing\b|\blong-?lines?\b"),
    "shrimp": (r"\bshrimps?\b|\bprawns?\b", r"\baquaculture\b|\bfarming\b|\bponds?\b"),
    "capture": (r"\bmarine fisheries\b|\bfishery landings\b", r"\bcatch(?:es)?\b|\bgears?\b|\bsurveys?\b"),
}
YEARS = (2020, 2025)


def match_strata(title, abstract):
    text = fold(title + " " + abstract)
    return [g for g, (a, b) in STRATUM_TERMS.items() if re.search(a, text) and re.search(b, text)]
EXCLUDED = {"10.3389/faquc.2026.1813389", "10.1111/fme.12749"}   # the two worked examples of the manuscript
OUT_OF_SCOPE = re.compile(r"virus|viral|virome|infect\w*|pathogen\w*|vibrios?\b|bacteriophage|attenuat\w*|vaccin\w*|immuniz\w*|immunis\w*|knockout|gene.edit\w*|genetically modified|virulen\w*|bacterial inocul\w*|challenge trial|antibiotic susceptib\w*|pancreas disease|cell cultur\w*", re.I)
SECONDARY = re.compile(r"\b(review|meta.analysis|scientometric|bibliometric)\b", re.I)
NEAR_DUPLICATE = .80          # MinHash Jaccard estimate on 5-word shingles of the body


def protocol():
    return {"source": API, "queries": {k: v + COMMON for k, v in STRATA.items()}, "filter_version": FILTER_VERSION,
            "out_of_scope": OUT_OF_SCOPE.pattern, "secondary": SECONDARY.pattern, "excluded_dois": sorted(EXCLUDED),
            "near_duplicate_threshold": NEAR_DUPLICATE, "article_types": ["research-article", "article"],
            "title_abstract_terms": STRATUM_TERMS, "years": YEARS,
            "fallback": {"source": NCBI, "queries": {k: v + PUBMED_DATES + PUBMED_PMC for k, v in PUBMED_STRATA.items()},
                         "completeness_queries": {k: v + PMC_COMMON + NCBI_LICENCE for k, v in PMC_STRATA.items()},
                         "order": f"seeded shuffle ({SAMPLE_SEED})", "licence_prefilter": NCBI_LICENCE[5:],
                         "used_when": "Europe PMC search returns 5xx after all retries"},
            "required": "methods section; CC BY or CC0 licence URL in the JATS permissions"}


RETRY_DELAYS = (5, 15, 30, 60, 90)   # seconds; ~3.3 min before a source is declared unavailable


def loads(raw):
    """JSON from an API response; NCBI occasionally emits raw control characters inside strings."""
    return json.loads(raw, strict=False)


def read_api(path):
    return loads(Path(path).read_bytes())


def request(url, delays=RETRY_DELAYS, data=None):
    for attempt in range(len(delays) + 1):
        try:
            with urlopen(Request(url, data=data, headers={"User-Agent": "MarineIR-research/2.0"}), timeout=45) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == len(delays):
                raise
            hint = exc.headers.get("Retry-After", "")
            wait = min(120, int(hint)) if hint.isdigit() else delays[attempt]
            print(f"  HTTP {exc.code} from {url.split('?')[0]}; retry {attempt + 1}/{len(delays)} in {wait}s", flush=True)
            time.sleep(wait)
        except (URLError, TimeoutError) as exc:
            if attempt == len(delays):
                raise
            print(f"  {type(exc).__name__}; retry {attempt + 1}/{len(delays)} in {delays[attempt]}s", flush=True)
            time.sleep(delays[attempt])


FORMULA_TAGS = {"inline-formula", "disp-formula", "tex-math", "math"}   # JATS / MathML markup, not prose


def _text(node):
    tag = node.tag.rsplit("}", 1)[-1] if isinstance(node.tag, str) else ""
    if tag in FORMULA_TAGS:
        return " [formula] "
    parts = [node.text or ""]
    for child in node:
        parts.append(_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def clean(node):
    """Visible prose of a JATS element; formulas (TeX source, MathML) become a [formula] placeholder."""
    if node is None:
        return ""
    return " ".join(html.unescape(_text(node)).split())


def canonical_title(s):
    return " ".join(words(s))


def minhash(text, k=128, shingle=5):
    """Bottom-k sketch: the k smallest 64-bit BLAKE2 hashes of the 5-word shingles."""
    import hashlib
    import numpy as np
    toks = words(text)
    grams = {" ".join(toks[i:i + shingle]) for i in range(max(1, len(toks) - shingle + 1))}
    h = np.fromiter((int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams),
                    dtype=np.uint64, count=len(grams))
    return np.sort(h)[:k]


def similarity(a, b, k=128):
    """Bottom-k estimate of the Jaccard similarity of two shingle sets."""
    import numpy as np
    union = np.union1d(a, b)[:k]
    both = np.intersect1d(a, b, assume_unique=True)
    return float(np.isin(union, both, assume_unique=True).sum() / len(union)) if len(union) else 0.0


def parse_xml(raw, entry, group):
    """Return (article, None) or (None, reason)."""
    root = ET.fromstring(raw)
    if root.tag.split("}")[-1] == "pmc-articleset":
        inner = [c for c in root if c.tag.split("}")[-1] == "article"]
        if not inner:
            return None, "no article in NCBI response"
        root = inner[0]
    if root.tag.split("}")[-1] != "article" or root.get("article-type") not in ("research-article", "article"):
        return None, f"article type {root.get('article-type')}"
    if entry.get("isRetracted") == "Y" or "retracted publication" in str(entry.get("pubType", "")).lower():
        return None, "retracted"
    for elem in root.iter():
        elem.tag = elem.tag.split("}")[-1]
    hdr = root.find("./front/article-meta")
    if hdr is None:
        return None, "no article-meta"
    title = clean(hdr.find("title-group/article-title"))
    abstract = " ".join(clean(n) for n in hdr.findall("abstract"))
    if OUT_OF_SCOPE.search(title + " " + abstract):
        return None, "out of scope (title/abstract)"
    if SECONDARY.search(title):
        return None, "secondary study (title)"
    license_url = None
    for lic in hdr.findall("./permissions/license"):
        contents = " ".join([str(lic.attrib), clean(lic)] + [str(n.attrib) for n in lic.iter()])
        m = re.search(r'https?://creativecommons\.org/(?:licenses/by/[0-9.]+|publicdomain/zero/[0-9.]+)/?', contents, re.I)
        if m:
            license_url = m.group().rstrip("/") + "/"
            break
    if not license_url:
        return None, "no CC BY/CC0 licence URL"
    paragraphs = []

    def visit(sec, heading):
        t = clean(sec.find("title"))
        chain = [*heading, t] if t else heading
        lower = fold(" ".join(chain)) + " " + (sec.get("sec-type") or "")
        if re.search(r"acknowledg|reference list|competing interest|contribution|supplementary material", lower):
            return
        if re.search(r"methods?|methodolog|experimental (design|procedures?)|study (area|site)|data collection|sampling", lower):
            role = "methods"
        elif re.search(r"results?|findings", lower):
            role = "results"
        else:
            role = "other"
        for child in sec:
            if child.tag == "p":
                text = clean(child)
                if len(text.split()) >= 7:
                    paragraphs.append({"section": " / ".join(chain) or "Body", "type": role, "text": text})
            elif child.tag == "sec":
                visit(child, chain)
    body = root.find("body")
    if body is None:
        return None, "no body"
    visit(body, [])
    if not any(p["type"] == "methods" for p in paragraphs):
        return None, "no methods section"
    pmcid = entry["pmcid"]
    doi = (entry.get("doi") or "").lower().strip()
    if not title:
        return None, "no title"
    if doi in EXCLUDED:
        return None, "manuscript worked example"
    return {"id": pmcid, "doi": doi, "url": f"https://europepmc.org/articles/{pmcid}",
            "title": title, "authors": entry.get("authorString", ""), "year": entry.get("pubYear", ""),
            "license": license_url, "stratum": group, "source": "EuropePMC", "abstract": abstract,
            "paragraphs": paragraphs, "xml_sha256": digest(raw)}, None


def europepmc_candidates(group):
    cursor = "*"
    while cursor:
        query = STRATA[group] + COMMON
        params = {"query": query, "format": "json", "resultType": "lite", "pageSize": 100, "cursorMark": cursor}
        cache = CACHE / "search" / (digest(params) + ".json")
        if not cache.exists():
            raw = request(API + "search?" + urlencode(params), delays=SEARCH_RETRY)
            loads(raw)
            atomic(cache, raw)
        data = read_api(cache)
        entries = data.get("resultList", {}).get("result", [])
        if not entries:
            break
        yield from entries
        nxt = data.get("nextCursorMark")
        cursor = nxt if nxt and nxt != cursor else None


def _esearch(term, db="pmc", retmax=5000, retstart=0):
    params = {"db": db, "term": term, "retmode": "json", "retmax": retmax, "tool": "MarineIR"}
    if retstart:
        params["retstart"] = retstart
    cache = CACHE / "search" / ("ncbi_" + digest(params) + ".json")
    if not cache.exists():
        raw = request(NCBI + "esearch.fcgi?" + urlencode(params))
        loads(raw)
        atomic(cache, raw)
        time.sleep(.4)
    return read_api(cache).get("esearchresult", {})


def _unknown(res):
    return any(res.get(k, {}).get(f) for k in ("errorlist", "warninglist")
               for f in ("phrasesnotfound", "quotedphrasesnotfound", "fieldsnotfound"))


def pmc_licence(uids):
    """Subset of PMC uids whose licence is CC BY or CC0 (one POST per batch); None if the filter cannot be used."""
    uids = [u for u in uids if u]
    if not uids or SOURCE["ncbi_licence_filter"] is False:
        return None
    term = "(" + " OR ".join(f"{u}[uid]" for u in uids) + ")" + NCBI_LICENCE
    params = {"db": "pmc", "term": term, "retmode": "json", "retmax": len(uids), "tool": "MarineIR"}
    cache = CACHE / "search" / ("pmclic_" + digest(params) + ".json")
    try:
        if not cache.exists():
            raw = request(NCBI + "esearch.fcgi", delays=(5, 15), data=urlencode(params).encode())
            loads(raw)
            atomic(cache, raw)
            time.sleep(.4)
        res = read_api(cache).get("esearchresult", {})
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        print(f"  PMC licence filter unavailable for this batch ({exc}); JATS decides", flush=True)
        return None
    if _unknown(res) or "idlist" not in res:
        SOURCE["ncbi_licence_filter"] = False
        print("  PMC licence filter not recognised; licence checked in JATS only", flush=True)
        return None
    SOURCE["ncbi_licence_filter"] = True
    return set(res["idlist"])


def pubmed_tiab(pmids):
    """Title + abstract of up to 200 PubMed records in one request (cached); {} if PubMed is unavailable."""
    pmids = [p for p in pmids if p and p != "0"]
    if not pmids:
        return {}
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "tool": "MarineIR"}
    cache = CACHE / "search" / ("pubmed_" + digest(params) + ".xml")
    try:
        if not cache.exists():
            raw = request(NCBI + "efetch.fcgi", delays=(5, 15), data=urlencode(params).encode())
            ET.fromstring(raw)
            atomic(cache, raw)
            time.sleep(.4)
        root = ET.fromstring(cache.read_bytes())
    except (HTTPError, URLError, TimeoutError, ET.ParseError) as exc:
        print(f"  PubMed abstracts unavailable for this batch ({exc}); full text decides", flush=True)
        return {}
    out = {}
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext("MedlineCitation/PMID") or ""
        title = " ".join("".join(t.itertext()) for t in art.iter("ArticleTitle"))
        abstract = " ".join("".join(t.itertext()) for t in art.iter("AbstractText"))
        out[pmid] = (" ".join(title.split()), " ".join(abstract.split()))
    return out


def pubmed_candidates(group):
    """PubMed title/abstract search -> PMC records, in a seeded random order, prefiltered in batches of 200."""
    term = PUBMED_STRATA[group] + PUBMED_DATES
    res = _esearch(term + PUBMED_PMC, db="pubmed", retmax=9999)
    if _unknown(res) or not res.get("idlist"):
        res = _esearch(term, db="pubmed", retmax=9999)      # subset tag not recognised: PMCID decides below
    ids, count = list(res.get("idlist", [])), int(res.get("count", 0) or 0)
    while len(ids) < min(count, 9999):          # PubMed esearch cannot page past 10,000 records
        try:
            more = _esearch(term + PUBMED_PMC, db="pubmed", retmax=9999, retstart=len(ids)).get("idlist", [])
        except (HTTPError, URLError, TimeoutError, ValueError):
            break
        if not more:
            break
        ids += more
    ids = sorted(set(ids), key=int)
    random.Random(f"{SAMPLE_SEED}-{group}").shuffle(ids)
    print(f"  PubMed {group}: {len(ids)} records with PMC full text", flush=True)
    for start in range(0, len(ids), 200):
        chunk = ids[start:start + 200]
        sp = {"db": "pubmed", "id": ",".join(chunk), "retmode": "json", "tool": "MarineIR"}
        sc = CACHE / "search" / ("pubmed_sum_" + digest(sp) + ".json")
        if not sc.exists():
            raw = request(NCBI + "esummary.fcgi", data=urlencode(sp).encode())
            loads(raw)
            atomic(sc, raw)
            time.sleep(.4)
        result = read_api(sc).get("result", {})
        entries = []
        for uid in chunk:
            r = result.get(uid, {})
            ids_ = {a.get("idtype"): a.get("value") for a in r.get("articleids", [])}
            pmcid = (ids_.get("pmc") or "").strip()
            entries.append({"pmcid": pmcid, "doi": (ids_.get("doi") or "").lower(), "title": r.get("title", ""),
                            "authorString": ", ".join(a.get("name", "") for a in r.get("authors", [])),
                            "pubYear": (r.get("sortpubdate") or r.get("pubdate") or "")[:4], "_source": "ncbi", "_pmid": uid,
                            "_route": "pubmed_tiab"})
        tiab = pubmed_tiab(chunk)
        lic = pmc_licence([e["pmcid"][3:] for e in entries if e["pmcid"].startswith("PMC")])
        for e in entries:
            if uid_t := tiab.get(e["_pmid"]):
                e["_tiab"] = uid_t
            if lic is not None and e["pmcid"].startswith("PMC"):
                e["_licence_ok"] = e["pmcid"][3:] in lic
            yield e


def pmc_candidates(group, skip):
    """PMC search (licence-filtered) for records the PubMed route did not return, screened on the PubMed abstract."""
    term = PMC_STRATA[group] + PMC_COMMON + NCBI_LICENCE
    try:
        res = _esearch(term, db="pmc", retmax=10000)
        if _unknown(res):
            term = PMC_STRATA[group] + PMC_COMMON
            res = _esearch(term, db="pmc", retmax=10000)
        ids, count = list(res.get("idlist", [])), int(res.get("count", 0) or 0)
        while len(ids) < min(count, 60000):
            more = _esearch(term, db="pmc", retmax=10000, retstart=len(ids)).get("idlist", [])
            if not more:
                break
            ids += more
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        print(f"  PMC search unavailable for {group} ({exc}); PubMed route only", flush=True)
        return
    ids = [u for u in sorted(set(ids), key=int) if "PMC" + u not in skip]
    random.Random(f"{SAMPLE_SEED}-pmc-{group}").shuffle(ids)
    print(f"  PMC search {group}: {len(ids)} further records to screen", flush=True)
    for start in range(0, len(ids), 200):
        chunk = ids[start:start + 200]
        sp = {"db": "pmc", "id": ",".join(chunk), "retmode": "json", "tool": "MarineIR"}
        sc = CACHE / "search" / ("ncbi_sum_" + digest(sp) + ".json")
        if not sc.exists():
            raw = request(NCBI + "esummary.fcgi", data=urlencode(sp).encode())
            loads(raw)
            atomic(sc, raw)
            time.sleep(.4)
        result = read_api(sc).get("result", {})
        entries = []
        for uid in chunk:
            r = result.get(uid, {})
            ids_ = {a.get("idtype"): a.get("value") for a in r.get("articleids", [])}
            pmcid = ids_.get("pmcid") or f"PMC{uid}"
            entries.append({"pmcid": pmcid if pmcid.startswith("PMC") else "PMC" + pmcid, "doi": (ids_.get("doi") or "").lower(),
                            "title": r.get("title", ""), "authorString": ", ".join(a.get("name", "") for a in r.get("authors", [])),
                            "pubYear": (r.get("pubdate") or "")[:4], "_source": "ncbi", "_pmid": ids_.get("pmid") or "",
                            "_route": "pmc_search"})
        tiab = pubmed_tiab([e["_pmid"] for e in entries])
        for e in entries:
            if e["_pmid"] in tiab:
                e["_tiab"] = tiab[e["_pmid"]]
            yield e


def ncbi_candidates(group):
    """Union of the two NCBI routes for one stratum, without duplicates."""
    returned = set()
    for e in pubmed_candidates(group):
        returned.add(e["pmcid"])
        yield e
    yield from pmc_candidates(group, returned)


def candidates(group):
    """Europe PMC first; if its search service stays unavailable, switch to NCBI for all strata."""
    if "ncbi" not in SOURCE["used"]:
        try:
            for e in europepmc_candidates(group):
                SOURCE["used"].add("europepmc")
                yield e
            return
        except (HTTPError, URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500:
                raise
            print(f"Europe PMC search unavailable ({exc}); switching to NCBI E-utilities.", flush=True)
            SOURCE["used"].add("ncbi")
    yield from ncbi_candidates(group)


def full_text(pmcid, source):
    """JATS XML from Europe PMC, or from NCBI efetch (fallback or when the candidate came from NCBI)."""
    if source != "ncbi":
        try:
            raw = request(API + pmcid + "/fullTextXML", delays=(5, 15))
            ET.fromstring(raw)
            return raw
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 404:
                raise
    raw = request(NCBI + "efetch.fcgi?" + urlencode({"db": "pmc", "id": pmcid.replace("PMC", ""), "tool": "MarineIR"}))
    ET.fromstring(raw)
    time.sleep(.4)
    return raw


def collect(target, seed=None):
    if target < 1:
        raise ValueError("The requested article count must be positive.")
    chosen = lines(seed)[:target] if seed else []
    seen = {d["id"] for d in chosen}
    dois = {d["doi"].casefold() for d in chosen if d["doi"]}
    titles = {canonical_title(d["title"]) for d in chosen}
    sigs = [(d["id"], minhash(" ".join(p["text"] for p in d["paragraphs"]))) for d in chosen]
    failures, rejected = [], []
    considered = downloads = 0

    def reject(e, group, reason):
        if e.get("_route") == "pmc_search":      # keep the completeness route separate in the exclusion flow
            reason = "pmc route: " + reason
        rejected.append({"pmcid": e.get("pmcid", ""), "doi": (e.get("doi") or "").lower(), "stratum": group,
                         "title": (e.get("title") or "")[:200], "reason": reason})

    def tagged(group):
        for item in candidates(group):
            yield group, item
    streams = [tagged(name) for name in STRATA]
    for batch in (itertools.zip_longest(*streams) if len(chosen) < target else ()):
        if len(chosen) >= target:
            break
        for pair in batch:
            if not pair or len(chosen) >= target:
                continue
            group, e = pair
            if e.get("_route") == "pmc_search" and e.get("pmcid") in seen:
                continue                     # already screened through another stratum: not a new record
            considered += 1
            SOURCE["considered_by_route"][e.get("_route", e.get("_source", "europepmc"))] += 1
            if considered % 500 == 0:
                print(f"  considered {considered} candidates, accepted {len(chosen)}, downloaded {downloads}", flush=True)
            if OUT_OF_SCOPE.search(e.get("title", "")):
                reject(e, group, "out of scope (search title)"); continue
            if SECONDARY.search(e.get("title", "")):
                reject(e, group, "secondary study (search title)"); continue
            year = str(e.get("pubYear") or "")[:4]
            if year.isdigit() and not YEARS[0] <= int(year) <= YEARS[1]:
                reject(e, group, f"publication year outside {YEARS[0]}-{YEARS[1]}"); continue
            pmcid = e.get("pmcid") or ""
            if not re.fullmatch(r"PMC[0-9]+", pmcid):
                reject(e, group, "no PMCID"); continue
            if pmcid in seen:
                reject(e, group, "duplicate PMCID (other stratum)"); continue
            seen.add(pmcid)
            doi = (e.get("doi") or "").lower()
            if doi in EXCLUDED:
                reject(e, group, "manuscript worked example"); continue
            if doi and doi in dois:
                reject(e, group, "duplicate DOI"); continue
            if e.get("_licence_ok") is False:
                SOURCE["pubmed_prefilter"] += 1
                reject(e, group, "no CC BY/CC0 licence (PMC filter)"); continue
            tiab = e.get("_tiab")
            if tiab and tiab[1]:          # PubMed title/abstract: same checks as after parsing, before downloading
                if OUT_OF_SCOPE.search(tiab[0] + " " + tiab[1]):
                    SOURCE["pubmed_prefilter"] += 1
                    reject(e, group, "out of scope (title/abstract)"); continue
                if not match_strata(*tiab):
                    SOURCE["pubmed_prefilter"] += 1
                    reject(e, group, "stratum terms not in title/abstract"); continue
            path = CACHE / "xml" / (pmcid + ".xml")
            try:
                if not path.exists():
                    downloads += 1
                    atomic(path, full_text(pmcid, e.get("_source", "europepmc")))
                    time.sleep(.12)
                article, why = parse_xml(path.read_bytes(), e, group)
            except (HTTPError, URLError, TimeoutError, ET.ParseError) as exc:
                failures.append((pmcid, str(exc)))
                reject(e, group, "download/parse failure")
                if len(failures) >= 8 and not len(chosen):
                    raise RuntimeError(f"Could not retrieve public articles. Last error: {exc}") from exc
                continue
            if not article:
                reject(e, group, why); continue
            strata = match_strata(article["title"], article["abstract"])
            if not strata:
                reject(e, group, "stratum terms not in title/abstract"); continue
            article["stratum"] = group if group in strata else strata[0]
            if canonical_title(article["title"]) in titles:
                reject(e, group, "duplicate normalised title"); continue
            sig = minhash(" ".join(p["text"] for p in article["paragraphs"]))
            near = next((i for i, s in sigs if similarity(sig, s) >= NEAR_DUPLICATE), None)
            if near:
                reject(e, group, f"near-duplicate text of {near}"); continue
            chosen.append(article); sigs.append((pmcid, sig))
            SOURCE["accepted_by_route"][e.get("_route", e.get("_source", "europepmc"))] += 1
            titles.add(canonical_title(article["title"]))
            if doi:
                dois.add(doi)
            if len(chosen) % 25 == 0:
                print(f"Accepted {len(chosen)} / {target} articles", flush=True)
    if not chosen:
        raise ValueError("No eligible articles were retrieved.")
    used = sorted(SOURCE["used"]) or ["seed only"]
    proto = digest({**protocol(), "source_used": used})
    dataset_id = f"pmc{len(chosen)}_{proto[:6]}_{digest(chosen)[:8]}"
    out = DATA / "corpora" / dataset_id
    out.mkdir(parents=True, exist_ok=True)
    save_lines(out / "documents.jsonl", chosen)
    write_table(out / "attribution.csv", ["id", "doi", "title", "authors", "year", "url", "license", "stratum", "xml_sha256"], chosen)
    write_table(out / "excluded.tsv", ["pmcid", "doi", "stratum", "title", "reason"], rejected)
    strata = Counter(d["stratum"] for d in chosen)
    if not (out / "collection.json").exists():
        save_json(out / "collection.json", {**protocol(), "source_used": used, "protocol_sha256": proto, "created_utc": now(), "target": target,
                                            "count": len(chosen), "by_stratum": dict(strata),
                                            "exclusion_reasons": dict(Counter(re.sub(r" of PMC\d+$", "", r["reason"]) for r in rejected)),
                                            "seed_documents": len(lines(seed)) if seed else 0,
                                            "ncbi_licence_filter": SOURCE["ncbi_licence_filter"],
                                            "candidates_considered": considered, "full_texts_downloaded": downloads,
                                            "rejected_before_download": SOURCE["pubmed_prefilter"],
                                            "accepted_by_route": dict(SOURCE["accepted_by_route"]),
                                            "considered_by_route": dict(SOURCE["considered_by_route"]),
                                            "pool_exhausted": len(chosen) < target,
                                            "failures": failures, "sha256": filehash(out / "documents.jsonl")})
    print(f"Corpus: {out.relative_to(DATA.parent)} ({len(chosen)} documents; {dict(strata)})", flush=True)
    return out
