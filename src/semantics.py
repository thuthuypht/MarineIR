"""Ontology, rule-based event extraction (v2) and event-level proofs.

Design (v2):
- Five realised event types plus a non-realised 'capture_intent' (fleets *targeting* a species).
  Sites are role-specific: observed_at, reared_at, fished_in, landed_at, origin, destination.
- Negation is local to a trigger; hedged/modelled clauses are skipped; both are logged.
- A generic noun or anaphor ("the fish", "individuals", "salmon") is linked to a specific taxon only
  when exactly one compatible taxon is in scope (paragraph < section < document). Ambiguity abstains.
- Every assertion keeps its mention, character span, source (explicit/linked-*) and confidence.
"""
import re
from collections import Counter
from pathlib import Path

from common import CONFIG, fold, fold_aligned, read_json

EVENT_TYPES = ("observation", "rearing", "transfer", "capture", "capture_intent", "landing")
TRIGGERS = {
    "landing": r"\b(?:landed|landings?|unloaded|unloading|offloaded)\b",
    "capture": r"\b(?:caught|captured|catches|bycatch|by-catch|hooked|retained|catch\s+(?:of|data|records?|composition|rates?|per|was|were|in))\b",
    "capture_intent": r"\b(?:target(?:ed|ing|s)?|directed\s+(?:at|towards?)|aim(?:ed|ing)\s+at|fishing\s+grounds?)\b",
    "transfer": r"\b(?:transferred|transported|supplied\s+by|sourced\s+from|obtained\s+from|purchased\s+from|provided\s+by|delivered|came\s+from|originat\w*\s+from|moved\s+(?:to|into)|relocated)\b",
    "rearing": r"\b(?:reared|raised|cultured|cultivated|farmed|stocked|held|kept|housed|acclimat\w+|fed)\b",
    "observation": r"\b(?:measured|monitored|assessed|recorded|sampled|sampling|collected|observed|weighed|counted|examined|genotyped|tagged|photographed|surveyed|exposed|dissected|euthani[sz]ed|anaesthetized|anesthetized)\b",
}
HARVEST = r"\bharvest(?:ed|ing)?\b"   # capture only in a fishing context, otherwise aquaculture harvest
FISHING_CONTEXT = r"\b(?:fisher(?:y|ies|s|men)|fishing|vessels?|fleets?|boats?|crews?|landings?)\b"
SITE = {"observation": "observed_at", "rearing": "reared_at", "capture": "fished_in",
        "capture_intent": "fished_in", "landing": "landed_at"}
NEGATION = r"\b(?:not(?!\s+only)|never|no(?!\.)|none|neither|nor|without|absence\s+of|failed\s+to)\b"
HEDGE = r"\b(?:might|could|may|would|should|hypothetical\w*|will\s+be|planned|potentially|predicted|projected|simulated|scenarios?|if)\b"
DATA_SUBJECT = r"\b(?:data|dataset|records?|information|statistics|images?|sequences?|reads|variables?|values|estimates|logbooks?|reports?|software|package|code|maps?|rates|identities|results|files|samples?|aliquots?|ejaculate|milt|sperm|tissues?|blood|plasma|water|sediments?|solutions?|feed|diets?)\b"
LOCATIVE = r"\b(?:in|at|off|from|within|near|around|along|across|throughout|inside|into|to)\s+(?:the\s+)?(?:(?:coastal\s+)?waters\s+(?:of|off)\s+(?:the\s+)?)?$"
BACKGROUND = r"\b(?:(?:has|have)\s+been\s+(?:used|applied|widely|shown|reported|described|documented)|previous(?:ly)?\s+(?:studies|study|reported|described|published)|in\s+(?:earlier|previous|prior|other)\s+(?:work|works|studies)|literature)\b"
MULTI_SPECIES = r"\b(?:each|all|several|multiple|different|other|these)\s+species\b|\bspecies[- ]specific\b|\bspp\b|\b(?:species|catch)\s+composition\b|\bmulti-?species\b"
RESULTS_OBSERVATION = r"\b(?:measured|sampled|sampling|collected|weighed|counted|tagged|dissected|genotyped)\b"
NOT_GENUS = set("""this that these those there their then than when where which while with within without from
for during after before between among under over into onto upon each both such some most more many other
table figure fig data total mean water sea ocean north south east west western eastern northern southern
central atlantic pacific indian arctic study studies results method methods model models sample samples
samples site sites species fish fishery fisheries fishing figure supplementary national international
since although however overall finally first second third these those using based following annual""".split())
CONF = {"explicit": 1.0, "coordinated": 0.9, "linked-paragraph": 0.8, "linked-section": 0.7, "linked-document": 0.6}
ABBREV = re.compile(r"(?:\be\.g|\bi\.e|\bet al|\bFigs?|\bapprox|\bca|\bno|\bNo|\bspp|\bsp|\bvs|\bcf|\bresp|\bEq|\bTab|(?<![\w°])[A-Z])\.$")
UNIT = re.compile(r"\d\s*°?\s*[A-Z]\.$")       # "12 C." ends a sentence; "S. salar" does not
BOUNDARY = re.compile(r"[.!?]\s+(?=[A-Z(])|;\s+")
CLAUSE_SPLIT = re.compile(r",\s+(?:whereas|while|but(?!\s+also)|although)\s+|\s+(?:whereas|but(?!\s+also))\s+|;\s+")


def lineage(value, parents):
    path = [value]
    while path[-1] in parents and parents[path[-1]] not in path:
        path.append(parents[path[-1]])
    return path


def geo_path(value, need, parents):
    """Shortest containment path value -> need in a DAG of 'within' edges (list of parents per node)."""
    frontier, seen = [[value]], {value}
    while frontier:
        nxt = []
        for path in frontier:
            if path[-1] == need:
                return path
            for p in parents.get(path[-1], []):
                if p not in seen:
                    seen.add(p)
                    nxt.append(path + [p])
        frontier = nxt
    return None


def geo_ancestors(value, parents):
    out, stack = [], [value]
    while stack:
        node = stack.pop()
        if node in out:
            continue
        out.append(node)
        stack.extend(parents.get(node, []))
    return out


def _patterns(entries):
    out = []
    for key, names in entries:
        for a in names:
            text = fold(a)
            out.append((re.compile(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])"), key))
    return out


def sentences(text):
    """Split a paragraph into (start, end, sentence) with character offsets.
    No split after common abbreviations or a capital initial (S. salar, et al.)."""
    out, start = [], 0
    for m in BOUNDARY.finditer(text):
        tail = text[max(0, m.start() - 8):m.start() + 1]
        if text[m.start()] == "." and ABBREV.search(tail) and not UNIT.search(tail):
            continue
        end = m.start() + 1 if text[m.start()] in ".!?" else m.start()
        if text[start:end].strip():
            out.append((start, end, text[start:end]))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text), text[start:]))
    return out


class Ontology:
    """Loads schema v1 (pilot) or v2 configs into the same internal representation."""

    def __init__(self, path=None):
        self.source_path = Path(path) if path else CONFIG / "ontology.json"
        raw = read_json(self.source_path)
        self.raw = raw
        self.schema = raw.get("schema", 1)
        if self.schema == 1:
            self._from_v1(raw)
        else:
            self._from_v2(raw)
        self.config = {"taxon_parent": self.taxon_parent, "region_parent": self.region_parent,
                       "area_roles": self.area_roles, "taxa": self.names["taxa"], "regions": self.names["regions"],
                       "gears": self.names["gears"], "systems": self.names["systems"]}
        self._compile()

    # -------- loading --------
    def _from_v1(self, raw):
        self.names = {g: raw[g] for g in ("taxa", "regions", "gears", "systems")}
        self.names["quantities"] = {}
        self.taxon_parent = dict(raw["taxon_parent"])
        self.region_parent = dict(raw["region_parent"])
        self.region_parents = {k: [v] for k, v in self.region_parent.items()}
        self.area_roles = list(raw["area_roles"])
        self.generic, self.anaphors = {}, []
        self.region_type, self.edges = {}, []
        self.disjoint_roots, self.point_types = set(), set()

    def _from_v2(self, raw):
        self.names = {
            "taxa": {k: v["names"] + v.get("synonyms", []) for k, v in raw["taxa"].items()},
            "regions": {k: v["names"] for k, v in raw["regions"].items()},
            "gears": {k: v["names"] for k, v in raw["gears"].items()},
            "systems": {k: v["names"] for k, v in raw["systems"].items()},
            "quantities": {k: v["names"] for k, v in raw.get("quantities", {}).items()},
        }
        rel = raw["inference_relations"]
        self.edges = raw["edges"]
        self.taxon_parent = {e["child"]: e["parent"] for e in self.edges
                             if e["relation"] in rel["taxon"] and e.get("status") != "rejected"}
        self.region_parents = {}
        for e in self.edges:
            if e["relation"] in rel["geo"] and e.get("status") != "rejected":
                self.region_parents.setdefault(e["child"], []).append(e["parent"])
        self.region_parent = {k: v[0] for k, v in self.region_parents.items()}   # v1-style view (first parent)
        self.area_roles = list(raw["area_roles"])
        self.generic = dict(raw.get("generic_taxa", {}))
        self.anaphors = list(raw.get("anaphors", []))
        self.region_type = {k: v.get("type", "") for k, v in raw["regions"].items()}
        self.disjoint_roots = set(raw.get("disjoint_region_roots", []))
        self.point_types = set(raw.get("point_region_types", []))
        self.taxon_names = {k: v for k, v in raw["taxa"].items()}

    def _compile(self):
        taxa = dict(self.names["taxa"])
        # Abbreviated binomials (S. salar, L. vannamei) when unambiguous.
        abbrev = {}
        scientific = {k: [v["accepted"], *v.get("synonyms", [])] for k, v in getattr(self, "taxon_names", {}).items()}
        for key, names in scientific.items():
            for n in names:
                parts = n.split()
                if len(parts) == 2 and parts[0][:1].isupper() and parts[1].islower() and parts[0].isalpha():
                    abbrev.setdefault(f"{parts[0][0]}. {parts[1]}", set()).add(key)
        self.abbreviations = {a: ks.pop() for a, ks in abbrev.items() if len(ks) == 1}
        for a, k in self.abbreviations.items():
            taxa[k] = taxa[k] + [a]
        self.patterns = {
            "taxa": _patterns(taxa.items()),
            "regions": _patterns(self.names["regions"].items()),
            "gears": _patterns(self.names["gears"].items()),
            "systems": _patterns(self.names["systems"].items()),
            "quantities": _patterns(self.names["quantities"].items()),
            "generic": _patterns((k, [k]) for k in self.generic),
            "anaphors": _patterns((a, [a]) for a in self.anaphors),
        }

    # -------- validation --------
    def check(self):
        """Structural checks on the ontology. Returns (errors, warnings)."""
        errors, warnings = [], []
        if self.schema == 1:
            return errors, ["schema 1 (v1 pilot): no edge provenance"]
        nodes = {"taxon_parent": set(self.names["taxa"]), "within": set(self.names["regions"])}
        sources = set(self.raw.get("sources", {}))
        seen = Counter()
        for e in self.edges:
            r = e.get("relation")
            if r not in nodes:
                errors.append(f"unknown relation {r}: {e}")
                continue
            for end in ("child", "parent"):
                if e.get(end) not in nodes[r]:
                    errors.append(f"{r} edge references missing node {e.get(end)}")
            if e.get("source") not in sources:
                errors.append(f"edge {e['child']}->{e['parent']} has unknown source {e.get('source')}")
            if e.get("status") not in ("verified", "pending", "rejected"):
                errors.append(f"edge {e['child']}->{e['parent']} has invalid status")
            if e.get("status") == "verified" and not e.get("retrieved"):
                errors.append(f"verified edge {e['child']}->{e['parent']} lacks a retrieval date")
            if e.get("status") == "pending":
                warnings.append(f"pending verification: {e['child']} -> {e['parent']} ({r})")
            seen[(r, e.get("child"))] += 1
        for (r, child), n in seen.items():
            if n > 1 and r == "taxon_parent":
                errors.append(f"{child} has {n} taxonomic parents (taxonomy must be a tree)")
        multi = {k: v for k, v in self.taxon_parent.items()}
        graphs = ({k: [v] for k, v in multi.items()}, self.region_parents)
        for parents in graphs:
            def visit(node, stack):
                if node in stack:
                    errors.append("cycle: " + " -> ".join(stack[stack.index(node):] + [node]))
                    return
                for p in parents.get(node, []):
                    visit(p, stack + [node])
            for start in parents:
                visit(start, [])
        for g in ("taxa", "regions", "gears", "systems"):
            owner = {}
            for key, names in self.names[g].items():
                for n in names:
                    f = fold(n)
                    if f in owner and owner[f] != key:
                        errors.append(f"alias collision in {g}: '{n}' -> {owner[f]} and {key}")
                    owner[f] = key
        for word, hint in self.generic.items():
            if hint not in self.names["taxa"]:
                errors.append(f"generic noun {word} points to unknown taxon {hint}")
        return errors, warnings

    # -------- mentions --------
    def mentions(self, text):
        """Non-overlapping mentions across groups; longer spans win (e.g. 'California spiny lobster')."""
        folded = fold_aligned(text)
        hits = []
        for group, pats in self.patterns.items():
            for rx, key in pats:
                for m in rx.finditer(folded):
                    hits.append((m.start(), m.end(), group, key))
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0]), h[2]))
        out = {g: [] for g in self.patterns}
        end = -1
        for start, stop, group, key in hits:
            if start >= end:
                out[group].append((key, start, stop))
                end = stop
        return out

    def inventory(self, doc):
        """All ontology values named in the title, abstract, methods or results (any role)."""
        text = [doc.get("title", ""), doc.get("abstract", "")] + [p["text"] for p in doc["paragraphs"] if p["type"] in ("methods", "results")]
        m = self.mentions(" . ".join(text))
        keys = {k for g in ("taxa", "regions", "gears", "systems", "quantities") for k, _, _ in m[g]}
        keys |= {self.generic[k] for k, _, _ in m["generic"]}
        return keys

    def chain(self, role, value, groups=("taxon", "geo")):
        """All values that `value` can support for this role (itself plus permitted ancestors)."""
        if role in ("taxon", "target_taxon") and "taxon" in groups:
            return lineage(value, self.taxon_parent)
        if role in self.area_roles and "geo" in groups:
            return geo_ancestors(value, self.region_parents)
        return [value]

    def path(self, role, found, need, groups=("taxon", "geo")):
        """Shortest permitted path from an observed value to the requested one, or None."""
        if found == need:
            return [found]
        if role in ("taxon", "target_taxon") and "taxon" in groups:
            chain = lineage(found, self.taxon_parent)
            return chain[:chain.index(need) + 1] if need in chain else None
        if role in self.area_roles and "geo" in groups:
            return geo_path(found, need, self.region_parents)
        return None

    def compatible_taxon(self, specific, hint):
        if specific.startswith("unknown:"):
            return hint is None  # unknown taxa compete with bare anaphors ("the fish"), not with "salmon"/"shrimp"
        return hint is None or hint in lineage(specific, self.taxon_parent)

    def disjoint(self, role, a, b):
        """True only when the ontology says the two values cannot describe the same event."""
        if a == b:
            return False
        if role in ("taxon", "target_taxon"):
            return a not in lineage(b, self.taxon_parent) and b not in lineage(a, self.taxon_parent)
        if role in self.area_roles:
            la, lb = geo_ancestors(a, self.region_parents), geo_ancestors(b, self.region_parents)
            if a in lb or b in la:
                return False
            if self.region_type.get(a) in self.point_types and self.region_type.get(b) in self.point_types:
                return True
            ra, rb = set(la) & self.disjoint_roots, set(lb) & self.disjoint_roots
            return bool(ra) and bool(rb) and not (ra & rb)
        if role in ("gear", "system"):
            return True
        return False

    # -------- queries --------
    def parse_query(self, text):
        m = self.mentions(text)
        s = fold(text)
        event = None
        if re.search(r"\bland(?:ing|ings|ed)\b", s):
            event = "landing"
        elif re.search(r"\b(?:captur\w*|catch\w*|caught|fished)\b", s):
            event = "capture"
        elif re.search(r"\btarget\w*\b", s) and re.search(r"\b(?:fisher\w*|fishing|fleets?)\b", s):
            event = "capture_intent"
        elif re.search(r"\b(?:transferr\w*|transport\w*|supplied|sourced|obtained|came)\b", s):
            event = "transfer"
        elif re.search(r"\b(?:measur\w*|observ\w*|sampl\w*|monitor\w*|growth|survival|mortality|health|weigh\w*|assess\w*)\b", s):
            event = "observation"
        elif re.search(r"\b(?:reared|rearing|raised|farmed|cultured|cultivated|stocked)\b", s):
            event = "rearing"
        elif re.search(r"\b(?:fishery|fisheries|fishing)\b", s):
            event = "capture"
        result = {"event_type": event} if event else {}
        taxa = {h[0] for h in m["taxa"]} | {self.generic[h[0]] for h in m["generic"]}
        groups = (("taxon", taxa), ("gear", {h[0] for h in m["gears"]}), ("system", {h[0] for h in m["systems"]}))
        for role, values in groups:
            if len(values) > 1:
                return {}
            if values:
                result[role] = values.pop()
        places = m["regions"]
        if len({h[0] for h in places}) > 1:
            return {}
        if places:
            key, a, _ = places[0]
            if event == "transfer":
                role = "destination" if re.search(r"\b(?:to|into)\s+(?:the\s+)?$", s[max(0, a - 12):a]) else "origin"
            else:
                role = SITE.get(event)
            if role:
                result[role] = key
        if event == "observation" and m["quantities"] and len({h[0] for h in m["quantities"]}) == 1:
            result["quantity"] = m["quantities"][0][0]
        if event == "capture_intent" and "taxon" in result:
            result["target_taxon"] = result.pop("taxon")
        return result if len(result) >= 2 else {}

    def validate(self, c):
        if not isinstance(c, dict):
            raise ValueError("Constraints must be a JSON object.")
        taxa = set(self.names["taxa"])
        valid = {"taxon": taxa, "target_taxon": taxa, "gear": self.names["gears"], "system": self.names["systems"],
                 "quantity": self.names["quantities"], "event_type": set(EVENT_TYPES),
                 **{r: self.names["regions"] for r in self.area_roles}}
        for k, v in c.items():
            if k not in valid or not isinstance(v, str) or v not in valid[k]:
                raise ValueError(f"Unknown role or value: {k}={v}. See {self.source_path.name}.")
        return c

    # -------- extraction --------
    def extract(self, doc, diagnostics=None):
        """Return events for one document. diagnostics (dict) receives counters if given."""
        diag = diagnostics if diagnostics is not None else {}
        for k in ("sentences", "hedged", "negated_triggers", "unresolved_links", "linked", "intent_only"):
            diag.setdefault(k, 0)
        focal = self._focal_taxa(doc)
        events, history = [], []          # history: explicit taxon/system/site mentions in reading order
        prev_section_top = None
        for i, p in enumerate(doc["paragraphs"]):
            top = p["section"].split(" / ")[0]
            if top != prev_section_top:
                history = []
                prev_section_top = top
            if p["type"] not in {"methods", "results"}:
                continue
            for j, (s0, s1, sentence) in enumerate(sentences(p["text"]), 1):
                diag["sentences"] += 1
                if len(sentence) > 1500:
                    continue
                m = self.mentions(sentence)
                new = self._sentence_events(doc, i, j, s0, sentence, p, m, history, focal, diag)
                events.extend(new)
                for key, a, b in m["taxa"]:
                    history.append(("taxon", key, i, j, s0 + a, s0 + b))
                for b in self.unknown_binomials(sentence, doc):
                    a = sentence.find(b)
                    history.append(("taxon", "unknown:" + b, i, j, s0 + a, s0 + a + len(b)))
                for key, a, b in m["systems"]:
                    history.append(("system", key, i, j, s0 + a, s0 + b))
                for e in new:
                    for role in ("reared_at", "observed_at", "destination", "fished_in"):
                        a = e["assertions"].get(role)
                        if a and a["source"] == "explicit":
                            history.append((role, a["value"], i, j, a["span"][0], a["span"][1]))
                    g = e["assertions"].get("gear")
                    if g and g["source"] == "explicit":
                        history.append(("gear", g["value"], i, j, g["span"][0], g["span"][1]))
        return events

    def _focal_taxa(self, doc):
        """Specific taxa named in title and abstract (document-scope link candidates), plus
        Latin binomials outside the ontology so that limited coverage cannot fake uniqueness."""
        head = doc.get("title", "") + " . " + doc.get("abstract", "")
        m = self.mentions(head)
        return sorted({k for k, _, _ in m["taxa"]} | {"unknown:" + b for b in self.unknown_binomials(head, doc)})

    def unknown_binomials(self, text, doc):
        """Genus-species pairs not covered by the ontology (heuristic: repeated in the document)."""
        if not hasattr(self, "_binomial_cache"):
            self._binomial_cache = {}
        body = " ".join(p["text"] for p in doc["paragraphs"])
        ck = (doc["id"], hash(doc.get("title", "") + doc.get("abstract", "") + body))
        if ck not in self._binomial_cache:
            known = {fold(n) for names in self.names["taxa"].values() for n in names}
            counts = Counter(f"{g} {e}" for g, e in re.findall(r"\b([A-Z][a-z]{3,})\s+([a-z]{4,})\b", doc.get("title", "") + " " + doc.get("abstract", "") + " " + body)
                             if g.lower() not in NOT_GENUS and e not in NOT_GENUS and e not in ("were", "was", "and", "species", "spp"))
            genera = {fold(n.split()[0]) for names in self.names["taxa"].values() for n in names if len(n.split()) == 2}
            latin_epithet = r"(?:us|a|um|is|i|ii|ae|ensis|oides|ops|ax|ix|yx|on|ata|atus|ana|anus|ina|inus|ica|icus|alis|aris|ella|ellus|ula|ulus|ys|odon|es)$"
            english = {"index", "indices", "test", "diversity", "residuals", "coast", "communities", "people", "peoples",
                       "histories", "region", "database", "software", "files", "solution", "biochemical", "commercial",
                       "ports", "marine", "have", "rank", "phylum", "trap", "plaice", "groundfish", "tuna", "genus", "correlation", "regression"}
            self._binomial_cache[ck] = {
                b for b, n in counts.items() if n >= 2 and fold(b) not in known and b.split()[1] not in english
                and re.search(latin_epithet, b.split()[1])
                and (fold(b.split()[0]) in genera or re.search(r"(?:us|a|is|es|ia|ae|um|on|ops|ys|ax|ichthys|odon)$", b.split()[0]))}
        unknown = self._binomial_cache[ck]
        return {b for b in unknown if b in text}

    def _sentence_events(self, doc, i, j, s0, sentence, p, m, history, focal, diag):
        s = fold_aligned(sentence)
        events = []
        offset = 0
        for c, clause in enumerate(CLAUSE_SPLIT.split(s), 1):
            a0 = s.find(clause, offset)
            offset = a0 + len(clause)
            if re.search(HEDGE, clause) or re.search(BACKGROUND, clause):
                if any(re.search(rx, clause) for rx in TRIGGERS.values()):
                    diag["hedged"] += 1
                continue
            occ = []
            for etype, rx in TRIGGERS.items():
                for t in re.finditer(rx, clause):
                    window = clause[max(0, t.start() - 40):t.start()]
                    negated = bool(re.search(NEGATION, " ".join(window.split()[-5:])))
                    occ.append((t.start(), t.end(), etype, negated))
            if p["type"] == "results":
                occ = [o for o in occ if o[2] != "observation" or re.match(RESULTS_OBSERVATION, clause[o[0]:o[1]])]
            if re.search(HARVEST, clause) and re.search(FISHING_CONTEXT, clause):
                h = re.search(HARVEST, clause)
                occ.append((h.start(), h.end(), "capture", False))
            if not occ:
                continue
            types = {o[2] for o in occ if not o[3]}
            for o in occ:
                if o[3]:
                    diag["negated_triggers"] += 1
            local = lambda spans: [(k, a - a0, b - a0) for k, a, b in spans if a0 <= a < a0 + len(clause)]
            mt = {g: local(v) for g, v in m.items()}
            organisms = sorted([(a, b) for g in ("taxa", "generic", "anaphors") for _, a, b in mt[g]])
            # Adjectival participles ("farmed salmon", "cultured shrimp") are not events.
            keep = []
            for o in occ:
                nxt = [a for a, b in organisms if a >= o[1]]
                if o[2] != "capture" and nxt and len(clause[o[1]:nxt[0]].split()) == 0 and \
                        not re.search(r"\b(?:were|was|are|is|been|be)\s+$", clause[max(0, o[0] - 12):o[0]]):
                    continue
                keep.append(o)
            occ = keep
            types = {o[2] for o in occ if not o[3]}
            # Transfer requires an organism as the thing moved; material/data provenance is not a transfer.
            if "transfer" in types:
                t0 = min(o[0] for o in occ if o[2] == "transfer")
                first_org = organisms[0][0] if organisms else None
                data = re.search(DATA_SUBJECT, clause)
                near_after = [a for a, b in organisms if t0 <= a and len(clause[t0:a].split()) <= 5]
                if first_org is None or (data and data.start() < first_org) or (first_org > t0 and not near_after):
                    types.discard("transfer")
                    occ = [o for o in occ if o[2] != "transfer"]
            if "capture" in types:
                types.discard("capture_intent")   # intent cue only re-labels the targeted taxon
            elif "capture_intent" in types:
                diag["intent_only"] += 1
            target = {k for k, a, b in mt["taxa"] if re.search(r"(?:target(?:ed|ing|s)?|directed\s+at|aim(?:ed|ing)\s+at)\s+(?:\w+\s+){0,3}$", clause[max(0, a - 40):a])}
            for etype in sorted(types):
                trig = [o for o in occ if o[2] == etype and not o[3]][0]
                ev = self._build(doc, i, j, c, s0 + a0, sentence, p, clause, etype, trig, mt, occ, target)
                if ev is None:
                    continue
                self._link(ev, mt, history, focal, i, j, diag)
                for e in self.split_coordinated(ev):
                    if len(e["roles"]) > 1:
                        events.append(e)
            for o in occ:   # explicit denials are kept (flagged) for the violation check
                if o[3] and o[2] in ("capture", "landing", "observation", "rearing", "transfer"):
                    ev = self._build(doc, i, j, c, s0 + a0, sentence, p, clause, o[2], o, mt, occ, target)
                    for e in self.split_coordinated(ev) if ev else []:
                        if len(e["roles"]) > 1:
                            e["negated"] = True
                            e["id"] += ".neg"
                            events.append(e)
        return events

    def _build(self, doc, i, j, c, base, sentence, p, clause, etype, trig, mt, occ, target):
        ev = {"id": f"p{i+1}.s{j}.c{c}.{etype}", "doc": doc["id"], "type": etype, "roles": {"event_type": etype},
              "assertions": {}, "section": p["section"], "paragraph": i + 1, "sentence": j,
              "text": sentence.strip(), "clause": clause,
              "trigger": {"word": clause[trig[0]:trig[1]], "span": [base + trig[0], base + trig[1]], "clause_start": trig[0]},
              "negated": False, "unresolved": {}}

        def put(role, key, a, b, source="explicit"):
            ev["roles"][role] = key
            ev["assertions"][role] = {"value": key, "mention": clause[a:b], "span": [base + a, base + b],
                                      "source": source, "confidence": CONF[source]}
        taxa = [(k, a, b) for k, a, b in mt["taxa"] if k not in target]
        tgt = [(k, a, b) for k, a, b in mt["taxa"] if k in target]
        role_taxon = "target_taxon" if etype == "capture_intent" else "taxon"
        if etype == "capture_intent":
            taxa, tgt = tgt + taxa, []
        if len({k for k, _, _ in taxa}) == 1:
            put(role_taxon, *taxa[0])
        elif len({k for k, _, _ in taxa}) > 1:
            ev["unresolved"][role_taxon] = sorted({k for k, _, _ in taxa})
        if tgt and len({k for k, _, _ in tgt}) == 1 and etype == "capture":
            put("target_taxon", *tgt[0])
        if etype in ("capture", "capture_intent", "landing") and len({k for k, _, _ in mt["gears"]}) == 1:
            put("gear", *mt["gears"][0])
        if etype in ("observation", "rearing", "transfer") and len({k for k, _, _ in mt["systems"]}) == 1:
            put("system", *mt["systems"][0])
        if etype == "observation" and len({k for k, _, _ in mt["quantities"]}) == 1:
            put("quantity", *mt["quantities"][0])
        elif etype == "observation" and re.search(r"\bweighed\b", clause):
            w = re.search(r"\bweighed\b", clause)
            put("quantity", "growth", w.start(), w.end())
        # Places: each locative place mention goes to the nearest preceding trigger in the clause.
        places = [(k, a, b) for k, a, b in mt["regions"] if re.search(LOCATIVE, clause[max(0, a - 40):a])]
        same = [o for o in occ if o[3] == trig[3]]
        assigned = {}
        for key, a, b in places:
            preceding = [o for o in same if o[1] <= a]
            owner = max(preceding, key=lambda o: o[1]) if preceding else min(same, key=lambda o: o[0])
            if owner[2] != etype:
                continue
            if etype == "transfer":
                between = clause[owner[1]:a]
                if re.search(r"\b(?:from|by)\b", clause[owner[0]:owner[1]]) or re.search(r"\bfrom\b", between):
                    role = "origin"
                elif re.search(r"\b(?:to|into)\b", between):
                    role = "destination"
                else:
                    continue
            else:
                role = SITE[etype]
            assigned.setdefault(role, set()).add(key)
            if len(assigned[role]) == 1:
                put(role, key, a, b)
            else:
                ev["roles"].pop(role, None)
                ev["assertions"].pop(role, None)
                ev["unresolved"][role] = sorted(assigned[role])
        # Coordinated species ("yellowfin and bigeye tuna were caught"): one event per taxon,
        # only when no other role is ambiguous (otherwise species-role pairing is unknown).
        if 1 < len(ev["unresolved"].get(role_taxon, [])) <= 3 and len(ev["unresolved"]) == 1:
            ev["coordinated"] = [(k, a, b) for k, a, b in taxa]
        return ev

    @staticmethod
    def split_coordinated(ev):
        if "coordinated" not in ev:
            return [ev]
        role = "target_taxon" if ev["type"] == "capture_intent" else "taxon"
        out, seen = [], set()
        for key, a, b in ev.pop("coordinated"):
            if key in seen:
                continue
            seen.add(key)
            e = {**ev, "roles": dict(ev["roles"]), "assertions": dict(ev["assertions"]),
                 "unresolved": {k: v for k, v in ev["unresolved"].items() if k != role}}
            e["id"] = f"{ev['id']}.{key}"
            base = ev["trigger"]["span"][0] - ev["trigger"]["clause_start"]
            e["roles"][role] = key
            e["assertions"][role] = {"value": key, "mention": ev["clause"][a:b], "span": [base + a, base + b],
                                     "source": "coordinated", "confidence": CONF["coordinated"]}
            out.append(e)
        return out

    def _put_link(self, ev, role, value, src, scope, mention="", span=None):
        ev["roles"][role] = value
        ev["assertions"][role] = {
            "value": value, "mention": mention, "span": span, "source": scope, "confidence": CONF[scope],
            "linked_from": None if src is None else {"paragraph": src[2] + 1, "sentence": src[3], "span": [src[4], src[5]]}}

    def _link(self, ev, mt, history, focal, i, j, diag):
        """Fill a missing taxon (and cohort gear/system/site) from context when unambiguous."""
        role_taxon = "target_taxon" if ev["type"] == "capture_intent" else "taxon"
        anaphor = (mt["generic"] or mt["anaphors"] or [None])[0]
        base = ev["trigger"]["span"][0] - ev["trigger"]["clause_start"]
        if anaphor and re.search(MULTI_SPECIES, ev["clause"]):
            ev["unresolved"].setdefault(role_taxon, ["multi-species context"])
            diag["unresolved_links"] += 1
        if role_taxon not in ev["roles"] and role_taxon not in ev["unresolved"] and anaphor:
            hint = self.generic.get(anaphor[0])
            span = [base + anaphor[1], base + anaphor[2]]
            scopes = (("linked-paragraph", [h for h in history if h[0] == "taxon" and h[2] == i and h[3] < j]),
                      ("linked-section", [h for h in history if h[0] == "taxon" and h[2] < i]),
                      ("linked-document", [("taxon", k, None, None, None, None) for k in focal]))
            for scope, rows in scopes:
                cands = sorted({h[1] for h in rows if self.compatible_taxon(h[1], hint)})
                if len(cands) == 1 and cands[0].startswith("unknown:"):
                    ev["unresolved"][role_taxon] = cands
                    diag["unresolved_links"] += 1
                    break
                if len(cands) == 1:
                    src = [h for h in rows if h[1] == cands[0]][-1]
                    self._put_link(ev, role_taxon, cands[0], None if src[2] is None else src, scope,
                                   ev["clause"][anaphor[1]:anaphor[2]], span)
                    if src[2] is None:
                        ev["assertions"][role_taxon]["linked_from"] = {"scope": "title/abstract"}
                    diag["linked"] += 1
                    break
                if len(cands) > 1:
                    ev["unresolved"][role_taxon] = cands
                    diag["unresolved_links"] += 1
                    break
        if not (role_taxon in ev["roles"] or anaphor):
            return
        wanted = []
        if ev["type"] == "observation":
            wanted = [("system", ("system",)), ("observed_at", ("reared_at", "destination", "observed_at"))]
        elif ev["type"] in ("capture", "capture_intent"):
            wanted = [("gear", ("gear",))]
        for role, kinds in wanted:
            if role in ev["roles"] or role in ev["unresolved"]:
                continue
            rows = [h for h in history if h[0] in kinds and h[2] in (i, i - 1)]
            vals = sorted({h[1] for h in rows})
            if len(vals) == 1:
                src = rows[-1]
                self._put_link(ev, role, vals[0], src, "linked-paragraph" if src[2] == i else "linked-section")
                diag["linked"] += 1
            elif len(vals) > 1:
                ev["unresolved"][role] = vals
                diag["unresolved_links"] += 1

    # -------- proofs --------
    @staticmethod
    def confidence(event, role):
        a = event.get("assertions", {}).get(role)
        return float(a["confidence"]) if a else float(event.get("confidence", 1.0)) if role != "event_type" else 1.0

    def assess(self, constraints, events, groups=("taxon", "geo"), tau=0.5, inventory=None):
        """Event-level evidence for one query-document pair.

        flat     : all requested values occur somewhere in the document's events (roles ignored)
        direct   : one event matches every condition with identical values, reliability >= tau
        inferred : as direct, but values may reach the requested one via permitted edges (groups)
        graded   : max over events of the min assertion confidence (manuscript Eq. 1), with inference
        violation: explicit conflict or denial for a mandatory condition and no supporting event
        """
        out = {"flat": 0, "direct": 0, "inferred": 0, "graded": 0.0, "violation": 0,
               "witness": None, "alternatives": 0, "conflict": None}
        if not constraints:
            return out
        positive = [e for e in events if not e.get("negated")]
        values = {v for e in positive for v in e["roles"].values()}
        out["flat"] = int(all(v in values for v in constraints.values()))
        proofs = []
        for e in positive:
            paths, confs = {}, []
            for role, need in constraints.items():
                found = e["roles"].get(role)
                if found is None:
                    break
                path = self.path(role, found, need, groups)
                if path is None:
                    break
                paths[role] = path
                confs.append(self.confidence(e, role))
            else:
                steps = sum(len(p) - 1 for p in paths.values())
                proofs.append((min(confs), steps, e, paths))
        for rel, steps, e, paths in proofs:
            out["graded"] = max(out["graded"], rel)
            if rel >= tau:
                out["inferred"] = 1
                if steps == 0:
                    out["direct"] = 1
        if proofs:
            proofs.sort(key=lambda p: (-p[0], p[1], p[2]["id"]))
            rel, steps, e, paths = proofs[0]
            out["witness"] = {"event": e["id"], "section": e.get("section"), "passage": e.get("text"),
                              "paragraph": e.get("paragraph"), "sentence": e.get("sentence"),
                              "steps": steps, "paths": paths, "reliability": rel,
                              "assertions": {r: e.get("assertions", {}).get(r) for r in constraints},
                              "edges": self.edges_on(paths)}
            out["alternatives"] = len(proofs) - 1
        if not out["inferred"]:
            out["conflict"] = self.conflict(constraints, events, groups, tau, inventory)
            out["violation"] = int(out["conflict"] is not None)
        return out

    def edges_on(self, paths):
        index = {(e["child"], e["parent"]): e for e in self.edges}
        used = []
        for chain in paths.values():
            for a, b in zip(chain, chain[1:]):
                e = index.get((a, b), {"child": a, "parent": b})
                used.append({k: e.get(k) for k in ("child", "parent", "relation", "source", "retrieved", "status")})
        return used

    def conflict(self, constraints, events, groups=("taxon", "geo"), tau=0.5, inventory=None):
        """Explicit violation of a mandatory condition (never mere absence of evidence):
        (a) denial: a negated event of the requested type that would otherwise satisfy all conditions; or
        (b) conflict: events of the requested type state the role only with values disjoint from the request
            (at least one explicit), and no compatible value is named anywhere in the document."""
        et = constraints.get("event_type")
        typed = [e for e in events if et is None or e["roles"].get("event_type") == et]
        for e in typed:
            if e.get("negated") and all(r in e["roles"] and self.path(r, e["roles"][r], need, groups)
                                        for r, need in constraints.items()):
                return {"kind": "denial", "event": e["id"], "passage": e.get("text")}
        for role, need in constraints.items():
            if role in ("event_type", "quantity"):
                continue
            vals = [(e["id"], e["roles"][role], e.get("assertions", {}).get(role, {}).get("source", "explicit"))
                    for e in typed if not e.get("negated") and role in e["roles"] and self.confidence(e, role) >= tau]
            if not vals or not any(src == "explicit" for _, _, src in vals):
                continue
            if not all(self.disjoint(role, v, need) for _, v, _ in vals):
                continue
            if inventory is not None and any(not self.disjoint(role, k, need) for k in inventory
                                             if self._same_kind(role, k)):
                continue
            return {"kind": "conflict", "role": role, "values": sorted({v for _, v, _ in vals}),
                    "events": [i for i, _, _ in vals][:5]}
        return None

    def _same_kind(self, role, key):
        if role in ("taxon", "target_taxon"):
            return key in self.names["taxa"]
        if role in self.area_roles:
            return key in self.names["regions"]
        if role == "gear":
            return key in self.names["gears"]
        if role == "system":
            return key in self.names["systems"]
        return False

    def proof(self, constraints, events):
        """v1-compatible interface: (flat, direct, inferred, best)."""
        r = self.assess(constraints, events, tau=0.0)
        best = None
        if r["witness"]:
            w = r["witness"]
            best = {"event": w["event"], "section": w["section"], "passage": w["passage"],
                    "steps": w["steps"], "paths": w["paths"]}
        return r["flat"], r["direct"], r["inferred"], best
