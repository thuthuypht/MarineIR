"""Build config/ontology.json (schema v2) from a compact, reviewable table.

Every edge carries its relation type, source key, retrieval date and verification status.
Edges inherited from v1 that were checked against WoRMS/OBIS on 2026-12-05 are 'verified'.
Edges added in v2 from the curators' knowledge are 'pending' until `run.py ontology-sync`
(WoRMS REST, needs Internet, e.g. on Kaggle) confirms them. Run:  python tools/build_ontology.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_DATE = "2026-12-05"

SOURCES = {
    "worms": {"title": "World Register of Marine Species (WoRMS)", "url": "https://www.marinespecies.org/", "doi": "10.14284/170"},
    "obis": {"title": "OBIS taxon pages (WoRMS classification)", "url": "https://obis.org/"},
    "fao_areas": {"title": "FAO Major Fishing Areas for statistical purposes", "url": "https://www.fao.org/fishery/docs/maps/Default.htm"},
    "marineregions": {"title": "Marine Regions gazetteer", "url": "https://marineregions.org/"},
    "isscfg": {"title": "ISSCFG rev.1 (2016) fishing gear classification, FAO CWP", "url": None},
    "curated": {"title": "Project curators (requires expert confirmation)", "url": None},
}

# key: (rank, accepted name, [names and vernaculars], [synonyms], aphia_id or None)
TAXA = {
    "salmonidae": ("family", "Salmonidae", ["salmonid", "salmonids", "Salmonidae", "salmonid fish", "salmonid fishes"], [], None),
    "salmo": ("genus", "Salmo", ["Salmo"], [], None),
    "salmo_salar": ("species", "Salmo salar", ["Atlantic salmon", "Salmo salar"], [], 127186),
    "salmo_trutta": ("species", "Salmo trutta", ["brown trout", "sea trout", "Salmo trutta"], [], None),
    "oncorhynchus": ("genus", "Oncorhynchus", ["Oncorhynchus", "Pacific salmon", "Pacific salmonids"], [], None),
    "oncorhynchus_mykiss": ("species", "Oncorhynchus mykiss", ["rainbow trout", "steelhead", "steelhead trout", "Oncorhynchus mykiss"], ["Salmo gairdneri"], None),
    "oncorhynchus_kisutch": ("species", "Oncorhynchus kisutch", ["coho salmon", "Oncorhynchus kisutch"], [], None),
    "oncorhynchus_tshawytscha": ("species", "Oncorhynchus tshawytscha", ["Chinook salmon", "Oncorhynchus tshawytscha"], [], None),
    "oncorhynchus_nerka": ("species", "Oncorhynchus nerka", ["sockeye salmon", "Oncorhynchus nerka"], [], None),
    "oncorhynchus_keta": ("species", "Oncorhynchus keta", ["chum salmon", "Oncorhynchus keta"], [], None),
    "oncorhynchus_gorbuscha": ("species", "Oncorhynchus gorbuscha", ["pink salmon", "Oncorhynchus gorbuscha"], [], None),
    "salvelinus": ("genus", "Salvelinus", ["Salvelinus"], [], None),
    "salvelinus_alpinus": ("species", "Salvelinus alpinus", ["Arctic charr", "Arctic char", "Salvelinus alpinus"], [], None),
    "scombridae": ("family", "Scombridae", ["scombrid", "scombrids", "Scombridae"], [], None),
    "thunnus": ("genus", "Thunnus", ["Thunnus"], [], None),
    "thunnus_albacares": ("species", "Thunnus albacares", ["yellowfin tuna", "yellowfin", "Thunnus albacares"], [], None),
    "thunnus_obesus": ("species", "Thunnus obesus", ["bigeye tuna", "Thunnus obesus"], [], None),
    "thunnus_alalunga": ("species", "Thunnus alalunga", ["albacore", "albacore tuna", "Thunnus alalunga"], [], None),
    "thunnus_thynnus": ("species", "Thunnus thynnus", ["Atlantic bluefin tuna", "Thunnus thynnus"], [], None),
    "thunnus_maccoyii": ("species", "Thunnus maccoyii", ["southern bluefin tuna", "Thunnus maccoyii"], [], None),
    "thunnus_orientalis": ("species", "Thunnus orientalis", ["Pacific bluefin tuna", "Thunnus orientalis"], [], None),
    "katsuwonus": ("genus", "Katsuwonus", ["Katsuwonus"], [], None),
    "katsuwonus_pelamis": ("species", "Katsuwonus pelamis", ["skipjack tuna", "skipjack", "Katsuwonus pelamis"], [], None),
    "rastrelliger_kanagurta": ("species", "Rastrelliger kanagurta", ["Indian mackerel", "Rastrelliger kanagurta"], [], None),
    "scomberomorus_commerson": ("species", "Scomberomorus commerson", ["narrow-barred Spanish mackerel", "Scomberomorus commerson"], [], None),
    "xiphias_gladius": ("species", "Xiphias gladius", ["swordfish", "Xiphias gladius"], [], None),
    "istiophoridae": ("family", "Istiophoridae", ["billfishes", "marlins", "Istiophoridae"], [], None),
    "kajikia_audax": ("species", "Kajikia audax", ["striped marlin", "Kajikia audax"], [], None),
    "istiophorus_platypterus": ("species", "Istiophorus platypterus", ["sailfish", "Istiophorus platypterus"], [], None),
    "coryphaena_hippurus": ("species", "Coryphaena hippurus", ["dolphinfish", "mahi-mahi", "mahi mahi", "Coryphaena hippurus"], [], None),
    "isurus_oxyrinchus": ("species", "Isurus oxyrinchus", ["shortfin mako", "shortfin mako shark", "Isurus oxyrinchus"], [], None),
    "mobula_birostris": ("species", "Mobula birostris", ["giant manta ray", "oceanic manta ray", "Mobula birostris"], ["Manta birostris"], None),
    "seriola": ("genus", "Seriola", ["Seriola"], [], None),
    "seriola_dumerili": ("species", "Seriola dumerili", ["greater amberjack", "Seriola dumerili"], [], None),
    "seriola_rivoliana": ("species", "Seriola rivoliana", ["almaco jack", "Seriola rivoliana"], [], None),
    "sardinella_longiceps": ("species", "Sardinella longiceps", ["Indian oil sardine", "Sardinella longiceps"], [], None),
    "decapoda": ("order", "Decapoda", ["decapods", "decapod crustaceans", "Decapoda"], [], None),
    "penaeidae": ("family", "Penaeidae", ["penaeid", "penaeids", "penaeid shrimp", "penaeid shrimps", "Penaeidae"], [], None),
    "penaeus": ("genus", "Penaeus", ["Penaeus"], ["Litopenaeus", "Fenneropenaeus", "Marsupenaeus"], None),
    "whiteleg_shrimp": ("species", "Penaeus vannamei", ["whiteleg shrimp", "white-leg shrimp", "Pacific white shrimp", "Penaeus vannamei", "Penaeus (Litopenaeus) vannamei"], ["Litopenaeus vannamei"], 377748),
    "penaeus_monodon": ("species", "Penaeus monodon", ["black tiger shrimp", "giant tiger prawn", "Penaeus monodon"], [], None),
    "penaeus_japonicus": ("species", "Penaeus japonicus", ["kuruma prawn", "kuruma shrimp", "Penaeus japonicus"], ["Marsupenaeus japonicus"], None),
    "penaeus_chinensis": ("species", "Penaeus chinensis", ["fleshy prawn", "Chinese white shrimp", "Penaeus chinensis"], ["Fenneropenaeus chinensis"], None),
    "xiphopenaeus_kroyeri": ("species", "Xiphopenaeus kroyeri", ["Atlantic seabob", "seabob shrimp", "Xiphopenaeus kroyeri"], [], None),
    "macrobrachium_rosenbergii": ("species", "Macrobrachium rosenbergii", ["giant freshwater prawn", "giant river prawn", "Macrobrachium rosenbergii"], [], None),
    "palinuridae": ("family", "Palinuridae", ["spiny lobsters", "spiny lobster", "Palinuridae"], [], None),
    "panulirus_interruptus": ("species", "Panulirus interruptus", ["California spiny lobster", "Panulirus interruptus"], [], None),
    "ostreidae": ("family", "Ostreidae", ["oysters", "Ostreidae"], [], None),
    "ostrea_lurida": ("species", "Ostrea lurida", ["Olympia oyster", "Ostrea lurida"], [], None),
}
# (child, parent, status). status 'verified' = checked against WoRMS/OBIS for v1; 'pending' = needs ontology-sync.
TAXON_EDGES = [
    ("salmo_salar", "salmo", "verified"), ("salmo", "salmonidae", "verified"),
    ("salmo_trutta", "salmo", "pending"),
    ("oncorhynchus_mykiss", "oncorhynchus", "pending"), ("oncorhynchus", "salmonidae", "pending"),
    *((k, "oncorhynchus", "pending") for k in ("oncorhynchus_kisutch", "oncorhynchus_tshawytscha", "oncorhynchus_nerka", "oncorhynchus_keta", "oncorhynchus_gorbuscha")),
    ("salvelinus_alpinus", "salvelinus", "pending"), ("salvelinus", "salmonidae", "pending"),
    *((k, "thunnus", "pending") for k in ("thunnus_albacares", "thunnus_obesus", "thunnus_alalunga", "thunnus_thynnus", "thunnus_maccoyii", "thunnus_orientalis")),
    # WoRMS (checked 2026-12-17): Scombridae > Scombrinae > Thunnus / Katsuwonus; there is no tribe Thunnini.
    ("thunnus", "scombridae", "pending"), ("katsuwonus", "scombridae", "pending"),
    ("katsuwonus_pelamis", "katsuwonus", "pending"),
    ("rastrelliger_kanagurta", "scombridae", "pending"), ("scomberomorus_commerson", "scombridae", "pending"),
    ("kajikia_audax", "istiophoridae", "pending"), ("istiophorus_platypterus", "istiophoridae", "pending"),
    ("seriola_dumerili", "seriola", "pending"), ("seriola_rivoliana", "seriola", "pending"),
    ("whiteleg_shrimp", "penaeus", "pending"), ("penaeus_monodon", "penaeus", "pending"),
    ("penaeus_japonicus", "penaeus", "pending"), ("penaeus_chinensis", "penaeus", "pending"),
    ("penaeus", "penaeidae", "pending"), ("xiphopenaeus_kroyeri", "penaeidae", "pending"),
    ("penaeidae", "decapoda", "pending"), ("palinuridae", "decapoda", "pending"),
    ("macrobrachium_rosenbergii", "decapoda", "pending"),
    ("panulirus_interruptus", "palinuridae", "pending"), ("ostrea_lurida", "ostreidae", "pending"),
]
# Generic nouns: valid as query values; in documents they are anaphors that must resolve to a
# unique, compatible specific taxon in context (never emitted as an event value on their own).
GENERIC = {"salmon": "salmonidae", "trout": "salmonidae", "charr": "salvelinus", "tuna": "scombridae", "tunas": "scombridae",
           "shrimp": "decapoda", "shrimps": "decapoda", "prawn": "decapoda", "prawns": "decapoda",
           "lobster": "decapoda", "lobsters": "decapoda", "oyster": "ostreidae", "amberjack": "seriola"}
ANAPHORS = ["fish", "fishes", "individuals", "animals", "specimens", "juveniles", "smolts", "post-smolts", "postsmolts",
            "parr", "fry", "fingerlings", "larvae", "postlarvae", "post-larvae", "broodstock", "brood fish", "broodfish",
            "breeders", "spawners", "males", "females", "eggs", "embryos", "alevins", "offspring", "progeny",
            "the species", "this species", "catches"]

# Regions: key -> (type, names, extra). Types used for disjointness: ocean basins are mutually
# disjoint; point-like places (port, facility, site) are disjoint from each other.
REGIONS = {
    "indian": ("ocean", ["Indian Ocean"], {}),
    "atlantic": ("ocean", ["Atlantic Ocean"], {}),
    "pacific": ("ocean", ["Pacific Ocean"], {}),
    "arctic": ("ocean", ["Arctic Ocean"], {}),
    "southern_ocean": ("ocean", ["Southern Ocean"], {}),
    "west_indian": ("fao_area", ["western Indian Ocean", "west Indian Ocean", "FAO area 51", "FAO Area 51"], {"fao_area": "51"}),
    "east_indian": ("fao_area", ["eastern Indian Ocean", "east Indian Ocean", "FAO area 57", "FAO Area 57"], {"fao_area": "57"}),
    "northeast_atlantic": ("fao_area", ["north-east Atlantic", "northeast Atlantic", "north-eastern Atlantic", "northeastern Atlantic", "Northeast Atlantic Ocean", "FAO area 27", "FAO Area 27"], {"fao_area": "27"}),
    "northwest_atlantic": ("fao_area", ["northwest Atlantic", "north-west Atlantic", "northwestern Atlantic", "FAO area 21", "FAO Area 21"], {"fao_area": "21"}),
    "north_atlantic": ("region", ["North Atlantic", "North Atlantic Ocean"], {}),
    "south_atlantic": ("region", ["South Atlantic", "South Atlantic Ocean"], {}),
    "western_central_pacific": ("region", ["western and central Pacific Ocean", "western and central Pacific", "Western Central Pacific", "WCPO", "FAO area 71", "FAO Area 71"], {"fao_area": "71"}),
    "eastern_pacific": ("region", ["eastern Pacific Ocean", "eastern Pacific", "Eastern Tropical Pacific", "eastern tropical Pacific"], {}),
    "north_pacific": ("region", ["North Pacific", "North Pacific Ocean"], {}),
    "south_pacific": ("region", ["South Pacific", "South Pacific Ocean"], {}),
    "north_sea": ("sea", ["North Sea"], {}),
    "baltic_sea": ("sea", ["Baltic Sea"], {}),
    "bering_sea": ("sea", ["Bering Sea"], {}),
    "mediterranean": ("sea", ["Mediterranean Sea", "Mediterranean"], {}),
    "norway": ("country", ["Norway"], {}), "chile": ("country", ["Chile"], {}), "ecuador": ("country", ["Ecuador"], {}),
    "china": ("country", ["China"], {}), "seychelles": ("country", ["Seychelles"], {}), "guyana": ("country", ["Guyana"], {}),
    "oman": ("country", ["Oman", "Sultanate of Oman"], {}), "sri_lanka": ("country", ["Sri Lanka"], {}),
    "maldives": ("country", ["Maldives"], {}), "peru": ("country", ["Peru"], {}), "croatia": ("country", ["Croatia"], {}),
    "taiwan": ("country", ["Taiwan"], {}), "vietnam": ("country", ["Vietnam", "Viet Nam"], {}),
    "usa": ("country", ["United States", "USA", "U.S."], {}),
    "california": ("state", ["California"], {}), "oregon": ("state", ["Oregon"], {}), "washington_state": ("state", ["Washington State"], {}),
    "chesapeake_bay": ("region", ["Chesapeake Bay"], {}), "san_francisco_bay": ("region", ["San Francisco Bay"], {}),
    "port_victoria": ("port", ["Port Victoria"], {}), "nanfangao": ("port", ["Nanfangao", "Nanfang-ao"], {}),
    "gudmundset": ("site", ["Gudmundset"], {}), "hjelvik": ("facility", ["Hjelvik Settefisk"], {}),
}
# (child, parent, source, status). Only 'within' edges license geographic inference.
REGION_EDGES = [
    ("west_indian", "indian", "fao_areas", "verified"), ("northeast_atlantic", "atlantic", "fao_areas", "verified"),
    ("east_indian", "indian", "fao_areas", "pending"), ("northwest_atlantic", "north_atlantic", "fao_areas", "pending"),
    ("northeast_atlantic", "north_atlantic", "curated", "pending"),
    ("north_atlantic", "atlantic", "curated", "pending"), ("south_atlantic", "atlantic", "curated", "pending"),
    ("western_central_pacific", "pacific", "curated", "pending"), ("eastern_pacific", "pacific", "curated", "pending"),
    ("north_pacific", "pacific", "curated", "pending"), ("south_pacific", "pacific", "curated", "pending"),
    ("north_sea", "northeast_atlantic", "fao_areas", "pending"), ("baltic_sea", "northeast_atlantic", "fao_areas", "pending"),
    ("bering_sea", "north_pacific", "curated", "pending"),
    ("california", "usa", "curated", "pending"), ("oregon", "usa", "curated", "pending"), ("washington_state", "usa", "curated", "pending"),
    ("chesapeake_bay", "usa", "curated", "pending"), ("san_francisco_bay", "california", "curated", "pending"),
    ("port_victoria", "seychelles", "curated", "pending"), ("nanfangao", "taiwan", "curated", "pending"),
    ("gudmundset", "norway", "curated", "pending"), ("hjelvik", "norway", "curated", "pending"),
]
GEARS = {
    "purse_seine": (["purse seine", "purse-seine", "purse seines", "purse seiners", "purse seiner"], "PS"),
    "longline": (["longline", "longlines", "long-line", "long-lines", "longliners", "longliner", "pelagic longline", "drifting longline", "set longline", "bottom longline"], "LL"),
    "trawl": (["trawl", "trawls", "trawling", "trawlers", "trawler", "bottom trawl", "midwater trawl", "otter trawl"], "TX"),
    "gillnet": (["gillnet", "gillnets", "gill net", "gill nets", "gill-net", "driftnet", "driftnets", "drift net", "set net", "set nets"], "GN"),
    "pole_and_line": (["pole-and-line", "pole and line", "pole and line fishing"], "LHP"),
    "handline": (["handline", "handlines", "hand line", "hand lines", "hook and line", "hook-and-line"], "LHP"),
    "trap": (["fish trap", "fish traps", "traps", "trap fishery", "pots", "pot fishery", "creel", "creels"], "FPO"),
    "beach_seine": (["beach seine", "beach seines"], "SB"),
    "dredge": (["dredge", "dredges", "dredging"], "DRB"),
}
SYSTEMS = {
    "sea_cage": ["sea cage", "sea cages", "sea-cage", "net pen", "net pens", "net-pen", "sea pen", "sea pens", "marine cage", "marine cages", "cage farm", "cage farms"],
    "pond": ["pond", "ponds", "earthen pond", "earthen ponds"],
    "tank": ["tank", "tanks", "flow-through tank", "flow-through tanks"],
    "raceway": ["raceway", "raceways"],
    "ras": ["recirculating aquaculture system", "recirculating aquaculture systems", "recirculation aquaculture system", "RAS"],
    "land_based": ["land-based facility", "land-based farm", "land-based farms", "land-based facilities"],
    "biofloc": ["biofloc", "biofloc system", "biofloc systems"],
}
# Measured quantities (observation role 'quantity').
QUANTITIES = {
    "growth": ["growth", "growth rate", "specific growth rate", "SGR", "weight gain", "body weight", "final weight", "fork length", "total length", "body length", "condition factor", "weighed"],
    "survival": ["survival", "mortality", "survival rate", "mortality rate"],
    "health": ["health", "welfare", "lesions", "haematology", "hematology", "hematological", "haematological", "blood parameters", "plasma"],
    "feeding": ["feed intake", "feed conversion ratio", "FCR", "feed conversion", "feeding rate"],
    "stress": ["stress", "cortisol", "stress response"],
    "catch_rate": ["CPUE", "catch per unit effort", "catch rate", "catch rates", "catch-per-unit-effort"],
    "microbiota": ["microbiota", "microbial community", "microbial communities", "microbiome", "prokaryotic communities", "bacterial community", "bacterial communities"],
}


def build():
    taxa = {k: {"rank": r, "accepted": a, "names": n, "synonyms": s, "aphia_id": i} for k, (r, a, n, s, i) in TAXA.items()}
    edges = []
    for child, parent, status in TAXON_EDGES:
        src, date = ("worms", V1_DATE) if status == "verified" else ("curated", None)
        edges.append({"child": child, "parent": parent, "relation": "taxon_parent", "source": src,
                      "retrieved": date, "status": status,
                      "note": "ancestor in WoRMS classification; intermediate ranks may be omitted"})
    for child, parent, src, status in REGION_EDGES:
        edges.append({"child": child, "parent": parent, "relation": "within", "source": src,
                      "retrieved": V1_DATE if status == "verified" else None, "status": status})
    out = {
        "schema": 2, "version": "2026-12-v2.1",
        "sources": SOURCES,
        "taxa": taxa, "generic_taxa": GENERIC, "anaphors": ANAPHORS,
        "regions": {k: {"type": t, "names": n, **x, "mrgid": None} for k, (t, n, x) in REGIONS.items()},
        "disjoint_region_roots": ["indian", "atlantic", "pacific", "arctic", "southern_ocean"],
        "point_region_types": ["port", "facility", "site"],
        "gears": {k: {"names": n, "isscfg": c} for k, (n, c) in GEARS.items()},
        "systems": {k: {"names": n} for k, n in SYSTEMS.items()},
        "quantities": {k: {"names": n} for k, n in QUANTITIES.items()},
        "edges": edges,
        "inference_relations": {"taxon": ["taxon_parent"], "geo": ["within"]},
        "area_roles": ["observed_at", "reared_at", "fished_in", "landed_at", "origin", "destination"],
    }
    path = ROOT / "config" / "ontology.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", path, "|", len(taxa), "taxa,", len(out["regions"]), "regions,", len(edges), "edges")


if __name__ == "__main__":
    build()
