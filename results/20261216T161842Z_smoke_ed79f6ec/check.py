"""Recompute the six logical examples in the manuscript using the standard library."""
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def taxon_matches(observed, requested, parents):
    seen = set()
    while observed is not None and observed not in seen:
        if observed == requested:
            return True
        seen.add(observed)
        observed = parents.get(observed)
    return False


def supported_event(events, required, parents):
    for event in events:
        roles = event["roles"]
        matches = []
        for role, requested in required.items():
            observed = roles.get(role)
            if role == "taxon":
                matches.append(taxon_matches(observed, requested, parents))
            else:
                matches.append(observed == requested)
        if all(matches):
            return event
    return None


def main():
    data = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    rows, latex = [], []
    for query in data["queries"]:
        events = data["events"][query["doc"]]
        required = query["roles"]
        inventory = {value for event in events for value in event["roles"].values()}
        flat = set(required.values()).issubset(inventory)
        direct = supported_event(events, required, {})
        inferred = supported_event(events, required, data["parents"])
        flags = [int(flat), int(direct is not None), int(inferred is not None)]
        if flags != query["expected"]:
            raise ValueError(f'{query["id"]}: observed {flags}, expected {query["expected"]}')
        locator_ids = inferred["evidence"] if inferred else []
        for key in locator_ids:
            assert key in data["sources"][query["doc"]]["locators"]
        rows.append([query["id"], *flags, inferred["id"] if inferred else "",
                     ",".join(locator_ids)])
        latex.append(" & ".join([query["id"], query["label"], *map(str, flags)]) + r" \\")
    with (HERE / "observed.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(["query", "flat", "event_direct", "event_inferred",
                         "supporting_event", "article_evidence"])
        writer.writerows(rows)
    table_macro = "\\newcommand{\\eventcheckrows}{%\n" + "\n".join(latex) + "%\n}\n"
    (HERE / "rows.tex").write_text(table_macro, encoding="utf-8")
    print(f"Reproduced {len(rows)} query-document checks.")


if __name__ == "__main__":
    main()
