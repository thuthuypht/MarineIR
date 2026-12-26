"""Verify the two event-based table columns against the independent RDF representation."""
from pathlib import Path
import csv
import json
from rdflib import Graph, Namespace


HERE = Path(__file__).resolve().parent
EX = Namespace("https://example.org/marine-events/")


def query_text(roles, inferred):
    triples = ["?document ex:reports ?event .", "?event a ?event_type ."]
    for role in roles:
        if role == "event_type":
            continue
        predicate = f"ex:{role}"
        if role == "taxon" and inferred:
            predicate += "/ex:taxonParent*"
        triples.append(f"?event {predicate} ?{role} .")
    return f"PREFIX ex: <{EX}> ASK WHERE {{\n" + "\n".join(triples) + "\n}"


def main():
    graph = Graph().parse(HERE / "events.ttl", format="turtle")
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    with (HERE / "observed.tsv").open(encoding="utf-8") as file:
        observed = {r["query"]: r for r in csv.DictReader(file, delimiter="\t")}
    total = 0
    for q in cases["queries"]:
        bindings = {role: EX[value] for role, value in q["roles"].items()}
        bindings["document"] = EX[q["doc"]]
        for inferred, column in [(False, "event_direct"), (True, "event_inferred")]:
            result = graph.query(query_text(q["roles"], inferred), initBindings=bindings)
            if int(result.askAnswer) != int(observed[q["id"]][column]):
                raise ValueError(f'RDF disagreement for {q["id"]} in {column}')
            total += 1
    print(f"SPARQL agreed on {total} event-based decisions for the six checks.")


if __name__ == "__main__":
    main()
