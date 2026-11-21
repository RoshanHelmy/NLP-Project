import json, sys
from pathlib import Path

data, domain = Path(sys.argv[1]), sys.argv[2]
d = data / "track1_tempo" / domain
for name in ["documents.jsonl", "examples_train.jsonl"]:
    with open(d / name, encoding="utf-8") as f:
        r = json.loads(f.readline())
    print(name, "->", {k: str(v)[:150] for k, v in r.items()})
print("qrels line:", open(d / "qrels_train.txt").readline())