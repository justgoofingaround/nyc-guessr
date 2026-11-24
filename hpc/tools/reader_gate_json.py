"""All test reader answers -> [{"row", "probs"}] for scripts/mk_reader_gate.py (borough order of geo_heads.BOROUGHS). Tiny; laptop.
  .venv/bin/python hpc/tools/reader_gate_json.py <map.json> '<answers glob>' <out.json>"""
import sys, json, glob
B = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]; M = json.load(open(sys.argv[1])); out = {}
for f in sorted(glob.glob(sys.argv[2])):
    for a in json.load(open(f)):
        k = a.get("id", "") + ".jpg"
        if k not in M: continue
        p = a.get("probs", {}); s = sum(float(v) for v in p.values() if isinstance(v, (int, float))) or 0
        if s <= 0: continue
        out[M[k]] = [float(p.get(b, 0) or 0) / s for b in B]
json.dump([{"row": r, "probs": v} for r, v in sorted(out.items())], open(sys.argv[3], "w")); print(len(out), "answers ->", sys.argv[3])
