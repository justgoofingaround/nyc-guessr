"""Reader answers -> compact chunks <out_prefix>_<k>.json (<= 1000 queries each, ~50 KB: big uploads through the portal fail) for
scripts/mk_reader_gate_sp.py. Each entry: [row, P(Bronx), P(Brooklyn), P(Manhattan), P(Queens), P(Staten Island), lat, lon, kind]
with kind "e" = basis text / landmark, "h" = style with confidence high / medium, "l" = style low. Tiny; laptop.
  .venv/bin/python hpc/tools/reader_gate_json_sp.py <map.json> '<answers glob>' <out_prefix>"""
import sys, json, glob
B = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]; M = json.load(open(sys.argv[1])); out = {}
for f in sorted(glob.glob(sys.argv[2])):
    for a in json.load(open(f)):
        k = a.get("id", "") + ".jpg"
        if k not in M: continue
        p = a.get("probs", {}); s = sum(float(v) for v in p.values() if isinstance(v, (int, float))) or 0
        if s <= 0: continue
        try: lat, lon = round(float(a.get("lat")), 5), round(float(a.get("lon")), 5)
        except (TypeError, ValueError): lat = lon = None
        kind = "e" if a.get("basis") in ("text", "landmark") else ("h" if a.get("confidence") in ("high", "medium") else "l")
        out[M[k]] = [round(float(p.get(b, 0) or 0) / s, 4) for b in B] + [lat, lon, kind]
rows = [[r] + v for r, v in sorted(out.items())]
for i in range(0, len(rows), 1000):
    json.dump(rows[i:i + 1000], open(f"{sys.argv[3]}_{i // 1000}.json", "w"), separators=(",", ":"))
print(len(rows), "answers ->", f"{sys.argv[3]}_*.json ({(len(rows) + 999) // 1000} files)")
