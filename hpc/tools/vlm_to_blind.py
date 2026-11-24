"""Turn vision-language-model answers (vlm_geo.py JSONL) into the blind-answer format, for the rows of a blind sample (map.json), so score_blind.py can compare
them with other readers on the same photos.   .venv/bin/python hpc/tools/vlm_to_blind.py <map.json> <answers.jsonl> <out.json>"""
import sys, json, re
M = json.load(open(sys.argv[1])); inv = {v: k[:-4] for k, v in M.items()}; out = []
B = ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")
def parse(raw):
    t = re.sub(r"^```(?:json)?", "", raw.strip()).strip(); t = re.sub(r"```$", "", t).strip(); m = re.search(r"\{.*\}", t, re.S)
    try: return json.loads(m.group(0))
    except Exception: return {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    if r["row"] not in inv: continue
    d = parse(r["raw"]); b = str(d.get("borough", "")).strip()
    b = next((x for x in B if x.lower() == b.lower()), "Queens" if not b else b)
    conf = str(d.get("confidence", "low")).lower(); p = {"high": 0.85, "medium": 0.6}.get(conf, 0.4)
    probs = {x: (p if x == b else (1 - p) / 4) for x in B}
    try: lat, lon = float(d.get("lat")), float(d.get("lon"))
    except Exception: lat, lon = 40.7, -73.9
    out.append(dict(id=inv[r["row"]], text=d.get("text", []), clues=d.get("street", ""), borough=b, probs=probs, neighborhood=str(d.get("neighborhood", "")), lat=lat, lon=lon, basis=str(d.get("basis", "style")), confidence=conf))
out.sort(key=lambda a: a["id"]); json.dump(out, open(sys.argv[3], "w")); print(len(out), "answers of the blind sample")
