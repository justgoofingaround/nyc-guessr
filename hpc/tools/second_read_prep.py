"""Second, independent reading of the photos where the first reader cited text / a landmark but failed the replacement rule
(evidence + confidence low, or own borough probability < 0.75; 161 photos in t_0000-t_3999). Copies those sheets under NEW neutral names
(s_000..) into a folder OUTSIDE the repo (so the readers do not load the project's CLAUDE.md) and writes one prompt per chunk.
  .venv/bin/python hpc/tools/second_read_prep.py [work_dir=~/nycg_second] [chunk=18]
Then: bash hpc/tools/second_read_run.sh ; then hpc/tools/apply_second.py"""
import os, sys, json, glob, shutil, random
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/nycg_second"); CH = int(sys.argv[2]) if len(sys.argv) > 2 else 18
M = json.load(open(os.path.join(REPO, "reader/test123_map.json")))
sel = []
for f in sorted(glob.glob(os.path.join(REPO, "reader/test1_answers_[0-3]*.json"))):
    for a in json.load(open(f)):
        if a.get("id", "") + ".jpg" not in M or a.get("basis") not in ("text", "landmark"): continue
        p = a.get("probs", {}); s = sum(float(v) for v in p.values()) or 1; pm = max(float(v) for v in p.values()) / s
        if a.get("confidence") in ("high", "medium") and pm >= 0.75: continue          # already replaced in r7 / sp6
        sel.append(a["id"])
sel = sorted(set(sel)); random.Random(7).shuffle(sel)
os.makedirs(os.path.join(W, "sheets"), exist_ok=True); os.makedirs(os.path.join(W, "prompts"), exist_ok=True)
mp = {}
for i, t in enumerate(sel):
    s = f"s_{i:03d}"; shutil.copyfile(os.path.join(REPO, "reader/sheets_t", t + ".jpg"), os.path.join(W, "sheets", s + ".jpg"))
    mp[s + ".jpg"] = {"row": M[t + ".jpg"], "first": t}
json.dump(mp, open(os.path.join(W, "map.json"), "w"), indent=0)
T = open(os.path.join(REPO, "reader/PROMPT.txt")).read(); D = os.path.join(W, "sheets"); n = 0
for i in range(0, len(sel), CH):
    e = min(i + CH, len(sel)) - 1; first, last = f"s_{i:03d}", f"s_{e:03d}"
    p = (T.replace("{DIR}", D).replace("{FIRST}", first).replace("{LAST}", last).replace("{N}", str(e - i + 1))
          .replace("{OUT}", os.path.join(W, f"answers_{first}.json")).replace("{EXAMPLE}", first))
    open(os.path.join(W, "prompts", f"p_{first}.txt"), "w").write(p); n += 1
print(f"{len(sel)} photos -> {W}/sheets (s_000..s_{len(sel) - 1:03d}), {n} prompts in {W}/prompts, key {W}/map.json")
