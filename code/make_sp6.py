"""Builds the final submission sp6 (public LB 0.78391) from the trained members and the reader answers.
  python code/make_sp6.py                      (NYCG_ROOT = project folder with data/, features/ and the members; Colab: a Drive folder)
  python code/make_sp6.py --base_csv X.csv     (skip steps 1-2: only apply the reader replacements to an existing ensemble output)
Steps:
  1. reader answers -> gate member: every candidate x P_reader(borough) * (floor + (1 - floor) * exp(-d / lam)), d = distance to
     the reader's point; (lam km, floor) per answer kind: text / landmark --sp_ev, style high / medium --sp_hm, style low --sp_lo
  2. the s9a ensemble (members_s9a.py) decoded with that gate                       -> <out_dir>/<name>_base.csv
  3. replacements: reader cites text / a landmark, confidence high / medium, p(borough) >= 0.75 -> <out_dir>/sub_<name>.csv"""
import os, sys, glob, argparse, tempfile, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); sys.path.insert(0, HERE)
from members_s9a import s9a

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="sp6")
ap.add_argument("--sp_ev", default="1,0.03"); ap.add_argument("--sp_hm", default="2,0.2"); ap.add_argument("--sp_lo", default="0")
ap.add_argument("--answers", default=os.path.join(REPO, "reader/answers/test1_answers_*.json"))
ap.add_argument("--map", default=os.path.join(REPO, "reader/test123_map.json"))
ap.add_argument("--out_dir", default=os.path.join(REPO, "submissions"))
ap.add_argument("--work", default=None, help="scratch folder (default: a temp folder on the local disk)")
ap.add_argument("--base_csv", help="use this ensemble output instead of running steps 1-2")
a = ap.parse_args()
work = a.work or tempfile.mkdtemp(prefix="nycg_"); os.makedirs(work, exist_ok=True); os.makedirs(a.out_dir, exist_ok=True)


def run(*args, env=None):
    print("$", " ".join(os.path.basename(x) if x.endswith(".py") else x for x in args), flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True, env=dict(os.environ, **(env or {})))


base = a.base_csv
if not base:
    from geo_features import ROOT
    # 1. gate member
    run(f"{HERE}/reader_gate_json_sp.py", a.map, a.answers, f"{work}/gate")
    gate = f"{work}/gate_dir"
    run(f"{HERE}/mk_reader_gate_sp.py", gate, *sorted(glob.glob(f"{work}/gate_*.json")), env={"SP_EV": a.sp_ev, "SP_HM": a.sp_hm, "SP_LO": a.sp_lo})
    # 2. ensemble decode: link the members into one folder (links on the local disk, files stay on Drive)
    members = s9a(ROOT); print(f"{len(members)} members (the final ensemble had 111)", flush=True)
    md = f"{work}/members"; os.makedirs(md, exist_ok=True)
    for alias, path, _ in members: os.symlink(path, f"{md}/{alias}.npz")
    weights = [f"{al}={w:g}" for al, _, w in members if w != 1]
    run(f"{HERE}/predict_ens.py", "--merge_dir", md, "--out", f"{a.name}_base", "--out_dir", a.out_dir,
        "--nn_temp", "0.02", "--nn_weight", "0.7", "--orient", "10", "--vpr", "4",
        "--gate_dir", gate, "--gate", "1", "--gate_cells", "1", "--weights", *weights)
    base = f"{a.out_dir}/{a.name}_base.csv"
# 3. replacements
run(f"{HERE}/apply_reader.py", base, f"{a.out_dir}/sub_{a.name}.csv", a.map, a.answers)
print("done ->", f"{a.out_dir}/sub_{a.name}.csv")
