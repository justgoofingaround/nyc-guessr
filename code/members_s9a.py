"""The final ensemble "s9a": which member files go into it and with what weight.
Each member is ROOT/<folder>/m<k>.npz (made by predict_ens.py --save_dir or finetune_geo.py --out, see MEMBERS.md).
Members are linked into one folder under an alias m<number>; predict_ens.py --merge_dir decodes them in alias order.
Missing files are skipped (the original recipe used only the files that existed), so check the printed count: 111.
  python code/members_s9a.py            -> prints the list and the count for $NYCG_ROOT"""
import os

# single-backbone heads frozen/sb_<token set>_ps6/m0..m5: (token set, weight before the WS factor); aliases m800 + 10 * position + i
SBW = [("pel_ft3", 4), ("pel_ft3b", 4), ("pel_ft5", 4), ("peg", 2), ("dv3_ft3", 2), ("dv3_ft1", 2), ("dv3_ft5", 2), ("dv2_ft3", 0), ("dv2_ft1", 0)]


def s9a(root, ws=2):
    """[(alias, path, weight)] in the order of the original recipe."""
    out = []

    def add(path, weight, alias=None):
        if os.path.exists(path): out.append((alias or os.path.basename(path)[:-4], path, weight))

    b, r, f = f"{root}/bundle", f"{root}/runs", f"{root}/frozen"
    for i in range(12): add(f"{b}/v9/full_frozen/m{i}.npz", 1)                       # 12 heads on 4x4 token grids (Colab v9)
    add(f"{b}/v10/full_ft/m101.npz", 3); add(f"{b}/v11/full_ft/m102.npz", 3)          # PE-L@336 end-to-end fine-tunes
    for run, m, w in [("p_pel448_e4", 201, 2), ("p_pel448_e4_s2", 204, 2), ("p_dv2_518_e4", 202, 3), ("p_dv3_512_e4", 203, 3),     # LP-FT fine-tunes
                      ("p_pel448_e11", 211, 2), ("p_dv2_518_e10", 212, 3), ("p_dv3_512_e10", 213, 3), ("p_pel448_g8", 221, 2), ("p_dv3_512_g8", 223, 2),
                      ("p_pel448_g8_ps", 231, 3), ("p_dv2_518_e4_ps", 232, 3), ("p_dv3_512_g8_ps", 233, 3)]:                    # + self-trained (round 1)
        add(f"{r}/{run}/m{m}.npz", w)
    i = 0                                                                             # six-backbone 8x8 heads, self-trained round 1
    while os.path.exists(f"{f}/six8_full_ps1/m{i}.npz"): add(f"{f}/six8_full_ps1/m{i}.npz", 2, f"m{300 + i}"); i += 1
    for i in range(12, 24): add(f"{f}/six8_full_ps2/m{i}.npz", 2, f"m{400 + i}")     # round 2
    for i in range(24, 30): add(f"{f}/six8_full_ps4/m{i}.npz", 2, f"m{500 + i}")     # round 4 (75% labels only)
    for i in (36, 37, 38, 42, 43, 44): add(f"{f}/six8_full_ps5/m{i}.npz", 2, f"m{600 + i}")   # round 5 (75% / 50% labels)
    for run in ("p_pel448_g8_ps3/m241", "p_dv2_518_e4_ps3/m242", "p_dv3_512_g8_ps3/m243", "p_pel448_e4_ps3/m244",       # self-trained fine-tunes
                "p_pel448_g8_ps5/m251", "p_dv2_518_e4_ps6/m252", "p_dv3_512_g8_ps5/m253", "p_pel448_e4_ps6/m254"):
        add(f"{r}/{run}.npz", 3)
    for d, lo, hi in (("six8ft3_full_ps6", 60, 71), ("six8ftb_full_ps6", 72, 83), ("six8ftc_full_ps7", 84, 95)):       # heads on fine-tuned tokens
        for i in range(lo, hi + 1): add(f"{f}/{d}/m{i}.npz", 2, f"m{700 + i}")
    for pos, (tokens, w) in enumerate(SBW):                                           # single-backbone heads
        if w * ws:
            for i in range(6): add(f"{f}/sb_{tokens}_ps6/m{i}.npz", w * ws, f"m{800 + 10 * pos + i}")
    aliases = [a for a, _, _ in out]; assert len(aliases) == len(set(aliases)), "duplicate member alias"
    return out


if __name__ == "__main__":
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from geo_features import ROOT
    M = s9a(ROOT)
    for a, p, w in M: print(f"{a:6s} x{w:g}  {os.path.relpath(p, ROOT)}")
    print(f"{len(M)} members, total weight {sum(w for *_, w in M):g} (the final ensemble had 111)")
