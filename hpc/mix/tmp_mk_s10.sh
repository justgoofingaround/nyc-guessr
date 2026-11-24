# source tmp_mk_s10.sh   (lib.sh sourced, cwd $ROOT): tmp_mk_s9.sh (same members, same env: NAME TR WS SBW W4 ... EXTRA) with the LABEL-FREE decode:
# every self-trained member gets the pseudo-label file it was trained with (predict_ens.py --labels); on the queries it had a label for it only repeats that label, so there
# its weight is multiplied by LF (default 0). Queries whose label-free members hold less than LF_MIN (0.15) of the weight keep all members (the confident half: only plain
# members are label-free there). 60/40 split, 20 members: 1.995 -> 1.941 km at LF=0, 1.950 at 0.25 (scripts/echo40.py). LF=1 switches it off (= tmp_mk_s9.sh).
# EXTRA_LABELS: more "alias=npz" pairs for members given in EXTRA.
P=$ROOT/pseudo
labs() { local f=$1 a; shift; for a in "$@"; do printf '%s ' "$a=$f"; done; }
LABELS="$(labs $P/test_r1.npz m231 m232 m233 $(seq -f 'm%g' 300 311)) $(labs $P/test_r2_f75.npz $(seq -f 'm%g' 412 423)) $(labs $P/test_r3_f75.npz m241 m242 m243 m244)"
LABELS="$LABELS $(labs $P/test_r4_f75.npz $(seq -f 'm%g' 524 529)) $(labs $P/test_r4_f100.npz m530 m531 m532) $(labs $P/test_r5_f75.npz m636 m637 m638 m642 m643 m644 m251 m253) $(labs $P/test_r5_f100.npz m639 m640 m641 m645 m646 m647)"
LABELS="$LABELS $(labs $P/test_r6_f75.npz m760 m761 m762 m766 m767 m768 m772 m773 m774) $(labs $P/test_r6_f50.npz m769 m770 m771 m775 m776 m777)"
for d in 0 1 2 3 4 5 6 7 8; do LABELS="$LABELS $(labs $P/test_r6_f75.npz m$((800 + 10 * d)) m$((801 + 10 * d))) $(labs $P/test_r6_f50.npz m$((802 + 10 * d)) m$((803 + 10 * d)))"; done   # single-backbone heads: m0, m1 f75; m2, m3 f50
LABELS="$LABELS $EXTRA_LABELS"; LF=${LF:-0}; NAME=${NAME:-s10a}
source $ROOT/tmp_mk_s9.sh
