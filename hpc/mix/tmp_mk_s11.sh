# source tmp_mk_s11.sh   (lib.sh sourced, cwd $ROOT): the s9a members (tmp_mk_s9.sh, through tmp_mk_s10.sh for the label files) + CROSS-FITTED generation 2
# (frozen/x7_0, frozen/x7_1: heads trained with one half of the r7 labels, hpc/queue/k0_x7_*.task) + the generation-2 PE-L singles with all r7 labels (frozen/sb_pel_*_ps7).
# env: NAME (s11a) | TR (2; empty = no query pool) | WS (2) | LF (1 = plain decode; 0 / 0.25 = label-free decode, see tmp_mk_s10.sh) | LF_MIN
#      X7: ids of the x7 heads to use (default 0..31, those that exist) | weights, 0 leaves the group out: WP (8) pair / triple heads m0-m9 m22-m31, WX (8) PE-L singles m10-m13 m18-m21,
#      WA7 (4) six backbones with three fine-tuned m14 m15, WZ (2) six frozen backbones m16 m17, WG (8) generation-2 singles with all r7 labels
x7() { local i w; for i in ${X7:-0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31}; do if [ $i -le 9 ]; then w=${WP:-8}; elif [ $i -le 13 ]; then w=${WX:-8}; elif [ $i -le 15 ]; then w=${WA7:-4}; elif [ $i -le 17 ]; then w=${WZ:-2}; elif [ $i -le 21 ]; then w=${WX:-8}; else w=${WP:-8}; fi
  [ "$w" = 0 ] || { [ -f $ROOT/frozen/x7_$((i % 2))/m$i.npz ] && printf '%s ' "m$((900 + i))@$ROOT/frozen/x7_$((i % 2))/m$i.npz=$w"; }; done; }
g7() { local t i n=0; for t in pel_ft5 pel_ft3 pel_ft3b; do for i in 4 5; do [ "${WG:-8}" = 0 ] || { [ -f $ROOT/frozen/sb_${t}_ps7/m$i.npz ] && printf '%s ' "m$((950 + n))@$ROOT/frozen/sb_${t}_ps7/m$i.npz=${WG:-8}"; }; n=$((n + 1)); done; done; }
EXTRA="$EXTRA $(x7) $(g7)"
EXTRA_LABELS="$EXTRA_LABELS $(for i in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31; do printf '%s ' "m$((900 + i))=$ROOT/pseudo/test_r7_f75_x$((i % 2)).npz"; done) $(for n in 0 1 2 3 4 5; do printf '%s ' "m$((950 + n))=$ROOT/pseudo/test_r7_f75.npz"; done)"
LF=${LF:-1}; NAME=${NAME:-s11a}; TR=${TR-2}; WS=${WS:-2}
source $ROOT/tmp_mk_s10.sh
