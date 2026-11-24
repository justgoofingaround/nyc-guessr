# source ensemble/mix_s9.sh   (lib.sh sourced, cwd $ROOT): the s8a members (s7c + round-5 heads + round-3 fine-tunes) + round-5 fine-tunes + the heads on FINE-TUNED tokens that exist
# env: NAME (s9a) | TR: query-pool factor (empty = off) | weights, 0 leaves the group out: W4 (2) round-4 heads, W5 (2) round-5 heads, W3 (3) round-3 fine-tunes m241-m244,
#      W5F (3) round-5 fine-tunes m251 / m253, WA (2) FT-token heads family a (frozen/six8ft3_full_ps6), WB (2) family b (frozen/six8ftb_full_ps6), WC (2) family c (frozen/six8ftc_full_ps7)
#      WS (1) x SBW: single-backbone heads (frozen/sb_*_ps6; fold 0: six such heads at x2-x3 take the balanced mix from 1.796 to 1.68 km; 60/40: 2.078 -> 2.005)
#      F100=1 keeps the heads trained with ALL queries pseudo-labelled (round 4: m30-m32, round 5: m39-m41, m45-m47). Default: left out. They repeat the labelling mix on every query
#      (top-1 neighbour 0.09-0.27 km from the label) and hurt the 60/40 mix (15 heads 2.114 km, without the three f100 heads 2.078).
#      PSEUDO_OUT / PSEUDO_FRAC as for mix (only without TR) | EXTRA: more mix arguments
source $ROOT/code/ensemble/mix_s7.sh defs > /dev/null 2>&1
F="$F|pseudo labels|region gate|label-free"
PS5=$ROOT/frozen/six8_full_ps5
ps4() { local w=$1 i; for i in 24 25 26 27 28 29 $([ "${F100:-0}" = 1 ] && echo 30 31 32); do [ -f $PS4/m$i.npz ] && printf '%s ' "m$((500 + i))@$PS4/m$i.npz=$w"; done; }
ps5() { local w=$1 i; for i in 36 37 38 42 43 44 $([ "${F100:-0}" = 1 ] && echo 39 40 41 45 46 47); do [ -f $PS5/m$i.npz ] && printf '%s ' "m$((600 + i))@$PS5/m$i.npz=$w"; done; }
st5() { local w=$1 r; for r in p_pel448_g8_ps5/m251 p_dv2_518_e4_ps6/m252 p_dv3_512_g8_ps5/m253 p_pel448_e4_ps6/m254; do [ -f $ROOT/runs/$r.npz ] && printf '%s ' "$ROOT/runs/$r.npz=$w"; done; }
fam() { local d=$1 a=$2 b=$3 w=$4 i; for i in $(seq $a $b); do [ -f $d/m$i.npz ] && printf '%s ' "m$((700 + i))@$d/m$i.npz=$w"; done; }
fta() { fam $ROOT/frozen/six8ft3_full_ps6 60 71 $1; }
ftb() { fam $ROOT/frozen/six8ftb_full_ps6 72 83 $1; }
ftc() { fam $ROOT/frozen/six8ftc_full_ps7 84 95 $1; }
# single-backbone heads (frozen/sb_<tokens>_ps6/m0..m3; m0, m1: f75 labels, m2, m3: f50), aliases m800+. SBW = '<token set>:<weight> ...' (PE-L is the core in both validations; DINOv3 on fine-tuned tokens
# adds +0.03-0.04 +- 0.02 on fold 0 at half PE-L's weight; PE-G adds nothing on top of PE-L (fold 0: x1 of PE-L's weight 0, x2 -0.035; 60/40: 2.012 -> 2.006); DINOv2 nothing); WS multiplies all of them (default 1, 0 = none)
sb() { local m=$1 d=0 e t w i; for e in ${SBW:-pel_ft3:4 pel_ft3b:4 pel_ft5:4 peg:2 dv3_ft3:2 dv3_ft1:2 dv3_ft5:2 dv2_ft3:0 dv2_ft1:0}; do t=${e%%:*}; w=$(awk "BEGIN { print ${e##*:} * $m }"); [ "$w" = 0 ] || for i in 0 1 2 3 4 5; do [ -f $ROOT/frozen/sb_${t}_ps6/m$i.npz ] && printf '%s ' "m$((800 + 10 * d + i))@$ROOT/frozen/sb_${t}_ps6/m$i.npz=$w"; done; d=$((d + 1)); done; }
grp() { [ "$2" = 0 ] || $1 $2; }
ORIENT=10 VPR=${VPRP:-4} TRANS=${TR:-} mix ${NAME:-s9a} $S5 $(grp ps4 ${W4:-2}) $(grp ps5 ${W5:-2}) $(grp st3 ${W3:-3}) $(grp st5 ${W5F:-3}) $(grp fta ${WA:-2}) $(grp ftb ${WB:-2}) $(grp ftc ${WC:-2}) $(grp sb ${WS:-1}) $EXTRA 2>&1 | grep -E "$F" | cut -c1-330
