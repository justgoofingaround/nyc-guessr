# source ensemble/mix_s7.sh <a|b|c|d>   (lib.sh sourced, cwd $ROOT)   a: s5a members, orientation + place recognition; b: a + queries in the pool; c/d: + new members
NEW="$ROOT/runs/p_pel448_e4/m201.npz=2 $ROOT/runs/p_pel448_e4_s2/m204.npz=2 $ROOT/runs/p_dv2_518_e4/m202.npz=3 $ROOT/runs/p_dv3_512_e4/m203.npz=3"
FT2="$ROOT/runs/p_pel448_e11/m211.npz=2 $ROOT/runs/p_dv2_518_e10/m212.npz=3 $ROOT/runs/p_dv3_512_e10/m213.npz=3 $ROOT/runs/p_pel448_g8/m221.npz=2 $ROOT/runs/p_dv3_512_g8/m223.npz=2"
ST="$ROOT/runs/p_pel448_g8_ps/m231.npz=3 $ROOT/runs/p_dv2_518_e4_ps/m232.npz=3 $ROOT/runs/p_dv3_512_g8_ps/m233.npz=3"
PS1=$ROOT/frozen/six8_full_ps1; PS2=$ROOT/frozen/six8_full_ps2; PS4=$ROOT/frozen/six8_full_ps4
ps2() { local w=$1 i; for i in $(seq 12 23); do [ -f $PS2/m$i.npz ] && printf '%s ' "m$((400 + i))@$PS2/m$i.npz=$w"; done; }
ps4() { local w=$1 i; for i in $(seq 24 35); do [ -f $PS4/m$i.npz ] && printf '%s ' "m$((500 + i))@$PS4/m$i.npz=$w"; done; }
st3() { local w=$1 r m; for r in p_pel448_g8_ps3/m241 p_dv2_518_e4_ps3/m242 p_dv3_512_g8_ps3/m243 p_pel448_e4_ps3/m244; do [ -f $ROOT/runs/$r.npz ] && printf '%s ' "$ROOT/runs/$r.npz=$w"; done; }
S5="$BASE $NEW $FT2 $ST $(members $PS1 300 2) $(ps2 2)"
F='wrote|rror|missing|duplicate|orientation|place-recognition|queries in the pool|merging'
case "$1" in
  a) ORIENT=10 VPR=${VPRP:-4} mix s7a $S5 2>&1 | grep -E "$F" | cut -c1-220 ;;
  b) ORIENT=10 VPR=${VPRP:-4} TRANS=${TR:-2} mix s7b $S5 2>&1 | grep -E "$F" | cut -c1-220 ;;
  c) ORIENT=10 VPR=${VPRP:-4} TRANS=${TR:-} mix ${NAME:-s7c} $S5 $(ps4 2) 2>&1 | grep -E "$F" | cut -c1-220 ;;
  d) ORIENT=10 VPR=${VPRP:-4} TRANS=${TR:-} mix ${NAME:-s8a} $S5 $(ps4 ${W4:-2}) $(st3 3) 2>&1 | grep -E "$F" | cut -c1-220 ;;
esac
