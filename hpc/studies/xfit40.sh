# bash hpc/studies/xfit40.sh   (lib.sh sourced, cwd $ROOT; CPU node is enough)   60/40 split: do CROSS-FITTED self-trained heads help where full-label heads cannot?
# A full-label head repeats its pseudo label on the queries it was labelled for, so the label-free decode drops it there and the confident half (band A) is decoded by
# the plain members alone. A head trained with the labels of one half of the queries (ps_cv40_r3_f75_x<k>.npz = rows with row % 2 != k) is label-free on the other half.
# Logs: logs/xfit40_<run>.log (scripts/echo40.py: all members / label-free members / per group).
P=pseudo; F=frozen
BASE="plain=$F/six8_cv40/m*.npz=1=- r1f50=$F/six8_cv40_ps/m*.npz=2=$P/pseudo_cv40.npz r1f75=$F/six8_cv40_ps_cv40_r1_f75/m*.npz=2=$P/ps_cv40_r1_f75.npz r2f75=$F/six8_cv40_ps_cv40_r2_f75/m*.npz=2=$P/ps_cv40_r2_f75.npz pel_r2=$F/sb40_pel_r2_f75/m*.npz=4=$P/ps_cv40_r2_f75.npz peg_r2=$F/sb40_peg_r2_f75/m*.npz=2=$P/ps_cv40_r2_f75.npz dv3_r2=$F/sb40_dv3_r2_f75/m*.npz=2=$P/ps_cv40_r2_f75.npz pel_r3f50=$F/sb40_pel_r3_f50/m*.npz=4=$P/ps_cv40_r3_f50.npz"
FULL3="pel_r3=$F/sb40_pel_r3_f75/m*.npz=4=$P/ps_cv40_r3_f75.npz peg_r3=$F/sb40_peg_r3_f75/m*.npz=2=$P/ps_cv40_r3_f75.npz"
XPEL="xpel0=$F/sb40_pel_r3_x0/m*.npz=${WX:-4}=$P/ps_cv40_r3_f75_x0.npz xpel1=$F/sb40_pel_r3_x1/m*.npz=${WX:-4}=$P/ps_cv40_r3_f75_x1.npz"
XPEG="xpeg0=$F/sb40_peg_r3_x0/m*.npz=${WG:-2}=$P/ps_cv40_r3_f75_x0.npz xpeg1=$F/sb40_peg_r3_x1/m*.npz=${WG:-2}=$P/ps_cv40_r3_f75_x1.npz"
XSIX="xsix0=$F/six8_cv40_r3_x0/m*.npz=2=$P/ps_cv40_r3_f75_x0.npz xsix1=$F/six8_cv40_r3_x1/m*.npz=4=$P/ps_cv40_r3_f75_x1.npz"
X90="xp90_0=$F/sb40_pel_r3f90_x0/m*.npz=4=$P/ps_cv40_r3_f90_x0.npz xp90_1=$F/sb40_pel_r3f90_x1/m*.npz=4=$P/ps_cv40_r3_f90_x1.npz"
run() { local n=$1; shift; THREADS=6 py '' scripts/echo40.py "$@" 2>&1 | grep -vE 'Warn|NOTE' > logs/xfit40_$n.log; echo "$n done $(date +%H:%M)"; }
run B $BASE $FULL3 &                       # reference: generation-2 heads with ALL r3 labels
run C $BASE $XPEL $XPEG &                  # the same kinds of heads, cross-fitted
run D $BASE $XPEL $XPEG $XSIX $X90 &       # all cross-fitted heads
run E plain=$F/six8_cv40/m*.npz=1=- $XPEL $XPEG $XSIX $X90 &   # a purely cross-fitted ensemble (no full-label members)
wait
WX=8 WG=4 run C2 $BASE $XPEL $XPEG &       # cross-fitted heads at double weight (only half of them are label-free for a labelled query)
run F $BASE $FULL3 $XPEL $XPEG $XSIX $X90 &
wait; echo all-done
