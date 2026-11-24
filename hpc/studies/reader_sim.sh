# Fold 0, best mix (1.635 km): what would a reader of signs / landmarks be worth as a borough gate on the queries the ensemble is unsure about?
# usage (CPU node): source code/hpc/lib.sh; READER="0.9:0.3:0.85:0.2:0.9 ..." bash code/hpc/studies/reader_sim.sh > logs/reader_sim.log 2>&1
source /scratch/$USER/nycg/code/hpc/lib.sh
export MEMBERS='frozen/six8_cv/m[0-5].npz=1 frozen/six_cv/m*.npz=0.5 runs/x_pel_448_u1e5/m963.npz=1 runs/x_dv3_512_g8/m973.npz=1 runs/x_dv2_518_u1e5/m961.npz=1 frozen/ftf0_pel_g8/m*.npz=2 frozen/ftf0_pel_g8a2/m*.npz=2 frozen/ftf0_dv3_g8/m*.npz=2 frozen/p2_f0/m0.npz=3 frozen/p2_f0/m1.npz=3 frozen/p2_f0/m8.npz=3'
export READER="${READER:-0.9:0.3:0.85:0.2:0.9 0.9:0.5:0.85:0.3:0.9 0.9:0.7:0.8:0.5:0.9 0.9:0.3:0.6:0.3:0.7 0.9:1.0:0.7:1.0:0.85}" GS="${GS:-1.0,2.0}" NSEED="${NSEED:-3}"
py '' scripts/boro_gate.py
