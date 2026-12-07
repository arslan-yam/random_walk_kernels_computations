#!/bin/zsh
# Exact RWK (A and P), WL and MCRWK on one stratified subsample per dataset (scale_check.py --sub N).
# Idempotent: skips finished steps and waits for exact parts that are already running.
# usage: zsh rebuttal/scripts/run_sub.sh NCI1|Mutagenicity|DD      (PY=... to choose the interpreter)
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${PY:-$HOME/.pyenv/versions/3.12.5/bin/python}
S=rebuttal/scripts/scale_check.py; L=rebuttal/norm_check/scale
d=$1
case $d in
  NCI1)         N=1000; P=1; LABS=(vertex);         MC=vertex ;;
  Mutagenicity) N=1000; P=1; LABS=(bond composite); MC=bond ;;
  DD)           N=400;  P=2; LABS=(vertex);         MC=vertex ;;
  PROTEINS)     N=1113; P=3; LABS=(vertex);         MC=vertex ;;
esac
log=$L/sub_${d}.log
variants() { [[ $1 == composite ]] && echo A || echo "A P"; }
for lab in $LABS; do
  for v in $(variants $lab); do
    st=${d}_sub${N}_${lab}_${v}
    [[ -f $L/$st.npz ]] && continue
    while pgrep -f "scale_check.py exact $d $v $lab --sub $N" > /dev/null; do sleep 30; done
    for k in $(seq 0 $((P - 1))); do
      [[ -f $L/$st.part${k}of${P}.npz ]] || $PY -W ignore $S exact $d $v $lab --sub $N --parts $P --part $k >> $log 2>&1 &
    done
    wait
    $PY -W ignore $S merge $d $v $lab --sub $N >> $log 2>&1
  done
done
for lab in $LABS; do
  for v in $(variants $lab); do
    [[ -f $L/eval_${d}_sub${N}_${lab}_${v}.json ]] || $PY -W ignore $S eval $d $v $lab --sub $N >> $log 2>&1
  done
done
[[ -f $L/wl_${d}_sub${N}.json ]] || $PY -W ignore $S wl $d --sub $N >> $log 2>&1
[[ -f $L/mc_${d}_sub${N}_${MC}.json ]] || $PY -W ignore $S mc $d $MC 1000,10000 --sub $N >> $log 2>&1
echo "== $d finished" >> $log
