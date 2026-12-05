# v2 node step: the model suite's prepared inputs (reused from v1's S0: versions/ledger.jsonl, v2 stage_start of S0)
# copied from the v1 tree, which is only read, into this tree's artifacts/models/<frontend tag>/, for the merge gate's
# regression check; each copy is then compared byte for byte with its source.
PY=$ROOT/venvs/xla/bin/python
TAG=$($PY -I -c "import sys; sys.path.insert(0, 'tools'); from harness import common as C; print(C.FRONTEND_TAG)")
SRC=$WORK/xla_a100/repo/artifacts/models/$TAG; DST=artifacts/models/$TAG
[ -d $SRC ] || { echo "no $SRC"; exit 2; }
models=$($PY -I -c "import json; print(' '.join(m['name'] for m in json.load(open('inputs/model_suite.json'))['models']))")
echo "frontend tag $TAG; models: $models"
for m in $models; do
  [ -e $DST/$m ] && { echo "$m: exists, not copied"; continue; }
  mkdir -p $DST/$(dirname $m)
  cp -a $SRC/$m $DST/$m || { echo "$m: copy failed"; exit 3; }
  if diff -rq $SRC/$m $DST/$m > /dev/null; then echo "$m: copied, identical ($(du -sh $DST/$m | cut -f1), $(ls $DST/$m | wc -l) files)"
  else echo "$m: DIFFERS after the copy"; exit 4; fi
done
