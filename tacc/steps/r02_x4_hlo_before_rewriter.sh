# v2 node step, round r02 S2-S4 (written 2026-11-28; training workloads only). Inspect: the attention-backward module
# as the fusion passes see it. Compile only (no check, no timing), XLA v2 on the exp side, with the module dumped after
# algorithm-checker (the pass right before fused-attention-rewriter, gpu_compiler.cc:2097-2106) and after
# fused-attention-rewriter: the input a backward rewriter at that point would match. Three shapes: MHA causal, GQA
# causal, GQA softcap (bf16). The dumps land in artifacts/compile/<key>/program/dump/ (key in the run.json).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V2=$ROOT/snapshots/v2
OUT=rounds/r02/inspect/hlo_before_rewriter; mkdir -p $OUT/logs
for w in v2b_bwd_f16/2x32x32x2048x64x1x0/normal v2b_bwd_f16/2x32x8x2048x64x1x0/normal v2b_bwd_bf16/2x32x8x2048x128x0x50/normal; do
  safe=$(echo $w | sed 's|/|__|g')
  $PY tools/run_workload.py $w --side exp=$V2 "--exp-flags=xla_dump_hlo_pass_re=algorithm-checker|fused-attention-rewriter" --steps compile --out $OUT >> $OUT/logs/$safe.log 2>&1 < /dev/null
  echo "rc=$?" >> $OUT/logs/$safe.log
  key=$($PY -I -c "import json,sys; print(json.load(open(sys.argv[1]))['sides']['exp']['compile_key'][:32])" $OUT/$safe/run.json 2>/dev/null)
  echo "--- $w: compile key $key: $(ls artifacts/compile/$key/program/dump/ 2>/dev/null | grep -c -E 'algorithm-checker|fused-attention-rewriter') pass dumps"
done
echo "## done"
