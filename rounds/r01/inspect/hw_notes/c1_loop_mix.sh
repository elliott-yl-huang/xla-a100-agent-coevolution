# Instruction mix of the key loop of c1's fused attention kernel (per thread, per 64-key tile): the PTX of the
# deviceless S6 compile of v2a_prefill_f16/4x32x8x2048x64 causal GQA (candidates/c1/s6_dev/g6_ptx.md).
# Run from the repo root: bash rounds/r01/inspect/hw_notes/c1_loop_mix.sh
F=rounds/r01/candidates/c1/s6_dev/deviceless_attempt1/c1_pf_gqa_d64_ptx.ptx.txt
A=$(grep -n -E '^\$L__BB0_1:' $F | cut -d: -f1); B=$(grep -n -E 'bra\s+\$L__BB0_1;' $F | cut -d: -f1)
echo "loop \$L__BB0_1: lines $A-$B of $F"
sed -n "${A},${B}p" $F | grep -o -E '^\s*(@%p[0-9]+\s+)?[a-z]+[0-9]*(\.[a-z0-9]+)*' | sed -E 's/^\s*(@%p[0-9]+\s+)?//' | sort | uniq -c | sort -rn
