"""Build-fix attempt 3 of r01/c1 (the last one allowed), part 1, applied to the branch r01/c1-triton-fused-attention
(run in the XLA tree root).

Failed step: dev test test_debug_options_flags_test_attempt2 (job 3616327): DebugOptions.AllFieldsHavePresence. Every
scalar field of DebugOptions must be labeled `optional` (xla/debug_options_flags_test.cc); attempt 2 declared field
584 as a plain `bool` when it renamed the option. Change: the label `optional` again. The option's default (false, the
proto default) and its meaning are unchanged; an absent field still reads false, so the pass stays on.
"""
import sys

PATH = "xla/xla.proto"
OLD = "  bool xla_gpu_experimental_disable_triton_fused_attention = 584;\n"
NEW = "  optional bool xla_gpu_experimental_disable_triton_fused_attention = 584;\n"

with open(PATH) as f:
    text = f.read()
if text.count(OLD) != 1:
    sys.exit(f"{PATH}: expected the old declaration once, found it {text.count(OLD)} times")
with open(PATH, "w") as f:
    f.write(text.replace(OLD, NEW))
print("edited:", PATH)
