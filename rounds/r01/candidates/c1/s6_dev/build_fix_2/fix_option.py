"""Build-fix attempt 2 of r01/c1, applied to the branch r01/c1-triton-fused-attention (run in the XLA tree root).

Failed step: the S6 development check (node step 083_r01_c1_s6_check). Every prefill training workload compiled by the
candidate through the harness (jax 0.12.1 + the candidate's PJRT plugin) kept v1's program: the pass never ran.
Cause: jaxlib's CompileOptions() fills DebugOptions from jaxlib's own XLA, whose DebugOptions end at field 574, and the
plugin uses that proto as it arrives. Field 584 (xla_gpu_experimental_enable_triton_fused_attention, default true in
debug_options_flags.cc) is absent from it, so the plugin read false. hlo-opt (the deviceless check) takes the plugin
build's own defaults and saw true.
Change: the option becomes a disable option whose default is the proto default (false), so DebugOptions from a frontend
that predates the field keep the pass on; a unit test pins that the default is the proto default. Same field number and
type, the pass and its gate are otherwise unchanged.
"""
import sys

EDITS = [
    ("xla/xla.proto",
     """  // If true, an attention (dot -> elementwise -> softmax over the key
  // dimension -> convert -> dot) on a device with CUDA compute capability >= 8.0
  // is emitted as one Triton kernel with an online softmax instead of two GEMM
  // fusions and a softmax fusion (FusedAttentionRewriter).
  optional bool xla_gpu_experimental_enable_triton_fused_attention = 584;
""",
     """  // Unless true, an attention (dot -> elementwise -> softmax over the key
  // dimension -> convert -> dot) on a device with CUDA compute capability >= 8.0
  // is emitted as one Triton kernel with an online softmax instead of two GEMM
  // fusions and a softmax fusion (FusedAttentionRewriter). The default is the
  // field's proto default, so DebugOptions serialized by a frontend built
  // before this field existed keep the pass on.
  bool xla_gpu_experimental_disable_triton_fused_attention = 584;
"""),
    ("xla/debug_options_flags.cc",
     "  opts.set_xla_gpu_experimental_enable_triton_fused_attention(true);\n",
     "  opts.set_xla_gpu_experimental_disable_triton_fused_attention(false);\n"),
    ("xla/debug_options_flags.cc",
     """        "xla_gpu_experimental_enable_triton_fused_attention",
        bool_setter_for(
            &DebugOptions::
                set_xla_gpu_experimental_enable_triton_fused_attention),
        debug_options->xla_gpu_experimental_enable_triton_fused_attention(),
        "Emit an attention (dot, softmax over the key dimension, dot) as one "
        "Triton kernel with an online softmax on CUDA devices of compute "
        "capability 8.0 and above."));
""",
     """        "xla_gpu_experimental_disable_triton_fused_attention",
        bool_setter_for(
            &DebugOptions::
                set_xla_gpu_experimental_disable_triton_fused_attention),
        debug_options->xla_gpu_experimental_disable_triton_fused_attention(),
        "If true, an attention (dot, softmax over the key dimension, dot) is "
        "not emitted as one Triton kernel with an online softmax; by default "
        "it is, on CUDA devices of compute capability 8.0 and above."));
"""),
    ("xla/service/gpu/gpu_compiler.cc",
     "    if (debug_options.xla_gpu_experimental_enable_triton_fused_attention() &&\n",
     "    if (!debug_options.xla_gpu_experimental_disable_triton_fused_attention() &&\n"),
    ("xla/backends/gpu/transforms/fused_attention_rewriter_test.cc",
     '#include "xla/backends/gpu/codegen/triton/fused_attention.h"\n',
     '#include "xla/backends/gpu/codegen/triton/fused_attention.h"\n#include "xla/debug_options_flags.h"\n'),
    ("xla/backends/gpu/transforms/fused_attention_rewriter_test.cc",
     '#include "xla/stream_executor/device_description.h"\n',
     '#include "xla/stream_executor/device_description.h"\n#include "xla/xla.pb.h"\n'),
    ("xla/backends/gpu/transforms/fused_attention_rewriter_test.cc",
     """}  // namespace
}  // namespace xla::gpu
""",
     """// The option that turns the pass off defaults to the proto default: a
// frontend built before the option existed serializes DebugOptions without it,
// and the pass must still run then.
TEST(FusedAttentionOptionTest, DefaultIsTheProtoDefault) {
  EXPECT_FALSE(
      DebugOptions().xla_gpu_experimental_disable_triton_fused_attention());
  EXPECT_FALSE(DefaultDebugOptionsIgnoringFlags()
                   .xla_gpu_experimental_disable_triton_fused_attention());
}

}  // namespace
}  // namespace xla::gpu
"""),
    ("xla/backends/gpu/transforms/BUILD",
     """    srcs = ["fused_attention_rewriter_test.cc"],
    deps = [
        ":fused_attention_rewriter",
        "//xla/backends/gpu/codegen/triton:fused_attention",
""",
     """    srcs = ["fused_attention_rewriter_test.cc"],
    deps = [
        ":fused_attention_rewriter",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/codegen/triton:fused_attention",
"""),
]


def main():
    texts = {}
    for path, old, new in EDITS:
        t = texts.get(path)
        if t is None:
            with open(path) as f:
                t = f.read()
        n = t.count(old)
        if n != 1:
            sys.exit(f"{path}: expected the old text once, found it {n} times:\n{old}")
        texts[path] = t.replace(old, new)
    for path, t in texts.items():
        if "experimental_enable_triton_fused_attention" in t:
            sys.exit(f"{path}: the old option name is still there")
        with open(path, "w") as f:
            f.write(t)
    print("edited:", ", ".join(sorted(texts)))


if __name__ == "__main__":
    main()
