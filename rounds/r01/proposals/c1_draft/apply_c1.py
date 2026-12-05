"""Applies candidate r01/c1 (fused attention) to an XLA tree at v1: edits of existing files (each anchor must
occur exactly once) and BUILD targets. The new source files are copied separately. Usage: python apply_c1.py XLA_ROOT"""
import os
import sys

root = sys.argv[1]


def edit(path, old, new, count=1):
    p = os.path.join(root, path)
    s = open(p).read()
    n = s.count(old)
    if n != count:
        raise SystemExit(f"{path}: anchor found {n} times, expected {count}: {old[:80]!r}")
    s = s.replace(old, new)
    open(p, "w").write(s)
    print("edited", path)


def edit_in_target(path, target, old, new):
    p = os.path.join(root, path)
    s = open(p).read()
    start = s.find(f'    name = "{target}",\n')
    if start < 0:
        raise SystemExit(f"{path}: target {target} not found")
    end = s.find("\n)\n", start)
    block = s[start:end]
    if block.count(old) != 1:
        raise SystemExit(f"{path} {target}: anchor found {block.count(old)} times: {old[:60]!r}")
    s = s[:start] + block.replace(old, new) + s[end:]
    open(p, "w").write(s)
    print("edited", path, target)


def append(path, text):
    p = os.path.join(root, path)
    s = open(p).read()
    if text.strip() in s:
        raise SystemExit(f"{path}: already applied")
    open(p, "w").write(s.rstrip("\n") + "\n\n" + text.strip("\n") + "\n")
    print("appended", path)


# 1. The fusion kind.
edit("xla/service/gpu/ir_emission_utils.h",
     '''inline constexpr absl::string_view kTritonNestedGemmFusionKind =
    "__triton_nested_gemm_fusion";
''',
     '''inline constexpr absl::string_view kTritonNestedGemmFusionKind =
    "__triton_nested_gemm_fusion";

// Fusions that hold one attention (dot -> elementwise -> softmax -> convert ->
// dot), emitted as a single Triton kernel with an online softmax
// (FusedAttentionRewriter, backends/gpu/codegen/triton/fused_attention.h).
inline constexpr absl::string_view kTritonFusedAttentionFusionKind =
    "__triton_fused_attention";
''')

# 2. Fusion analysis: the Triton emitter.
edit("xla/service/gpu/hlo_fusion_analysis.cc",
     '''      fusion_backend_config.kind() == kTritonNestedGemmFusionKind ||
      fusion_backend_config.kind() == kTritonCollectiveFusionKind) {''',
     '''      fusion_backend_config.kind() == kTritonNestedGemmFusionKind ||
      fusion_backend_config.kind() == kTritonCollectiveFusionKind ||
      fusion_backend_config.kind() == kTritonFusedAttentionFusionKind) {''')

# 3. The Triton fusion emitter: the module of a fused attention comes from its template.
edit("xla/backends/gpu/codegen/triton/fusion.cc",
     '''#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LLVM.h"
''',
     '''#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
''')
edit("xla/backends/gpu/codegen/triton/fusion.cc",
     '''#include "xla/backends/gpu/codegen/triton/collective_emitter.h"
''',
     '''#include "xla/backends/gpu/codegen/triton/collective_emitter.h"
#include "xla/backends/gpu/codegen/triton/fused_attention.h"
''')
edit("xla/backends/gpu/codegen/triton/fusion.cc",
     '''#include "xla/hlo/utils/hlo_traversal.h"
''',
     '''#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/mlir/utils/error_util.h"
''')
edit("xla/backends/gpu/codegen/triton/fusion.cc",
     '''xla::Future<TritonWrapperResult> TritonFusion::GenerateTritonKernelAndWrapper(''',
     '''// The Triton module of a kTritonFusedAttentionFusionKind fusion: the kernel
// text of FusedAttentionTritonIr for the attention of the fused computation,
// with the tiling of the fusion's block-level parameters.
static absl::StatusOr<TritonKernelSource> CreateFusedAttentionModule(
    const HloFusionInstruction& fusion, absl::string_view fn_name,
    const BlockLevelParameters& params, mlir::MLIRContext& mlir_context) {
  ABSL_ASSIGN_OR_RETURN(FusedAttentionMatch match,
                        MatchFusedAttention(fusion.fused_expression_root()));
  if (params.output_tile_sizes.size() != 1 ||
      params.output_tile_sizes[0].size() < 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("Fused attention needs one output tile: ",
                     fusion.ToString()));
  }
  const std::vector<int64_t>& tile = params.output_tile_sizes[0];
  ABSL_ASSIGN_OR_RETURN(
      FusedAttentionTiling tiling,
      FusedAttentionTilingFromConfig(match.spec, tile[tile.size() - 2],
                                     params.num_warps, params.num_stages));
  std::string ir = FusedAttentionTritonIr(match.spec, tiling, fn_name);
  LoadMlirDialectsForTriton(mlir_context);
  mlir::BaseScopedDiagnosticHandler diagnostic_handler(&mlir_context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(ir, &mlir_context);
  if (!module) {
    return absl::InternalError(
        absl::StrCat("Failed to parse the fused attention kernel: ",
                     diagnostic_handler.ConsumeStatus().message()));
  }
  return TritonKernelSource(std::move(module));
}

xla::Future<TritonWrapperResult> TritonFusion::GenerateTritonKernelAndWrapper(''')
edit("xla/backends/gpu/codegen/triton/fusion.cc",
     '''  BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          analysis_.fusion_backend_config().block_level_fusion_config());
  ABSL_ASSIGN_OR_RETURN(
      TritonKernelSource kernel_source,
      CreateTritonModule(impl_fn_name, fusion, device_info,
                         block_level_parameters, **borrowed_context));
''',
     '''  BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          analysis_.fusion_backend_config().block_level_fusion_config());
  if (analysis_.fusion_backend_config().kind() ==
      kTritonFusedAttentionFusionKind) {
    ABSL_ASSIGN_OR_RETURN(
        TritonKernelSource attention_source,
        CreateFusedAttentionModule(fusion, impl_fn_name,
                                   block_level_parameters, **borrowed_context));
    return compiler->CompileTritonToLlvm(
        impl_fn_name, *fusion.GetModule(), device_info, block_level_parameters,
        target_triple, data_layout, std::move(attention_source),
        std::move(borrowed_context),
        /*is_xla_fusion=*/false);
  }
  ABSL_ASSIGN_OR_RETURN(
      TritonKernelSource kernel_source,
      CreateTritonModule(impl_fn_name, fusion, device_info,
                         block_level_parameters, **borrowed_context));
''')
edit("xla/backends/gpu/codegen/triton/fusion.cc",
     '''          const std::vector<absl::string_view> kSupportedFusionKinds = {
              kTritonFusionKind,
              kTritonNestedGemmFusionKind,
              kTritonCollectiveFusionKind,
          };''',
     '''          const std::vector<absl::string_view> kSupportedFusionKinds = {
              kTritonFusionKind,
              kTritonNestedGemmFusionKind,
              kTritonCollectiveFusionKind,
              kTritonFusedAttentionFusionKind,
          };''')

# 4. The pass, in the "hlo normalization" pipeline before the GEMM fusions and rewriters.
edit("xla/service/gpu/gpu_compiler.cc",
     '''#include "xla/backends/gpu/transforms/fusion_wrapper.h"
''',
     '''#include "xla/backends/gpu/transforms/fused_attention_rewriter.h"
#include "xla/backends/gpu/transforms/fusion_wrapper.h"
''')
edit("xla/service/gpu/gpu_compiler.cc",
     '''    pipeline.AddPass<AlgorithmChecker>(gpu_version);

    if (IsTritonGemmEnabled(debug_options, gpu_version)) {''',
     '''    pipeline.AddPass<AlgorithmChecker>(gpu_version);

    // One Triton kernel per attention, before the dots are claimed by the GEMM
    // fusions and rewriters below.
    if (debug_options.xla_gpu_experimental_enable_triton_fused_attention() &&
        IsTritonEnabled(gpu_version)) {
      pipeline.AddPass<FusedAttentionRewriter>(
          gpu_target_config.device_description);
    }

    if (IsTritonGemmEnabled(debug_options, gpu_version)) {''')

# 5. The option.
edit("xla/xla.proto",
     '''  // Next id: 584
''',
     '''  // If true, an attention (dot -> elementwise -> softmax over the key
  // dimension -> convert -> dot) on a device with CUDA compute capability >= 8.0
  // is emitted as one Triton kernel with an online softmax instead of two GEMM
  // fusions and a softmax fusion (FusedAttentionRewriter).
  optional bool xla_gpu_experimental_enable_triton_fused_attention = 584;

  // Next id: 585
''')
edit("xla/debug_options_flags.cc",
     '''  opts.set_xla_gpu_experimental_enable_triton_heroless_priority_fusion(false);
''',
     '''  opts.set_xla_gpu_experimental_enable_triton_heroless_priority_fusion(false);
  opts.set_xla_gpu_experimental_enable_triton_fused_attention(true);
''')
edit("xla/debug_options_flags.cc",
     '''        "Enable heroless Triton fusions in the PriorityFusion pass. The pass "
        "will try to make Triton fusions first and foremost where it is "
        "possible."));
''',
     '''        "Enable heroless Triton fusions in the PriorityFusion pass. The pass "
        "will try to make Triton fusions first and foremost where it is "
        "possible."));
    flag_list->push_back(tsl::Flag(
        "xla_gpu_experimental_enable_triton_fused_attention",
        bool_setter_for(
            &DebugOptions::
                set_xla_gpu_experimental_enable_triton_fused_attention),
        debug_options->xla_gpu_experimental_enable_triton_fused_attention(),
        "Emit an attention (dot, softmax over the key dimension, dot) as one "
        "Triton kernel with an online softmax on CUDA devices of compute "
        "capability 8.0 and above."));
''')

# 5b. Float normalization skips the fused attention's computation (the kernel rounds 16-bit ops itself); horizontal
#     fusion and the cost-model statistics leave the kind alone (consumer audit, rounds/r01/proposals/c1_consumer_audit.md).
edit("xla/service/gpu/gpu_float_support.h",
     """  bool SupportsMixedPrecisions(const HloInstruction& hlo) const override;
""",
     """  bool SupportsMixedPrecisions(const HloInstruction& hlo) const override;

  // The computation of a fused attention (kTritonFusedAttentionFusionKind) is
  // not normalized: its kernel computes the 16-bit elementwise ops in f32 and
  // rounds them, as normalization would, and its emitter matches the
  // computation in the form FusedAttentionRewriter formed it.
  bool ShouldSkipComputationsOf(const HloInstruction& hlo) const override;
""")
edit("xla/service/gpu/gpu_float_support.cc",
     """#include "xla/service/float_support.h"
""",
     """#include "xla/service/float_support.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
""")
edit("xla/service/gpu/gpu_float_support.cc",
     """bool GpuFloatSupport::SupportsMixedPrecisions(const HloInstruction& hlo) const {""",
     """bool GpuFloatSupport::ShouldSkipComputationsOf(
    const HloInstruction& hlo) const {
  if (hlo.opcode() != HloOpcode::kFusion) return false;
  auto config = hlo.backend_config<GpuBackendConfig>();
  return config.ok() && config->fusion_backend_config().kind() ==
                            kTritonFusedAttentionFusionKind;
}

bool GpuFloatSupport::SupportsMixedPrecisions(const HloInstruction& hlo) const {""")
edit("xla/backends/gpu/transforms/horizontal_fusion.cc",
     """  } else if (analysis.emitter_fusion_kind() ==
             HloFusionAnalysis::EmitterFusionKind::kTriton) {
    std::optional<TritonFusion::LaunchConfig> launch_config =""",
     """  } else if (analysis.emitter_fusion_kind() ==
             HloFusionAnalysis::EmitterFusionKind::kTriton) {
    // A fused attention's kernel comes from its own template, not from the
    // tiled emitter that horizontal fusion batches.
    if (analysis.fusion_backend_config().kind() ==
        kTritonFusedAttentionFusionKind) {
      return std::nullopt;
    }
    std::optional<TritonFusion::LaunchConfig> launch_config =""")
edit("xla/backends/gpu/transforms/gpu_cost_model_stats_collection.cc",
     """  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig config,
                        fusion->backend_config<GpuBackendConfig>());

  if (config.fusion_backend_config().has_block_level_fusion_config()) {""",
     """  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig config,
                        fusion->backend_config<GpuBackendConfig>());

  if (config.fusion_backend_config().kind() ==
      kTritonFusedAttentionFusionKind) {
    return absl::FailedPreconditionError(
        "No indexing cost model for a fused attention.");
  }

  if (config.fusion_backend_config().has_block_level_fusion_config()) {""")

# 6. BUILD.
edit_in_target("xla/backends/gpu/codegen/triton/BUILD", "fusion",
               '''        ":collective_emitter",
''',
               '''        ":collective_emitter",
        ":fused_attention",
''')
edit_in_target("xla/backends/gpu/codegen/triton/BUILD", "fusion",
               '''        "//xla/hlo/utils:hlo_traversal",
''',
               '''        "//xla/hlo/utils:hlo_traversal",
        "//xla/mlir/utils:error_util",
''')
edit_in_target("xla/backends/gpu/codegen/triton/BUILD", "fusion",
               '''        "@llvm-project//mlir:IR",
''',
               '''        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
''')
edit_in_target("xla/service/gpu/BUILD", "gpu_float_support",
               '''        "//xla/backends/gpu/codegen/triton:support",
''',
               '''        ":backend_configs_cc",
        ":ir_emission_utils",
        "//xla/backends/gpu/codegen/triton:support",
''')
edit_in_target("xla/service/gpu/BUILD", "gpu_compiler",
               '''        "//xla/backends/gpu/transforms:fusion_wrapper",
''',
               '''        "//xla/backends/gpu/transforms:fused_attention_rewriter",
        "//xla/backends/gpu/transforms:fusion_wrapper",
''')
append("xla/backends/gpu/codegen/triton/BUILD", '''
cc_library(
    name = "fused_attention",
    srcs = ["fused_attention.cc"],
    hdrs = ["fused_attention.h"],
    deps = [
        "//xla:comparison_util",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "fused_attention_test",
    srcs = ["fused_attention_test.cc"],
    deps = [
        ":fused_attention",
        ":xtile_compiler",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service/gpu:gpu_device_info_for_tests",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
    ],
)
''')
append("xla/backends/gpu/transforms/BUILD", '''
cc_library(
    name = "fused_attention_rewriter",
    srcs = ["fused_attention_rewriter.cc"],
    hdrs = ["fused_attention_rewriter.h"],
    deps = [
        "//xla/backends/gpu/codegen/triton:fused_attention",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/service/gpu:ir_emission_utils",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "fused_attention_rewriter_test",
    srcs = ["fused_attention_rewriter_test.cc"],
    deps = [
        ":fused_attention_rewriter",
        "//xla/backends/gpu/codegen/triton:fused_attention",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/transforms/simplifiers:float_normalization",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/service/gpu:gpu_device_info_for_tests",
        "//xla/service/gpu:gpu_float_support",
        "//xla/service/gpu:ir_emission_utils",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)
''')
print("done")
