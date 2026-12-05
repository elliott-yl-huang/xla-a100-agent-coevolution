module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<461x400xf16>, %arg1: tensor<2x400x752xf16>) -> (tensor<461x752xf16> {jax.result_info = "result"}) {
    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f16>
    %a0 = stablehlo.slice %arg0 [0:2, 0:400] : (tensor<461x400xf16>) -> tensor<2x400xf16>
    %p0 = stablehlo.pad %a0, %zero, low = [0, 0], high = [457, 0], interior = [0, 0] : (tensor<2x400xf16>, tensor<f16>) -> tensor<459x400xf16>
    %q0 = stablehlo.reshape %p0 : (tensor<459x400xf16>) -> tensor<1x459x400xf16>
    %a1 = stablehlo.slice %arg0 [2:461, 0:400] : (tensor<461x400xf16>) -> tensor<459x400xf16>
    %p1 = stablehlo.pad %a1, %zero, low = [0, 0], high = [0, 0], interior = [0, 0] : (tensor<459x400xf16>, tensor<f16>) -> tensor<459x400xf16>
    %q1 = stablehlo.reshape %p1 : (tensor<459x400xf16>) -> tensor<1x459x400xf16>
    %ap = stablehlo.concatenate %q0, %q1, dim = 0 : (tensor<1x459x400xf16>, tensor<1x459x400xf16>) -> tensor<2x459x400xf16>
    %full = stablehlo.dot_general %ap, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<2x459x400xf16>, tensor<2x400x752xf16>) -> tensor<2x459x752xf16>
    %s0 = stablehlo.slice %full [0:1, 0:2, 0:752] : (tensor<2x459x752xf16>) -> tensor<1x2x752xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<1x2x752xf16>) -> tensor<2x752xf16>
    %s1 = stablehlo.slice %full [1:2, 0:459, 0:752] : (tensor<2x459x752xf16>) -> tensor<1x459x752xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<1x459x752xf16>) -> tensor<459x752xf16>
    %out = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<2x752xf16>, tensor<459x752xf16>) -> tensor<461x752xf16>
    return %out : tensor<461x752xf16>
  }
}
