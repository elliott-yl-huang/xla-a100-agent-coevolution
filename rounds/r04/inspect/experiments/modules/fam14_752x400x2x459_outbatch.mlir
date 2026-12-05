module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<461x400xf16>, %arg1: tensor<2x400x752xf16>) -> (tensor<461x752xf16> {jax.result_info = "result"}) {
    %ab = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<461x400xf16>) -> tensor<2x461x400xf16>
    %full = stablehlo.dot_general %ab, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<2x461x400xf16>, tensor<2x400x752xf16>) -> tensor<2x461x752xf16>
    %s0 = stablehlo.slice %full [0:1, 0:2, 0:752] : (tensor<2x461x752xf16>) -> tensor<1x2x752xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<1x2x752xf16>) -> tensor<2x752xf16>
    %s1 = stablehlo.slice %full [1:2, 2:461, 0:752] : (tensor<2x461x752xf16>) -> tensor<1x459x752xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<1x459x752xf16>) -> tensor<459x752xf16>
    %out = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<2x752xf16>, tensor<459x752xf16>) -> tensor<461x752xf16>
    return %out : tensor<461x752xf16>
  }
}
