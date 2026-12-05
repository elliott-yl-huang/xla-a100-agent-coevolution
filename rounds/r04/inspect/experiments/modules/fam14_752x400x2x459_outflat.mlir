module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<461x400xf16>, %arg1: tensor<2x400x752xf16>) -> (tensor<461x752xf16> {jax.result_info = "result"}) {
    %full = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<461x400xf16>, tensor<2x400x752xf16>) -> tensor<461x2x752xf16>
    %s0 = stablehlo.slice %full [0:2, 0:1, 0:752] : (tensor<461x2x752xf16>) -> tensor<2x1x752xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<2x1x752xf16>) -> tensor<2x752xf16>
    %s1 = stablehlo.slice %full [2:461, 1:2, 0:752] : (tensor<461x2x752xf16>) -> tensor<459x1x752xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<459x1x752xf16>) -> tensor<459x752xf16>
    %out = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<2x752xf16>, tensor<459x752xf16>) -> tensor<461x752xf16>
    return %out : tensor<461x752xf16>
  }
}
