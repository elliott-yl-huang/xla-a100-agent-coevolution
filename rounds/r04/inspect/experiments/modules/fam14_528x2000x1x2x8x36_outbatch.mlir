module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<47x2000xf16>, %arg1: tensor<4x2000x528xf16>) -> (tensor<47x528xf16> {jax.result_info = "result"}) {
    %ab = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<47x2000xf16>) -> tensor<4x47x2000xf16>
    %full = stablehlo.dot_general %ab, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<4x47x2000xf16>, tensor<4x2000x528xf16>) -> tensor<4x47x528xf16>
    %s0 = stablehlo.slice %full [0:1, 0:1, 0:528] : (tensor<4x47x528xf16>) -> tensor<1x1x528xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<1x1x528xf16>) -> tensor<1x528xf16>
    %s1 = stablehlo.slice %full [1:2, 1:3, 0:528] : (tensor<4x47x528xf16>) -> tensor<1x2x528xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<1x2x528xf16>) -> tensor<2x528xf16>
    %s2 = stablehlo.slice %full [2:3, 3:11, 0:528] : (tensor<4x47x528xf16>) -> tensor<1x8x528xf16>
    %r2 = stablehlo.reshape %s2 : (tensor<1x8x528xf16>) -> tensor<8x528xf16>
    %s3 = stablehlo.slice %full [3:4, 11:47, 0:528] : (tensor<4x47x528xf16>) -> tensor<1x36x528xf16>
    %r3 = stablehlo.reshape %s3 : (tensor<1x36x528xf16>) -> tensor<36x528xf16>
    %out = stablehlo.concatenate %r0, %r1, %r2, %r3, dim = 0 : (tensor<1x528xf16>, tensor<2x528xf16>, tensor<8x528xf16>, tensor<36x528xf16>) -> tensor<47x528xf16>
    return %out : tensor<47x528xf16>
  }
}
