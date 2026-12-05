module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<32x1000xf16>, %arg1: tensor<4x1000x2120xf16>) -> (tensor<32x2120xf16> {jax.result_info = "result"}) {
    %ab = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<32x1000xf16>) -> tensor<4x32x1000xf16>
    %full = stablehlo.dot_general %ab, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<4x32x1000xf16>, tensor<4x1000x2120xf16>) -> tensor<4x32x2120xf16>
    %s0 = stablehlo.slice %full [0:1, 0:1, 0:2120] : (tensor<4x32x2120xf16>) -> tensor<1x1x2120xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<1x1x2120xf16>) -> tensor<1x2120xf16>
    %s1 = stablehlo.slice %full [1:2, 1:6, 0:2120] : (tensor<4x32x2120xf16>) -> tensor<1x5x2120xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<1x5x2120xf16>) -> tensor<5x2120xf16>
    %s2 = stablehlo.slice %full [2:3, 6:7, 0:2120] : (tensor<4x32x2120xf16>) -> tensor<1x1x2120xf16>
    %r2 = stablehlo.reshape %s2 : (tensor<1x1x2120xf16>) -> tensor<1x2120xf16>
    %s3 = stablehlo.slice %full [3:4, 7:32, 0:2120] : (tensor<4x32x2120xf16>) -> tensor<1x25x2120xf16>
    %r3 = stablehlo.reshape %s3 : (tensor<1x25x2120xf16>) -> tensor<25x2120xf16>
    %out = stablehlo.concatenate %r0, %r1, %r2, %r3, dim = 0 : (tensor<1x2120xf16>, tensor<5x2120xf16>, tensor<1x2120xf16>, tensor<25x2120xf16>) -> tensor<32x2120xf16>
    return %out : tensor<32x2120xf16>
  }
}
