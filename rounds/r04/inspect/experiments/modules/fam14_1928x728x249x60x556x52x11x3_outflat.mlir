module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<931x728xf16>, %arg1: tensor<6x728x1928xf16>) -> (tensor<931x1928xf16> {jax.result_info = "result"}) {
    %full = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<931x728xf16>, tensor<6x728x1928xf16>) -> tensor<931x6x1928xf16>
    %s0 = stablehlo.slice %full [0:249, 0:1, 0:1928] : (tensor<931x6x1928xf16>) -> tensor<249x1x1928xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<249x1x1928xf16>) -> tensor<249x1928xf16>
    %s1 = stablehlo.slice %full [249:309, 1:2, 0:1928] : (tensor<931x6x1928xf16>) -> tensor<60x1x1928xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<60x1x1928xf16>) -> tensor<60x1928xf16>
    %s2 = stablehlo.slice %full [309:865, 2:3, 0:1928] : (tensor<931x6x1928xf16>) -> tensor<556x1x1928xf16>
    %r2 = stablehlo.reshape %s2 : (tensor<556x1x1928xf16>) -> tensor<556x1928xf16>
    %s3 = stablehlo.slice %full [865:917, 3:4, 0:1928] : (tensor<931x6x1928xf16>) -> tensor<52x1x1928xf16>
    %r3 = stablehlo.reshape %s3 : (tensor<52x1x1928xf16>) -> tensor<52x1928xf16>
    %s4 = stablehlo.slice %full [917:928, 4:5, 0:1928] : (tensor<931x6x1928xf16>) -> tensor<11x1x1928xf16>
    %r4 = stablehlo.reshape %s4 : (tensor<11x1x1928xf16>) -> tensor<11x1928xf16>
    %s5 = stablehlo.slice %full [928:931, 5:6, 0:1928] : (tensor<931x6x1928xf16>) -> tensor<3x1x1928xf16>
    %r5 = stablehlo.reshape %s5 : (tensor<3x1x1928xf16>) -> tensor<3x1928xf16>
    %out = stablehlo.concatenate %r0, %r1, %r2, %r3, %r4, %r5, dim = 0 : (tensor<249x1928xf16>, tensor<60x1928xf16>, tensor<556x1928xf16>, tensor<52x1928xf16>, tensor<11x1928xf16>, tensor<3x1928xf16>) -> tensor<931x1928xf16>
    return %out : tensor<931x1928xf16>
  }
}
