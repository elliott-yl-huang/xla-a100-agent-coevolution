module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4096x4096xi8>, %arg1: tensor<4096x4096xi8>) -> (tensor<4096x4096xi32> {jax.result_info = "result"}) {
    %0 = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<4096x4096xi8>) -> tensor<4096x4096xi8>
    %1 = stablehlo.dot_general %arg0, %0, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<4096x4096xi8>, tensor<4096x4096xi8>) -> tensor<4096x4096xi32>
    %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<4096x4096xi32>) -> tensor<4096x4096xi32>
    return %2 : tensor<4096x4096xi32>
  }
}
