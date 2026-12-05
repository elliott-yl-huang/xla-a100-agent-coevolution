module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<3277x51xf32>, %arg1: tensor<51x181xf32>) -> (tensor<3277x181xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<3277x51xf32>, tensor<51x181xf32>) -> tensor<3277x181xf32>
    return %0 : tensor<3277x181xf32>
  }
}
