module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<47x2000xf16>, %arg1: tensor<4x2000x528xf16>) -> (tensor<47x528xf16> {jax.result_info = "result"}) {
    %0 = stablehlo.constant dense<[1, 2, 8, 36]> : tensor<4xi32>
    %1 = "chlo.ragged_dot"(%arg0, %arg1, %0) {ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>, precision_config = [#chlo<precision HIGHEST>, #chlo<precision HIGHEST>]} : (tensor<47x2000xf16>, tensor<4x2000x528xf16>, tensor<4xi32>) -> tensor<47x528xf16>
    return %1 : tensor<47x528xf16>
  }
}
