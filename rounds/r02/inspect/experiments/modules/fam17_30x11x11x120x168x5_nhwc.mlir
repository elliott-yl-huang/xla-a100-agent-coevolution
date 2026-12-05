module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<30x11x11x120xf16>, %arg1: tensor<168x5x5x120xf16>) -> (tensor<30x11x11x168xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, 0, 1, f]x[o, 0, 1, i]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[2, 2], [2, 2]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]} : (tensor<30x11x11x120xf16>, tensor<168x5x5x120xf16>) -> tensor<30x11x11x168xf32>
    return %0 : tensor<30x11x11x168xf32>
  }
}
