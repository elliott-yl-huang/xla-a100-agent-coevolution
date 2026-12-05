module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x154x154x40xf16>, %arg1: tensor<16x5x5x40xf16>) -> (tensor<1x154x154x16xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.transpose %arg0, dims = [0, 3, 1, 2] : (tensor<1x154x154x40xf16>) -> tensor<1x40x154x154xf16>
    %1 = stablehlo.transpose %arg1, dims = [0, 3, 1, 2] : (tensor<16x5x5x40xf16>) -> tensor<16x40x5x5xf16>
    %2 = stablehlo.convert %0 : (tensor<1x40x154x154xf16>) -> tensor<1x40x154x154xf32>
    %3 = stablehlo.convert %1 : (tensor<16x40x5x5xf16>) -> tensor<16x40x5x5xf32>
    %4 = stablehlo.convolution(%2, %3) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[2, 2], [2, 2]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<1x40x154x154xf32>, tensor<16x40x5x5xf32>) -> tensor<1x16x154x154xf32>
    %5 = stablehlo.transpose %4, dims = [0, 2, 3, 1] : (tensor<1x16x154x154xf32>) -> tensor<1x154x154x16xf32>
    return %5 : tensor<1x154x154x16xf32>
  }
}
