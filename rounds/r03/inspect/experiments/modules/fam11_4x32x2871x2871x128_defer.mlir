module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4x32x2871x128xf16>, %arg1: tensor<4x32x2871x128xf16>, %arg2: tensor<4x32x2871x128xf16>) -> (tensor<4x32x2871x128xf16> {jax.result_info = "result"}) {
    %cst = stablehlo.constant dense<1.131250e+01> : tensor<f16>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f16>) -> tensor<4x32x2871x128xf16>
    %1 = stablehlo.divide %arg0, %0 : tensor<4x32x2871x128xf16>
    %2 = stablehlo.transpose %arg1, dims = [0, 1, 3, 2] : (tensor<4x32x2871x128xf16>) -> tensor<4x32x128x2871xf16>
    %3 = stablehlo.reshape %1 : (tensor<4x32x2871x128xf16>) -> tensor<128x2871x128xf16>
    %4 = stablehlo.reshape %2 : (tensor<4x32x128x2871xf16>) -> tensor<128x128x2871xf16>
    %5 = stablehlo.dot_general %3, %4, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<128x2871x128xf16>, tensor<128x128x2871xf16>) -> tensor<128x2871x2871xf16>
    %6 = stablehlo.reshape %5 : (tensor<128x2871x2871xf16>) -> tensor<4x32x2871x2871xf16>
    %7 = stablehlo.convert %6 : (tensor<4x32x2871x2871xf16>) -> tensor<4x32x2871x2871xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %8 = stablehlo.reduce(%7 init: %cst_0) applies stablehlo.maximum across dimensions = [3] : (tensor<4x32x2871x2871xf32>, tensor<f32>) -> tensor<4x32x2871xf32>
    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %9 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x32x2871xf32>
    %10 = stablehlo.maximum %9, %8 : tensor<4x32x2871xf32>
    %11 = stablehlo.broadcast_in_dim %10, dims = [0, 1, 2] : (tensor<4x32x2871xf32>) -> tensor<4x32x2871x1xf32>
    %12 = stablehlo.broadcast_in_dim %11, dims = [0, 1, 2, 3] : (tensor<4x32x2871x1xf32>) -> tensor<4x32x2871x2871xf32>
    %13 = stablehlo.subtract %7, %12 : tensor<4x32x2871x2871xf32>
    %14 = stablehlo.exponential %13 : tensor<4x32x2871x2871xf32>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %15 = stablehlo.reduce(%14 init: %cst_2) applies stablehlo.add across dimensions = [3] : (tensor<4x32x2871x2871xf32>, tensor<f32>) -> tensor<4x32x2871xf32>
    %16 = stablehlo.convert %14 : (tensor<4x32x2871x2871xf32>) -> tensor<4x32x2871x2871xf16>
    %17 = stablehlo.reshape %16 : (tensor<4x32x2871x2871xf16>) -> tensor<128x2871x2871xf16>
    %18 = stablehlo.reshape %arg2 : (tensor<4x32x2871x128xf16>) -> tensor<128x2871x128xf16>
    %19 = stablehlo.dot_general %17, %18, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<128x2871x2871xf16>, tensor<128x2871x128xf16>) -> tensor<128x2871x128xf32>
    %20 = stablehlo.reshape %19 : (tensor<128x2871x128xf32>) -> tensor<4x32x2871x128xf32>
    %21 = stablehlo.broadcast_in_dim %15, dims = [0, 1, 2] : (tensor<4x32x2871xf32>) -> tensor<4x32x2871x128xf32>
    %22 = stablehlo.divide %20, %21 : tensor<4x32x2871x128xf32>
    %23 = stablehlo.convert %22 : (tensor<4x32x2871x128xf32>) -> tensor<4x32x2871x128xf16>
    return %23 : tensor<4x32x2871x128xf16>
  }
}
