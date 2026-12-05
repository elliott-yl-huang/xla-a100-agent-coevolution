module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x32x2463x128xf16>, %arg1: tensor<1x32x2463x128xf16>, %arg2: tensor<1x32x2463x128xf16>) -> (tensor<1x32x2463x128xf16> {jax.result_info = "result"}) {
    %cst = stablehlo.constant dense<1.131250e+01> : tensor<f16>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f16>) -> tensor<1x32x2463x128xf16>
    %1 = stablehlo.divide %arg0, %0 : tensor<1x32x2463x128xf16>
    %2 = stablehlo.transpose %arg1, dims = [0, 1, 3, 2] : (tensor<1x32x2463x128xf16>) -> tensor<1x32x128x2463xf16>
    %3 = stablehlo.reshape %1 : (tensor<1x32x2463x128xf16>) -> tensor<32x2463x128xf16>
    %4 = stablehlo.reshape %2 : (tensor<1x32x128x2463xf16>) -> tensor<32x128x2463xf16>
    %5 = stablehlo.dot_general %3, %4, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2463x128xf16>, tensor<32x128x2463xf16>) -> tensor<32x2463x2463xf16>
    %6 = stablehlo.reshape %5 : (tensor<32x2463x2463xf16>) -> tensor<1x32x2463x2463xf16>
    %7 = stablehlo.convert %6 : (tensor<1x32x2463x2463xf16>) -> tensor<1x32x2463x2463xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %8 = stablehlo.reduce(%7 init: %cst_0) applies stablehlo.maximum across dimensions = [3] : (tensor<1x32x2463x2463xf32>, tensor<f32>) -> tensor<1x32x2463xf32>
    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %9 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<1x32x2463xf32>
    %10 = stablehlo.maximum %9, %8 : tensor<1x32x2463xf32>
    %11 = stablehlo.broadcast_in_dim %10, dims = [0, 1, 2] : (tensor<1x32x2463xf32>) -> tensor<1x32x2463x1xf32>
    %12 = stablehlo.broadcast_in_dim %11, dims = [0, 1, 2, 3] : (tensor<1x32x2463x1xf32>) -> tensor<1x32x2463x2463xf32>
    %13 = stablehlo.subtract %7, %12 : tensor<1x32x2463x2463xf32>
    %14 = stablehlo.exponential %13 : tensor<1x32x2463x2463xf32>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %15 = stablehlo.reduce(%14 init: %cst_2) applies stablehlo.add across dimensions = [3] : (tensor<1x32x2463x2463xf32>, tensor<f32>) -> tensor<1x32x2463xf32>
    %16 = stablehlo.convert %14 : (tensor<1x32x2463x2463xf32>) -> tensor<1x32x2463x2463xf16>
    %17 = stablehlo.reshape %16 : (tensor<1x32x2463x2463xf16>) -> tensor<32x2463x2463xf16>
    %18 = stablehlo.reshape %arg2 : (tensor<1x32x2463x128xf16>) -> tensor<32x2463x128xf16>
    %19 = stablehlo.dot_general %17, %18, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2463x2463xf16>, tensor<32x2463x128xf16>) -> tensor<32x2463x128xf32>
    %20 = stablehlo.reshape %19 : (tensor<32x2463x128xf32>) -> tensor<1x32x2463x128xf32>
    %21 = stablehlo.broadcast_in_dim %15, dims = [0, 1, 2] : (tensor<1x32x2463xf32>) -> tensor<1x32x2463x128xf32>
    %22 = stablehlo.divide %20, %21 : tensor<1x32x2463x128xf32>
    %23 = stablehlo.convert %22 : (tensor<1x32x2463x128xf32>) -> tensor<1x32x2463x128xf16>
    return %23 : tensor<1x32x2463x128xf16>
  }
}
