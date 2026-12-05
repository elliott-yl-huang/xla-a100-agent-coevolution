module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4x6x2048x128xf16>, %arg1: tensor<4x6x2048x128xf16>, %arg2: tensor<4x6x2048x128xf16>, %arg3: tensor<4x6x2048x128xf16>) -> (tensor<4x6x2048x128xf16> {jax.result_info = "result[0]"}, tensor<4x6x2048x128xf16> {jax.result_info = "result[1]"}, tensor<4x6x2048x128xf16> {jax.result_info = "result[2]"}) {
    %0 = stablehlo.transpose %arg1, dims = [0, 1, 3, 2] : (tensor<4x6x2048x128xf16>) -> tensor<4x6x128x2048xf16>
    %1 = stablehlo.reshape %arg0 : (tensor<4x6x2048x128xf16>) -> tensor<24x2048x128xf16>
    %2 = stablehlo.reshape %0 : (tensor<4x6x128x2048xf16>) -> tensor<24x128x2048xf16>
    %3 = stablehlo.dot_general %1, %2, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<24x2048x128xf16>, tensor<24x128x2048xf16>) -> tensor<24x2048x2048xf16>
    %4 = stablehlo.reshape %3 : (tensor<24x2048x2048xf16>) -> tensor<4x6x2048x2048xf16>
    %cst = stablehlo.constant dense<8.837890e-02> : tensor<f16>
    %5 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f16>) -> tensor<4x6x2048x2048xf16>
    %6 = stablehlo.multiply %4, %5 : tensor<4x6x2048x2048xf16>
    %7 = stablehlo.convert %6 : (tensor<4x6x2048x2048xf16>) -> tensor<4x6x2048x2048xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %8 = stablehlo.reduce(%7 init: %cst_0) applies stablehlo.maximum across dimensions = [3] : (tensor<4x6x2048x2048xf32>, tensor<f32>) -> tensor<4x6x2048xf32>
    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %9 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x6x2048xf32>
    %10 = stablehlo.maximum %9, %8 : tensor<4x6x2048xf32>
    %11 = stablehlo.broadcast_in_dim %10, dims = [0, 1, 2] : (tensor<4x6x2048xf32>) -> tensor<4x6x2048x1xf32>
    %12 = stablehlo.broadcast_in_dim %11, dims = [0, 1, 2, 3] : (tensor<4x6x2048x1xf32>) -> tensor<4x6x2048x2048xf32>
    %13 = stablehlo.subtract %7, %12 : tensor<4x6x2048x2048xf32>
    %14 = stablehlo.exponential %13 : tensor<4x6x2048x2048xf32>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %15 = stablehlo.reduce(%14 init: %cst_2) applies stablehlo.add across dimensions = [3] : (tensor<4x6x2048x2048xf32>, tensor<f32>) -> tensor<4x6x2048xf32>
    %16 = stablehlo.broadcast_in_dim %15, dims = [0, 1, 2] : (tensor<4x6x2048xf32>) -> tensor<4x6x2048x1xf32>
    %17 = stablehlo.broadcast_in_dim %16, dims = [0, 1, 2, 3] : (tensor<4x6x2048x1xf32>) -> tensor<4x6x2048x2048xf32>
    %18 = stablehlo.divide %14, %17 : tensor<4x6x2048x2048xf32>
    %pb = stablehlo.optimization_barrier %18 : tensor<4x6x2048x2048xf32>
    %19 = stablehlo.convert %pb : (tensor<4x6x2048x2048xf32>) -> tensor<4x6x2048x2048xf16>
    %20 = stablehlo.transpose %19, dims = [0, 1, 3, 2] : (tensor<4x6x2048x2048xf16>) -> tensor<4x6x2048x2048xf16>
    %21 = stablehlo.reshape %20 : (tensor<4x6x2048x2048xf16>) -> tensor<24x2048x2048xf16>
    %22 = stablehlo.reshape %arg3 : (tensor<4x6x2048x128xf16>) -> tensor<24x2048x128xf16>
    %23 = stablehlo.dot_general %21, %22, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<24x2048x2048xf16>, tensor<24x2048x128xf16>) -> tensor<24x2048x128xf16>
    %24 = stablehlo.reshape %23 : (tensor<24x2048x128xf16>) -> tensor<4x6x2048x128xf16>
    %25 = stablehlo.transpose %arg2, dims = [0, 1, 3, 2] : (tensor<4x6x2048x128xf16>) -> tensor<4x6x128x2048xf16>
    %26 = stablehlo.reshape %arg3 : (tensor<4x6x2048x128xf16>) -> tensor<24x2048x128xf16>
    %27 = stablehlo.reshape %25 : (tensor<4x6x128x2048xf16>) -> tensor<24x128x2048xf16>
    %28 = stablehlo.dot_general %26, %27, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<24x2048x128xf16>, tensor<24x128x2048xf16>) -> tensor<24x2048x2048xf16>
    %29 = stablehlo.reshape %28 : (tensor<24x2048x2048xf16>) -> tensor<4x6x2048x2048xf16>
    %30 = stablehlo.convert %29 : (tensor<4x6x2048x2048xf16>) -> tensor<4x6x2048x2048xf32>
    %31 = stablehlo.multiply %30, %pb : tensor<4x6x2048x2048xf32>
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %32 = stablehlo.reduce(%31 init: %cst_3) applies stablehlo.add across dimensions = [3] : (tensor<4x6x2048x2048xf32>, tensor<f32>) -> tensor<4x6x2048xf32>
    %33 = stablehlo.broadcast_in_dim %32, dims = [0, 1, 2] : (tensor<4x6x2048xf32>) -> tensor<4x6x2048x1xf32>
    %cst_4 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %34 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<4x6x2048x1xf32>
    %35 = stablehlo.multiply %33, %34 : tensor<4x6x2048x1xf32>
    %36 = stablehlo.broadcast_in_dim %35, dims = [0, 1, 2, 3] : (tensor<4x6x2048x1xf32>) -> tensor<4x6x2048x2048xf32>
    %37 = stablehlo.subtract %30, %36 : tensor<4x6x2048x2048xf32>
    %38 = stablehlo.multiply %pb, %37 : tensor<4x6x2048x2048xf32>
    %39 = stablehlo.convert %38 : (tensor<4x6x2048x2048xf32>) -> tensor<4x6x2048x2048xf16>
    %40 = stablehlo.reshape %39 : (tensor<4x6x2048x2048xf16>) -> tensor<24x2048x2048xf16>
    %41 = stablehlo.reshape %arg1 : (tensor<4x6x2048x128xf16>) -> tensor<24x2048x128xf16>
    %42 = stablehlo.dot_general %40, %41, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<24x2048x2048xf16>, tensor<24x2048x128xf16>) -> tensor<24x2048x128xf16>
    %43 = stablehlo.reshape %42 : (tensor<24x2048x128xf16>) -> tensor<4x6x2048x128xf16>
    %cst_5 = stablehlo.constant dense<8.837890e-02> : tensor<f16>
    %44 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f16>) -> tensor<4x6x2048x128xf16>
    %45 = stablehlo.multiply %43, %44 : tensor<4x6x2048x128xf16>
    %46 = stablehlo.transpose %39, dims = [0, 1, 3, 2] : (tensor<4x6x2048x2048xf16>) -> tensor<4x6x2048x2048xf16>
    %47 = stablehlo.reshape %46 : (tensor<4x6x2048x2048xf16>) -> tensor<24x2048x2048xf16>
    %48 = stablehlo.reshape %arg0 : (tensor<4x6x2048x128xf16>) -> tensor<24x2048x128xf16>
    %49 = stablehlo.dot_general %47, %48, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<24x2048x2048xf16>, tensor<24x2048x128xf16>) -> tensor<24x2048x128xf16>
    %50 = stablehlo.reshape %49 : (tensor<24x2048x128xf16>) -> tensor<4x6x2048x128xf16>
    %cst_6 = stablehlo.constant dense<8.837890e-02> : tensor<f16>
    %51 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f16>) -> tensor<4x6x2048x128xf16>
    %52 = stablehlo.multiply %50, %51 : tensor<4x6x2048x128xf16>
    return %45, %52, %24 : tensor<4x6x2048x128xf16>, tensor<4x6x2048x128xf16>, tensor<4x6x2048x128xf16>
  }
}
