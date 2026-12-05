module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x16x2048x192xf16>, %arg1: tensor<2x4x2048x192xf16>, %arg2: tensor<2x4x2048x192xf16>, %arg3: tensor<2x16x2048x192xf16>) -> (tensor<2x16x2048x192xf16> {jax.result_info = "result[0]"}, tensor<2x4x2048x192xf16> {jax.result_info = "result[1]"}, tensor<2x4x2048x192xf16> {jax.result_info = "result[2]"}) {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1, 3, 4] : (tensor<2x4x2048x192xf16>) -> tensor<2x4x1x2048x192xf16>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1, 3, 4] : (tensor<2x4x2048x192xf16>) -> tensor<2x4x1x2048x192xf16>
    %2 = stablehlo.broadcast_in_dim %1, dims = [0, 1, 2, 3, 4] : (tensor<2x4x1x2048x192xf16>) -> tensor<2x4x4x2048x192xf16>
    %3 = stablehlo.reshape %2 : (tensor<2x4x4x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %4 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1, 3, 4] : (tensor<2x4x2048x192xf16>) -> tensor<2x4x1x2048x192xf16>
    %5 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1, 3, 4] : (tensor<2x4x2048x192xf16>) -> tensor<2x4x1x2048x192xf16>
    %6 = stablehlo.broadcast_in_dim %5, dims = [0, 1, 2, 3, 4] : (tensor<2x4x1x2048x192xf16>) -> tensor<2x4x4x2048x192xf16>
    %7 = stablehlo.reshape %6 : (tensor<2x4x4x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %cst = stablehlo.constant dense<0.07216878364870323> : tensor<f32>
    %8 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x16x2048x192xf32>
    %exs1x = stablehlo.convert %arg0 : (tensor<2x16x2048x192xf16>) -> tensor<2x16x2048x192xf32>
    %exs1p = stablehlo.multiply %exs1x, %8 : tensor<2x16x2048x192xf32>
    %9 = stablehlo.convert %exs1p : (tensor<2x16x2048x192xf32>) -> tensor<2x16x2048x192xf16>
    %10 = stablehlo.transpose %3, dims = [0, 1, 3, 2] : (tensor<2x16x2048x192xf16>) -> tensor<2x16x192x2048xf16>
    %11 = stablehlo.reshape %9 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %12 = stablehlo.reshape %10 : (tensor<2x16x192x2048xf16>) -> tensor<32x192x2048xf16>
    %13 = stablehlo.dot_general %11, %12, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x192xf16>, tensor<32x192x2048xf16>) -> tensor<32x2048x2048xf16>
    %14 = stablehlo.reshape %13 : (tensor<32x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %cst_0 = stablehlo.constant dense<5.000000e+01> : tensor<f16>
    %15 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f16>) -> tensor<2x16x2048x2048xf16>
    %16 = stablehlo.divide %14, %15 : tensor<2x16x2048x2048xf16>
    %17 = stablehlo.tanh %16 : tensor<2x16x2048x2048xf16>
    %cst_1 = stablehlo.constant dense<5.000000e+01> : tensor<f16>
    %18 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f16>) -> tensor<2x16x2048x2048xf16>
    %19 = stablehlo.multiply %17, %18 : tensor<2x16x2048x2048xf16>
    %20 = stablehlo.convert %19 : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf32>
    %cst_2 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %21 = stablehlo.reduce(%20 init: %cst_2) applies stablehlo.maximum across dimensions = [3] : (tensor<2x16x2048x2048xf32>, tensor<f32>) -> tensor<2x16x2048xf32>
    %cst_3 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %22 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<2x16x2048xf32>
    %23 = stablehlo.maximum %22, %21 : tensor<2x16x2048xf32>
    %24 = stablehlo.broadcast_in_dim %23, dims = [0, 1, 2] : (tensor<2x16x2048xf32>) -> tensor<2x16x2048x1xf32>
    %25 = stablehlo.broadcast_in_dim %24, dims = [0, 1, 2, 3] : (tensor<2x16x2048x1xf32>) -> tensor<2x16x2048x2048xf32>
    %26 = stablehlo.subtract %20, %25 : tensor<2x16x2048x2048xf32>
    %27 = stablehlo.exponential %26 : tensor<2x16x2048x2048xf32>
    %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %28 = stablehlo.reduce(%27 init: %cst_4) applies stablehlo.add across dimensions = [3] : (tensor<2x16x2048x2048xf32>, tensor<f32>) -> tensor<2x16x2048xf32>
    %29 = stablehlo.broadcast_in_dim %28, dims = [0, 1, 2] : (tensor<2x16x2048xf32>) -> tensor<2x16x2048x1xf32>
    %30 = stablehlo.broadcast_in_dim %29, dims = [0, 1, 2, 3] : (tensor<2x16x2048x1xf32>) -> tensor<2x16x2048x2048xf32>
    %31 = stablehlo.divide %27, %30 : tensor<2x16x2048x2048xf32>
    %32 = stablehlo.convert %31 : (tensor<2x16x2048x2048xf32>) -> tensor<2x16x2048x2048xf16>
    %33 = stablehlo.transpose %32, dims = [0, 1, 3, 2] : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %34 = stablehlo.reshape %33 : (tensor<2x16x2048x2048xf16>) -> tensor<32x2048x2048xf16>
    %35 = stablehlo.reshape %arg3 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %36 = stablehlo.dot_general %34, %35, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x2048xf16>, tensor<32x2048x192xf16>) -> tensor<32x2048x192xf16>
    %37 = stablehlo.reshape %36 : (tensor<32x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %38 = stablehlo.transpose %7, dims = [0, 1, 3, 2] : (tensor<2x16x2048x192xf16>) -> tensor<2x16x192x2048xf16>
    %39 = stablehlo.reshape %arg3 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %40 = stablehlo.reshape %38 : (tensor<2x16x192x2048xf16>) -> tensor<32x192x2048xf16>
    %41 = stablehlo.dot_general %39, %40, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x192xf16>, tensor<32x192x2048xf16>) -> tensor<32x2048x2048xf16>
    %42 = stablehlo.reshape %41 : (tensor<32x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %43 = stablehlo.convert %42 : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf32>
    %44 = stablehlo.multiply %43, %31 : tensor<2x16x2048x2048xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %45 = stablehlo.reduce(%44 init: %cst_5) applies stablehlo.add across dimensions = [3] : (tensor<2x16x2048x2048xf32>, tensor<f32>) -> tensor<2x16x2048xf32>
    %46 = stablehlo.broadcast_in_dim %45, dims = [0, 1, 2] : (tensor<2x16x2048xf32>) -> tensor<2x16x2048x1xf32>
    %cst_6 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %47 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<2x16x2048x1xf32>
    %48 = stablehlo.multiply %46, %47 : tensor<2x16x2048x1xf32>
    %49 = stablehlo.broadcast_in_dim %48, dims = [0, 1, 2, 3] : (tensor<2x16x2048x1xf32>) -> tensor<2x16x2048x2048xf32>
    %50 = stablehlo.subtract %43, %49 : tensor<2x16x2048x2048xf32>
    %51 = stablehlo.multiply %31, %50 : tensor<2x16x2048x2048xf32>
    %52 = stablehlo.convert %17 : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf32>
    %53 = stablehlo.convert %17 : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf32>
    %54 = stablehlo.multiply %52, %53 : tensor<2x16x2048x2048xf32>
    %cst_7 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %55 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<2x16x2048x2048xf32>
    %56 = stablehlo.multiply %54, %55 : tensor<2x16x2048x2048xf32>
    %cst_8 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %57 = stablehlo.broadcast_in_dim %cst_8, dims = [] : (tensor<f32>) -> tensor<2x16x2048x2048xf32>
    %58 = stablehlo.subtract %57, %56 : tensor<2x16x2048x2048xf32>
    %59 = stablehlo.multiply %51, %58 : tensor<2x16x2048x2048xf32>
    %60 = stablehlo.convert %59 : (tensor<2x16x2048x2048xf32>) -> tensor<2x16x2048x2048xf16>
    %61 = stablehlo.reshape %60 : (tensor<2x16x2048x2048xf16>) -> tensor<32x2048x2048xf16>
    %62 = stablehlo.reshape %3 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %63 = stablehlo.dot_general %61, %62, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x2048xf16>, tensor<32x2048x192xf16>) -> tensor<32x2048x192xf16>
    %64 = stablehlo.reshape %63 : (tensor<32x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %cst_9 = stablehlo.constant dense<0.07216878364870323> : tensor<f32>
    %65 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<2x16x2048x192xf32>
    %exs2x = stablehlo.convert %64 : (tensor<2x16x2048x192xf16>) -> tensor<2x16x2048x192xf32>
    %exs2p = stablehlo.multiply %exs2x, %65 : tensor<2x16x2048x192xf32>
    %66 = stablehlo.convert %exs2p : (tensor<2x16x2048x192xf32>) -> tensor<2x16x2048x192xf16>
    %67 = stablehlo.transpose %60, dims = [0, 1, 3, 2] : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %68 = stablehlo.reshape %67 : (tensor<2x16x2048x2048xf16>) -> tensor<32x2048x2048xf16>
    %69 = stablehlo.reshape %arg0 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %70 = stablehlo.dot_general %68, %69, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x2048xf16>, tensor<32x2048x192xf16>) -> tensor<32x2048x192xf16>
    %71 = stablehlo.reshape %70 : (tensor<32x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %cst_10 = stablehlo.constant dense<0.07216878364870323> : tensor<f32>
    %72 = stablehlo.broadcast_in_dim %cst_10, dims = [] : (tensor<f32>) -> tensor<2x16x2048x192xf32>
    %exs3x = stablehlo.convert %71 : (tensor<2x16x2048x192xf16>) -> tensor<2x16x2048x192xf32>
    %exs3p = stablehlo.multiply %exs3x, %72 : tensor<2x16x2048x192xf32>
    %73 = stablehlo.convert %exs3p : (tensor<2x16x2048x192xf32>) -> tensor<2x16x2048x192xf16>
    %74 = stablehlo.reshape %73 : (tensor<2x16x2048x192xf16>) -> tensor<2x4x4x2048x192xf16>
    %75 = stablehlo.convert %74 : (tensor<2x4x4x2048x192xf16>) -> tensor<2x4x4x2048x192xf32>
    %cst_11 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %76 = stablehlo.reduce(%75 init: %cst_11) applies stablehlo.add across dimensions = [2] : (tensor<2x4x4x2048x192xf32>, tensor<f32>) -> tensor<2x4x2048x192xf32>
    %77 = stablehlo.convert %76 : (tensor<2x4x2048x192xf32>) -> tensor<2x4x2048x192xf16>
    %78 = stablehlo.reshape %37 : (tensor<2x16x2048x192xf16>) -> tensor<2x4x4x2048x192xf16>
    %79 = stablehlo.convert %78 : (tensor<2x4x4x2048x192xf16>) -> tensor<2x4x4x2048x192xf32>
    %cst_12 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %80 = stablehlo.reduce(%79 init: %cst_12) applies stablehlo.add across dimensions = [2] : (tensor<2x4x4x2048x192xf32>, tensor<f32>) -> tensor<2x4x2048x192xf32>
    %81 = stablehlo.convert %80 : (tensor<2x4x2048x192xf32>) -> tensor<2x4x2048x192xf16>
    return %66, %77, %81 : tensor<2x16x2048x192xf16>, tensor<2x4x2048x192xf16>, tensor<2x4x2048x192xf16>
  }
}
