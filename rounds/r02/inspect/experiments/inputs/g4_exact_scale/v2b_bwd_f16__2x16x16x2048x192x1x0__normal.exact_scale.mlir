module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x16x2048x192xf16>, %arg1: tensor<2x16x2048x192xf16>, %arg2: tensor<2x16x2048x192xf16>, %arg3: tensor<2x16x2048x192xf16>) -> (tensor<2x16x2048x192xf16> {jax.result_info = "result[0]"}, tensor<2x16x2048x192xf16> {jax.result_info = "result[1]"}, tensor<2x16x2048x192xf16> {jax.result_info = "result[2]"}) {
    %cst = stablehlo.constant dense<0.07216878364870323> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x16x2048x192xf32>
    %exs1x = stablehlo.convert %arg0 : (tensor<2x16x2048x192xf16>) -> tensor<2x16x2048x192xf32>
    %exs1p = stablehlo.multiply %exs1x, %0 : tensor<2x16x2048x192xf32>
    %1 = stablehlo.convert %exs1p : (tensor<2x16x2048x192xf32>) -> tensor<2x16x2048x192xf16>
    %2 = stablehlo.transpose %arg1, dims = [0, 1, 3, 2] : (tensor<2x16x2048x192xf16>) -> tensor<2x16x192x2048xf16>
    %3 = stablehlo.reshape %1 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %4 = stablehlo.reshape %2 : (tensor<2x16x192x2048xf16>) -> tensor<32x192x2048xf16>
    %5 = stablehlo.dot_general %3, %4, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x192xf16>, tensor<32x192x2048xf16>) -> tensor<32x2048x2048xf16>
    %6 = stablehlo.reshape %5 : (tensor<32x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %7 = stablehlo.convert %6 : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf32>
    %8 = stablehlo.iota dim = 0 : tensor<2048xi64>
    %c = stablehlo.constant dense<1> : tensor<i64>
    %9 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i64>) -> tensor<2048xi64>
    %10 = stablehlo.multiply %9, %8 : tensor<2048xi64>
    %c_0 = stablehlo.constant dense<0> : tensor<i64>
    %11 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i64>) -> tensor<2048xi64>
    %12 = stablehlo.add %11, %10 : tensor<2048xi64>
    %13 = stablehlo.broadcast_in_dim %12, dims = [0] : (tensor<2048xi64>) -> tensor<2048x1xi64>
    %14 = stablehlo.iota dim = 0 : tensor<2048xi64>
    %c_1 = stablehlo.constant dense<1> : tensor<i64>
    %15 = stablehlo.broadcast_in_dim %c_1, dims = [] : (tensor<i64>) -> tensor<2048xi64>
    %16 = stablehlo.multiply %15, %14 : tensor<2048xi64>
    %c_2 = stablehlo.constant dense<0> : tensor<i64>
    %17 = stablehlo.broadcast_in_dim %c_2, dims = [] : (tensor<i64>) -> tensor<2048xi64>
    %18 = stablehlo.add %17, %16 : tensor<2048xi64>
    %19 = stablehlo.broadcast_in_dim %18, dims = [1] : (tensor<2048xi64>) -> tensor<1x2048xi64>
    %20 = stablehlo.broadcast_in_dim %12, dims = [0] : (tensor<2048xi64>) -> tensor<2048x1xi64>
    %c_3 = stablehlo.constant dense<0> : tensor<i64>
    %21 = stablehlo.broadcast_in_dim %c_3, dims = [] : (tensor<i64>) -> tensor<2048x1xi64>
    %22 = stablehlo.add %20, %21 : tensor<2048x1xi64>
    %23 = stablehlo.broadcast_in_dim %18, dims = [1] : (tensor<2048xi64>) -> tensor<1x2048xi64>
    %24 = stablehlo.broadcast_in_dim %23, dims = [0, 1] : (tensor<1x2048xi64>) -> tensor<2048x2048xi64>
    %25 = stablehlo.broadcast_in_dim %22, dims = [0, 1] : (tensor<2048x1xi64>) -> tensor<2048x2048xi64>
    %26 = stablehlo.compare LE, %24, %25, SIGNED : (tensor<2048x2048xi64>, tensor<2048x2048xi64>) -> tensor<2048x2048xi1>
    %27 = stablehlo.not %26 : tensor<2048x2048xi1>
    %cst_4 = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
    %28 = call @_where(%27, %cst_4, %7) : (tensor<2048x2048xi1>, tensor<f64>, tensor<2x16x2048x2048xf32>) -> tensor<2x16x2048x2048xf32>
    %cst_5 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %29 = stablehlo.reduce(%28 init: %cst_5) applies stablehlo.maximum across dimensions = [3] : (tensor<2x16x2048x2048xf32>, tensor<f32>) -> tensor<2x16x2048xf32>
    %cst_6 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %30 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<2x16x2048xf32>
    %31 = stablehlo.maximum %30, %29 : tensor<2x16x2048xf32>
    %32 = stablehlo.broadcast_in_dim %31, dims = [0, 1, 2] : (tensor<2x16x2048xf32>) -> tensor<2x16x2048x1xf32>
    %33 = stablehlo.broadcast_in_dim %32, dims = [0, 1, 2, 3] : (tensor<2x16x2048x1xf32>) -> tensor<2x16x2048x2048xf32>
    %34 = stablehlo.subtract %28, %33 : tensor<2x16x2048x2048xf32>
    %35 = stablehlo.exponential %34 : tensor<2x16x2048x2048xf32>
    %cst_7 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %36 = stablehlo.reduce(%35 init: %cst_7) applies stablehlo.add across dimensions = [3] : (tensor<2x16x2048x2048xf32>, tensor<f32>) -> tensor<2x16x2048xf32>
    %37 = stablehlo.broadcast_in_dim %36, dims = [0, 1, 2] : (tensor<2x16x2048xf32>) -> tensor<2x16x2048x1xf32>
    %38 = stablehlo.broadcast_in_dim %37, dims = [0, 1, 2, 3] : (tensor<2x16x2048x1xf32>) -> tensor<2x16x2048x2048xf32>
    %39 = stablehlo.divide %35, %38 : tensor<2x16x2048x2048xf32>
    %40 = stablehlo.convert %39 : (tensor<2x16x2048x2048xf32>) -> tensor<2x16x2048x2048xf16>
    %41 = stablehlo.transpose %40, dims = [0, 1, 3, 2] : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %42 = stablehlo.reshape %41 : (tensor<2x16x2048x2048xf16>) -> tensor<32x2048x2048xf16>
    %43 = stablehlo.reshape %arg3 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %44 = stablehlo.dot_general %42, %43, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x2048xf16>, tensor<32x2048x192xf16>) -> tensor<32x2048x192xf16>
    %45 = stablehlo.reshape %44 : (tensor<32x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %46 = stablehlo.transpose %arg2, dims = [0, 1, 3, 2] : (tensor<2x16x2048x192xf16>) -> tensor<2x16x192x2048xf16>
    %47 = stablehlo.reshape %arg3 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %48 = stablehlo.reshape %46 : (tensor<2x16x192x2048xf16>) -> tensor<32x192x2048xf16>
    %49 = stablehlo.dot_general %47, %48, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x192xf16>, tensor<32x192x2048xf16>) -> tensor<32x2048x2048xf16>
    %50 = stablehlo.reshape %49 : (tensor<32x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %51 = stablehlo.convert %50 : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf32>
    %52 = stablehlo.multiply %51, %39 : tensor<2x16x2048x2048xf32>
    %cst_8 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %53 = stablehlo.reduce(%52 init: %cst_8) applies stablehlo.add across dimensions = [3] : (tensor<2x16x2048x2048xf32>, tensor<f32>) -> tensor<2x16x2048xf32>
    %54 = stablehlo.broadcast_in_dim %53, dims = [0, 1, 2] : (tensor<2x16x2048xf32>) -> tensor<2x16x2048x1xf32>
    %cst_9 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %55 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<2x16x2048x1xf32>
    %56 = stablehlo.multiply %54, %55 : tensor<2x16x2048x1xf32>
    %57 = stablehlo.broadcast_in_dim %56, dims = [0, 1, 2, 3] : (tensor<2x16x2048x1xf32>) -> tensor<2x16x2048x2048xf32>
    %58 = stablehlo.subtract %51, %57 : tensor<2x16x2048x2048xf32>
    %59 = stablehlo.multiply %39, %58 : tensor<2x16x2048x2048xf32>
    %60 = stablehlo.convert %59 : (tensor<2x16x2048x2048xf32>) -> tensor<2x16x2048x2048xf16>
    %61 = stablehlo.reshape %60 : (tensor<2x16x2048x2048xf16>) -> tensor<32x2048x2048xf16>
    %62 = stablehlo.reshape %arg1 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %63 = stablehlo.dot_general %61, %62, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x2048xf16>, tensor<32x2048x192xf16>) -> tensor<32x2048x192xf16>
    %64 = stablehlo.reshape %63 : (tensor<32x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %cst_10 = stablehlo.constant dense<0.07216878364870323> : tensor<f32>
    %65 = stablehlo.broadcast_in_dim %cst_10, dims = [] : (tensor<f32>) -> tensor<2x16x2048x192xf32>
    %exs2x = stablehlo.convert %64 : (tensor<2x16x2048x192xf16>) -> tensor<2x16x2048x192xf32>
    %exs2p = stablehlo.multiply %exs2x, %65 : tensor<2x16x2048x192xf32>
    %66 = stablehlo.convert %exs2p : (tensor<2x16x2048x192xf32>) -> tensor<2x16x2048x192xf16>
    %67 = stablehlo.transpose %60, dims = [0, 1, 3, 2] : (tensor<2x16x2048x2048xf16>) -> tensor<2x16x2048x2048xf16>
    %68 = stablehlo.reshape %67 : (tensor<2x16x2048x2048xf16>) -> tensor<32x2048x2048xf16>
    %69 = stablehlo.reshape %arg0 : (tensor<2x16x2048x192xf16>) -> tensor<32x2048x192xf16>
    %70 = stablehlo.dot_general %68, %69, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<32x2048x2048xf16>, tensor<32x2048x192xf16>) -> tensor<32x2048x192xf16>
    %71 = stablehlo.reshape %70 : (tensor<32x2048x192xf16>) -> tensor<2x16x2048x192xf16>
    %cst_11 = stablehlo.constant dense<0.07216878364870323> : tensor<f32>
    %72 = stablehlo.broadcast_in_dim %cst_11, dims = [] : (tensor<f32>) -> tensor<2x16x2048x192xf32>
    %exs3x = stablehlo.convert %71 : (tensor<2x16x2048x192xf16>) -> tensor<2x16x2048x192xf32>
    %exs3p = stablehlo.multiply %exs3x, %72 : tensor<2x16x2048x192xf32>
    %73 = stablehlo.convert %exs3p : (tensor<2x16x2048x192xf32>) -> tensor<2x16x2048x192xf16>
    return %66, %73, %45 : tensor<2x16x2048x192xf16>, tensor<2x16x2048x192xf16>, tensor<2x16x2048x192xf16>
  }
  func.func private @_where(%arg0: tensor<2048x2048xi1>, %arg1: tensor<f64>, %arg2: tensor<2x16x2048x2048xf32>) -> tensor<2x16x2048x2048xf32> {
    %0 = stablehlo.convert %arg1 : (tensor<f64>) -> tensor<f32>
    %1 = stablehlo.broadcast_in_dim %arg0, dims = [2, 3] : (tensor<2048x2048xi1>) -> tensor<2x16x2048x2048xi1>
    %2 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<2x16x2048x2048xf32>
    %3 = stablehlo.select %1, %2, %arg2 : tensor<2x16x2048x2048xi1>, tensor<2x16x2048x2048xf32>
    return %3 : tensor<2x16x2048x2048xf32>
  }
}
