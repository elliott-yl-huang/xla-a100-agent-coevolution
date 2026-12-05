module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<32x56x56x64xi8>, %arg1: tensor<64x3x3x64xi8>, %arg2: tensor<64xf32>, %arg3: tensor<128x1x1x64xi8>, %arg4: tensor<128xi8>) -> (tensor<32x56x56x128xi8> {jax.result_info = "result"}) {
    %0 = stablehlo.convert %arg0 : (tensor<32x56x56x64xi8>) -> tensor<32x56x56x64xf32>
    %1 = stablehlo.transpose %0, dims = [0, 3, 1, 2] : (tensor<32x56x56x64xf32>) -> tensor<32x64x56x56xf32>
    %2 = stablehlo.convert %arg1 : (tensor<64x3x3x64xi8>) -> tensor<64x3x3x64xf32>
    %3 = stablehlo.transpose %2, dims = [0, 3, 1, 2] : (tensor<64x3x3x64xf32>) -> tensor<64x64x3x3xf32>
    %4 = stablehlo.convolution(%1, %3) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]} : (tensor<32x64x56x56xf32>, tensor<64x64x3x3xf32>) -> tensor<32x64x56x56xf32>
    %5 = stablehlo.transpose %4, dims = [0, 2, 3, 1] : (tensor<32x64x56x56xf32>) -> tensor<32x56x56x64xf32>
    %cst = stablehlo.constant dense<2.44140625E-4> : tensor<f32>
    %6 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32x56x56x64xf32>
    %7 = stablehlo.multiply %5, %6 : tensor<32x56x56x64xf32>
    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %8 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<64xf32>
    %9 = stablehlo.multiply %arg2, %8 : tensor<64xf32>
    %10 = stablehlo.broadcast_in_dim %9, dims = [3] : (tensor<64xf32>) -> tensor<1x1x1x64xf32>
    %11 = stablehlo.broadcast_in_dim %10, dims = [0, 1, 2, 3] : (tensor<1x1x1x64xf32>) -> tensor<32x56x56x64xf32>
    %12 = stablehlo.add %7, %11 : tensor<32x56x56x64xf32>
    %13 = call @relu(%12) : (tensor<32x56x56x64xf32>) -> tensor<32x56x56x64xf32>
    %14 = call @round(%13) : (tensor<32x56x56x64xf32>) -> tensor<32x56x56x64xf32>
    %c = stablehlo.constant dense<-128> : tensor<i64>
    %c_1 = stablehlo.constant dense<127> : tensor<i64>
    %15 = call @clip(%14, %c, %c_1) : (tensor<32x56x56x64xf32>, tensor<i64>, tensor<i64>) -> tensor<32x56x56x64xf32>
    %16 = stablehlo.convert %15 : (tensor<32x56x56x64xf32>) -> tensor<32x56x56x64xi8>
    %17 = stablehlo.convert %16 : (tensor<32x56x56x64xi8>) -> tensor<32x56x56x64xf32>
    %18 = stablehlo.transpose %17, dims = [0, 3, 1, 2] : (tensor<32x56x56x64xf32>) -> tensor<32x64x56x56xf32>
    %19 = stablehlo.convert %arg3 : (tensor<128x1x1x64xi8>) -> tensor<128x1x1x64xf32>
    %20 = stablehlo.transpose %19, dims = [0, 3, 1, 2] : (tensor<128x1x1x64xf32>) -> tensor<128x64x1x1xf32>
    %21 = stablehlo.convolution(%18, %20) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]} : (tensor<32x64x56x56xf32>, tensor<128x64x1x1xf32>) -> tensor<32x128x56x56xf32>
    %22 = stablehlo.transpose %21, dims = [0, 2, 3, 1] : (tensor<32x128x56x56xf32>) -> tensor<32x56x56x128xf32>
    %cst_2 = stablehlo.constant dense<0.001953125> : tensor<f32>
    %23 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<32x56x56x128xf32>
    %24 = stablehlo.multiply %22, %23 : tensor<32x56x56x128xf32>
    %25 = stablehlo.convert %arg4 : (tensor<128xi8>) -> tensor<128xf32>
    %cst_3 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %26 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128xf32>
    %27 = stablehlo.multiply %25, %26 : tensor<128xf32>
    %28 = stablehlo.broadcast_in_dim %27, dims = [3] : (tensor<128xf32>) -> tensor<1x1x1x128xf32>
    %29 = stablehlo.broadcast_in_dim %28, dims = [0, 1, 2, 3] : (tensor<1x1x1x128xf32>) -> tensor<32x56x56x128xf32>
    %30 = stablehlo.add %24, %29 : tensor<32x56x56x128xf32>
    %31 = call @relu_0(%30) : (tensor<32x56x56x128xf32>) -> tensor<32x56x56x128xf32>
    %32 = call @round_1(%31) : (tensor<32x56x56x128xf32>) -> tensor<32x56x56x128xf32>
    %c_4 = stablehlo.constant dense<-128> : tensor<i64>
    %c_5 = stablehlo.constant dense<127> : tensor<i64>
    %33 = call @clip_2(%32, %c_4, %c_5) : (tensor<32x56x56x128xf32>, tensor<i64>, tensor<i64>) -> tensor<32x56x56x128xf32>
    %34 = stablehlo.convert %33 : (tensor<32x56x56x128xf32>) -> tensor<32x56x56x128xi8>
    return %34 : tensor<32x56x56x128xi8>
  }
  func.func private @relu(%arg0: tensor<32x56x56x64xf32>) -> tensor<32x56x56x64xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32x56x56x64xf32>
    %1 = stablehlo.maximum %arg0, %0 : tensor<32x56x56x64xf32>
    return %1 : tensor<32x56x56x64xf32>
  }
  func.func private @round(%arg0: tensor<32x56x56x64xf32>) -> tensor<32x56x56x64xf32> {
    return %arg0 : tensor<32x56x56x64xf32>
  }
  func.func private @clip(%arg0: tensor<32x56x56x64xf32>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> tensor<32x56x56x64xf32> {
    %0 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<32x56x56x64xf32>
    %2 = stablehlo.maximum %1, %arg0 : tensor<32x56x56x64xf32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<32x56x56x64xf32>
    %5 = stablehlo.minimum %4, %2 : tensor<32x56x56x64xf32>
    return %5 : tensor<32x56x56x64xf32>
  }
  func.func private @relu_0(%arg0: tensor<32x56x56x128xf32>) -> tensor<32x56x56x128xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32x56x56x128xf32>
    %1 = stablehlo.maximum %arg0, %0 : tensor<32x56x56x128xf32>
    return %1 : tensor<32x56x56x128xf32>
  }
  func.func private @round_1(%arg0: tensor<32x56x56x128xf32>) -> tensor<32x56x56x128xf32> {
    return %arg0 : tensor<32x56x56x128xf32>
  }
  func.func private @clip_2(%arg0: tensor<32x56x56x128xf32>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> tensor<32x56x56x128xf32> {
    %0 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<32x56x56x128xf32>
    %2 = stablehlo.maximum %1, %arg0 : tensor<32x56x56x128xf32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<32x56x56x128xf32>
    %5 = stablehlo.minimum %4, %2 : tensor<32x56x56x128xf32>
    return %5 : tensor<32x56x56x128xf32>
  }
}
