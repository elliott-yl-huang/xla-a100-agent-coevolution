module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<461x400xf16>, %arg1: tensor<2x400x752xf16>) -> (tensor<461x752xf16> {jax.result_info = "result"}) {
    %0 = stablehlo.slice %arg0 [0:2, 0:400] : (tensor<461x400xf16>) -> tensor<2x400xf16>
    %1 = stablehlo.slice %arg1 [0:1, 0:400, 0:752] : (tensor<2x400x752xf16>) -> tensor<1x400x752xf16>
    %2 = stablehlo.reshape %1 : (tensor<1x400x752xf16>) -> tensor<400x752xf16>
    %3 = stablehlo.slice %arg0 [0:2, 0:400] : (tensor<461x400xf16>) -> tensor<2x400xf16>
    %4 = stablehlo.slice %arg1 [0:1, 0:400, 0:752] : (tensor<2x400x752xf16>) -> tensor<1x400x752xf16>
    %5 = stablehlo.reshape %4 : (tensor<1x400x752xf16>) -> tensor<400x752xf16>
    %6 = stablehlo.dot_general %3, %5, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<2x400xf16>, tensor<400x752xf16>) -> tensor<2x752xf16>
    %7 = stablehlo.slice %arg0 [2:461, 0:400] : (tensor<461x400xf16>) -> tensor<459x400xf16>
    %8 = stablehlo.slice %arg1 [1:2, 0:400, 0:752] : (tensor<2x400x752xf16>) -> tensor<1x400x752xf16>
    %9 = stablehlo.reshape %8 : (tensor<1x400x752xf16>) -> tensor<400x752xf16>
    %10 = stablehlo.slice %arg0 [2:461, 0:400] : (tensor<461x400xf16>) -> tensor<459x400xf16>
    %11 = stablehlo.slice %arg1 [1:2, 0:400, 0:752] : (tensor<2x400x752xf16>) -> tensor<1x400x752xf16>
    %12 = stablehlo.reshape %11 : (tensor<1x400x752xf16>) -> tensor<400x752xf16>
    %13 = stablehlo.dot_general %10, %12, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<459x400xf16>, tensor<400x752xf16>) -> tensor<459x752xf16>
    %14 = stablehlo.concatenate %6, %13, dim = 0 : (tensor<2x752xf16>, tensor<459x752xf16>) -> tensor<461x752xf16>
    return %14 : tensor<461x752xf16>
  }
}
