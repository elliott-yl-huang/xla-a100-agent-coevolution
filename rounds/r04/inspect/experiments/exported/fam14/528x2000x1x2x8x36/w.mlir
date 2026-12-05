module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<47x2000xf16>, %arg1: tensor<4x2000x528xf16>) -> (tensor<47x528xf16> {jax.result_info = "result"}) {
    %0 = stablehlo.slice %arg0 [0:1, 0:2000] : (tensor<47x2000xf16>) -> tensor<1x2000xf16>
    %1 = stablehlo.slice %arg1 [0:1, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %2 = stablehlo.reshape %1 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %3 = stablehlo.slice %arg0 [0:1, 0:2000] : (tensor<47x2000xf16>) -> tensor<1x2000xf16>
    %4 = stablehlo.slice %arg1 [0:1, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %5 = stablehlo.reshape %4 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %6 = stablehlo.dot_general %3, %5, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<1x2000xf16>, tensor<2000x528xf16>) -> tensor<1x528xf16>
    %7 = stablehlo.slice %arg0 [1:3, 0:2000] : (tensor<47x2000xf16>) -> tensor<2x2000xf16>
    %8 = stablehlo.slice %arg1 [1:2, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %9 = stablehlo.reshape %8 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %10 = stablehlo.slice %arg0 [1:3, 0:2000] : (tensor<47x2000xf16>) -> tensor<2x2000xf16>
    %11 = stablehlo.slice %arg1 [1:2, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %12 = stablehlo.reshape %11 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %13 = stablehlo.dot_general %10, %12, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<2x2000xf16>, tensor<2000x528xf16>) -> tensor<2x528xf16>
    %14 = stablehlo.slice %arg0 [3:11, 0:2000] : (tensor<47x2000xf16>) -> tensor<8x2000xf16>
    %15 = stablehlo.slice %arg1 [2:3, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %16 = stablehlo.reshape %15 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %17 = stablehlo.slice %arg0 [3:11, 0:2000] : (tensor<47x2000xf16>) -> tensor<8x2000xf16>
    %18 = stablehlo.slice %arg1 [2:3, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %19 = stablehlo.reshape %18 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %20 = stablehlo.dot_general %17, %19, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<8x2000xf16>, tensor<2000x528xf16>) -> tensor<8x528xf16>
    %21 = stablehlo.slice %arg0 [11:47, 0:2000] : (tensor<47x2000xf16>) -> tensor<36x2000xf16>
    %22 = stablehlo.slice %arg1 [3:4, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %23 = stablehlo.reshape %22 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %24 = stablehlo.slice %arg0 [11:47, 0:2000] : (tensor<47x2000xf16>) -> tensor<36x2000xf16>
    %25 = stablehlo.slice %arg1 [3:4, 0:2000, 0:528] : (tensor<4x2000x528xf16>) -> tensor<1x2000x528xf16>
    %26 = stablehlo.reshape %25 : (tensor<1x2000x528xf16>) -> tensor<2000x528xf16>
    %27 = stablehlo.dot_general %24, %26, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<36x2000xf16>, tensor<2000x528xf16>) -> tensor<36x528xf16>
    %28 = stablehlo.concatenate %6, %13, %20, %27, dim = 0 : (tensor<1x528xf16>, tensor<2x528xf16>, tensor<8x528xf16>, tensor<36x528xf16>) -> tensor<47x528xf16>
    return %28 : tensor<47x528xf16>
  }
}
