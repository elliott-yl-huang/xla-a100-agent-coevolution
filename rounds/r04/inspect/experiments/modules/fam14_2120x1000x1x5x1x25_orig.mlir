module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<32x1000xf16>, %arg1: tensor<4x1000x2120xf16>) -> (tensor<32x2120xf16> {jax.result_info = "result"}) {
    %0 = stablehlo.slice %arg0 [0:1, 0:1000] : (tensor<32x1000xf16>) -> tensor<1x1000xf16>
    %1 = stablehlo.slice %arg1 [0:1, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %2 = stablehlo.reshape %1 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %3 = stablehlo.slice %arg0 [0:1, 0:1000] : (tensor<32x1000xf16>) -> tensor<1x1000xf16>
    %4 = stablehlo.slice %arg1 [0:1, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %5 = stablehlo.reshape %4 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %6 = stablehlo.dot_general %3, %5, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<1x1000xf16>, tensor<1000x2120xf16>) -> tensor<1x2120xf16>
    %7 = stablehlo.slice %arg0 [1:6, 0:1000] : (tensor<32x1000xf16>) -> tensor<5x1000xf16>
    %8 = stablehlo.slice %arg1 [1:2, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %9 = stablehlo.reshape %8 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %10 = stablehlo.slice %arg0 [1:6, 0:1000] : (tensor<32x1000xf16>) -> tensor<5x1000xf16>
    %11 = stablehlo.slice %arg1 [1:2, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %12 = stablehlo.reshape %11 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %13 = stablehlo.dot_general %10, %12, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<5x1000xf16>, tensor<1000x2120xf16>) -> tensor<5x2120xf16>
    %14 = stablehlo.slice %arg0 [6:7, 0:1000] : (tensor<32x1000xf16>) -> tensor<1x1000xf16>
    %15 = stablehlo.slice %arg1 [2:3, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %16 = stablehlo.reshape %15 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %17 = stablehlo.slice %arg0 [6:7, 0:1000] : (tensor<32x1000xf16>) -> tensor<1x1000xf16>
    %18 = stablehlo.slice %arg1 [2:3, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %19 = stablehlo.reshape %18 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %20 = stablehlo.dot_general %17, %19, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<1x1000xf16>, tensor<1000x2120xf16>) -> tensor<1x2120xf16>
    %21 = stablehlo.slice %arg0 [7:32, 0:1000] : (tensor<32x1000xf16>) -> tensor<25x1000xf16>
    %22 = stablehlo.slice %arg1 [3:4, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %23 = stablehlo.reshape %22 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %24 = stablehlo.slice %arg0 [7:32, 0:1000] : (tensor<32x1000xf16>) -> tensor<25x1000xf16>
    %25 = stablehlo.slice %arg1 [3:4, 0:1000, 0:2120] : (tensor<4x1000x2120xf16>) -> tensor<1x1000x2120xf16>
    %26 = stablehlo.reshape %25 : (tensor<1x1000x2120xf16>) -> tensor<1000x2120xf16>
    %27 = stablehlo.dot_general %24, %26, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<25x1000xf16>, tensor<1000x2120xf16>) -> tensor<25x2120xf16>
    %28 = stablehlo.concatenate %6, %13, %20, %27, dim = 0 : (tensor<1x2120xf16>, tensor<5x2120xf16>, tensor<1x2120xf16>, tensor<25x2120xf16>) -> tensor<32x2120xf16>
    return %28 : tensor<32x2120xf16>
  }
}
