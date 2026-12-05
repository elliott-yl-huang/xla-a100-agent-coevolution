module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<931x728xf16>, %arg1: tensor<6x728x1928xf16>) -> (tensor<931x1928xf16> {jax.result_info = "result"}) {
    %0 = stablehlo.slice %arg0 [0:249, 0:728] : (tensor<931x728xf16>) -> tensor<249x728xf16>
    %1 = stablehlo.slice %arg1 [0:1, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %2 = stablehlo.reshape %1 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %3 = stablehlo.slice %arg0 [0:249, 0:728] : (tensor<931x728xf16>) -> tensor<249x728xf16>
    %4 = stablehlo.slice %arg1 [0:1, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %5 = stablehlo.reshape %4 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %6 = stablehlo.dot_general %3, %5, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<249x728xf16>, tensor<728x1928xf16>) -> tensor<249x1928xf16>
    %7 = stablehlo.slice %arg0 [249:309, 0:728] : (tensor<931x728xf16>) -> tensor<60x728xf16>
    %8 = stablehlo.slice %arg1 [1:2, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %9 = stablehlo.reshape %8 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %10 = stablehlo.slice %arg0 [249:309, 0:728] : (tensor<931x728xf16>) -> tensor<60x728xf16>
    %11 = stablehlo.slice %arg1 [1:2, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %12 = stablehlo.reshape %11 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %13 = stablehlo.dot_general %10, %12, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<60x728xf16>, tensor<728x1928xf16>) -> tensor<60x1928xf16>
    %14 = stablehlo.slice %arg0 [309:865, 0:728] : (tensor<931x728xf16>) -> tensor<556x728xf16>
    %15 = stablehlo.slice %arg1 [2:3, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %16 = stablehlo.reshape %15 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %17 = stablehlo.slice %arg0 [309:865, 0:728] : (tensor<931x728xf16>) -> tensor<556x728xf16>
    %18 = stablehlo.slice %arg1 [2:3, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %19 = stablehlo.reshape %18 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %20 = stablehlo.dot_general %17, %19, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<556x728xf16>, tensor<728x1928xf16>) -> tensor<556x1928xf16>
    %21 = stablehlo.slice %arg0 [865:917, 0:728] : (tensor<931x728xf16>) -> tensor<52x728xf16>
    %22 = stablehlo.slice %arg1 [3:4, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %23 = stablehlo.reshape %22 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %24 = stablehlo.slice %arg0 [865:917, 0:728] : (tensor<931x728xf16>) -> tensor<52x728xf16>
    %25 = stablehlo.slice %arg1 [3:4, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %26 = stablehlo.reshape %25 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %27 = stablehlo.dot_general %24, %26, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<52x728xf16>, tensor<728x1928xf16>) -> tensor<52x1928xf16>
    %28 = stablehlo.slice %arg0 [917:928, 0:728] : (tensor<931x728xf16>) -> tensor<11x728xf16>
    %29 = stablehlo.slice %arg1 [4:5, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %30 = stablehlo.reshape %29 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %31 = stablehlo.slice %arg0 [917:928, 0:728] : (tensor<931x728xf16>) -> tensor<11x728xf16>
    %32 = stablehlo.slice %arg1 [4:5, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %33 = stablehlo.reshape %32 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %34 = stablehlo.dot_general %31, %33, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<11x728xf16>, tensor<728x1928xf16>) -> tensor<11x1928xf16>
    %35 = stablehlo.slice %arg0 [928:931, 0:728] : (tensor<931x728xf16>) -> tensor<3x728xf16>
    %36 = stablehlo.slice %arg1 [5:6, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %37 = stablehlo.reshape %36 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %38 = stablehlo.slice %arg0 [928:931, 0:728] : (tensor<931x728xf16>) -> tensor<3x728xf16>
    %39 = stablehlo.slice %arg1 [5:6, 0:728, 0:1928] : (tensor<6x728x1928xf16>) -> tensor<1x728x1928xf16>
    %40 = stablehlo.reshape %39 : (tensor<1x728x1928xf16>) -> tensor<728x1928xf16>
    %41 = stablehlo.dot_general %38, %40, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<3x728xf16>, tensor<728x1928xf16>) -> tensor<3x1928xf16>
    %42 = stablehlo.concatenate %6, %13, %20, %27, %34, %41, dim = 0 : (tensor<249x1928xf16>, tensor<60x1928xf16>, tensor<556x1928xf16>, tensor<52x1928xf16>, tensor<11x1928xf16>, tensor<3x1928xf16>) -> tensor<931x1928xf16>
    return %42 : tensor<931x1928xf16>
  }
}
