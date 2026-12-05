module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<931x728xf16>, %arg1: tensor<6x728x1928xf16>) -> (tensor<931x1928xf16> {jax.result_info = "result"}) {
    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f16>
    %a0 = stablehlo.slice %arg0 [0:249, 0:728] : (tensor<931x728xf16>) -> tensor<249x728xf16>
    %p0 = stablehlo.pad %a0, %zero, low = [0, 0], high = [307, 0], interior = [0, 0] : (tensor<249x728xf16>, tensor<f16>) -> tensor<556x728xf16>
    %q0 = stablehlo.reshape %p0 : (tensor<556x728xf16>) -> tensor<1x556x728xf16>
    %a1 = stablehlo.slice %arg0 [249:309, 0:728] : (tensor<931x728xf16>) -> tensor<60x728xf16>
    %p1 = stablehlo.pad %a1, %zero, low = [0, 0], high = [496, 0], interior = [0, 0] : (tensor<60x728xf16>, tensor<f16>) -> tensor<556x728xf16>
    %q1 = stablehlo.reshape %p1 : (tensor<556x728xf16>) -> tensor<1x556x728xf16>
    %a2 = stablehlo.slice %arg0 [309:865, 0:728] : (tensor<931x728xf16>) -> tensor<556x728xf16>
    %p2 = stablehlo.pad %a2, %zero, low = [0, 0], high = [0, 0], interior = [0, 0] : (tensor<556x728xf16>, tensor<f16>) -> tensor<556x728xf16>
    %q2 = stablehlo.reshape %p2 : (tensor<556x728xf16>) -> tensor<1x556x728xf16>
    %a3 = stablehlo.slice %arg0 [865:917, 0:728] : (tensor<931x728xf16>) -> tensor<52x728xf16>
    %p3 = stablehlo.pad %a3, %zero, low = [0, 0], high = [504, 0], interior = [0, 0] : (tensor<52x728xf16>, tensor<f16>) -> tensor<556x728xf16>
    %q3 = stablehlo.reshape %p3 : (tensor<556x728xf16>) -> tensor<1x556x728xf16>
    %a4 = stablehlo.slice %arg0 [917:928, 0:728] : (tensor<931x728xf16>) -> tensor<11x728xf16>
    %p4 = stablehlo.pad %a4, %zero, low = [0, 0], high = [545, 0], interior = [0, 0] : (tensor<11x728xf16>, tensor<f16>) -> tensor<556x728xf16>
    %q4 = stablehlo.reshape %p4 : (tensor<556x728xf16>) -> tensor<1x556x728xf16>
    %a5 = stablehlo.slice %arg0 [928:931, 0:728] : (tensor<931x728xf16>) -> tensor<3x728xf16>
    %p5 = stablehlo.pad %a5, %zero, low = [0, 0], high = [553, 0], interior = [0, 0] : (tensor<3x728xf16>, tensor<f16>) -> tensor<556x728xf16>
    %q5 = stablehlo.reshape %p5 : (tensor<556x728xf16>) -> tensor<1x556x728xf16>
    %ap = stablehlo.concatenate %q0, %q1, %q2, %q3, %q4, %q5, dim = 0 : (tensor<1x556x728xf16>, tensor<1x556x728xf16>, tensor<1x556x728xf16>, tensor<1x556x728xf16>, tensor<1x556x728xf16>, tensor<1x556x728xf16>) -> tensor<6x556x728xf16>
    %full = stablehlo.dot_general %ap, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<6x556x728xf16>, tensor<6x728x1928xf16>) -> tensor<6x556x1928xf16>
    %s0 = stablehlo.slice %full [0:1, 0:249, 0:1928] : (tensor<6x556x1928xf16>) -> tensor<1x249x1928xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<1x249x1928xf16>) -> tensor<249x1928xf16>
    %s1 = stablehlo.slice %full [1:2, 0:60, 0:1928] : (tensor<6x556x1928xf16>) -> tensor<1x60x1928xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<1x60x1928xf16>) -> tensor<60x1928xf16>
    %s2 = stablehlo.slice %full [2:3, 0:556, 0:1928] : (tensor<6x556x1928xf16>) -> tensor<1x556x1928xf16>
    %r2 = stablehlo.reshape %s2 : (tensor<1x556x1928xf16>) -> tensor<556x1928xf16>
    %s3 = stablehlo.slice %full [3:4, 0:52, 0:1928] : (tensor<6x556x1928xf16>) -> tensor<1x52x1928xf16>
    %r3 = stablehlo.reshape %s3 : (tensor<1x52x1928xf16>) -> tensor<52x1928xf16>
    %s4 = stablehlo.slice %full [4:5, 0:11, 0:1928] : (tensor<6x556x1928xf16>) -> tensor<1x11x1928xf16>
    %r4 = stablehlo.reshape %s4 : (tensor<1x11x1928xf16>) -> tensor<11x1928xf16>
    %s5 = stablehlo.slice %full [5:6, 0:3, 0:1928] : (tensor<6x556x1928xf16>) -> tensor<1x3x1928xf16>
    %r5 = stablehlo.reshape %s5 : (tensor<1x3x1928xf16>) -> tensor<3x1928xf16>
    %out = stablehlo.concatenate %r0, %r1, %r2, %r3, %r4, %r5, dim = 0 : (tensor<249x1928xf16>, tensor<60x1928xf16>, tensor<556x1928xf16>, tensor<52x1928xf16>, tensor<11x1928xf16>, tensor<3x1928xf16>) -> tensor<931x1928xf16>
    return %out : tensor<931x1928xf16>
  }
}
