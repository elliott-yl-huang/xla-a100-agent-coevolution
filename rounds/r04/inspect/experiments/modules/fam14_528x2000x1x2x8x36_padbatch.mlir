module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<47x2000xf16>, %arg1: tensor<4x2000x528xf16>) -> (tensor<47x528xf16> {jax.result_info = "result"}) {
    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f16>
    %a0 = stablehlo.slice %arg0 [0:1, 0:2000] : (tensor<47x2000xf16>) -> tensor<1x2000xf16>
    %p0 = stablehlo.pad %a0, %zero, low = [0, 0], high = [35, 0], interior = [0, 0] : (tensor<1x2000xf16>, tensor<f16>) -> tensor<36x2000xf16>
    %q0 = stablehlo.reshape %p0 : (tensor<36x2000xf16>) -> tensor<1x36x2000xf16>
    %a1 = stablehlo.slice %arg0 [1:3, 0:2000] : (tensor<47x2000xf16>) -> tensor<2x2000xf16>
    %p1 = stablehlo.pad %a1, %zero, low = [0, 0], high = [34, 0], interior = [0, 0] : (tensor<2x2000xf16>, tensor<f16>) -> tensor<36x2000xf16>
    %q1 = stablehlo.reshape %p1 : (tensor<36x2000xf16>) -> tensor<1x36x2000xf16>
    %a2 = stablehlo.slice %arg0 [3:11, 0:2000] : (tensor<47x2000xf16>) -> tensor<8x2000xf16>
    %p2 = stablehlo.pad %a2, %zero, low = [0, 0], high = [28, 0], interior = [0, 0] : (tensor<8x2000xf16>, tensor<f16>) -> tensor<36x2000xf16>
    %q2 = stablehlo.reshape %p2 : (tensor<36x2000xf16>) -> tensor<1x36x2000xf16>
    %a3 = stablehlo.slice %arg0 [11:47, 0:2000] : (tensor<47x2000xf16>) -> tensor<36x2000xf16>
    %p3 = stablehlo.pad %a3, %zero, low = [0, 0], high = [0, 0], interior = [0, 0] : (tensor<36x2000xf16>, tensor<f16>) -> tensor<36x2000xf16>
    %q3 = stablehlo.reshape %p3 : (tensor<36x2000xf16>) -> tensor<1x36x2000xf16>
    %ap = stablehlo.concatenate %q0, %q1, %q2, %q3, dim = 0 : (tensor<1x36x2000xf16>, tensor<1x36x2000xf16>, tensor<1x36x2000xf16>, tensor<1x36x2000xf16>) -> tensor<4x36x2000xf16>
    %full = stablehlo.dot_general %ap, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<4x36x2000xf16>, tensor<4x2000x528xf16>) -> tensor<4x36x528xf16>
    %s0 = stablehlo.slice %full [0:1, 0:1, 0:528] : (tensor<4x36x528xf16>) -> tensor<1x1x528xf16>
    %r0 = stablehlo.reshape %s0 : (tensor<1x1x528xf16>) -> tensor<1x528xf16>
    %s1 = stablehlo.slice %full [1:2, 0:2, 0:528] : (tensor<4x36x528xf16>) -> tensor<1x2x528xf16>
    %r1 = stablehlo.reshape %s1 : (tensor<1x2x528xf16>) -> tensor<2x528xf16>
    %s2 = stablehlo.slice %full [2:3, 0:8, 0:528] : (tensor<4x36x528xf16>) -> tensor<1x8x528xf16>
    %r2 = stablehlo.reshape %s2 : (tensor<1x8x528xf16>) -> tensor<8x528xf16>
    %s3 = stablehlo.slice %full [3:4, 0:36, 0:528] : (tensor<4x36x528xf16>) -> tensor<1x36x528xf16>
    %r3 = stablehlo.reshape %s3 : (tensor<1x36x528xf16>) -> tensor<36x528xf16>
    %out = stablehlo.concatenate %r0, %r1, %r2, %r3, dim = 0 : (tensor<1x528xf16>, tensor<2x528xf16>, tensor<8x528xf16>, tensor<36x528xf16>) -> tensor<47x528xf16>
    return %out : tensor<47x528xf16>
  }
}
