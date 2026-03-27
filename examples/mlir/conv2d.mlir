// 2D convolution example for MLIR compilation testing
func.func @conv2d(
    %input: memref<1x16x16x3xf32>,
    %filter: memref<3x3x3x8xf32>,
    %output: memref<1x14x14x8xf32>) {
  linalg.conv_2d_nhwc_hwcf
    ins(%input, %filter : memref<1x16x16x3xf32>, memref<3x3x3x8xf32>)
    outs(%output : memref<1x14x14x8xf32>)
  return
}
