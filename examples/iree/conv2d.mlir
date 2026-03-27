// 2D convolution examples for IREE compilation benchmarking.
// Compile with: iree-compile conv2d.mlir --iree-hal-target-backends=llvm-cpu \
//               --iree-input-type=linalg-on-tensors -o conv2d.vmfb

module @conv2d {

  // Standard NHWC conv2d: input [1,16,16,32], filter [3,3,32,64] -> [1,14,14,64]
  func.func @conv2d_nhwc(%input:  tensor<1x16x16x32xf32>,
                          %filter: tensor<3x3x32x64xf32>) -> tensor<1x14x14x64xf32> {
    %c0f = arith.constant 0.0 : f32
    %empty  = tensor.empty() : tensor<1x14x14x64xf32>
    %output = linalg.fill ins(%c0f : f32) outs(%empty : tensor<1x14x14x64xf32>)
              -> tensor<1x14x14x64xf32>
    %result = linalg.conv_2d_nhwc_hwcf
        ins(%input, %filter : tensor<1x16x16x32xf32>, tensor<3x3x32x64xf32>)
        outs(%output : tensor<1x14x14x64xf32>) -> tensor<1x14x14x64xf32>
    return %result : tensor<1x14x14x64xf32>
  }

  // Depthwise conv2d: input [1,32,32,16], filter [3,3,16,1] -> [1,30,30,16]
  func.func @depthwise_conv2d(%input:  tensor<1x32x32x16xf32>,
                               %filter: tensor<3x3x16x1xf32>) -> tensor<1x30x30x16xf32> {
    %c0f = arith.constant 0.0 : f32
    %empty  = tensor.empty() : tensor<1x30x30x16xf32>
    %output = linalg.fill ins(%c0f : f32) outs(%empty : tensor<1x30x30x16xf32>)
              -> tensor<1x30x30x16xf32>
    %result = linalg.depthwise_conv_2d_nhwc_hwcm
        ins(%input, %filter : tensor<1x32x32x16xf32>, tensor<3x3x16x1xf32>)
        outs(%output : tensor<1x30x30x16xf32>) -> tensor<1x30x30x16xf32>
    return %result : tensor<1x30x30x16xf32>
  }

  // Strided conv2d (stride=2): input [1,32,32,16], filter [3,3,16,32] -> [1,15,15,32]
  func.func @conv2d_strided(%input:  tensor<1x32x32x16xf32>,
                             %filter: tensor<3x3x16x32xf32>) -> tensor<1x15x15x32xf32> {
    %c0f = arith.constant 0.0 : f32
    %empty  = tensor.empty() : tensor<1x15x15x32xf32>
    %output = linalg.fill ins(%c0f : f32) outs(%empty : tensor<1x15x15x32xf32>)
              -> tensor<1x15x15x32xf32>
    %result = linalg.conv_2d_nhwc_hwcf
        {strides = dense<2> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}
        ins(%input, %filter : tensor<1x32x32x16xf32>, tensor<3x3x16x32xf32>)
        outs(%output : tensor<1x15x15x32xf32>) -> tensor<1x15x15x32xf32>
    return %result : tensor<1x15x15x32xf32>
  }

}
