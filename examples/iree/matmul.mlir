// Matrix multiplication examples for IREE compilation benchmarking.
// Compile with: iree-compile matmul.mlir --iree-hal-target-backends=llvm-cpu \
//               --iree-input-type=linalg-on-tensors -o matmul.vmfb

module @matmul {

  // 64x64 float32 matmul
  func.func @matmul_64(%lhs: tensor<64x64xf32>,
                        %rhs: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %empty = tensor.empty() : tensor<64x64xf32>
    %result = linalg.matmul
        ins(%lhs, %rhs : tensor<64x64xf32>, tensor<64x64xf32>)
        outs(%empty : tensor<64x64xf32>) -> tensor<64x64xf32>
    return %result : tensor<64x64xf32>
  }

  // 128x128 float32 matmul
  func.func @matmul_128(%lhs: tensor<128x128xf32>,
                         %rhs: tensor<128x128xf32>) -> tensor<128x128xf32> {
    %empty = tensor.empty() : tensor<128x128xf32>
    %result = linalg.matmul
        ins(%lhs, %rhs : tensor<128x128xf32>, tensor<128x128xf32>)
        outs(%empty : tensor<128x128xf32>) -> tensor<128x128xf32>
    return %result : tensor<128x128xf32>
  }

  // 512x512 float32 matmul
  func.func @matmul_512(%lhs: tensor<512x512xf32>,
                         %rhs: tensor<512x512xf32>) -> tensor<512x512xf32> {
    %empty = tensor.empty() : tensor<512x512xf32>
    %result = linalg.matmul
        ins(%lhs, %rhs : tensor<512x512xf32>, tensor<512x512xf32>)
        outs(%empty : tensor<512x512xf32>) -> tensor<512x512xf32>
    return %result : tensor<512x512xf32>
  }

  // 128x128 float16 matmul (for GPU backends)
  func.func @matmul_128_f16(%lhs: tensor<128x128xf16>,
                              %rhs: tensor<128x128xf16>) -> tensor<128x128xf16> {
    %empty = tensor.empty() : tensor<128x128xf16>
    %result = linalg.matmul
        ins(%lhs, %rhs : tensor<128x128xf16>, tensor<128x128xf16>)
        outs(%empty : tensor<128x128xf16>) -> tensor<128x128xf16>
    return %result : tensor<128x128xf16>
  }

  // Batch matmul: [4, 128, 128] x [4, 128, 128]
  func.func @batch_matmul(%lhs: tensor<4x128x128xf32>,
                           %rhs: tensor<4x128x128xf32>) -> tensor<4x128x128xf32> {
    %empty = tensor.empty() : tensor<4x128x128xf32>
    %result = linalg.batch_matmul
        ins(%lhs, %rhs : tensor<4x128x128xf32>, tensor<4x128x128xf32>)
        outs(%empty : tensor<4x128x128xf32>) -> tensor<4x128x128xf32>
    return %result : tensor<4x128x128xf32>
  }

}
