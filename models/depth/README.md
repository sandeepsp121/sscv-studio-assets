# Depth Anything V2 Small (int8 ONNX)

Used by SSCV Studio for Text behind: the distance of every point from the camera, so a person standing behind the tapped person is never cut out with them.
Downloaded by the app the first time Text behind follows a person.

- Model: Depth-Anything-V2-Small (https://huggingface.co/depth-anything/Depth-Anything-V2-Small), ONNX int8 weights from https://huggingface.co/onnx-community/depth-anything-v2-small
- License: Apache-2.0
- Input `pixel_values` [1, 3, H, W] (H and W multiples of 14, ImageNet mean/std), output `predicted_depth` [1, H, W] (relative, bigger = nearer)
- sha256: 01aa7a23de3f4a0ee1a2bb9997e6918104c85a9f95dea46d27b9b3fb0c6b9001


## depth-anything-v2-small-mm8.onnx (replaces the int8 file above in the app, Dec 19)

The int8 file above uses ConvInteger, which ONNX Runtime 1.22 on Android does not have (the app's 3D model failed to load on a Galaxy S23 Ultra). This file is the fp32 model (https://huggingface.co/onnx-community/depth-anything-v2-small, onnx/model.onnx) with only the MatMul weights made int8 (onnxruntime.quantization.quantize_dynamic, op_types_to_quantize=["MatMul"], QInt8); the convolutions stay fp32. Same input and output as above. Checked on ONNX Runtime 1.22.0 (loads and runs) and against the int8 file on a real picture (correlation 0.998).

- Bytes: 35408356
- sha256: e05d1b08361fb52aae60417e85bd5420996f1a4b68cb3db488b8d934f7bc7596
