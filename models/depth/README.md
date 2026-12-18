# Depth Anything V2 Small (int8 ONNX)

Used by SSCV Studio for Text behind: the distance of every point from the camera, so a person standing behind the tapped person is never cut out with them.
Downloaded by the app the first time Text behind follows a person.

- Model: Depth-Anything-V2-Small (https://huggingface.co/depth-anything/Depth-Anything-V2-Small), ONNX int8 weights from https://huggingface.co/onnx-community/depth-anything-v2-small
- License: Apache-2.0
- Input `pixel_values` [1, 3, H, W] (H and W multiples of 14, ImageNet mean/std), output `predicted_depth` [1, H, W] (relative, bigger = nearer)
- sha256: 01aa7a23de3f4a0ee1a2bb9997e6918104c85a9f95dea46d27b9b3fb0c6b9001
