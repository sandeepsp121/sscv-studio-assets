# ViTMatte small (matting with a trimap, ONNX int8)

Used by SSCV Studio for Text behind: the edge of the chosen person (only a narrow ring round the followed edge is asked).
Downloaded by the app together with the follow model.

- Model: ViTMatte small, https://huggingface.co/hustvl/vitmatte-small-composition-1k; ONNX export from https://huggingface.co/Xenova/vitmatte-small-composition-1k (`onnx/model.onnx`)
- Changed here: MatMul weights made int8 (onnxruntime `quantize_dynamic`, MatMul only, per channel); no ConvInteger, so it runs on ONNX Runtime 1.22
- License: Apache-2.0
- Input `pixel_values` [1, 4, H, W] (H and W multiples of 32; RGB (x / 255 - 0.5) / 0.5, then the trimap 0 / 0.5 / 1), output alpha 0..1
- bytes 40672561, sha256: d8b123568259898796a8afa0606c4495014f385d0d230ba61a5f8bef402298ec

## vitmatte-gpu.tflite (Dec 22)

The same model from hustvl/vitmatte-small-composition-1k (Apache-2.0), not made int8, weights at half precision, for the phone's graphics chip (LiteRT). One size only: input [1, 4, 256, 352],
output [1, 1, 256, 352]. Made with `tools/vparts.py` and `tools/vconv.py`. bytes 53859824, sha256 fb4eb2dbf0cce01ceeeef2bc757889727c6a3ad583cf5f4f783a841f75d3918c
