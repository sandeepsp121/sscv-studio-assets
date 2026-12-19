# MODNet (portrait matting, ONNX fp32)

Used by SSCV Studio for Text behind: the soft edge of hair and clothes of the person that EdgeTAM follows (only in a thin band round the followed edge).
Downloaded by the app together with the follow model.

- Model: MODNet, trimap-free portrait matting (https://github.com/ZHKKKe/MODNet), ONNX export from https://huggingface.co/Xenova/modnet (`onnx/model.onnx`)
- License: Apache-2.0
- Input `input` [1, 3, H, W] (H and W multiples of 32, RGB 0..1 then (x - 0.5) / 0.5), output `output` [1, 1, H, W] alpha 0..1
- bytes 25888640, sha256: 07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9
