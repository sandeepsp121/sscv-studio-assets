# EdgeTAM for Text behind (SSCV Spark)

EdgeTAM ("EdgeTAM: On-Device Track Anything Model", Meta, CVPR 2025, Apache-2.0), weights from the Hugging Face port
`yonigozlan/EdgeTAM-hf`, split into four fixed-shape ONNX parts so the phone runs the tracking loop itself:

| file | what | precision |
|---|---|---|
| enc.onnx | picture (1x3x1024x1024) -> features | fp32 (int8 broke the masks) |
| attn.onnx | features + memory of earlier pictures -> features that know the object | int8 weights |
| attn_dyn.onnx | the same as attn.onnx with any number of memories and pointers (no padded keys; Dec 19, 8 % quicker) | int8 weights |
| dec.onnx | features -> three masks, their scores, object pointers | int8 weights of MatMul only (ONNX Runtime 1.22 on the phone has no ConvInteger) |
| mem.onnx | features + mask -> memory of this picture | fp32 (int8 was slower) |
| pick.onnx | picture features + points (N x 2, 1024 space) -> three 0/1 masks per point and their ratings (drawing round a thing) | int8 weights of MatMul only |
| pickbox.onnx | picture features + boxes (N x 4, 1024 space) -> one 0/1 mask per box and its rating (Auto cut) | int8 weights of MatMul only |
| tables.bin | memory time codes (7x64 float32) then memory places (512x64 float32), little-endian | |

`tools/` holds the code that made them (`parts.py`, `export.py`) and the reference loop (`loop.py`) the app's Kotlin loop follows.
On S's bus clip the loop on these files matches the Hugging Face model (IoU mean 0.995 over 120 pictures).
