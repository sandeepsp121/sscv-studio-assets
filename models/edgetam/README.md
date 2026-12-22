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

## s768 (Dec 22): the same model on pictures of 768 x 768

`s768/enc768, attn768, dec768, mem768, box768.onnx`: the same weights (`yonigozlan/EdgeTAM-hf`, Apache-2.0) exported for a 48 x 48 grid, for the follow of
Text behind (about 0.6 of the work of 1024). The decoder's and the box part's masks come out at 256 x 256 (logits). The turning places of the picture are counted as on the 64 x 64 grid:
place = (i + 0.5) * 64 / 48 - 0.5. Made with `tools/parts_s768.py`, `tools/export_s768.py` (`python3 export_s768.py 48 <folder>`) and `tools/export_s768_box.py`; the scripts import the first as `parts`.
The files above (1024) stay: older versions of the app use them, and choosing a person still does.

## gpu (Dec 22): the 768 parts for the phone's graphics chip (LiteRT)

`gpu/enc, track, mem, box.tflite` and `gpu/codes.bin`: the same weights (Apache-2.0), kept at half precision, written so that every step runs on the chip (`tools/gparts.py`, `tools/gconv.py`,
litert-torch 0.12). `track` is the memory attention and the decoder in one, for exactly 5 memories and 20 pointers (empty ones masked). `mem` must run at full precision: at half its answers are up
to 17 % off. `codes.bin`: 1024 little-endian floats for the codes of a box, worked out on the processor. `tools/gpu_check.py` runs a part on a graphics chip (a software one on a computer
without: `VK_ICD_FILENAMES=...vk_swiftshader_icd.json`) and compares it with PyTorch.
