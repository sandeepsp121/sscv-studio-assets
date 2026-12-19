# Person finder for Auto cut (SSCV Spark, Text behind)

`yolox_nano.onnx`: YOLOX-Nano (Megvii, Apache-2.0), unchanged from the YOLOX release 0.1.1rc0
(https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx). Input `images` 1x3x416x416 BGR 0..255
(letterboxed, the rest 114); output 1x3549x85 (x, y, w, h on the grids of strides 8/16/32, object score, 80 COCO class scores; person = class 0).
