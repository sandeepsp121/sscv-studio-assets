import sys,torch,parts
from transformers import EdgeTamVideoModel
from onnxruntime.quantization import quantize_dynamic,QuantType
m=EdgeTamVideoModel.from_pretrained('.',attn_implementation='eager').eval(); z=torch.zeros
for G in (32,48):
    parts.G=G
    a=(z(1,256,G,G),z(1,32,4*G,4*G),z(1,64,2*G,2*G),z(2,4))
    # boxes stay in the 1024 space
    with torch.no_grad(): torch.onnx.export(parts.PickBox(m).eval(),a,f'g{G}/box.fp.onnx',input_names=['feat','hr0','hr1','boxes'],output_names=['masks','iou'],dynamic_axes={'boxes':{0:'n'},'masks':{0:'n'},'iou':{0:'n'}},opset_version=17,dynamo=False)
    quantize_dynamic(f'g{G}/box.fp.onnx',f'g{G}/box.onnx',op_types_to_quantize=['MatMul'],weight_type=QuantType.QInt8)
print('ok')
