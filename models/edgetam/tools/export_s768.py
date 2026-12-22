
import sys,torch,parts
G=parts.G=int(sys.argv[1]); out=sys.argv[2]
from transformers import EdgeTamVideoModel
m=EdgeTamVideoModel.from_pretrained('.',attn_implementation='eager').eval()
z=torch.zeros
from parts import *
ref=m.get_image_wide_positional_embeddings().detach()
g=parts.G; parts.G=64; print('ipe same', (parts.ipe(m)-ref).abs().max().item()); parts.G=g
n=3*512
specs={
 'enc':(Enc(m),(z(1,3,16*G,16*G),),['px'],['hr0','hr1','feat','pos'],None),
 'attn':(Attn(m),(z(1,256,G,G),z(1,256,G,G),z(n,64),z(n,64),z(64,64),z(n+64),z(G*G,256),z(G*G,256),z(n+64,256),z(n+64,256)),['feat','pos','mem','mpos','ptr','keymask','cos','sin','ck','sk'],['cond'],{'mem':{0:'m'},'mpos':{0:'m'},'ptr':{0:'p'},'keymask':{0:'k'},'ck':{0:'k'},'sk':{0:'k'}}),
 'dec':(Dec(m),(z(1,256,G,G),z(1,32,4*G,4*G),z(1,64,2*G,2*G),z(1,1,16*G,16*G),z(1)),['cond','hr0','hr1','mask','has'],['low','iou','score','ptr'],None),
 'mem':(Mem(m),(z(1,256,G,G),z(1,1,256,256),z(1,1,16*G,16*G),z(1)),['feat','low','user','use'],['mem','mpos'],None),
}
for k,(mod,a,i,o,dy) in specs.items():
    with torch.no_grad(): torch.onnx.export(mod.eval(),a,f'{out}/{k}.fp.onnx',input_names=i,output_names=o,dynamic_axes=dy,opset_version=17,dynamo=False,do_constant_folding=True)
from onnxruntime.quantization import quantize_dynamic,QuantType
import shutil
for k,d in (('attn','attn_dyn'),('dec','dec')): quantize_dynamic(f'{out}/{k}.fp.onnx',f'{out}/{d}.onnx',op_types_to_quantize=['MatMul'],weight_type=QuantType.QInt8)
for k in ('enc','mem'): shutil.move(f'{out}/{k}.fp.onnx',f'{out}/{k}.onnx')
print('done',G)
