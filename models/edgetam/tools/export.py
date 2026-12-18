import torch,numpy as np
from transformers import EdgeTamVideoModel
from parts import Enc,Attn,Dec,Mem,SLOTS,TOK,PTRS,tables
m=EdgeTamVideoModel.from_pretrained("yonigozlan/EdgeTAM-hf").eval()
z=torch.zeros
def grid(n):
    h,w=torch.meshgrid(torch.arange(n),torch.arange(n),indexing='ij')
    return torch.stack([w.flatten(),h.flatten()],-1).float()
N=SLOTS*TOK
specs={
 'enc':(Enc(m),(z(1,3,1024,1024),),['px'],['hr0','hr1','feat','pos']),
 'attn':(Attn(m),(z(1,256,64,64),z(1,256,64,64),z(N,64),z(N,64),z(PTRS*4,64),z(N+PTRS*4),*[torch.from_numpy(t) for t in tables()]),['feat','pos','mem','mpos','ptr','keymask','cos','sin','ck','sk'],['cond']),
 'dec':(Dec(m),(z(1,256,64,64),z(1,32,256,256),z(1,64,128,128),z(1,1,1024,1024),z(1)),['cond','hr0','hr1','mask','has'],['low','iou','score','ptr']),
 'mem':(Mem(m),(z(1,256,64,64),z(1,1,256,256),z(1,1,1024,1024),z(1)),['feat','low','user','use'],['mem','mpos']),
}
import sys
for k,(mod,args,i,o) in specs.items():
    if len(sys.argv)>1 and k not in sys.argv[1:]: continue
    with torch.no_grad():
        torch.onnx.export(mod.eval(),args,f'onnx/{k}.onnx',input_names=i,output_names=o,opset_version=17,dynamo=False,do_constant_folding=True)
    print('ok',k)
