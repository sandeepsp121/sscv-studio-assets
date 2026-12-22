import sys,time,numpy as np,torch,gparts as g,parts,gchk
import litert_torch
from litert_quantizer import quantizer,qtyping
m=gchk.m; k=sys.argv[1]
def half(src,dst):
    """the weights kept at half precision (what the phone's GPU works with anyway): half the download"""
    q=quantizer.Quantizer(src)
    q.update_quantization_recipe(regex='.*',operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,op_config=qtyping.OpQuantizationConfig(weight_tensor_config=qtyping.TensorQuantizationConfig(num_bits=16,dtype=qtyping.TensorDataType.FLOAT),compute_precision=qtyping.ComputePrecision.FLOAT),algorithm_key=quantizer.AlgorithmName.FLOAT_CASTING)
    import os
    if os.path.exists(dst): os.remove(dst)
    q.quantize().export_model(dst)
if __name__=='__main__':
    with torch.no_grad():
        (hr0,hr1,feat,pos),mem,mp,ptr,km=gchk.inputs(); L=lambda: g.GTrack(m,pos)(feat,hr0,hr1,mem[None],mp[None],ptr[None],km[None])
        if k=='enc': mod,a=g.GEnc(m),(gchk.px(6),)
        elif k=='track': mod,a=g.GTrack(m,pos),(feat,hr0,hr1,mem[None],mp[None],ptr[None],km[None])
        elif k=='mem': mod,a=g.GMem(m),(feat,L()[0][:,:1])
        elif k=='box': mod,a=g.GBox(m),(feat,hr0,hr1,m.prompt_encoder._embed_boxes(torch.tensor([[[300.,300.,600.,1000.]]])))
        ref=mod.eval()(*a); ref=ref if isinstance(ref,tuple) else (ref,)
    e=litert_torch.convert(mod,a); e.export(f'gpu/{k}.f32.tflite'); half(f'gpu/{k}.f32.tflite',f'gpu/{k}.tflite')
    np.savez(f'gpu/{k}.npz',**{f'i{i}':x.numpy() for i,x in enumerate(a)},**{f'o{i}':x.numpy() for i,x in enumerate(ref)})
