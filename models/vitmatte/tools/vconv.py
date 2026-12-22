import sys,os,numpy as np,torch
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),'/tmp/claude-0/s/157379581137/scratchpad/etam']
import vparts as v,litert_torch
os.chdir('/tmp/claude-0/s/157379581137/scratchpad/etam'); sys.argv=['x','none']
from gconv import half
m=v.load('/tmp/claude-0/s/157379581137/scratchpad/vit'); torch.manual_seed(0); g=v.GVit(m).eval()
x=torch.nn.functional.interpolate(torch.randn(1,4,16,22),size=(v.HH,v.WW),mode='bicubic').clamp(-1,1); x[:,3]=(x[:,3]*1.5).round().clamp(-1,1)/2+.5
with torch.no_grad(): r=g(x)
e=litert_torch.convert(g,(x,)); e.export('gpu/vit.f32.tflite'); half('gpu/vit.f32.tflite','gpu/vit.tflite'); np.savez('gpu/vit.npz',i0=x.numpy(),o0=r.numpy())
