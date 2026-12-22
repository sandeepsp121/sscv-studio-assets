"""runs a part on the (made-up) GPU here and compares with PyTorch: gpu.py file.tflite data.npz [f32]"""
import sys,time,numpy as np
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.hardware_accelerator import HardwareAccelerator as H
f,z=sys.argv[1],np.load(sys.argv[2]); xs=[z[f'i{i}'] for i in range(20) if f'i{i}' in z]; ref=[z[f'o{i}'] for i in range(20) if f'o{i}' in z]
t=time.time(); m=CompiledModel.from_file(f,hardware_accel=H.GPU|H.CPU); print(f,'open',round(time.time()-t,1),'all on the GPU:',m.is_non_cpu_fully_accelerated(),[(a['accelerator_name'],a['delegated_node_count']) for a in m.get_delegation_metrics()['accelerators']])
a=m.create_input_buffers(0); b=m.create_output_buffers(0); print(m.get_signature_by_index(0))
for k,x in zip(a,xs): k.write(np.ascontiguousarray(x,dtype=np.float32))
t=time.time(); m.run_by_index(0,a,b)
for k,r in zip(b,ref): v=k.read(r.size,np.float32).reshape(r.shape); print('  ',r.shape,'difference %.2g'%(np.abs(v-r).max()/np.abs(r).max()),'sides %.5f'%(((v>0)==(r>0)).mean()))
print('   run',round(time.time()-t,1),'s')
