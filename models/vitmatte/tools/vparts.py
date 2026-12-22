"""ViTMatte small for the phone's GPU: the same weights at one fixed size (HH x WW), nothing with more than 4 dimensions."""
import torch, torch.nn as nn, torch.nn.functional as F
from transformers.models.vitdet.modeling_vitdet import get_rel_pos
from transformers import VitMatteForImageMatting
HH, WW, WIN = 256, 352, 14
class GVit(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m; b = m.backbone; s.h, s.w = HH//16, WW//16
        e = b.embeddings; s.register_buffer('ab', e.get_absolute_positions(e.position_embeddings, True, s.h, s.w).detach().clone().contiguous())
        s.ph, s.pw = -(-s.h//WIN)*WIN, -(-s.w//WIN)*WIN
        for i, L in enumerate(b.encoder.layer):
            a = L.attention; h, w = (WIN, WIN) if L.window_size else (s.h, s.w)
            s.register_buffer(f'rh{i}', get_rel_pos(h, h, a.rel_pos_h).detach().transpose(1, 2).contiguous().clone()); s.register_buffer(f'rw{i}', get_rel_pos(w, w, a.rel_pos_w).detach().transpose(1, 2).contiguous().clone())
    def att(s, a, x, h, w, i):   # x (B, h*w, 384)
        B, N, H = x.shape[0], h*w, a.num_heads
        q, k, v = [t.reshape(B, N, H, 64).transpose(1, 2).reshape(B*H, N, 64) for t in torch.split(a.qkv(x), 384, -1)]
        sc = (q*a.scale) @ k.transpose(1, 2); r = q.reshape(B*H, h, w, 64)
        rh = (r.transpose(0, 1).reshape(h, B*H*w, 64) @ getattr(s, f'rh{i}')).reshape(h, B*H, w, h).transpose(0, 1).reshape(B*H, N, h, 1)
        rw = (r.permute(2, 0, 1, 3).reshape(w, B*H*h, 64) @ getattr(s, f'rw{i}')).reshape(w, B*H, h, w).permute(1, 2, 0, 3).reshape(B*H, N, 1, w)
        sc = sc + (rh + rw).reshape(B*H, N, N)
        return a.proj((torch.softmax(sc, -1) @ v).reshape(B, H, N, 64).transpose(1, 2).reshape(B, N, 384))
    def forward(s, px):
        m = s.m; b = m.backbone; x = b.embeddings.projection(px).permute(0, 2, 3, 1) + s.ab
        for i, L in enumerate(b.encoder.layer):
            y = L.norm1(x)
            if L.window_size:
                nh, nw = s.ph//WIN, s.pw//WIN
                y = F.pad(y, (0, 0, 0, s.pw - s.w, 0, s.ph - s.h)).reshape(nh, WIN, nw, WIN*384).transpose(1, 2).reshape(nh*nw, WIN*WIN, 384)
                y = s.att(L.attention, y, WIN, WIN, i)
                y = y.reshape(nh, nw, WIN, WIN*384).transpose(1, 2).reshape(1, s.ph, s.pw, 384)[:, :s.h, :s.w]
            else: y = s.att(L.attention, y.reshape(1, s.h*s.w, 384), s.h, s.w, i).reshape(1, s.h, s.w, 384)
            x = x + y; x = x + L.mlp(L.norm2(x))
            if L.use_residual_block: x = L.residual(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        f = x.permute(0, 3, 1, 2)
        return m.decoder(f, px)
def load(d): return VitMatteForImageMatting.from_pretrained(d, attn_implementation='eager').eval()
if __name__ == '__main__':
    import os; m = load(os.path.dirname(os.path.abspath(__file__))); torch.manual_seed(0)
    with torch.no_grad(): x = torch.randn(1, 4, HH, WW).clamp(-1, 1); a = m(x).alphas; b = GVit(m)(x); print('same as the model:', float((a-b).abs().max()), a.shape)
