"""EdgeTAM (768) for the phone's GPU (LiteRT): the same weights and the same sums as parts.py, written so that every step is one the GPU takes: nothing with
more than 4 dimensions, everything that never changes (places, turning tables, empty points) worked out beforehand, fixed sizes.

  GEnc     px(1,3,768,768)                                       -> hr0(1,32,192,192) hr1(1,64,96,96) feat(1,256,48,48)
  GTrack   feat hr0 hr1 mem(1,2560,64) mpos(1,2560,64) ptr(1,80,64) keymask(1,2640) -> low(1,3,256,256) iou(1,3) ptr(1,3,256)
  GMem     feat low(1,1,256,256)                                 -> mem(1,512,64)
  GBox     feat hr0 hr1 pts(1,1,3,256)                           -> low(1,4,192,192) iou(1,4)   (which of the four: TamBox in the app)
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, parts
from transformers.models.edgetam_video.modeling_edgetam_video import rotate_pairwise
parts.G = 48; G = 48
SL, PT, TOK = 5, 20, 512
NK = SL*TOK + PT*4
NO_OBJ = -1024.0

def grid(n):
    inv = 1.0/(10000.0**(np.arange(0, 128, 2, dtype=np.float32)/128.0)); at = (np.arange(n)+.5)*(64/n if n == G else 1) - .5 if n == G else np.arange(n)
    h, w = np.meshgrid(at, at, indexing='ij'); a = np.concatenate([w.ravel()[:, None]*inv[None], h.ravel()[:, None]*inv[None]], 1); a = np.repeat(a, 2, 1)
    return torch.tensor(np.cos(a), dtype=torch.float32), torch.tensor(np.sin(a), dtype=torch.float32)

def turn(x):   # rotate_pairwise without a fifth dimension: the pairs swapped and one of each negated
    n = x.shape[1]
    y = x.reshape(1, n*128, 2); a, b = y[..., :1], y[..., 1:]
    return torch.cat([-b, a], -1).reshape(1, n, 256)

class Const(nn.Module):
    def __init__(s, t): super().__init__(); s.register_buffer('t', t.detach().clone())
    def forward(s, *a, **k): return s.t

class GEnc(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
        with torch.no_grad(): p = parts.Enc(m)(torch.zeros(1, 3, 768, 768))[3]
        s.pos = p.clone(); neck = m.vision_encoder.neck
        outs = []; pe = neck.position_encoding; f = pe.forward
        def keep(*a, **k): r = f(*a, **k); outs.append(r.detach().clone()); return r
        pe.forward = keep
        with torch.no_grad(): parts.Enc(m)(torch.zeros(1, 3, 768, 768))
        pe.forward = lambda shape, *a, **k: next(o for o in outs if o.shape[-1] == shape[-1])
    def forward(s, px): return parts.Enc.forward(s, px)[:3]

class Decode(nn.Module):
    """The mask decoder for one object, 4 dimensions at most."""
    def __init__(s, m):
        super().__init__(); s.m = m; d = m.mask_decoder; s.d = d
        s.register_buffer('ipe', parts.ipe(m).flatten(2).transpose(1, 2)[:, None].contiguous())
        s.register_buffer('own', torch.cat([d.obj_score_token.weight, d.iou_token.weight, d.mask_tokens.weight])[None, None].detach().clone())
        s.register_buffer('dense', m.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).detach().clone())
    def att(s, a, q, k, v):
        def h(x): return x.reshape(1, x.shape[2], a.num_attention_heads, a.head_dim).transpose(1, 2)
        q, k, v = h(a.q_proj(q)), h(a.k_proj(k)), h(a.v_proj(v))
        o = torch.softmax(q @ k.transpose(2, 3) * a.scaling, -1) @ v
        return a.o_proj(o.transpose(1, 2).reshape(1, 1, -1, a.num_attention_heads*a.head_dim))
    def forward(s, feat, hr0, hr1, sparse, nought=None):
        # [nought]: a 0 that comes in from outside (the first memory's key mask), so nothing here is a fixed table, which the GPU's product does not take first
        d = s.d; tok = torch.cat([s.own if nought is None else s.own + nought, sparse], 2)
        x = (feat + s.dense).flatten(2).transpose(1, 2).unsqueeze(1); q = tok
        for L in d.transformer.layers:
            q = L.layer_norm1(s.att(L.self_attn, q, q, q) if L.skip_first_layer_pe else q + s.att(L.self_attn, q + tok, q + tok, q))
            q = L.layer_norm2(q + s.att(L.cross_attn_token_to_image, q + tok, x + s.ipe, x))
            q = L.layer_norm3(q + L.mlp(q))
            x = L.layer_norm4(x + s.att(L.cross_attn_image_to_token, x + s.ipe, q + tok, q))
        q = d.transformer.layer_norm_final_attn(q + s.att(d.transformer.final_attn_token_to_image, q + tok, x + s.ipe, x))
        im = x[:, 0].transpose(1, 2).reshape(1, 256, G, G)
        u = d.activation(d.upscale_layer_norm(d.upscale_conv1(im) + hr1))
        u = d.activation(d.upscale_conv2(u) + hr0)
        # each mask: the picture's 32 layers weighed and added (as a product of 32 x 36864 it is wider than a GPU picture may be)
        lo = torch.cat([(d.output_hypernetworks_mlps[i](q[:, 0, 2+i:3+i]).reshape(1, 32, 1, 1)*u).sum(1, keepdim=True) for i in range(d.num_mask_tokens)], 1)
        return lo, d.iou_prediction_head(q[:, 0, 1:2])[:, 0], q[:, 0, 2:2+d.num_mask_tokens], d.pred_obj_score_head(q[:, 0, 0:1])

class GTrack(nn.Module):
    def __init__(s, m, pos):
        super().__init__(); s.m = m; s.ma = m.memory_attention; s.dec = Decode(m)
        c, n = grid(G); ck, sk = grid(16); CK = torch.ones(NK, 256); SK = torch.zeros(NK, 256)
        for g in range(SL): a = g*TOK + 256; CK[a:a+256] = ck; SK[a:a+256] = sk
        for k, v in dict(cos=c[None], sin=n[None], ck=CK[None], sk=SK[None], pos=0.1*pos.flatten(2).transpose(1, 2), zp=torch.zeros(1, PT*4, 64)).items(): s.register_buffer(k, v.contiguous())
        with torch.no_grad(): sp = m.prompt_encoder._embed_points(torch.zeros(1, 1, 1, 2), -torch.ones(1, 1, 1, dtype=torch.int64), pad=True)
        s.register_buffer('sparse', sp.clone())
    def forward(s, feat, hr0, hr1, mem, mpos, ptr, keymask):
        x = feat.flatten(2).transpose(1, 2) + s.pos
        keys = torch.cat([mem, ptr], 1); kpos = torch.cat([mpos, s.zp], 1); km = keymask.reshape(1, 1, NK)
        def look(q, k, v, scale, add=None):
            w = q @ k.transpose(1, 2) * scale
            return torch.softmax(w if add is None else w + add, -1) @ v
        for L in s.ma.layers:
            q = L.layer_norm1(x); a = L.self_attn; qq = a.q_proj(q); kk = a.k_proj(q)
            x = x + a.o_proj(look(qq*s.cos + turn(qq)*s.sin, kk*s.cos + turn(kk)*s.sin, a.v_proj(q), a.scaling))
            q = L.layer_norm2(x); c = L.cross_attn_image; qq = c.q_proj(q); kk = c.k_proj(keys + kpos)
            x = x + c.o_proj(look(qq*s.cos + turn(qq)*s.sin, kk*s.ck + turn(kk)*s.sk, c.v_proj(keys), c.scaling, km))
            x = x + L.mlp(L.layer_norm3(x))
        cond = s.ma.layer_norm(x).transpose(1, 2).reshape(1, 256, G, G)
        lo, iou, tok, score = s.dec(cond, hr0, hr1, s.sparse + keymask.reshape(1, 1, 1, NK)[..., :1], keymask.reshape(1, 1, 1, NK)[..., :1])
        lo = F.interpolate(lo[:, 1:], size=(256, 256), mode='bilinear', align_corners=False)
        there = torch.clamp(score.reshape(1, 1, 1)*1e3, 0., 1.)   # 1 when the person is there (score above 0), no comparing
        low = there[..., None]*lo + (1 - there[..., None])*NO_OBJ
        p = s.m.object_pointer_proj(tok[:, 1:])
        return low, iou[:, 1:], there*p + (1 - there)*s.m.no_object_pointer.reshape(1, 1, 256)

class GMem(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m; e = m.memory_encoder; r = m.spatial_perceiver
        with torch.no_grad(): p = e.position_encoding(torch.Size([1, 64, G, G]), torch.device('cpu'), torch.float32)
        s.register_buffer('p', p.permute(0, 2, 3, 1).reshape(1, G*G, 64).contiguous())
        s.register_buffer('l1', r.latents_1d[None].detach().clone()); s.register_buffer('l2', r.latents_2d.reshape(1, 256, 64).detach().clone())
    def forward(s, feat, low):
        e = s.m.memory_encoder; r = s.m.spatial_perceiver
        mk = torch.sigmoid(F.interpolate(low, size=(16*G, 16*G), mode='bilinear', align_corners=False))*20.0 - 10.0
        f = e.projection(e.memory_fuser(e.feature_projection(feat) + e.mask_downsampler(mk))).permute(0, 2, 3, 1)
        x = f.reshape(1, G*G, 64); l = s.l1
        for L in r.layers:
            a = L.cross_attention; q = a.q_proj(L.layer_norm_latents(l)); n = L.layer_norm_input(x); k = a.k_proj(n) + s.p; v = a.v_proj(n) + s.p
            l = l + a.o_proj(torch.softmax(q @ k.transpose(1, 2)*a.scaling, -1) @ v); l = l + L.mlp(l)
            a = L.self_attention; n = L.layer_norm_self(l)
            l = l + a.o_proj(torch.softmax(a.q_proj(n) @ a.k_proj(n).transpose(1, 2)*a.scaling, -1) @ a.v_proj(n)); l = l + L.self_mlp(l)
        # the placed half: 16 x 16 windows of 3 x 3 points, one key each: plain sums over the nine
        w = f.reshape(16, 3, 16, 192).transpose(1, 2).reshape(1, 2304, 64); t = s.l2
        for L in r.layers:
            a = L.cross_attention; q = a.q_proj(L.layer_norm_latents(t)); n = L.layer_norm_input(w); k = a.k_proj(n); v = a.v_proj(n)
            sc = torch.softmax((q.reshape(1, 256, 1, 64)*k.reshape(1, 256, 9, 64)).sum(-1)*a.scaling, -1).unsqueeze(-1)
            t = t + a.o_proj((sc*v.reshape(1, 256, 9, 64)).sum(2)); t = t + L.mlp(t)
            t = t + L.self_attention.o_proj(L.self_attention.v_proj(L.layer_norm_self(t))); t = t + L.self_mlp(t)   # one key: it sees only itself
        return torch.cat([r.layer_norm(l), r.layer_norm(t)], 1)

class GBox(nn.Module):
    """The box's two corners come in as the model's own codes ([box_codes], worked out on the phone's processor)."""
    def __init__(s, m): super().__init__(); s.dec = Decode(m); s.register_buffer('nm', m.no_memory_embedding.reshape(1, -1, 1, 1).detach().clone())
    def forward(s, feat, hr0, hr1, sparse):
        lo, iou, _, _ = s.dec(feat + s.nm, hr0, hr1, sparse)
        return lo, iou
