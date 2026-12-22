"""EdgeTAM split into four fixed-shape parts for the phone, and a plain tracking loop that uses them.

Parts (batch 1, one object):
  Enc     px(1,3,1024,1024)                      -> hr0(1,32,256,256) hr1(1,64,128,128) feat(1,256,64,64) pos(1,256,64,64)
  Attn    feat, pos, mem(SLOTS*512,64), mpos, ptr(PTRS*4,64), keymask(SLOTS*512+PTRS*4)  -> cond(1,256,64,64)
  Dec     cond, hr0, hr1, mask(1,1,1024,1024), has(1)    -> low(1,1,256,256) score(1,1) pointer(1,256)
  Mem     feat, low(1,1,256,256), user(1,1,1024,1024), use(1)   -> mem(1,512,64) mpos(1,512,64)
"""
import torch, torch.nn as nn, torch.nn.functional as F
from transformers.models.edgetam_video.modeling_edgetam_video import rotate_pairwise

SLOTS = 10   # spatial memories: up to 4 frames the user fixed + the 6 frames before
PTRS = 20    # object pointers: up to 4 fixed frames + 15 frames before (+1 spare)
G = 32       # the grid: the picture's side / 16 (64 for 1024)
TOK = 512    # tokens per spatial memory (256 plain + 256 placed)
NO_OBJ = -1024.0


def ipe(m):
    g = torch.ones(G, G); y = (g.cumsum(0) - .5) / G; x = (g.cumsum(1) - .5) / G
    return m.shared_image_embedding(torch.stack([x, y], -1)).permute(2, 0, 1)[None].detach()


class Enc(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m

    def forward(s, px):
        o = s.m.get_image_features(px, return_dict=True)
        f, p = o.fpn_hidden_states, o.fpn_position_encoding
        hr0 = f[0].permute(1, 2, 0).reshape(1, 32, 4*G, 4*G)
        hr1 = f[1].permute(1, 2, 0).reshape(1, 64, 2*G, 2*G)
        feat = f[2].permute(1, 2, 0).reshape(1, 256, G, G)
        pos = p[2].permute(1, 2, 0).reshape(1, 256, G, G)
        return hr0, hr1, feat, pos


class Attn(nn.Module):
    def __init__(s, m):
        super().__init__(); s.ma = m.memory_attention

    def forward(s, feat, pos, mem, mpos, ptr, keymask, cos, sin, CK, SK):
        # cos/sin (4096,256) for the 64x64 grid; CK/SK (SLOTS*512+PTRS*4, 256) for the memory keys
        # (1 and 0 where a key gets no turning). Made by tables() here and by the same rule on the phone.
        x = feat.flatten(2).transpose(1, 2) + 0.1 * pos.flatten(2).transpose(1, 2)   # (1,4096,256)
        keys = torch.cat([mem, ptr], 0)[None]                                       # (1,N,64)
        kpos = torch.cat([mpos, torch.zeros_like(ptr)], 0)[None]
        for L in s.ma.layers:
            q = L.layer_norm1(x)
            a = L.self_attn
            qq = a.q_proj(q); kk = a.k_proj(q); vv = a.v_proj(q)
            qq = qq * cos + rotate_pairwise(qq) * sin
            kk = kk * cos + rotate_pairwise(kk) * sin
            w = torch.softmax(qq @ kk.transpose(1, 2) * a.scaling, -1)
            x = x + a.o_proj(w @ vv)
            q = L.layer_norm2(x)
            c = L.cross_attn_image
            qq = c.q_proj(q); qq = qq * cos + rotate_pairwise(qq) * sin
            kk = c.k_proj(keys + kpos); kk = kk * CK + rotate_pairwise(kk) * SK
            vv = c.v_proj(keys)
            w = torch.softmax(qq @ kk.transpose(1, 2) * c.scaling + keymask, -1)
            x = x + c.o_proj(w @ vv)
            x = x + L.mlp(L.layer_norm3(x))
        x = s.ma.layer_norm(x)
        return x.transpose(1, 2).reshape(1, 256, G, G)


class Dec(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer('ipe', ipe(m))

    def forward(s, cond, hr0, hr1, mask, has):
        m = s.m; pe = m.prompt_encoder
        pts = torch.zeros(1, 1, 1, 2); lab = -torch.ones(1, 1, 1, dtype=torch.int64)
        sparse = pe._embed_points(pts, lab, pad=True)
        dm = pe.mask_embed(m.mask_downsample(mask))
        dn = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, G, G)
        h = has.reshape(1, 1, 1, 1)
        dense = h * dm + (1 - h) * dn
        low, iou, tok, score = m.mask_decoder(image_embeddings=cond, image_positional_embeddings=s.ipe,
                                              sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                              multimask_output=True, high_resolution_features=[hr0, hr1])
        app = (score > 0).float()                                   # (1,1,1)
        if G != 64: low = F.interpolate(low[0], size=(256, 256), mode='bilinear', align_corners=False)[None]
        low = app[..., None, None] * low + (1 - app[..., None, None]) * NO_OBJ   # (1,1,3,256,256)
        ptr = m.object_pointer_proj(tok[0, 0])                      # (3,256)
        a = app.reshape(1, 1)
        ptr = a * ptr + (1 - a) * m.no_object_pointer
        return low[0], iou[0], score.reshape(1, 1), ptr


class Mem(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m

    def forward(s, feat, low, user, use):
        u = use.reshape(1, 1, 1, 1)
        hr = F.interpolate(low, size=(16*G, 16*G), mode='bilinear', align_corners=False)
        mk = u * user + (1 - u) * torch.sigmoid(hr)
        mk = mk * 20.0 - 10.0
        f, p = s.m.memory_encoder(feat, mk)
        f, p = s.m.spatial_perceiver(f, p)
        return f, p


def tables():
    import numpy as np
    inv = 1.0 / (10000.0 ** (np.arange(0, 128, 2, dtype=np.float32) / 128.0))      # 64
    def grid(n):
        h, w = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
        cx, cy = w.ravel().astype(np.float32), h.ravel().astype(np.float32)
        ang = np.concatenate([cx[:, None] * inv[None], cy[:, None] * inv[None]], 1)  # (n*n,128)
        ang = np.repeat(ang, 2, axis=1)                                             # (n*n,256)
        return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    cos, sin = grid(64); ck, sk = grid(16)
    CK = np.ones((SLOTS * TOK + PTRS * 4, 256), np.float32); SK = np.zeros_like(CK)
    for g in range(SLOTS):
        a = g * TOK + 256; CK[a:a + 256] = ck; SK[a:a + 256] = sk
    return cos, sin, CK, SK


class Pick(nn.Module):
    """Text behind, drawing round a thing (S, Dec 19): one point per row of pts (N,2, in the 1024 x 1024 picture) on the picture's own features
    (not the memory ones). For each point the model's three masks (0/1, 256 x 256) and their ratings."""
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer('ipe', ipe(m))

    def forward(s, feat, hr0, hr1, pts):
        m = s.m; pe = m.prompt_encoder
        n = pts.shape[0]
        p = pts.reshape(1, n, 1, 2)
        lab = torch.ones(1, n, 1, dtype=torch.int64)
        sparse = pe._embed_points(p, lab, pad=True)
        dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, G, G)
        feat = feat + m.no_memory_embedding.reshape(1, -1, 1, 1)   # a picture with no memory, as the image model sees it
        low, iou, tok, score = m.mask_decoder(image_embeddings=feat, image_positional_embeddings=s.ipe,
                                              sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                              multimask_output=True, high_resolution_features=[hr0, hr1])
        return (low[0] > 0).to(torch.uint8), iou[0]


class PickBox(nn.Module):
    """Auto cut (S, Dec 19): one box per row of boxes (N,4: x0,y0,x1,y1 in the 1024 x 1024 picture), from the person finder; the model's one
    mask per box (0/1, 256 x 256) and its rating."""
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer('ipe', ipe(m))

    def forward(s, feat, hr0, hr1, boxes):
        m = s.m; pe = m.prompt_encoder
        n = boxes.shape[0]
        sparse = pe._embed_boxes(boxes.reshape(1, n, 4))
        dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, G, G)
        feat = feat + m.no_memory_embedding.reshape(1, -1, 1, 1)
        low, iou, tok, score = m.mask_decoder(image_embeddings=feat, image_positional_embeddings=s.ipe,
                                              sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                              multimask_output=False, high_resolution_features=[hr0, hr1])
        return F.interpolate(low[0], size=(256, 256), mode='bilinear', align_corners=False)[:, 0], iou[0, :, 0]
