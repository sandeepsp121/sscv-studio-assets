"""Tracking loop over the four parts. run(parts, frames, user) where parts is a dict of callables
enc(px)->(hr0,hr1,feat,pos), attn(...), dec(...), mem(...) taking/returning numpy float32.
user: {frame_index: mask HxW in 0..1 at frame size}. Returns probability masks (n,256,256) per frame."""
import numpy as np, cv2
from parts import SLOTS, TOK, PTRS

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def grid(n):
    h, w = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    return np.stack([w.ravel(), h.ravel()], -1).astype(np.float32)


from parts import tables
TAB = tables()


def prep(rgb):
    x = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None].copy()


PICK = {'n': 0}


def pick(low3, iou, prev):
    """The mask the model rates best, unless it disagrees with the last frame and another one the model rates
    nearly as well agrees with it (a hand that is there in the frames around it is not dropped for one frame)."""
    best = int(np.argmax(iou))
    if prev is None: return best
    p = prev['low'][0, 0] > 0
    def agree(i):
        c = low3[i] > 0
        return (c & p).sum() / max(1, (c | p).sum())
    ag = [agree(i) for i in range(3)]
    sc = [iou[i] + ag[i] if iou[i] > iou[best] - 0.15 else -1 for i in range(3)]
    alt = int(np.argmax(sc))
    if alt != best: PICK['n'] += 1
    return alt


def run(P, frames, user, temporal, log=print):
    n = len(frames)
    out = {}          # t -> dict(low, mem, mpos, ptr, cond)
    feats = {}

    def F(t):
        if t not in feats:
            feats[t] = P['enc'](prep(frames[t]))
            if len(feats) > 3:   # keep a few
                for k in sorted(feats, key=lambda k: abs(k - t))[3:]: feats.pop(k)
        return feats[t]

    def user_step(t):
        hr0, hr1, feat, pos = F(t)
        u = cv2.resize(user[t].astype(np.float32), (1024, 1024), interpolation=cv2.INTER_LINEAR)
        u = (u > 0.5).astype(np.float32)[None, None]
        _, iou, _, ptr3 = P['dec'](feat, hr0, hr1, u, np.ones(1, np.float32))
        ptr = ptr3[int(np.argmax(iou[0]))][None]
        low = cv2.resize(u[0, 0] * 20 - 10, (256, 256), interpolation=cv2.INTER_AREA)[None, None].astype(np.float32)
        m, mp = P['mem'](feat, np.zeros((1, 1, 256, 256), np.float32), u, np.ones(1, np.float32))
        out[t] = dict(low=low, mem=m[0], mpos=mp[0], ptr=ptr[0], cond=True)

    def track(t, d):
        hr0, hr1, feat, pos = F(t)
        conds = sorted([k for k, v in out.items() if v['cond']], key=lambda k: abs(k - t))[:4]
        mem = np.zeros((SLOTS * TOK, 64), np.float32); mpos = np.zeros_like(mem)
        ptr = np.zeros((PTRS * 4, 64), np.float32); km = np.full(SLOTS * TOK + PTRS * 4, -1e4, np.float32)
        s = 0
        for k in conds:
            o = out[k]; mem[s * TOK:(s + 1) * TOK] = o['mem']; mpos[s * TOK:(s + 1) * TOK] = o['mpos'] + temporal[-1]
            km[s * TOK:(s + 1) * TOK] = 0; s += 1
        for off in range(6, 0, -1):
            k = t - off * d
            o = out.get(k)
            if o is None or o['cond']: continue
            mem[s * TOK:(s + 1) * TOK] = o['mem']; mpos[s * TOK:(s + 1) * TOK] = o['mpos'] + temporal[off - 1]
            km[s * TOK:(s + 1) * TOK] = 0; s += 1
        p = 0
        base = SLOTS * TOK
        def addp(v):
            nonlocal p
            ptr[p * 4:(p + 1) * 4] = v.reshape(4, 64); km[base + p * 4:base + (p + 1) * 4] = 0; p += 1
        for k in conds:
            if (k - t) * d <= 0: addp(out[k]['ptr'])
        for off in range(1, min(n, 16)):
            k = t - off * d
            if k < 0 or k >= n: break
            o = out.get(k)
            if o is not None and not o['cond']: addp(o['ptr'])
        cond = P['attn'](feat, pos, mem, mpos, ptr, km, *TAB)
        z = np.zeros((1, 1, 1024, 1024), np.float32)
        low3, iou, score, ptr3 = P['dec'](cond, hr0, hr1, z, np.zeros(1, np.float32))
        b = pick(low3[0], iou[0], out.get(t - d))
        low = low3[0, b][None, None]; pt = ptr3[b][None]
        m, mp = P['mem'](feat, low, z, np.zeros(1, np.float32))
        out[t] = dict(low=low, mem=m[0], mpos=mp[0], ptr=pt[0], cond=False)

    keys = sorted(user)
    for k in keys: user_step(k)
    first = keys[0]
    for t in range(first + 1, n):
        if t in user: continue
        track(t, 1); log(t)
    for t in range(first - 1, -1, -1):
        track(t, -1); log(t)
    log('picked', PICK['n'])
    res = np.zeros((n, 256, 256), np.float32)
    for t in range(n):
        res[t] = 1 / (1 + np.exp(-out[t]['low'][0, 0]))
    return res
