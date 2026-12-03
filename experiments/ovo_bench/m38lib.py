"""ovo-38 shared code: mainstream encoding (as ovo_stream6 full KV: 2 fps, 2 frames per 1-s chunk, 98-112 visual tokens, chunk
timestamps k+0.25 s, prompt 'ours'), block prefill, answer pass with capture / patch hooks, logit lens, attention mass."""
import os, sys, json, math, numpy as np
sys.path.insert(0, os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/memory_splice')   # SMT_ROOT: repo root (default: the Spartan checkout)
from memc3 import *            # model, proc, lm, LT, FULL, VTOK, LET, DEV, fwd, build_gpu, maxpos, CAP, apply_rotary_pos_emb
import torch
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
B = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench'
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']; NL = len(LT)
TXT0 = 'The following is a video stream, shown in time order.'
ALLID = sorted({i for L in 'ABCD' for i in LET[L]}); LPOS = [[ALLID.index(i) for i in LET[L]] for L in 'ABCD']
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))   # align 'end', as ovo-03 full KV
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{"ABCD"[i]}. {o}' for i, o in enumerate(x['options']))
def dims(w, h, lo=98, hi=112):
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
class Vid:
    """decoded frames of one video at mainstream size; frames(ks) -> (2*len(ks), H, W, 3)"""
    def __init__(self, v, all_frames=False, wh=None):
        x0 = next(x for x in QALL.values() if x['video_rel'] == v); self.v = v; self.x0 = x0
        self.W, self.H = wh if wh is not None else dims(x0['w'], x0['h']); self.vr = VideoReader(x0['video'], ctx=dcpu(0), width=self.W, height=self.H)
        self.fps = self.vr.get_avg_fps(); self.n = len(self.vr)
        self.nC = max(nvis(x['realtime']) for x in QALL.values() if x['video_rel'] == v); self.arr = None
        if all_frames: self.arr = self._get(list(range(self.nC)))
    def _get(self, ks):
        idx = [min(self.n - 1, int(round((k + d) * self.fps))) for k in ks for d in (0.0, 0.5)]
        return np.concatenate([self.vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
    def frames(self, ks):
        if self.arr is not None: return np.concatenate([self.arr[2 * k:2 * k + 2] for k in ks], 0)
        return self._get(ks)
def build_inp(frames, ks, nC):
    """input for chunks ks (absolute chunk indices, timestamps k+0.25 s); frames = (2*len(ks), H, W, 3)."""
    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * len(ks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in ks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(frames[2 * j:2 * j + 2]) for j in range(len(ks))], video_metadata=metas, do_sample_frames=False,
                    size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(ks), T=2 * len(ks), ks=list(ks))
def build(frames, ks, nC):
    Bc = build_inp(frames, ks, nC); S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
def qprefix():
    content = [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); return pre, post
def visb(S, ks):
    need = [k for k in ks if k not in S['VC']]
    if not need: return
    with torch.no_grad():
        vo = model.model.get_video_features(S['pv'][S['offs'][need[0]]:S['offs'][need[-1] + 1]].to(DEV), S['grid'][need[0]:need[-1] + 1].to(DEV), return_dict=True)
    po = list(vo.pooler_output); assert len(po) == len(need), (len(po), len(need))
    for k, t in zip(need, po): S['VC'][k] = t.to(torch.bfloat16)
ST = {'cap': None, 'patch': None, 'last': False, 'ch': None, 'vm': None}
def _mk(kind, i):
    def h(mod, inp, out):
        tup = isinstance(out, tuple); o = out[0] if tup else out
        if ST['ch'] is not None and kind == 'block' and i in FULL:
            ST['ch'][i] = (o[0][ST['vm']].float().mean(0).half().cpu(), o[0, -1].float().half().cpu())
        if ST['cap'] is not None: ST['cap'][(kind, i)] = o[0].detach().clone()
        pt = ST['patch']
        if pt is not None and (kind, i) in pt:
            src = pt[(kind, i)]; o = o.clone()
            if ST['last']: o[0, -1] = src[-1]
            else:
                assert tuple(src.shape) == tuple(o.shape[1:]), (kind, i, src.shape, o.shape); o[0] = src
            return (o,) + tuple(out[1:]) if tup else o
        return None
    return h
for _i, _l in enumerate(lm.layers):
    _l.register_forward_hook(_mk('block', _i)); _l.mlp.register_forward_hook(_mk('mlp', _i))
    if _i in FULL: _l.self_attn.register_forward_hook(_mk('attn', _i))
    else: _l.linear_attn.register_forward_hook(_mk('lin', _i))
def _clone_state(x):
    """Snapshot a linear-attn cache state. transformers 5.17 stores conv/recurrent states as dicts of tensors."""
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone_state(v) for k, v in x.items()}
    raise TypeError(f"unsupported lin state type: {type(x)}")

def _set_state(dst, src):
    """Restore a lin_states snapshot; copy_ into existing tensors when shapes match (TF 5.17 static addresses)."""
    if src is None:
        return None
    if torch.is_tensor(src):
        if torch.is_tensor(dst) and dst.shape == src.shape and dst.dtype == src.dtype and dst.device == src.device:
            dst.copy_(src)
            return dst
        return src.clone()
    if isinstance(src, dict):
        if isinstance(dst, dict):
            for k, v in src.items():
                dst[k] = _set_state(dst[k], v) if k in dst else _clone_state(v)
            return dst
        return _clone_state(src)
    raise TypeError(f"unsupported lin state type: {type(src)}")

def lin_states(c): return {i: (_clone_state(c.layers[i].recurrent_states), _clone_state(c.layers[i].conv_states)) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items():
        layer = c.layers[i]
        layer.recurrent_states = _set_state(layer.recurrent_states, r)
        layer.conv_states = _set_state(layer.conv_states, cv)
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v
@torch.no_grad()
def prefill(S, block=48, perchunk=None):
    """block prefill of prefix + all chunks; perchunk(k, cache, feats) -> 1-s chunks with per-chunk feature capture."""
    P = S['P']; cache = fwd(S, 0, P, None); sp = S['spans']; n = len(sp)
    if perchunk is None:
        for i in range(0, n, block):
            ks = list(range(i, min(i + block, n))); visb(S, ks)
            cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks)
            for k in ks: S['VC'].pop(k, None)
    else:
        for k in range(n):
            a, b = sp[k]; visb(S, [k]); ST['ch'] = {}; ST['vm'] = S['ids'][a:b] == VTOK
            cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None); ch = ST['ch']; ST['ch'] = None; perchunk(k, cache, ch)
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache, maxpos(S, n - 1)
@torch.no_grad()
def prefill_q(pre):
    ids = torch.tensor(proc.tokenizer.encode(pre, add_special_tokens=False), device=DEV)
    p = torch.arange(len(ids), device=DEV).view(1, 1, -1).expand(3, 1, -1)
    return lm(input_ids=ids[None], position_ids=p, use_cache=True).past_key_values, len(ids) - 1
def suffix(x, post):
    return torch.tensor(proc.tokenizer.encode('\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
def lscore(hn):   # hn: (..., d) bf16 after final norm -> (..., 4) letter scores, as memc.answer
    g = model.lm_head(hn).float()[..., ALLID]
    return torch.stack([torch.logsumexp(g[..., p], -1) for p in LPOS], -1)
@torch.no_grad()
def apass(cache, mp, sid, cap=False, lens=False, patch=None, last=False, state=None, att=None):
    """one answer pass on cache (restored afterwards). state: {layer: (rec, conv)} replaces DeltaNet state at question start.
    att: dict(kid=LongTensor key->segment id for context keys, nseg=int) -> per-layer per-head segment masses."""
    st = lin_states(cache); orig = kv_of(cache)
    if state is not None:
        set_lin(cache, state)
    ST['cap'] = {} if (cap or lens) else None; ST['patch'] = patch; ST['last'] = last; CAP['on'] = att is not None; CAP['H'] = {}
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        res = dict(lg=lscore(out.last_hidden_state[0, -1]).cpu())
        C = ST['cap']
        if lens:
            hb = torch.stack([C[('block', i)][-1] for i in range(NL)])
            res['lens'] = lscore(lm.norm(hb[None])[0]).cpu()          # (NL, 4)
            res['res_last'] = hb.float().cpu()
        if cap: res['cap'] = C; res['state'] = st
        if att is not None: res['att'] = attmass(cache, CAP['H'], p, att, C if att.get('check') else None)
    finally:
        CAP['on'] = False; ST['cap'] = None; ST['patch'] = None; ST['last'] = False
        set_kv(cache, orig); set_lin(cache, st)
    return res
@torch.no_grad()
def attmass(cache, H, p, att, Ccap=None):
    """masses of the answer-suffix queries on key segments (context segment ids att['kid'] in [0, nseg); suffix keys -> nseg).
    returns dict last=(8, Hq, nseg+1), mean=(8, Hq, nseg+1) fp32 (mean over suffix tokens)."""
    kid = att['kid']; nseg = att['nseg']; outl, outm = [], []
    for li in FULL:
        A = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]
        q, gate = torch.chunk(A.q_proj(h).view(L, -1, A.head_dim * 2), 2, dim=-1)
        q = A.q_norm(q).transpose(0, 1)[None]; cos, sin = lm.rotary_emb(h[None], p); q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        K = cache.layers[li].keys; N = K.shape[2] - L; rep = q.shape[1] // K.shape[1]; assert N == len(kid), (N, len(kid))
        seg = torch.cat([kid, torch.full((L,), nseg, dtype=torch.long, device=DEV)])
        causal = torch.arange(N + L, device=DEV)[None] > (N + torch.arange(L, device=DEV))[:, None]
        ml, mm, ao = [], [], []
        for g in range(K.shape[1]):
            s = (q[0, g * rep:(g + 1) * rep].float() @ K[0, g].float().T) * A.scaling
            s.masked_fill_(causal[None], float('-inf')); a = torch.softmax(s, -1); del s
            if Ccap is not None and li in FULL[:2]: ao.append(a @ cache.layers[li].values[0, g].float())
            zl = torch.zeros(rep, nseg + 1, device=DEV).index_add_(1, seg, a[:, -1]); zm = torch.zeros(rep, nseg + 1, device=DEV).index_add_(1, seg, a.mean(1))
            ml.append(zl); mm.append(zm); del a
        outl.append(torch.cat(ml)); outm.append(torch.cat(mm))
        if ao:   # reconstruct the module output from the manual weights and compare with the real self_attn output
            o = torch.cat(ao).transpose(0, 1).reshape(L, -1) * torch.sigmoid(gate.reshape(L, -1).float())
            o = A.o_proj(o.to(torch.bfloat16)).float(); ref = Ccap[('attn', li)].float()
            print('ATTCHECK layer', li, 'rel err %.4f' % float((o - ref).norm() / ref.norm()), flush=True)
    return dict(last=torch.stack(outl).cpu(), mean=torch.stack(outm).cpu())
def kid_of(S):
    """segment id per context key: chunk j (index into S['ks']) -> j, prefix -> len(ks). Use nseg = len(ks) + 1."""
    n = len(S['ks']); N = S['spans'][-1][1]; kid = torch.full((N,), n, dtype=torch.long, device=DEV)
    for j, (a, b) in enumerate(S['spans']): kid[a:b] = j
    return kid
