
import os, json, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
from decord import VideoReader, cpu
MODEL = os.environ.get('MEMC_MODEL', '/data/gpfs/projects/punim2888/models/Qwen3.5-9B')   # ovo-100: env override (default unchanged)
VIDEOS = 'data/nextqa/NExTVideo'
LETTERS = 'ABCDE'; DEV = 'cuda'
proc = AutoProcessor.from_pretrained(MODEL)
_DM = os.environ.get('MEMC_DEVMAP', 'cuda')   # 'balanced': split layers over all visible GPUs (long full-KV runs)
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map=_DM).eval()
for _p in model.parameters(): _p.requires_grad_(False)
lm = model.model.language_model
LT = model.config.text_config.layer_types; FULL = [i for i, t in enumerate(LT) if t == 'full_attention']
VTOK = model.config.video_token_id; VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>'); VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in LETTERS}
# ---- Gated DeltaNet: transformers 5.17 already continues conv/recurrent state across multi-token
# chunks (update_conv_state + chunk_gated_delta_rule). The old tensor cache workaround is incompatible
# with conv_states being a per-state dict. Keep a thin wrapper for empty sequences and kwargs.
GDN = type(lm.layers[[i for i, t in enumerate(LT) if t == 'linear_attention'][0]].linear_attn); ORIG = GDN.forward
def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    if hidden_states.shape[1] == 0:
        return hidden_states
    return ORIG(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
GDN.forward = gdn_forward
# ---- capture inputs of full-attention layers (post input_layernorm hidden states)
CAP = {'on': False, 'H': {}}
def _pre(mod, args, kwargs):
    if CAP['on']: CAP['H'][mod.layer_idx] = kwargs['hidden_states'][0].detach()
for li in FULL: lm.layers[li].self_attn.register_forward_pre_hook(_pre, with_kwargs=True)
# ---- sample building (CPU part can run in DataLoader workers)
def decode_sample(s, black=False, chunk=16):
    frames, ev = [], None; T0 = 0
    for seg in s['segments']:
        vr = VideoReader(f"{VIDEOS}/{seg['video']}.mp4", ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr)
        idx = [min(n - 1, int(round(x * fps))) for x in np.arange(seg['start'] + 0.5, seg['end'], 1.0)]
        if not idx: continue
        arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
        arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        if seg['role'] == 'evidence':
            ev = (T0, T0 + len(idx))
            if black: arr = np.zeros_like(arr)
        frames.append(arr); T0 += len(idx)
    return np.concatenate(frames, 0), ev
def build_cpu(s, black=False, chunk=16):
    arr, ev = decode_sample(s, black, chunk); T = len(arr)
    chunks = [list(range(c, min(c + chunk, T))) for c in range(0, T, chunk)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    vids = [np.ascontiguousarray(arr[c]) for c in chunks]
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = proc(text=[pre], videos=vids, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    ev_chunks = sorted({k for k, c in enumerate(chunks) if any(ev[0] <= f < ev[1] for f in c)})
    return dict(inp=dict(inp), post=post, ev=ev, ev_chunks=ev_chunks, nchunks=len(chunks), T=T)
def build_gpu(B):
    inp = B['inp']; ids = inp['input_ids'][0]
    pos, _ = model.model.get_rope_index(inp['input_ids'].to(DEV), inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    vend = (ids == VEND).nonzero().squeeze(1).tolist(); grid = inp['video_grid_thw']
    ends, j = [], 0
    for g in grid: j += int(g[0]); ends.append(vend[j - 1])
    P = int((ids == VSTART).nonzero()[0])
    while P > 0 and '<' not in proc.tokenizer.decode([int(ids[P - 1])]): P -= 1
    P -= 1
    spans = [(P if k == 0 else ends[k - 1] + 1, ends[k] + 1) for k in range(B['nchunks'])]
    return dict(ids=ids.to(DEV), pos=pos, spans=spans, P=P, pv=inp['pixel_values_videos'], grid=grid, offs=np.cumsum([0] + grid.prod(-1).tolist()),
                post=B['post'], ev=B['ev'], ev_chunks=B['ev_chunks'], VC={})
def vis(S, k):
    if k not in S['VC']:
        pv = S['pv'][S['offs'][k]:S['offs'][k + 1]].to(DEV)
        with torch.no_grad(): vo = model.model.get_video_features(pv, S['grid'][k:k + 1].to(DEV), return_dict=True)
        S['VC'][k] = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    return S['VC'][k]
@torch.no_grad()
def fwd(S, a, b, cache, ks=()):
    # transformers 5.17 chat templates can leave no text prefix (P=0); official GDN cannot reshape an empty sequence
    if a >= b:
        return cache
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK
    if m.any(): e[0, m] = torch.cat([vis(S, k) for k in ks], 0)
    return lm(inputs_embeds=e, position_ids=S['pos'][:, :, a:b], past_key_values=cache, use_cache=True).past_key_values
def maxpos(S, k): return int(S['pos'][:, :, :S['spans'][k][1]].max())
def answer(S, cache, mp, q, grad=False):
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
    with torch.set_grad_enabled(grad):
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        lg = model.lm_head(h)[0].float()
        return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS]), h[0].float()
def set_mem(cache, mem):
    if mem is None: return 0
    for li, (K, V) in zip(FULL, mem):
        L = cache.layers[li]; L.keys = torch.cat([K, L.keys], 2); L.values = torch.cat([V, L.values], 2)
    return mem[0][0].shape[2]
def strip_mem(cache, n):
    if n == 0: return
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
def keep_recent(kept, W):
    out, tot = [], 0
    for k, n in reversed(kept):
        if out and tot + n > W: break
        out.append((k, n)); tot += n
    return out[::-1]
def apply_keep(cache, all_chunks, keep, P):
    keepset = {k for k, _ in keep}; idx = [torch.arange(0, P, device=DEV)]; off = P
    for k, n in all_chunks:
        if k in keepset: idx.append(torch.arange(off, off + n, device=DEV))
        off += n
    idx = torch.cat(idx)
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, idx]; L.values = L.values[:, :, idx]
# ---- the memory branch
class Writer(nn.Module):
    def __init__(self, m=16, r=256, K=16):
        super().__init__(); d = model.config.text_config.hidden_size; nL = len(FULL); self.m, self.K, self.r = m, K, r
        g = torch.Generator().manual_seed(0)
        self.Q = nn.Parameter(torch.randn(nL, m, r, generator=g) * 0.02)
        self.Wk = nn.Parameter(torch.randn(nL, d, r, generator=g) / math.sqrt(d))
        self.down = nn.Parameter(torch.randn(nL, d, 64, generator=g) / math.sqrt(d)); self.up = nn.Parameter(torch.zeros(nL, 64, d))
        self.vgate = nn.Parameter(torch.ones(nL))
        self.Wr = nn.Parameter(torch.randn(d, r, generator=g) / math.sqrt(d)); self.tau = nn.Parameter(torch.tensor(10.0)); self.bnew = nn.Parameter(torch.tensor(6.0))
        self.register_buffer('mu', torch.zeros(d)); self.register_buffer('mu_n', torch.zeros(()))
        self.Pg = nn.Parameter(torch.randn(d, 64, generator=g) / math.sqrt(d)); self.g1 = nn.Linear(129, 64); self.g2 = nn.Linear(64, 1)
        nn.init.zeros_(self.g2.weight); nn.init.constant_(self.g2.bias, 0.0)
    def compress(self, H):   # H: {layer_idx: (L, d) bf16} -> (nL, m, d) float
        out = []
        for i, li in enumerate(FULL):
            h = H[li].float(); A = torch.softmax(self.Q[i] @ (h @ self.Wk[i]).T / math.sqrt(self.r), -1)
            p = A @ h; out.append(p + (p @ self.down[i]) @ self.up[i])
        return torch.stack(out)
    def key(self, tok): return F.normalize((tok.mean((0, 1)) - self.mu) @ self.Wr, dim=0)
    def update_mu(self, c):
        if self.training:
            x = c.detach().mean((0, 1)); w = max(0.01, 1.0 / float(self.mu_n + 1)); self.mu.mul_(1 - w).add_(w * x); self.mu_n.add_(1)
    def write(self, bank, H, pos, step, stats=None):
        c = self.compress(H); self.update_mu(c); items = bank['items']
        if not items:
            items.append(dict(tok=c, pos=pos, last=step)); stats is not None and stats.append('new'); return
        keys = torch.stack([self.key(it['tok']) for it in items]); s = self.tau * (keys @ self.key(c))
        p = torch.softmax(torch.cat([s, self.bnew[None]]), 0); j = int(p.argmax())
        if j < len(items):
            it = items[j]; a = it['tok'] @ self.Pg; b = c @ self.Pg; cs = F.cosine_similarity(it['tok'], c, dim=-1)[..., None]
            gate = torch.sigmoid(self.g2(F.gelu(self.g1(torch.cat([a, b, cs], -1)))))     # (nL, m, 1), starts at 0.5
            it['tok'] = it['tok'] + p[j] * gate * (c - it['tok']); it['pos'] = pos; it['last'] = step
            stats is not None and stats.append('merge')
        else:
            new = dict(tok=c * (p[-1] / p[-1].detach()), pos=pos, last=step)
            if len(items) >= self.K: items[min(range(len(items)), key=lambda i: items[i]['last'])] = new; stats is not None and stats.append('replace')
            else: items.append(new); stats is not None and stats.append('new')
    def kv(self, bank):
        items = bank['items']
        if not items: return None
        out = []
        for i, li in enumerate(FULL):
            T = torch.cat([it['tok'][i] for it in items], 0).to(torch.bfloat16)   # (N, d)
            attn = lm.layers[li].self_attn; N = T.shape[0]
            k = attn.k_norm(attn.k_proj(T).view(N, -1, attn.head_dim)).transpose(0, 1)[None]
            v = (attn.v_proj(T).view(N, -1, attn.head_dim).transpose(0, 1)[None] * self.vgate[i]).to(torch.bfloat16)
            pos = torch.tensor([it['pos'] for it in items for _ in range(self.m)], device=DEV).view(1, 1, -1).expand(3, 1, -1)
            cos, sin = lm.rotary_emb(T[None], pos)
            _, k = apply_rotary_pos_emb(k, k, cos, sin)
            out.append((k.to(torch.bfloat16), v))
        return out

class Writer2(Writer):
    """route: 'learned' (features + Gumbel straight-through over merge/new/skip, learned victim), 'cosine' (fixed cosine threshold, LRU),
       'single' (one item, always merge), 'fifo' (always new item, replace oldest; no merging)."""
    def __init__(self, m=16, r=256, K=4, route='learned'):
        super().__init__(m=m, r=r, K=K); d = model.config.text_config.hidden_size; self.route = route
        self.register_buffer('muh', torch.zeros(d)); self.register_buffer('muh_n', torch.zeros(()))
        self.fm1 = nn.Linear(5, 32); self.fm2 = nn.Linear(32, 1); self.fn = nn.Linear(3, 1); self.fs = nn.Linear(3, 1)
        self.fv1 = nn.Linear(2, 16); self.fv2 = nn.Linear(16, 1)
        for l in [self.fm2, self.fn, self.fs, self.fv2]: nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        self.bskip = nn.Parameter(torch.tensor(-3.0)); self.aage = nn.Parameter(torch.tensor(3.0))
        if route in ('cosine', 'single', 'fifo'):
            for p in [self.tau, self.bnew, self.bskip, self.aage] + list(self.fm1.parameters()) + list(self.fm2.parameters()) + list(self.fn.parameters()) + list(self.fs.parameters()) + list(self.fv1.parameters()) + list(self.fv2.parameters()):
                p.requires_grad_(False)
    def scalars(self): return [self.vgate, self.tau, self.bnew, self.bskip, self.aage]
    def _st(self, logits, noise):
        p = torch.softmax(logits, 0)
        z = logits + (-torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1 - 1e-9))) if noise else 0)
        h = F.one_hot(z.argmax(), len(logits)).float(); return h - p.detach() + p, int(z.argmax())
    def write(self, bank, H, pos, step, stats=None):
        c = self.compress(H); self.update_mu(c); items = bank['items']; log = (lambda a: stats.append(a)) if stats is not None else (lambda a: None)
        new_item = lambda tok: dict(tok=tok, pos=pos, last=step, made=step, count=1)
        if not items: items.append(new_item(c)); log('new'); return
        if self.route == 'single':
            it = items[0]; it['tok'] = it['tok'] + self.gate(it['tok'], c) * (c - it['tok']); it['pos'] = pos; it['last'] = step; it['count'] += 1; log('merge'); return
        if self.route == 'fifo':
            if len(items) >= self.K: items.pop(min(range(len(items)), key=lambda i: items[i]['made'])); log('replace')
            else: log('new')
            items.append(new_item(c)); return
        n = len(items); kc = self.key(c); f1 = torch.stack([self.key(it['tok']) for it in items]) @ kc
        with torch.no_grad():
            h0 = H[FULL[0]].float()
            if self.training:
                w = max(0.01, 1.0 / float(self.muh_n + 1)); self.muh.mul_(1 - w).add_(w * h0.mean(0)); self.muh_n.add_(1)
            h0 = F.normalize(h0 - self.muh, dim=-1); T0 = F.normalize(torch.stack([it['tok'][0] for it in items]).float() - self.muh, dim=-1)
            mc = (h0 @ T0.reshape(n * self.m, -1).T).reshape(h0.shape[0], n, self.m).max(-1).values
            f2 = mc.mean(0); f3 = (mc >= 0.5).float().mean(0)
            f4 = torch.log1p(torch.tensor([float(step - it['last']) for it in items], device=DEV)); f5 = torch.log1p(torch.tensor([float(it['count']) for it in items], device=DEV))
        if self.route == 'cosine':
            logits = torch.cat([self.tau * f1, self.bnew[None]]); vlog = f4
        else:
            s = self.tau * f1 + self.fm2(F.gelu(self.fm1(torch.stack([f1, f2, f3, f4, f5], -1)))).squeeze(-1)
            g = torch.stack([f1.max(), f2.max(), torch.tensor(n / self.K, device=DEV)])
            logits = torch.cat([s, self.bnew[None] + self.fn(g), self.bskip[None] + self.fs(g)])
            vlog = self.aage * f4 + self.fv2(F.gelu(self.fv1(torch.stack([f4, f5], -1)))).squeeze(-1)
        noise = self.training and self.route == 'learned'
        y, j = self._st(logits, noise)
        if j < n:
            it = items[j]; it['tok'] = it['tok'] + y[j] * self.gate(it['tok'], c) * (c - it['tok']); it['pos'] = pos; it['last'] = step; it['count'] += 1; log('merge')
        elif j == n:
            tok = c * y[n]
            if n < self.K: items.append(new_item(tok)); log('new')
            else:
                q, v = self._st(vlog, noise); old = items[v]['tok']
                items[v] = new_item(old + q[v] * (tok - old)); log('replace')
        else: log('skip')
    def gate(self, a_tok, c):
        a = a_tok @ self.Pg; b = c @ self.Pg; cs = F.cosine_similarity(a_tok, c, dim=-1)[..., None]
        return torch.sigmoid(self.g2(F.gelu(self.g1(torch.cat([a, b, cs], -1)))))

def detach_mem(mem): return None if mem is None else [(k.detach(), v.detach()) for k, v in mem]
def stream(S, writer, W, on_chunk=None, stats=None, full=False):
    """Stream all chunks with bounded KV window W (+ memory if writer). on_chunk(k, cache, cacheA, bank) called after each chunk."""
    P = S['P']; nC = len(S['spans'])
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0) if full else None
    bank = dict(items=[]); win = []; Hs = {}; mem = None
    for k in range(nC):
        a, b = S['spans'][k]
        if full: cA = fwd(S, a, b, cA, [k])
        n = set_mem(cache, detach_mem(mem)); CAP['on'] = writer is not None; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; strip_mem(cache, n)
        if writer is not None: Hs[k] = CAP['H']
        win.append((k, b - a)); keep = keep_recent(win, W)
        if len(keep) < len(win):
            gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]
            apply_keep(cache, win, keep, P); win = keep
            if writer is not None:
                for kk in gone:
                    writer.write(bank, Hs.pop(kk), maxpos(S, kk), k, stats)
                mem = writer.kv(bank)
        if on_chunk is not None: on_chunk(k, cache, cA, bank, mem, win)
    return cache, cA, bank, mem, win, c0
