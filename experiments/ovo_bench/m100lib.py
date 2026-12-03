"""ovo-100 shared code: m90lib on any Qwen3.5 size (MEMC_MODEL env picks the checkpoint; memc reads it).
FACL = per full-attention-layer store factor (env M100_FAC, ':'-separated): 2 = long detail store with twice the per-layer budget,
1 = per-head store at the normal per-layer budget, 0 = prefix + recent window only. Default = the B1 analogue (first half 2, rest 0).
stream100 = m90lib.stream90 generalised to any FACL: per layer capacity = max(0, min(f * base, vcnt_f) - carve) with carve =
NL * ns / (#store layers) (segment entries are carved from the store layers only, equal bytes), and the per-chunk budget check against
the base stream of the same FACL (sum over layers of P + recent + min(f * base, vcnt_f))."""
import os
from m90lib import *
import m90lib
NL = len(FULL); HID = model.config.text_config.hidden_size
_f = os.environ.get('M100_FAC', '')
FACL = [int(x) for x in _f.split(':')] if _f else [2] * (NL // 2) + [0] * (NL - NL // 2)
assert len(FACL) == NL, (FACL, NL)
NSTORE = sum(1 for f in FACL if f > 0)
@torch.no_grad()
def stream100(S, seed, VCc, nsched, nsec, hook=None, track=None, facl=None):
    FACL_ = facl or FACL; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None)
    # P=0 (no text prefix) leaves cache=None; take KV head count from the model config instead
    NKV = cache.layers[FULL[0]].keys.shape[1] if cache is not None else int(model.config.text_config.num_key_value_heads); NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            if FACL_[j] == 0: continue
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)
            if nprev:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
        for f in vc: vc[f] = min(f * base, vc[f] + nf)
        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)
            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]
            if nc_ > capj:
                ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
            cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1)
            if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                ix = cols[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ruse[j] = ruse[j][:, nf:]; tot += Lr.keys.shape[2]
        rtok = rtok[nf:]; rchk = rchk[nf:]
        if hook is not None: hook(k, cache)
        btot = sum(P + len(rtok) + (min(f * base, vc[f]) if f > 0 else 0) for f in FACL_); tot += NL * ns
        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)
        if track is not None: track.append((dict(vc), [int(otok[j].shape[1]) for j in range(NL)], tot, btot))
    for j in range(NL): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]
    return cache, lay, st
class Proj100(nn.Module):
    """WeMM vector (din) -> 2-layer MLP -> m soft tokens in the Qwen hidden size, rescaled to the visual-token RMS (scale) x learned gain."""
    def __init__(s, scale, m=8, din=2048, hid=2048, dout=None):
        super().__init__(); dout = dout or HID; s.m = m; s.dout = dout; s.ln = nn.LayerNorm(din, elementwise_affine=False); s.l1 = nn.Linear(din, hid); s.l2 = nn.Linear(hid, m * dout)
        s.gain = nn.Parameter(torch.ones(dout)); s.drop = nn.Dropout(0.1); s.scale = scale
    def forward(s, x):
        h = s.l2(s.drop(Fn.gelu(s.l1(s.ln(x))))).view(-1, s.m, s.dout)
        return (h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * s.scale * s.gain).to(torch.bfloat16)
def load_proj100(path):
    ck = torch.load(path, map_location='cpu'); sc = float(ck.pop('VIS_RMS')); sd = {k: v.float() for k, v in ck.items()}
    p = Proj100(sc).to(DEV); p.load_state_dict(sd); return p
def qpass_seq(cache, mp, ids, E=None, BZ=None):
    """like m90lib.qpass but returns the final-norm hidden states of every token of ids (for teacher-forced description KL)."""
    st = lin_states(cache); orig = kv_of(cache)
    if E is not None:
        set_kv(cache, {li: (torch.cat([orig[li][0], E[li][0]], 2), torch.cat([orig[li][1], E[li][1]], 2)) for li in FULL}); m90lib.TRN['bias'] = dict(BZ)
    m90lib.TRN['on'] = True; m90lib.TRN['calls'] = 0
    try:
        L = len(ids); e = EMB(ids[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        assert m90lib.TRN['calls'] == NL, m90lib.TRN['calls']; return out.last_hidden_state[0]
    finally:
        m90lib.TRN['on'] = False; m90lib.TRN['bias'] = {}; set_kv(cache, orig); set_lin(cache, st)
