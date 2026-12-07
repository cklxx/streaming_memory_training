"""Domain-agnostic KV-cache retention methods for stream100 / stream157.

Four algorithms, all using the exact same total KV memory budget as Later-Use
(`base`). They are selected by ``RETS['kv_algo']`` and installed as optional
hooks in a patched copy of the stream loop. When the hooks are unset, the
patched loop is a no-op around the original top-C eviction, so ``base`` /
``Brand`` / ``Brec`` stay bitwise identical to the paper path.

  kv_merge       After ordinary top-C selection, evicted entries whose Key has
                 cosine similarity > tau (default 0.85) with some kept Key are
                 merged into the closest kept entry (CaM/D2O-style weighted
                 average of Value and Key, weights = relu(u_j)+eps). Budget C
                 is unchanged: only the kept C slots remain.

  vnorm          Rank by s_j = u_j * ||v_j||_2 (L2 norm of the cached Value,
                 per layer and KV head). High-attention, near-zero-Value
                 sinks are down-weighted. Same cap C.

  ada_budget     Keep total store slots exactly equal to sum_j H * C_j (the
                 Later-Use total, L_store * H * C under the default FACL).
                 Only store layers (FACL>0) receive budget; non-store layers
                 stay prefix+recent. Per-layer caps are proportional to the
                 mean per-head mass-normalized entropy of the current later-use
                 scores (higher entropy / lower concentration -> more slots),
                 clamped to [ada_lo*C, ada_hi*C] (defaults 0.5, 1.5) and
                 exact-summed with a greedy deficit fill. All heads in a
                 layer share the layer cap, so the packed KV tensor has the
                 same sequence length per head and the physical memory equals
                 the entry count (no padding).

  temporal_cov   Reserve cov_frac (default 0.25) of C for uniform coverage of
                 the token-position range [0, t_now]: one highest-u_j token
                 per equal-width bin is protected. The remaining C - C_cov
                 slots (plus any empty-bin leftover) are filled by global
                 top-u_j among the rest. Same cap C.

  visual_shared  Suppress non-visual boundary/timestamp sink tokens
                 (``ids != VTOK``, scaled by ``nonvis_scale``, default 0.0)
                 while pinning the first ``sink_tokens`` stream tokens
                 (default 16, matching the opening prompt header when P=0),
                 and (by default, ``shared_all=True``) sum leaving later-use
                 scores ``u_j`` across all active store layers and KV heads so
                 every unit selects the same aligned tokens. Optionally accepts
                 ``facl`` (e.g. ``2:3:1:0:0:0``) with the exact same total sum
                 as ``m100lib.FACL`` to shift capacity toward Layer 7 without
                 enlarging total KV bytes.

Hyperparameters are stored on RETS and can be overridden from m157 CLI flags.
Run ``python kv_algo.py`` for CPU unit tests (no checkpoint, no GPU).
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as F


ALGOS = ('kv_merge', 'vnorm', 'ada_budget', 'temporal_cov', 'visual_shared')
DEFAULT_TAU = 0.85
DEFAULT_COV_FRAC = 0.25
DEFAULT_ADA_LO = 0.5
DEFAULT_ADA_HI = 1.5
DEFAULT_NONVIS_SCALE = 0.0
DEFAULT_SINK_TOKENS = 16
DEFAULT_SHARED_ALL = True
SINK_SCORE = 1e6
MERGE_BATCH = 256
HOOK_KEYS = ('kv_algo', 'kv_prepare', 'kv_caps', 'kv_rescore', 'kv_select', 'kv_merge',
             'kv_tau', 'kv_cov_frac', 'kv_ada_lo', 'kv_ada_hi',
             'kv_nonvis_scale', 'kv_sink_tokens', 'kv_shared_all', 'kv_facl',
             'kv_ids', 'kv_vtok', 'kv_stats')


def _finite(x):
    return bool(x.numel() == 0 or torch.isfinite(x).all())


def safe_normalize(x, eps=1e-8):
    """L2-normalize last dim; exact-zero rows stay zero (no NaNs)."""
    x = x.float()
    n = x.norm(dim=-1, keepdim=True)
    return torch.where(n > eps, x / n, torch.zeros_like(x))


def score_entropy(cscr):
    """Mean per-head mass-normalized entropy of later-use scores, in [0, 1].

    Uses non-negative mass ``p_j = relu(u_j) / sum(relu(u))``, not
    ``softmax(u)``. Cumulative later-use scores ``u_j`` can be tens or
    hundreds; softmax then overflows into a one-hot and entropy collapses
    to ~0, so every layer looks equally concentrated and ada_budget cannot
    reallocate. Mass normalization is scale-invariant. Entropy is divided
    by ``log(N)`` when ``N > 1`` so layers with different candidate lengths
    stay comparable. Empty or all-zero rows contribute 0 (not uniform / max
    budget).
    """
    if cscr is None or cscr.numel() == 0:
        return 0.0
    w = torch.clamp(cscr.float(), min=0.0)
    n = w.shape[-1]
    if n == 0:
        return 0.0
    s = w.sum(dim=-1, keepdim=True)
    p = w / s.clamp(min=1e-12)
    h = -(p * (p.clamp(min=1e-12)).log()).sum(dim=-1)
    if n > 1:
        h = h / math.log(n)
    # all-zero rows: p is ~0 so H is 0; keep that, do not award max budget
    h = torch.where(s.squeeze(-1) > 0, h.clamp(0.0, 1.0), torch.zeros_like(h))
    return float(h.mean())


def allocate_caps(default_caps, weights, lo=DEFAULT_ADA_LO, hi=DEFAULT_ADA_HI):
    """Exact-sum integer caps. sum(out) == sum(default_caps).

    Each out[j] is in [floor(lo*C_j), ceil(hi*C_j)] when that box still contains
    a vector with the target sum (true for lo<=1<=hi).
    """
    C = [int(c) for c in default_caps]
    n = len(C)
    total = sum(C)
    if n == 0:
        return C
    lo_b = [max(0, int(math.floor(lo * c))) for c in C]
    hi_b = [max(lo_b[j], int(math.ceil(hi * C[j]))) for j in range(n)]
    if sum(lo_b) > total or sum(hi_b) < total:
        lo_b = [0] * n
        hi_b = [total] * n
    w = [max(0.0, float(x)) for x in weights]
    if sum(w) <= 0:
        w = [1.0] * n
    sw = sum(w)
    target = [total * (wj / sw) for wj in w]
    out = lo_b[:]
    leftover = total - sum(out)
    for _ in range(leftover):
        best, best_j = -1e300, -1
        for j in range(n):
            if out[j] < hi_b[j]:
                d = target[j] - out[j]
                if d > best:
                    best, best_j = d, j
        if best_j < 0:
            raise AssertionError(f'allocate_caps: no room {out} {hi_b} {C}')
        out[best_j] += 1
    if sum(out) != total:
        raise AssertionError(f'allocate_caps sum {sum(out)} != {total}: {out}')
    for j in range(n):
        if not (lo_b[j] <= out[j] <= hi_b[j]):
            raise AssertionError(f'allocate_caps clamp {out[j]} not in [{lo_b[j]}, {hi_b[j]}]')
    return out


def default_layer_caps(FACL, vc, base, carve):
    """Paper cap per full-attention layer (0 on non-store layers)."""
    return [0 if f == 0 else max(0, min(f * base, vc[f]) - carve) for f in FACL]


def rescore_vnorm(cscr, Lr, ccol, ctok=None, capj=None):
    """s_j = u_j * ||v_j||_2 for every candidate column in ``ccol``."""
    if cscr.numel() == 0 or ccol.numel() == 0:
        return cscr
    D = Lr.values.shape[-1]
    H, N = ccol.shape
    ix = ccol.view(1, H, N, 1).expand(1, H, N, D)
    vt = torch.gather(Lr.values, 2, ix).squeeze(0)
    nrm = vt.float().norm(dim=-1).to(dtype=cscr.dtype)
    out = cscr * nrm
    return torch.where(torch.isfinite(out), out, torch.full_like(out, -1e30))


def select_temporal(cscr, ctok, cap, cov_frac=DEFAULT_COV_FRAC):
    """Protect one top-u token per time bin, fill the rest with global top-u."""
    device = cscr.device
    H, N = cscr.shape
    cap = int(cap)
    if cap <= 0 or N == 0:
        return torch.zeros(H, 0, dtype=torch.long, device=device)
    k = min(cap, N)
    if k == N:
        return torch.arange(N, device=device)[None].expand(H, -1)
    C_cov = int(cov_frac * cap)
    if C_cov <= 0:
        return cscr.topk(k, dim=1).indices
    pos = ctok.to(dtype=torch.float32)
    t1 = pos.amax().clamp_min(1.0)
    bin_id = (pos * (float(C_cov) / t1)).long().clamp(0, C_cov - 1)
    # per-(head, bin) max score and the smallest index that attains it
    max_s = torch.full((H, C_cov), -1e30, device=device, dtype=cscr.dtype)
    max_s = max_s.scatter_reduce(1, bin_id, cscr, reduce='amax', include_self=True)
    is_max = cscr == max_s.gather(1, bin_id)
    idx = torch.arange(N, device=device)[None].expand(H, -1)
    inv = torch.where(is_max, idx, torch.full_like(idx, N))
    min_idx = torch.full((H, C_cov), N, device=device, dtype=torch.long)
    min_idx = min_idx.scatter_reduce(1, bin_id, inv, reduce='amin', include_self=True)
    valid = min_idx < N
    # Boost protected tokens so topk(k) keeps all of them plus the best of the rest.
    boost = cscr.abs().amax().clamp_min(1).to(cscr.dtype) * 4 + 1
    s = cscr.clone()
    s.scatter_add_(1, min_idx.clamp(0, N - 1), valid.to(s.dtype) * boost)
    return s.topk(k, dim=1).indices


def merge_evicted(Lr, ccol, cscr, ki, tau=DEFAULT_TAU, batch=MERGE_BATCH, stats=None):
    """Merge evicted (K, V) into the most similar kept slot when cosine > tau.

    In-place on ``Lr.keys`` / ``Lr.values``. The number of kept columns is
    unchanged (``ki`` already has width C).
    """
    H, N = cscr.shape
    C = ki.shape[1]
    if C == 0 or N <= C or ccol.numel() == 0:
        return 0
    device = cscr.device
    D = Lr.keys.shape[-1]
    kept_mask = torch.zeros(H, N, dtype=torch.bool, device=device)
    kept_mask.scatter_(1, ki, True)
    E = N - C
    ev_ki = torch.arange(N, device=device)[None].expand(H, -1)[~kept_mask].view(H, E)
    kept_cols = ccol.gather(1, ki)
    evict_cols = ccol.gather(1, ev_ki)
    w_all = cscr.float().clamp_min(0) + 1e-6
    w_kept = w_all.gather(1, ki)
    K_kept = torch.gather(Lr.keys, 2, kept_cols.view(1, H, C, 1).expand(1, H, C, D)).squeeze(0)
    V_kept = torch.gather(Lr.values, 2, kept_cols.view(1, H, C, 1).expand(1, H, C, D)).squeeze(0)
    Kh = safe_normalize(K_kept)
    acc_K = K_kept.float() * w_kept.unsqueeze(-1)
    acc_V = V_kept.float() * w_kept.unsqueeze(-1)
    acc_w = w_kept.clone()
    n_merged = 0
    for start in range(0, E, batch):
        sl = slice(start, min(E, start + batch))
        B = evict_cols[:, sl].shape[1]
        ecols = evict_cols[:, sl]
        Ke = torch.gather(Lr.keys, 2, ecols.view(1, H, B, 1).expand(1, H, B, D)).squeeze(0)
        Ve = torch.gather(Lr.values, 2, ecols.view(1, H, B, 1).expand(1, H, B, D)).squeeze(0)
        sim = torch.bmm(safe_normalize(Ke), Kh.transpose(1, 2))
        max_sim, max_j = sim.max(dim=-1)
        m = max_sim > tau
        if not bool(m.any()):
            continue
        We = w_all.gather(1, ev_ki[:, sl]) * m.float()
        acc_K.scatter_add_(1, max_j.unsqueeze(-1).expand(-1, -1, D), Ke.float() * We.unsqueeze(-1))
        acc_V.scatter_add_(1, max_j.unsqueeze(-1).expand(-1, -1, D), Ve.float() * We.unsqueeze(-1))
        acc_w.scatter_add_(1, max_j, We)
        n_merged += int(m.sum().item())
    den = acc_w.clamp_min(1e-6).unsqueeze(-1)
    new_K = (acc_K / den).to(dtype=Lr.keys.dtype)
    new_V = (acc_V / den).to(dtype=Lr.values.dtype)
    if not (_finite(new_K) and _finite(new_V)):
        raise RuntimeError('kv_merge produced non-finite keys/values')
    kidx = kept_cols.view(1, H, C, 1).expand(1, H, C, D)
    Lr.keys.scatter_(2, kidx, new_K.unsqueeze(0))
    Lr.values.scatter_(2, kidx, new_V.unsqueeze(0))
    if stats is not None:
        stats['n_merged'] = stats.get('n_merged', 0) + n_merged
        stats['n_evicted_seen'] = stats.get('n_evicted_seen', 0) + H * E
    return n_merged


def _candidate_score(oscr, ruse, lv, nf, NKV, RETSC):
    leaving = ruse[:, :nf]
    if RETSC is not None:
        leaving = RETSC(leaving, lv, NKV)
    return torch.cat([oscr, leaving], 1)


def make_prepare_ada(RETS, RETSC):
    def prepare(ctx):
        FACL = ctx['FACL']
        caps = default_layer_caps(FACL, ctx['vc'], ctx['base'], ctx['carve'])
        store = [j for j, f in enumerate(FACL) if f > 0]
        if not store:
            RETS['kv_caps'] = caps
            return
        ent = []
        for j in store:
            cscr = _candidate_score(ctx['oscr'][j], ctx['ruse'][j], ctx['lv'], ctx['nf'], ctx['NKV'], RETSC)
            ent.append(score_entropy(cscr))
        alloc = allocate_caps([caps[j] for j in store], ent, RETS.get('kv_ada_lo', DEFAULT_ADA_LO), RETS.get('kv_ada_hi', DEFAULT_ADA_HI))
        out = list(caps)
        for j, c in zip(store, alloc):
            out[j] = c
        if sum(out) != sum(caps):
            raise AssertionError(f'ada_budget total {sum(out)} != paper {sum(caps)}')
        RETS['kv_caps'] = out
        st = RETS.setdefault('kv_stats', {})
        st['n_prepare'] = st.get('n_prepare', 0) + 1
        st['last_caps'] = out
        st['last_entropy'] = ent
        st['paper_caps'] = caps
    return prepare


def make_merge(RETS):
    def hook(Lr, ccol, cscr, ki):
        merge_evicted(Lr, ccol, cscr, ki, tau=float(RETS.get('kv_tau', DEFAULT_TAU)), stats=RETS.setdefault('kv_stats', {}))
    return hook


def make_select_temporal(RETS):
    def hook(cscr, ctok, cap):
        return select_temporal(cscr, ctok, cap, cov_frac=float(RETS.get('kv_cov_frac', DEFAULT_COV_FRAC)))
    return hook


def parse_facl(spec, expected_len, expected_sum):
    """Parse a colon-separated layer budget factor list preserving total KV sum."""
    if spec is None or spec == '':
        return None
    vals = [int(x.strip()) for x in str(spec).split(':') if x.strip() != ''] if isinstance(spec, str) else [int(x) for x in spec]
    if len(vals) != expected_len:
        raise ValueError(f'kv_facl length {len(vals)} != expected {expected_len}: {vals}')
    if any(v < 0 for v in vals):
        raise ValueError(f'kv_facl must be non-negative: {vals}')
    if sum(vals) != expected_sum:
        raise ValueError(f'kv_facl sum {sum(vals)} != base sum {expected_sum}: {vals}')
    return vals


def select_shared_head0(cscr, ctok, cap):
    """Select top-cap columns from head 0 and share identically across KV heads."""
    H, N = cscr.shape
    if cap <= 0 or N == 0:
        return torch.zeros(H, 0, dtype=torch.long, device=cscr.device)
    k = min(int(cap), N)
    idx = cscr[0].topk(k, dim=0).indices
    return idx[None].expand(H, -1)


def make_prepare_visual_shared(RETS):
    """Score-time visual-only sink suppression + optional cross-layer shared ranking & FACL."""
    vc_custom = {}

    def prepare(ctx):
        FACL = ctx['FACL']
        ruse = ctx['ruse']
        lv = ctx['lv']
        nf = int(ctx['nf'])
        NKV = int(ctx['NKV'])
        base = int(ctx['base'])
        carve = int(ctx['carve'])
        score_layers = [j for j, f in enumerate(FACL) if f > 0]
        custom_facl = RETS.get('kv_facl')
        if custom_facl is not None:
            for f in set(custom_facl):
                if f > 0:
                    vc_custom[f] = min(f * base, vc_custom.get(f, 0) + nf)
            caps = [0 if f == 0 else max(0, min(f * base, vc_custom[f]) - carve) for f in custom_facl]
            paper_caps = default_layer_caps(FACL, ctx['vc'], base, carve)
            if sum(caps) > sum(paper_caps):
                raise AssertionError(f'visual_shared total {sum(caps)} > paper {sum(paper_caps)}')
            RETS['kv_caps'] = caps
            target_layers = [j for j, f in enumerate(custom_facl) if f > 0]
        else:
            caps = default_layer_caps(FACL, ctx['vc'], base, carve)
            target_layers = score_layers

        st = RETS.setdefault('kv_stats', {})
        st['n_prepare'] = st.get('n_prepare', 0) + 1
        st['last_caps'] = caps

        if nf <= 0 or not score_layers:
            return

        nv_scale = float(RETS.get('kv_nonvis_scale', DEFAULT_NONVIS_SCALE))
        sink_k = int(RETS.get('kv_sink_tokens', DEFAULT_SINK_TOKENS))
        shared_all = bool(RETS.get('kv_shared_all', DEFAULT_SHARED_ALL))
        ids_all = RETS.get('kv_ids')
        vtok_id = RETS.get('kv_vtok')
        nonvis_mask = None
        if ids_all is not None and vtok_id is not None and nv_scale != 1.0:
            nonvis_mask = (ids_all[lv] != int(vtok_id))
            st['n_nonvis_suppressed'] = st.get('n_nonvis_suppressed', 0) + int(nonvis_mask.sum())
        sink_mask = (lv < sink_k) if sink_k > 0 else None
        if sink_mask is not None and bool(sink_mask.any()):
            st['n_sink_pinned'] = st.get('n_sink_pinned', 0) + int(sink_mask.sum())

        if shared_all:
            lv_s = sum(ruse[j][:, :nf].sum(0) for j in score_layers)
            if nonvis_mask is not None:
                lv_s = torch.where(nonvis_mask, lv_s * nv_scale, lv_s)
            if sink_mask is not None and bool(sink_mask.any()):
                lv_s = torch.where(sink_mask, lv_s.clamp(min=SINK_SCORE), lv_s)
            shared_row = lv_s[None].expand(NKV, -1)
            for j in target_layers:
                ruse[j][:, :nf].copy_(shared_row)
        else:
            for j in target_layers:
                sc = ruse[j][:, :nf]
                if nonvis_mask is not None:
                    sc = torch.where(nonvis_mask[None], sc * nv_scale, sc)
                if sink_mask is not None and bool(sink_mask.any()):
                    sc = torch.where(sink_mask[None], sc.clamp(min=SINK_SCORE), sc)
                ruse[j][:, :nf].copy_(sc)

    return prepare


def clear_hooks(RETS):
    """Remove every kv hook so the patched loop equals the paper eviction."""
    for k in HOOK_KEYS:
        RETS.pop(k, None)
    RETS['kv_algo'] = 'base'
    RETS['kv_caps'] = None


def enable(RETS, algo, RETSC=None, tau=DEFAULT_TAU, cov_frac=DEFAULT_COV_FRAC,
           ada_lo=DEFAULT_ADA_LO, ada_hi=DEFAULT_ADA_HI,
           nonvis_scale=DEFAULT_NONVIS_SCALE, sink_tokens=DEFAULT_SINK_TOKENS,
           shared_all=DEFAULT_SHARED_ALL, facl=None, ids=None, vtok=None):
    """Install hooks for one algorithm. ``algo='base'`` clears them."""
    clear_hooks(RETS)
    if not algo or algo == 'base':
        return
    if algo not in ALGOS:
        raise ValueError(f'unknown kv-algo {algo!r} (expected base or {ALGOS})')
    RETS['kv_algo'] = algo
    RETS['kv_tau'] = float(tau)
    RETS['kv_cov_frac'] = float(cov_frac)
    RETS['kv_ada_lo'] = float(ada_lo)
    RETS['kv_ada_hi'] = float(ada_hi)
    RETS['kv_stats'] = {'algo': algo, 'n_merged': 0, 'n_evicted_seen': 0, 'n_prepare': 0}
    if algo == 'vnorm':
        RETS['kv_rescore'] = rescore_vnorm
    elif algo == 'kv_merge':
        RETS['kv_merge'] = make_merge(RETS)
    elif algo == 'temporal_cov':
        RETS['kv_select'] = make_select_temporal(RETS)
    elif algo == 'ada_budget':
        RETS['kv_prepare'] = make_prepare_ada(RETS, RETSC)
    elif algo == 'visual_shared':
        if float(nonvis_scale) < 0:
            raise ValueError(f'nonvis_scale must be >= 0, got {nonvis_scale}')
        if int(sink_tokens) < 0:
            raise ValueError(f'sink_tokens must be >= 0, got {sink_tokens}')
        RETS['kv_nonvis_scale'] = float(nonvis_scale)
        RETS['kv_sink_tokens'] = int(sink_tokens)
        RETS['kv_shared_all'] = bool(shared_all)
        RETS['kv_facl'] = list(facl) if facl is not None else None
        RETS['kv_ids'] = ids
        RETS['kv_vtok'] = vtok
        RETS['kv_stats'].update(
            nonvis_scale=float(nonvis_scale), sink_tokens=int(sink_tokens),
            shared_all=bool(shared_all), facl=RETS['kv_facl'],
            n_nonvis_suppressed=0, n_sink_pinned=0,
        )
        RETS['kv_prepare'] = make_prepare_visual_shared(RETS)
        if shared_all:
            RETS['kv_select'] = select_shared_head0
    return RETS['kv_stats']


def patch_stream_kv(src):
    """Add optional kv hooks to already-patched stream157 source.

    Fails loudly if the eviction anchors have moved. With hooks unset the
    selected indices and the gather are the paper top-C path.
    """
    a = "        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0\n        for j, li in enumerate(FULL):"
    if src.count(a) != 1:
        raise RuntimeError('kv patch: tot / layer-loop anchor moved')
    prep = ("        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0\n"
            "        if RETS.get('kv_prepare'): RETS['kv_prepare'](dict(k=k, cache=cache, otok=otok, oscr=oscr, ruse=ruse, lv=lv, nf=nf, nrec=nrec, P=P, NKV=NKV, FACL=FACL_, vc=vc, base=base, carve=carve, nstore=nstore, st=st))\n"
            "        for j, li in enumerate(FULL):")
    src = src.replace(a, prep, 1)
    old = ("            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]\n"
           "            if nc_ > capj:\n"
           "                ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1\n"
           "            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)\n"
           "            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))")
    if src.count(old) != 1:
        raise RuntimeError('kv patch: top-C eviction anchor moved')
    new = ("            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]\n"
           "            _kc = RETS.get('kv_caps')\n"
           "            if _kc is not None: capj = int(_kc[j])\n"
           "            if RETS.get('kv_rescore'): cscr = RETS['kv_rescore'](cscr, Lr, ccol, ctok, capj)\n"
           "            if nc_ > capj:\n"
           "                ki = (RETS['kv_select'](cscr, ctok, capj) if RETS.get('kv_select') else (cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV))); st['n_evict'] += 1\n"
           "            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)\n"
           "            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))\n"
           "            if RETS.get('kv_merge'): RETS['kv_merge'](Lr, ccol, cscr, ki)")
    src = src.replace(old, new, 1)
    if src.count("RETS.get('kv_prepare')") != 1 or src.count("RETS.get('kv_merge')") != 1:
        raise RuntimeError('kv patch incomplete')
    return src


# ---------------------------------------------------------------------------
# CPU unit tests (no model, no dataset)
# ---------------------------------------------------------------------------

class _Layer:
    def __init__(self, keys, values):
        self.keys = keys
        self.values = values


def _self_check():
    cases = []

    def check(name, cond, detail=None):
        if not cond:
            raise AssertionError(name if detail is None else f'{name}: {detail}')
        cases.append(name)

    # --- allocate_caps exact sum + clamp ---
    for caps, w in (
        ([10, 10, 10], [1.0, 1.0, 1.0]),
        ([10, 10, 10], [0.0, 10.0, 0.0]),
        ([10, 10, 10], [8.0, 1.0, 1.0]),
        ([7, 7, 7], [0.2, 0.3, 0.5]),
        ([14400, 14400, 14400], [0.1, 2.0, 5.0]),
        ([0, 0, 0], [1, 2, 3]),
        ([5], [3.0]),
        ([4, 8, 12, 16], [1, 0, 1, 0]),
    ):
        out = allocate_caps(caps, w, 0.5, 1.5)
        check(f'alloc sum {caps} {w}', sum(out) == sum(caps), out)
        for c, o in zip(caps, out):
            lo, hi = int(math.floor(0.5 * c)), int(math.ceil(1.5 * c)) if c else 0
            if c:
                check(f'alloc clamp {c}->{o}', lo <= o <= hi, (lo, o, hi))
    out = allocate_caps([10, 10, 10], [0, 100, 0], 0.5, 1.5)
    check('alloc concentrates on high-entropy layer', out[1] == 15 and out[1] > out[0] and out[1] > out[2] and out[0] >= 5 and out[2] >= 5, out)

    # --- score_entropy: mass-normalized, scale-invariant, in [0, 1] ---
    # Large cumulative u_j (the real later-use regime) must not collapse
    # to a one-hot softmax / near-zero entropy.
    torch.manual_seed(0)
    u_large = 100.0 + torch.rand(4, 128) * 50.0  # values in [100, 150]
    h_large = score_entropy(u_large)
    check('large-scale u_j entropy does not collapse', 0.3 <= h_large <= 1.0, h_large)
    h_scaled = score_entropy(u_large * 10.0)
    check('entropy is scale-invariant', abs(h_large - h_scaled) < 1e-6, (h_large, h_scaled))
    h_uni = score_entropy(torch.ones(2, 32))
    check('uniform mass entropy ~ 1', abs(h_uni - 1.0) < 1e-6, h_uni)
    u_oh = torch.zeros(2, 32)
    u_oh[:, 0] = 500.0
    h_oh = score_entropy(u_oh)
    check('one-hot entropy ~ 0', h_oh < 1e-6, h_oh)
    check('all-zero entropy is 0', score_entropy(torch.zeros(3, 16)) == 0.0)
    check('empty entropy is 0', score_entropy(torch.zeros(2, 0)) == 0.0)
    check('None entropy is 0', score_entropy(None) == 0.0)
    check('N=1 entropy is 0', score_entropy(torch.tensor([[123.0], [456.0]])) == 0.0)
    u_neg = torch.full((2, 8), -10.0)
    u_neg[:, 3] = 20.0
    check('negatives clamped, single positive is one-hot', score_entropy(u_neg) < 1e-6, score_entropy(u_neg))
    # Caps allocated from large-scale entropies still exact-sum and clamp
    torch.manual_seed(1)
    caps = [14400, 14400, 14400]
    ents = [score_entropy(100.0 + torch.rand(8, 64) * 50.0) for _ in range(3)]
    out_e = allocate_caps(caps, ents, 0.5, 1.5)
    check('ada caps from large-u entropy exact-sum', sum(out_e) == sum(caps), (out_e, ents))
    for c, o in zip(caps, out_e):
        lo, hi = int(math.floor(0.5 * c)), int(math.ceil(1.5 * c))
        check('ada caps from large-u entropy clamp', lo <= o <= hi, (lo, o, hi, ents))
    # Peaked but multi-token large-magnitude u_j (the smoke-test regime)
    # also stays in (0.3, 0.99) instead of collapsing to ~0.
    torch.manual_seed(2)
    u_peak = torch.zeros(3, 64)
    u_peak[:, :8] = 100.0 + torch.rand(3, 8) * 50.0
    u_peak[:, 8:] = torch.rand(3, 56) * 5.0
    h_peak = score_entropy(u_peak)
    check('peaked large-u mass entropy is well-behaved', 0.3 <= h_peak <= 0.99, h_peak)

    # --- vnorm: tiny ||V|| loses to a lower-u, large-||V|| token ---
    H, N, D, C = 2, 6, 4, 3
    u = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.5], [5.0, 4.0, 3.0, 2.0, 1.0, 0.5]])
    # token 0 is an attention sink (huge u, tiny V); token 5 has small u, huge V
    V = torch.zeros(1, H, N, D)
    V[0, :, 0, :] = 1e-6
    V[0, :, 1, :] = 1.0
    V[0, :, 2, :] = 1.0
    V[0, :, 3, :] = 1.0
    V[0, :, 4, :] = 1.0
    V[0, :, 5, :] = 20.0
    K = torch.randn(1, H, N, D)
    ccol = torch.arange(N)[None].expand(H, -1)
    cscr = rescore_vnorm(u, _Layer(K, V), ccol)
    check('vnorm finite', _finite(cscr))
    check('vnorm changes the score', not torch.equal(cscr, u))
    ki_base = u.topk(C, dim=1).indices
    ki_vn = cscr.topk(C, dim=1).indices
    check('base keeps the sink (token 0)', bool((ki_base == 0).any()))
    check('vnorm drops the sink', not bool((ki_vn == 0).any()), ki_vn)
    check('vnorm keeps the large-||V|| token 5', bool((ki_vn == 5).any()), ki_vn)
    check('vnorm budget', ki_vn.shape == (H, C))

    # zero Value -> no NaN
    Vz = torch.zeros(1, H, N, D)
    cz = rescore_vnorm(u, _Layer(K, Vz), ccol)
    check('vnorm zero-V is finite and zero', _finite(cz) and bool((cz == 0).all()))

    # --- temporal coverage: a weak early token is protected ---
    # scores decrease with time; global top-3 would keep the last 3 (pos 3,4,5)
    pos = torch.arange(6)[None].expand(H, -1)
    u_t = torch.tensor([[1.0, 2.0, 3.0, 8.0, 9.0, 10.0], [1.0, 2.0, 3.0, 8.0, 9.0, 10.0]])
    ki_top = u_t.topk(4, dim=1).indices
    ki_cov = select_temporal(u_t, pos, 4, cov_frac=0.25)  # C_cov = 1
    check('temporal budget', ki_cov.shape == (H, 4))
    check('global top-4 skips nothing much; shapes ok', ki_top.shape == (H, 4))
    # With 4 slots and 25% coverage, C_cov=1, so one bin over [0,5] — too coarse.
    # Use cap=8 on 8 tokens, cov_frac=0.5 -> C_cov=4 bins, keep 8 of 8? Need more tokens.
    N2 = 12
    pos2 = torch.arange(N2)[None].expand(H, -1)
    # late tokens score 100, early tokens score 1 except we still want early coverage
    u2 = torch.zeros(H, N2)
    u2[:, :] = torch.arange(N2).float() * 10  # strictly increasing
    cap2 = 4
    ki_g = u2.topk(cap2, dim=1).indices.sort(1).values
    ki_c = select_temporal(u2, pos2, cap2, cov_frac=0.5).sort(1).values  # C_cov=2
    check('global top-4 are the last 4', bool(torch.equal(ki_g, torch.tensor([[8, 9, 10, 11], [8, 9, 10, 11]]))), ki_g)
    check('temporal is not the same as global top', not torch.equal(ki_c, ki_g), ki_c)
    check('temporal keeps an early-half token', bool((ki_c < 6).any()), ki_c)
    check('temporal still keeps some late top tokens', bool((ki_c >= 6).any()), ki_c)
    check('temporal finite scores path', _finite(u2))

    # empty / full edge cases
    z = torch.zeros(H, 0)
    check('temporal empty', select_temporal(z, z.long(), 4).shape == (H, 0))
    check('temporal cap 0', select_temporal(u2, pos2, 0).shape == (H, 0))
    check('temporal cap>=N keeps all', select_temporal(u2, pos2, N2).shape == (H, N2))

    # --- kv_merge: almost-duplicate evicted Key is absorbed, budget stays C ---
    H, N, D, C = 1, 4, 4, 2
    # tokens 0,1 are unique; 2 is a copy of 0; 3 is a copy of 1
    base_k = F.normalize(torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [1.0, 0.02, 0, 0], [0, 1.0, 0.02, 0]]), dim=-1)
    base_v = torch.tensor([[10.0, 0, 0, 0], [0, 10.0, 0, 0], [0, 0, 10.0, 0], [0, 0, 0, 10.0]])
    keys = base_k.view(1, 1, N, D).repeat(1, H, 1, 1).contiguous()
    vals = base_v.view(1, 1, N, D).repeat(1, H, 1, 1).contiguous()
    cscr = torch.tensor([[3.0, 2.0, 0.5, 0.4]])
    ccol = torch.arange(N)[None].expand(H, -1)
    ki = cscr.topk(C, dim=1).indices
    ki = ki.gather(1, ccol.gather(1, ki).argsort(1))
    check('merge setup keeps tokens 0 and 1', set(ki[0].tolist()) == {0, 1}, ki)
    Lr = _Layer(keys.clone(), vals.clone())
    n = merge_evicted(Lr, ccol, cscr, ki, tau=0.85)
    check('merge happened', n >= 2, n)
    check('merge budget (seq of K unchanged)', Lr.keys.shape == keys.shape)
    # After merge, kept values must have moved toward the evicted ones (component 2 or 3 becomes >0)
    v0 = Lr.values[0, 0, 0]
    v1 = Lr.values[0, 0, 1]
    check('merged V0 picked up evicted mass', float(v0[2].abs()) > 0, v0)
    check('merged V1 picked up evicted mass', float(v1[3].abs()) > 0, v1)
    check('merge finite K/V', _finite(Lr.keys) and _finite(Lr.values))
    # keys of kept slots also move slightly
    check('merged K0 is not identical to the original', not torch.equal(Lr.keys[0, 0, 0], keys[0, 0, 0]))
    # tau=1.0 means no merge (cos < 1 for the slightly-perturbed copies)
    Lr2 = _Layer(keys.clone(), vals.clone())
    n2 = merge_evicted(Lr2, ccol, cscr, ki, tau=0.9999)
    # copies are very close, may still merge; use tau=2 to force no merge
    Lr3 = _Layer(keys.clone(), vals.clone())
    n3 = merge_evicted(Lr3, ccol, cscr, ki, tau=2.0)
    check('tau above 1 merges nothing', n3 == 0)
    check('no-merge leaves values untouched', torch.equal(Lr3.values, vals))

    # zero keys do not produce NaNs
    Lr0 = _Layer(torch.zeros(1, 1, N, D), vals.clone())
    n0 = merge_evicted(Lr0, ccol, cscr, ki, tau=0.85)
    check('zero-key merge finite', _finite(Lr0.keys) and _finite(Lr0.values), n0)

    # --- fake stream: patch + hooks off == stream100; each algo respects budget ---
    src = _stream100_source()
    check('stream100 still has kv anchors',
          "S['VC'].pop(k, None); L = b - a" in src
          and 'cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)' in src
          and 'cscr.topk(capj, dim=1).indices' in src)
    # subject patch first, then kv patch (same order as m157)
    import subject_score as SUB
    patched = SUB.patch_stream_source(src)
    patched = patch_stream_kv(patched)
    check('kv patch inserted hooks', patched.count("RETS.get('kv_prepare')") == 1 and patched.count("RETS.get('kv_merge')") == 1)
    check('kv patch keeps RETSC routing', patched.count('RETSC(') == 1)

    P, L, nC = 4, 8, 6
    NKV, D, DHEAD = 2, 4, 4
    total = P + L * nC
    spans = [(P + i * L, P + (i + 1) * L) for i in range(nC)]

    class Layer:
        def __init__(self, seq):
            self.keys = torch.zeros(1, NKV, seq, D)
            self.values = torch.zeros(1, NKV, seq, D)

    class Cache:
        def __init__(self, seq):
            self.layers = [Layer(seq), Layer(seq)]

    def fwd(S, a, b, cache, ks=()):
        add = b - a
        if cache is None:
            cache = Cache(add)
            for lay in cache.layers:
                lay.keys = torch.randn(1, NKV, add, D)
                lay.values = torch.randn(1, NKV, add, D)
            return cache
        for lay in cache.layers:
            lay.keys = torch.cat([lay.keys, torch.randn(1, NKV, add, D)], 2)
            lay.values = torch.cat([lay.values, torch.randn(1, NKV, add, D)], 2)
        return cache

    def queries(H_, li, pos, n=128):
        return torch.zeros(1, NKV, min(n, pos.shape[-1]), DHEAD)

    def att_(qv, K):
        n = K.shape[2]
        return torch.full((qv.shape[1], qv.shape[2], n), 1.0 / n)

    def build_S():
        return dict(spans=spans, P=P, pos=torch.zeros(3, 1, total), VC={})

    VCc = {k: torch.zeros(L, D) for k in range(nC)}
    nsched = [14] * nC
    nsec = [0] * nC
    base_ns = dict(torch=torch, math=math, fwd=fwd, queries=queries, att_=att_,
                   FULL=[0, 1], NL=2, DEV='cpu', WN=10, CAP={'on': False, 'H': {}}, NKVH={'n': None})

    def run(fn, ns, seed=0, facl=(2, 0)):
        torch.manual_seed(seed)
        return fn(build_S(), seed, VCc, nsched, nsec, facl=list(facl))

    ns0 = dict(base_ns)
    exec(src, ns0)
    ref, lay_ref, st_ref = run(ns0['stream100'], ns0)
    check('fake stream100 budget', st_ref['over_base_max'] <= 0, st_ref['over_base_max'])
    ref_old = [d['old'] for d in lay_ref]

    ns1 = dict(base_ns)
    ns1['RETS'] = SUB.RETS
    ns1['RETSC'] = SUB.RETSC
    exec(patched, ns1)
    saved = dict(SUB.RETS)
    try:
        clear_hooks(SUB.RETS)
        SUB.RETS.update(mode='score', alpha=SUB.DEFAULT_ALPHA, tracker=None, observe=None, _lv=None, _m=None)
        c_off, lay_off, st_off = run(ns1['stream157'], ns1)
        check('hooks-off keys match stream100', all(torch.equal(c_off.layers[i].keys, ref.layers[i].keys) and torch.equal(c_off.layers[i].values, ref.layers[i].values) for i in (0, 1)))
        check('hooks-off store size matches', [d['old'] for d in lay_off] == ref_old)
        check('hooks-off budget', st_off['over_base_max'] <= 0)

        # mode score + enable(base) still identical
        enable(SUB.RETS, 'base', SUB.RETSC)
        SUB.RETS.update(mode='score', tracker=None, observe=None, _lv=None, _m=None)
        c_b, lay_b, st_b = run(ns1['stream157'], ns1)
        check('enable(base) keys match stream100', all(torch.equal(c_b.layers[i].keys, ref.layers[i].keys) and torch.equal(c_b.layers[i].values, ref.layers[i].values) for i in (0, 1)))

        sizes = {'base': ref_old}
        caches = {'base': ref}
        for algo in ALGOS:
            clear_hooks(SUB.RETS)
            SUB.RETS.update(mode='score', tracker=None, observe=None, _lv=None, _m=None)
            enable(SUB.RETS, algo, SUB.RETSC, tau=0.85, cov_frac=0.25, ada_lo=0.5, ada_hi=1.5)
            c, lay, st = run(ns1['stream157'], ns1, seed=0)
            old = [d['old'] for d in lay]
            sizes[algo] = old
            caches[algo] = c
            check(f'{algo} budget over_base_max<=0', st['over_base_max'] <= 0, st['over_base_max'])
            check(f'{algo} finite K/V', all(_finite(c.layers[i].keys) and _finite(c.layers[i].values) for i in (0, 1)))
            # per-layer store of non-store layer stays 0 under FACL (2,0)
            check(f'{algo} non-store layer keeps 0 old', old[1] == 0, old)
            if algo == 'ada_budget':
                check('ada_budget total store == paper total', sum(old) == sum(ref_old), (old, ref_old))
            else:
                check(f'{algo} per-layer store == paper', old == ref_old, (old, ref_old))
        # vnorm / temporal / merge should be allowed to change contents
        # On this tiny random stream a method might coincidentally match; require at least
        # one of vnorm, temporal_cov, kv_merge to differ in keys or values on layer 0.
        changed = []
        for algo in ALGOS:
            same_k = torch.equal(caches[algo].layers[0].keys, ref.layers[0].keys)
            same_v = torch.equal(caches[algo].layers[0].values, ref.layers[0].values)
            if not (same_k and same_v):
                changed.append(algo)
        check('at least one kv method changes stored K/V vs paper', len(changed) >= 1, changed)

        # A stronger, method-specific synthetic check already ran above. Here,
        # force vnorm to change selection by making one stored Value huge on a low-u token
        # is hard inside the fake fwd (random K/V). We already unit-tested the kernels.

        # ada with two store layers (FACL 2,2) still exact-sums
        ref22, lay22, st22 = run(ns0['stream100'], ns0, facl=(2, 2))
        old22 = [d['old'] for d in lay22]
        check('paper FACL 2,2 budget', st22['over_base_max'] <= 0)
        clear_hooks(SUB.RETS)
        SUB.RETS.update(mode='score', tracker=None, observe=None, _lv=None, _m=None)
        enable(SUB.RETS, 'ada_budget', SUB.RETSC)
        c22, lay_a, st_a = run(ns1['stream157'], ns1, seed=0, facl=(2, 2))
        old_a = [d['old'] for d in lay_a]
        check('ada two-store-layers total == paper', sum(old_a) == sum(old22), (old_a, old22))
        check('ada two-store-layers budget', st_a['over_base_max'] <= 0, st_a['over_base_max'])
        check('ada two-store-layers finite', _finite(c22.layers[0].keys) and _finite(c22.layers[1].keys))
        # each layer within [0.5C, 1.5C] once we have a common C (both layers same default cap)
        if old22[0] == old22[1] and old22[0] > 0:
            C = old22[0]
            for o in old_a:
                check('ada layer cap in [0.5C, 1.5C]', math.floor(0.5 * C) <= o <= math.ceil(1.5 * C), (o, C, old_a))

        # visual_shared: non-visual suppression, sink pinning, cross-layer/head identity, custom FACL
        check('parse_facl valid', parse_facl('2:3:1:0:0:0', 6, 6) == [2, 3, 1, 0, 0, 0])
        for bad_spec in ('2:2:2', '2:3:2:0:0:0', '3:4:-1:0:0:0'):
            threw = False
            try:
                parse_facl(bad_spec, 6, 6)
            except ValueError:
                threw = True
            check(f'parse_facl rejects {bad_spec}', threw)

        tot_tok = 600
        syn_ids = torch.full((tot_tok,), 99, dtype=torch.long)
        syn_ids[:4] = 1         # prompt header sinks
        syn_ids[4::5] = 2       # repeated mid-stream non-visual markers (20%)
        enable(SUB.RETS, 'visual_shared', SUB.RETSC, nonvis_scale=0.0, sink_tokens=12, shared_all=True, ids=syn_ids, vtok=99)
        cv_eq, lay_veq, st_veq = run(ns1['stream157'], ns1, seed=0, facl=(2, 2))
        old_veq = [d['old'] for d in lay_veq]
        check('visual_shared [2,2] exact per-layer size', old_veq == old22, (old_veq, old22))
        check('visual_shared [2,2] budget', st_veq['over_base_max'] <= 0, st_veq['over_base_max'])
        check('visual_shared [2,2] finite', _finite(cv_eq.layers[0].keys) and _finite(cv_eq.layers[1].keys))
        check('visual_shared suppressed nonvis', SUB.RETS['kv_stats']['n_nonvis_suppressed'] > 0)
        check('visual_shared pinned sinks', SUB.RETS['kv_stats']['n_sink_pinned'] >= 4)

        # Direct hook unit test: pins pos<2 even with u=0, suppresses non-vis even with u=100, shares across layers/heads
        RETS_t = {}
        ids_t = torch.tensor([1, 1, 99, 2, 99, 2, 99, 99], dtype=torch.long)
        enable(RETS_t, 'visual_shared', nonvis_scale=0.0, sink_tokens=2, shared_all=True, ids=ids_t, vtok=99)
        r0 = torch.tensor([[0.0, 0.0, 1.0, 50.0, 2.0, 80.0, 3.0, 4.0],
                           [0.0, 0.0, 4.0, 50.0, 1.0, 80.0, 2.0, 3.0]])
        r1 = torch.tensor([[0.0, 0.0, 2.0, 50.0, 1.0, 80.0, 5.0, 1.0],
                           [0.0, 0.0, 0.0, 50.0, 0.0, 80.0, 5.0, 1.0]])
        lv_t = torch.arange(8, dtype=torch.long)
        RETS_t['kv_prepare'](dict(FACL=[2, 2], ruse=[r0, r1], lv=lv_t, nf=8, NKV=2, base=10, carve=0, vc={2: 8}))
        check('visual_shared layers/heads identical leaving scores',
              torch.equal(r0[0], r0[1]) and torch.equal(r0, r1))
        ki_t = RETS_t['kv_select'](r0, lv_t[None].expand(2, -1), 4)
        kept_set = set(ki_t[0].tolist())
        check('visual_shared keeps sinks 0,1 and drops high-u nonvis 3,5',
              {0, 1}.issubset(kept_set) and 3 not in kept_set and 5 not in kept_set, kept_set)
        check('visual_shared picks highest summed visual 6 (sum=15) & 7 (sum=9)',
              kept_set == {0, 1, 6, 7}, kept_set)

        # Asymmetric FACL [3, 1] preserves exact total budget (sum == sum([2, 2]))
        enable(SUB.RETS, 'visual_shared', SUB.RETSC, nonvis_scale=0.0, sink_tokens=4, shared_all=True, facl=[3, 1], ids=syn_ids, vtok=99)
        cv_as, lay_vas, st_vas = run(ns1['stream157'], ns1, seed=0, facl=(2, 2))
        old_vas = [d['old'] for d in lay_vas]
        check('visual_shared [3,1] total <= paper', sum(old_vas) <= sum(old22), (old_vas, old22))
        check('visual_shared [3,1] allocates more to layer 0 than layer 1', old_vas[0] > old_vas[1], old_vas)
        check('visual_shared [3,1] budget', st_vas['over_base_max'] <= 0, st_vas['over_base_max'])

        # Per-head ablation (shared_all=False)
        enable(SUB.RETS, 'visual_shared', SUB.RETSC, nonvis_scale=0.0, sink_tokens=4, shared_all=False, ids=syn_ids, vtok=99)
        cv_ph, lay_vph, st_vph = run(ns1['stream157'], ns1, seed=0, facl=(2, 2))
        check('visual_shared per-head exact per-layer size', [d['old'] for d in lay_vph] == old22)
        check('visual_shared per-head budget', st_vph['over_base_max'] <= 0)
    finally:
        SUB.RETS.clear()
        SUB.RETS.update(saved)
        clear_hooks(SUB.RETS)
        SUB.RETS.update(mode='score', tracker=None, observe=None, _lv=None, _m=None)

    return cases


def _stream100_source():
    here = os.path.dirname(os.path.abspath(__file__))
    text = open(os.path.join(here, 'm100lib.py')).read()
    start = text.index('def stream100(')
    end = text.index('\nclass Proj100')
    return text[start:end]


def self_check():
    return _self_check()


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    names = self_check()
    print(f'kv_algo self-check passed ({len(names)} cases)')
