"""Optional subject bonus stacked on the later-use score. Does not replace u_j.

Paper Later-Use (store) is retention mode ``score`` (the default): the score of an
entry leaving the recent window is the frozen later-use sum u_j, unchanged.
Mode ``subject`` keeps that sum and adds a bonus for visual tokens of a main subject:

    s_j = u_j + alpha * mu_h * m_j

m_j is 1 when token j belongs to a main subject and 0 otherwise (background,
non-visual tokens, or an entity not yet seen in ``min_hits`` chunks). mu_h is the
mean of max(u, 0) over the tokens leaving the window on KV head h. alpha defaults
to 0.5. alpha 0, or a membership vector that is all zero, returns the same tensor
u_j, so the paper ranking is unchanged.

A main subject is a compact region of visual tokens that is distinctive from the
rest of its chunk and that reappears across chunks (matched by cosine similarity
of the region's feature). At most ``max_subjects`` such tracks are main. This is
an appearance tracker on the stream's own visual tokens, not a trained detector,
and it does not read or write segment tokens. Segment entries stay an optional
add-on of the caller (the same-budget comparison passes nsec = 0).

Mode ``band_rerank`` is applied at eviction (see ``select_band_rerank``): the top ``floor(head_frac * C)`` tokens by ``u_j`` are protected, a per-head cap ``delta_h = max(0, band_lambda * (tau_head - tau_C))`` boosts subject tokens only in the contested gray band, and the exact budget ``C`` is kept. ``band_lambda`` 0 or all-zero membership is bitwise identical to the paper ranking.

``patch_stream_source`` turns ``m100lib.stream100`` into the same loop with two
hooks: an optional per-chunk observe, and ``RETSC`` for the leaving-token score.
Mode ``score`` makes ``RETSC`` return u_j.
"""
import math
import os
import torch
import numpy as np

DEFAULT_ALPHA = 0.5
DEFAULT_HEAD_FRAC = 0.8
DEFAULT_BAND_LAMBDA = 0.85
RETS = {'mode': 'score', 'alpha': DEFAULT_ALPHA, 'tracker': None, 'observe': None, '_lv': None, '_m': None}


def merged_thw(grid_thw, n_tok, spatial_merge=2):
    """(t, h, w) of the visual tokens. Qwen-VL's grid is pre-merge; the LLM sees the spatially merged grid.

    Tries (t, h/merge, w/merge), then the raw grid, then a temporal merge as well. The first candidate
    whose product equals n_tok wins. Token order is that grid flattened time-major, then row-major.
    """
    t, h, w = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2]))
    ms = int(spatial_merge)
    cands = []
    if ms >= 1 and h % ms == 0 and w % ms == 0:
        cands.append((t, h // ms, w // ms))
    cands.append((t, h, w))
    if ms > 1 and t % ms == 0 and h % ms == 0 and w % ms == 0:
        cands.append((t // ms, h // ms, w // ms))
    seen = set()
    for c in cands:
        if c in seen or min(c) < 1:
            continue
        seen.add(c)
        if c[0] * c[1] * c[2] == int(n_tok):
            return c
    raise ValueError(f'cannot map {int(n_tok)} visual tokens onto grid {(t, h, w)} with spatial merge {ms}')


def _l2(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def _components(mask):
    """4-connected components of a bool (h, w) mask, largest first. Each component is a list of (y, x)."""
    h, w = mask.shape
    seen = torch.zeros_like(mask, dtype=torch.bool)
    comps = []
    ys, xs = torch.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if bool(seen[y0, x0]):
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        cells = []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                y2, x2 = y + dy, x + dx
                if 0 <= y2 < h and 0 <= x2 < w and bool(mask[y2, x2]) and not bool(seen[y2, x2]):
                    seen[y2, x2] = True
                    stack.append((y2, x2))
        comps.append(cells)
    comps.sort(key=len, reverse=True)
    return comps


def chunk_saliency(feat, thw):
    """Per-cell salience of one chunk. feat is (t*h*w, D) in (t, h, w) order.

    Salience is how unlike a cell is from the other cells (center-surround). With two or more
    frames it is averaged with how much the cell changes between consecutive frames.
    Returns (sal (h, w), spatial (h, w, D) averaged over time).
    """
    t, h, w = thw
    if feat.ndim != 2 or feat.shape[0] != t * h * w:
        raise ValueError((tuple(feat.shape), thw))
    x = torch.nan_to_num(feat.float().reshape(t, h, w, -1), nan=0.0, posinf=0.0, neginf=0.0)
    spatial = x.mean(0)
    flat = _l2(spatial.reshape(-1, spatial.shape[-1]))
    others = flat.sum(0) - flat
    sal = (1.0 - (flat * _l2(others)).sum(-1)).reshape(h, w)
    if t >= 2:
        a = _l2(x[:-1])
        b = _l2(x[1:])
        motion = (1.0 - (a * b).sum(-1)).mean(0)
        sal = 0.5 * (sal / sal.amax().clamp_min(1e-8)) + 0.5 * (motion / motion.amax().clamp_min(1e-8))
    return sal, spatial


def _proto(spatial, cells):
    v = torch.stack([spatial[y, x] for y, x in cells]).mean(0)
    n = v.norm()
    if float(n) < 1e-8:
        return None
    return v / n


class SubjectTracker:
    """Online tracks of compact, distinctive visual regions. A track is a main subject after ``min_hits`` chunks.

    ``observe(positions, feat, thw)`` records which absolute token positions belong to which track.
    ``membership(positions)`` is 1 for positions whose track is currently main. Confirmation is read at
    query time, so a token still in the recent window picks up the bonus once its subject has reappeared,
    including tokens that left the chunk before the second sighting but have not yet been scored.
    """

    def __init__(self, match_cos=0.70, min_hits=2, max_subjects=4, max_proto=16, ema=0.3, min_cells=3, sal_z=0.5, max_frac=0.45, bg_cos=0.92):
        self.match_cos = float(match_cos)
        self.min_hits = int(min_hits)
        self.max_subjects = int(max_subjects)
        self.max_proto = int(max_proto)
        self.ema = float(ema)
        self.min_cells = int(min_cells)
        self.sal_z = float(sal_z)
        self.max_frac = float(max_frac)
        self.bg_cos = float(bg_cos)
        self.protos = []
        self.next_id = 0
        self.assign = None
        self.chunk = -1

    def _ensure(self, n):
        if n <= 0:
            return
        if self.assign is None:
            self.assign = torch.full((n,), -1, dtype=torch.int64)
        elif self.assign.shape[0] < n:
            g = torch.full((n,), -1, dtype=torch.int64)
            g[:self.assign.shape[0]] = self.assign
            self.assign = g

    def main_ids(self):
        cand = [p for p in self.protos if p['hits'] >= self.min_hits]
        cand.sort(key=lambda p: (-p['hits'], -p['support'], -p['last'], -p['id']))
        return {p['id'] for p in cand[:self.max_subjects]}

    def _evict_if_needed(self):
        if len(self.protos) < self.max_proto:
            return
        mains = self.main_ids()

        def key(p):
            return (p['id'] in mains, p['hits'], p['last'], p['support'])

        self.protos.remove(min(self.protos, key=key))

    def _update(self, p, vec, ncells):
        v = (1.0 - self.ema) * p['vec'] + self.ema * vec
        p['vec'] = v / v.norm().clamp_min(1e-8)
        p['hits'] += 1
        p['support'] += int(ncells)
        p['last'] = self.chunk

    def _match(self, locals_):
        """locals_: list of (unit proto, cells). Returns a global id per local entity."""
        assign = [-1] * len(locals_)
        if not locals_:
            return assign
        used_b, used_l = set(), set()
        if self.protos:
            bank = torch.stack([p['vec'] for p in self.protos])
            loc = torch.stack([v for v, _ in locals_])
            if bank.shape[-1] != loc.shape[-1]:
                raise ValueError(f'subject feature dim changed from {bank.shape[-1]} to {loc.shape[-1]}')
            sim = loc @ bank.T
            pairs = sorted(((float(sim[i, j]), i, j) for i in range(sim.shape[0]) for j in range(sim.shape[1])), reverse=True)
            for s, i, j in pairs:
                if s < self.match_cos or i in used_l or j in used_b:
                    continue
                used_l.add(i)
                used_b.add(j)
                assign[i] = self.protos[j]['id']
                self._update(self.protos[j], locals_[i][0], len(locals_[i][1]))
        for i, (vec, cells) in enumerate(locals_):
            if assign[i] != -1:
                continue
            self._evict_if_needed()
            pid = self.next_id
            self.next_id += 1
            self.protos.append(dict(id=pid, vec=vec.detach().clone(), hits=1, support=len(cells), last=self.chunk))
            assign[i] = pid
        return assign

    def _entities(self, feat, thw):
        t, h, w = thw
        sal, spatial = chunk_saliency(feat, thw)
        mu, sd = sal.mean(), sal.std(correction=0)
        if float(sd) == 0.0:
            return torch.full((t * h * w,), -1, dtype=torch.int64)
        mask = sal > (mu + self.sal_z * sd)
        frame = _l2(spatial.reshape(-1, spatial.shape[-1]).mean(0))
        area_cap = max(self.min_cells, int(self.max_frac * h * w))
        locals_ = []
        for cells in _components(mask):
            if len(cells) < self.min_cells or len(cells) > area_cap:
                continue
            v = _proto(spatial, cells)
            if v is None or float(v @ frame) > self.bg_cos:
                continue
            locals_.append((v, cells))
        gids = self._match(locals_)
        grid = torch.full((h, w), -1, dtype=torch.int64)
        for gid, (_, cells) in zip(gids, locals_):
            for y, x in cells:
                grid[y, x] = gid
        return grid.reshape(-1).repeat(t)

    def observe(self, positions, feat, thw):
        positions = positions.detach().cpu().long().view(-1)
        feat = feat.detach().float().cpu()
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        if min(t, h, w) < 1 or t * h * w != feat.shape[0] or feat.shape[0] != positions.numel() or feat.ndim != 2:
            raise ValueError((tuple(positions.shape), tuple(feat.shape), (t, h, w)))
        self.chunk += 1
        if positions.numel() == 0:
            return
        ids = self._entities(feat, (t, h, w))
        self._ensure(int(positions.max()) + 1)
        self.assign[positions] = ids

    def membership(self, positions):
        pos = positions.detach().cpu().long().view(-1)
        out = torch.zeros(pos.numel(), dtype=torch.float32)
        if pos.numel() == 0 or self.assign is None:
            return out
        mains = self.main_ids()
        if not mains:
            return out
        n = self.assign.shape[0]
        ok = (pos >= 0) & (pos < n)
        if not bool(ok.any()):
            return out
        ids = torch.full((pos.numel(),), -1, dtype=torch.int64)
        ids[ok] = self.assign[pos[ok]]
        return torch.isin(ids, torch.tensor(sorted(mains), dtype=torch.int64)).to(torch.float32)

    def stats(self):
        n_as = int((self.assign >= 0).sum()) if self.assign is not None else 0
        n_mem = int(self.membership(torch.arange(self.assign.shape[0])).sum()) if self.assign is not None else 0
        return dict(n_proto=len(self.protos), n_main=len(self.main_ids()), n_assigned=n_as, n_member=n_mem, main_ids=sorted(self.main_ids()))


class KeyCosineNoveltyTracker:
    """Online visual-feature novelty used as m_j for band_rerank.

    For each visual token at time t and spatial cell (y, x):

        m_j = clamp(1 - cos(feat_t[y,x], feat_{t-1}[y,x]), 0, 1)

    ``feat`` is the stream's own visual token features (VCc), reshaped
    time-major onto the merged grid (t, h, w, d). Only the previous frame
    is used: the preceding frame inside this chunk, or the last frame of
    the previous chunk. The first frame of the video has m_j = 0 (no
    predecessor). No future frame is ever read.

    This is the same online signal as ``diag_change_subject_lift.py``
    (``key_cosine_novelty``), with a clamp into [0, 1] so it can be used
    as a band_rerank membership. Cosine of L2-normalized features is in
    [-1, 1], so raw ``1-cos`` is in [0, 2]; values above 1 saturate at 1
    and are counted in ``stats()['n_clipped']``. YOLO/OCR is not involved.
    """

    def __init__(self, eps=1e-8):
        self.eps = float(eps)
        self.score = None          # float32, per absolute position
        self.prev_feat = None      # (h, w, d) last observed frame
        self.prev_hw = None
        self.chunk = -1
        self.n_frames = 0
        self.n_positive = 0
        self.n_clipped = 0
        self.sum_m = 0.0
        self.max_m = 0.0
        self.n_scored = 0

    def main_ids(self):
        return {0} if self.score is not None and bool((self.score > 0).any()) else set()

    def _ensure(self, n):
        if n <= 0:
            return
        if self.score is None:
            self.score = torch.zeros(n, dtype=torch.float32)
        elif self.score.shape[0] < n:
            g = torch.zeros(n, dtype=torch.float32)
            g[: self.score.shape[0]] = self.score
            self.score = g

    def _novelty(self, cur):
        """cur: (h, w, d). Returns clamped m of length h*w, plus raw max and n_clipped."""
        h, w, d = cur.shape
        if self.prev_feat is None or self.prev_feat.shape != cur.shape:
            return torch.zeros(h * w, dtype=torch.float32), 0.0, 0
        eps = self.eps
        prev = self.prev_feat
        cn = cur / cur.norm(dim=-1, keepdim=True).clamp_min(eps)
        pn = prev / prev.norm(dim=-1, keepdim=True).clamp_min(eps)
        raw = (1.0 - (cn * pn).sum(dim=-1)).reshape(-1).to(dtype=torch.float32)
        raw = raw.clamp_min(0)
        n_clipped = int((raw > 1.0).sum().item())
        raw_max = float(raw.max().item()) if raw.numel() else 0.0
        return raw.clamp(0, 1), raw_max, n_clipped

    def observe(self, positions, feat, thw, frames=None):
        # frames is ignored: novelty is computed from VCc features only.
        positions = positions.detach().cpu().long().view(-1)
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        if positions.numel() == 0:
            return
        if positions.numel() != t * h * w:
            raise ValueError((tuple(positions.shape), (t, h, w)))
        self.chunk += 1
        feat = feat.detach().float().cpu()
        if feat.shape[0] != t * h * w:
            raise ValueError((tuple(feat.shape), (t, h, w)))
        feat = feat.reshape(t, h, w, -1)
        self._ensure(int(positions.max()) + 1)
        for ti in range(t):
            cur = feat[ti]
            sl = positions[ti * h * w:(ti + 1) * h * w]
            m, raw_max, n_clip = self._novelty(cur)
            self.score[sl] = m
            self.n_frames += 1
            self.n_scored += int(m.numel())
            self.n_positive += int((m > 0).sum().item())
            self.n_clipped += n_clip
            self.sum_m += float(m.sum().item())
            if raw_max > self.max_m:
                self.max_m = raw_max
            self.prev_feat = cur.contiguous().clone()
            self.prev_hw = (h, w)

    def membership(self, positions):
        pos = positions.detach().cpu().long().view(-1)
        out = torch.zeros(pos.numel(), dtype=torch.float32)
        if pos.numel() == 0 or self.score is None:
            return out
        n = self.score.shape[0]
        ok = (pos >= 0) & (pos < n)
        if not bool(ok.any()):
            return out
        out[ok] = self.score[pos[ok]]
        return out

    def stats(self):
        n_as = int((self.score > 0).sum().item()) if self.score is not None else 0
        mean_m = (self.sum_m / self.n_scored) if self.n_scored else 0.0
        return dict(
            n_proto=0,
            n_main=1 if n_as else 0,
            n_assigned=int(self.score.numel()) if self.score is not None else 0,
            n_member=n_as,
            main_ids=sorted(self.main_ids()),
            subject_mode='key_cosine_novelty',
            n_frames=self.n_frames,
            n_scored=self.n_scored,
            n_positive=self.n_positive,
            n_clipped=self.n_clipped,
            mean_m=mean_m,
            max_m_raw=self.max_m,
            frac_positive=(self.n_positive / self.n_scored) if self.n_scored else 0.0,
        )


class KeyCosineNoveltySparseTracker(KeyCosineNoveltyTracker):
    """Online sparse visual-feature novelty used as m_j for band_rerank.

    Starts from the same per-cell raw score as ``KeyCosineNoveltyTracker``:

        raw_j = clamp(1 - cos(feat_t[y,x], feat_{t-1}[y,x]), 0, 1)

    (previous frame only; first frame raw_j = 0; no future leakage; no YOLO/OCR).
    Then keeps only the excess over the per-frame 75th percentile:

        p75 = quantile(raw, 0.75)
        m_j = clamp((raw_j - p75) / max(1e-6, 1.0 - p75), 0.0, 1.0)

    If ``raw`` is constant on the frame, or ``p75 >= 1 - 1e-6``, every cell is
    set to 0. Routine / static cells at or below p75 therefore get m_j = 0,
    and only the top ~25% most novel cells get m_j in (0, 1].
    """

    def __init__(self, eps=1e-8, quantile=0.75):
        super().__init__(eps=eps)
        self.quantile = float(quantile)

    def _novelty(self, cur):
        raw, raw_max, n_clipped = super()._novelty(cur)
        if raw.numel() == 0:
            return raw, raw_max, n_clipped
        # Constant frame (including first-frame all-zeros): no excess to keep.
        if float((raw.max() - raw.min()).item()) <= 1e-12:
            return torch.zeros_like(raw), raw_max, n_clipped
        p75 = float(torch.quantile(raw, self.quantile).item())
        if p75 >= 1.0 - 1e-6:
            return torch.zeros_like(raw), raw_max, n_clipped
        denom = max(1e-6, 1.0 - p75)
        m = ((raw - p75) / denom).clamp(0.0, 1.0)
        return m, raw_max, n_clipped

    def stats(self):
        d = super().stats()
        d['subject_mode'] = 'key_cosine_novelty_sparse'
        d['sparse_quantile'] = self.quantile
        return d


def sparse_excess_from_raw(raw, quantile=0.75, eps=1e-6):
    """Per-frame top-(1-quantile) excess: m = clamp((raw-p75)/max(eps, 1-p75), 0, 1).

    If ``raw`` is constant, or p75 >= 1-1e-6, every cell is 0. ``raw`` is a 1-d
    float tensor already scaled into [0, 1].
    """
    if raw.numel() == 0:
        return raw
    if float((raw.max() - raw.min()).item()) <= 1e-12:
        return torch.zeros_like(raw)
    p75 = float(torch.quantile(raw, float(quantile)).item())
    if p75 >= 1.0 - 1e-6:
        return torch.zeros_like(raw)
    denom = max(float(eps), 1.0 - p75)
    return ((raw - p75) / denom).clamp(0.0, 1.0)


def patch_l1_pixel(cur, prev, h, w):
    """Mean L1 over each merged visual-token patch, scaled to [0, 1].

    Matches ``diag_change_subject_lift.patch_l1``: if the frames look like
    8-bit pixels (max > 1.5), divide by 255 first, then take the mean absolute
    difference in each (h, w) cell. ``cur``/``prev`` are (H, W, 3) RGB.
    """
    a = np.asarray(cur, dtype=np.float32)
    b = np.asarray(prev, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = np.transpose(a, (1, 2, 0))
        b = np.transpose(b, (1, 2, 0))
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        return torch.zeros(h * w, dtype=torch.float32)
    if float(a.max()) > 1.5:
        a = a / 255.0
        b = b / 255.0
    H, W, _ = a.shape
    out = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        y0 = int(round(y * H / h))
        y1 = int(round((y + 1) * H / h))
        for x in range(w):
            x0 = int(round(x * W / w))
            x1 = int(round((x + 1) * W / w))
            cell = np.abs(a[y0:y1, x0:x1] - b[y0:y1, x0:x1])
            out[y, x] = float(cell.mean()) if cell.size else 0.0
    return torch.from_numpy(out.reshape(-1)).to(dtype=torch.float32)


def _as_frame_list(frames):
    """Normalize observe frames to a list of (H, W, 3) arrays. Accepts (H,W,3) or (F,H,W,3) or (F,3,H,W)."""
    if frames is None:
        return []
    arr = frames.detach().cpu().numpy() if torch.is_tensor(frames) else np.asarray(frames)
    if arr.ndim == 3:
        if arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        return [arr]
    if arr.ndim == 4:
        if arr.shape[1] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (0, 2, 3, 1))
        return [arr[i] for i in range(arr.shape[0])]
    raise ValueError(tuple(arr.shape))


class FrameDiffPixelSparseTracker:
    """Online sparse patch-level L1 pixel novelty used as m_j for band_rerank.

    For each visual token at time t and spatial cell (y, x):

        raw_j = mean_abs_diff(frame_t[cell], frame_{t-1}[cell]) / 255   (in [0, 1])

    then the same per-frame 75th-percentile excess as key_cosine_novelty_sparse.
    Previous frame only; first frame is 0; no future leakage; no YOLO/OCR.
    This is the diagnostic ``frame_diff_pixel`` signal, then sparsified.
    """

    def __init__(self, quantile=0.75):
        self.quantile = float(quantile)
        self.score = None
        self.prev_frame = None
        self.chunk = -1
        self.n_frames = 0
        self.n_positive = 0
        self.n_clipped = 0
        self.sum_m = 0.0
        self.max_m = 0.0
        self.n_scored = 0

    def main_ids(self):
        return {0} if self.score is not None and bool((self.score > 0).any()) else set()

    def _ensure(self, n):
        if n <= 0:
            return
        if self.score is None:
            self.score = torch.zeros(n, dtype=torch.float32)
        elif self.score.shape[0] < n:
            g = torch.zeros(n, dtype=torch.float32)
            g[: self.score.shape[0]] = self.score
            self.score = g

    def observe(self, positions, feat, thw, frames=None):
        if frames is None:
            raise RuntimeError('FrameDiffPixelSparseTracker.observe needs frames=')
        positions = positions.detach().cpu().long().view(-1)
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        if positions.numel() == 0:
            return
        if positions.numel() != t * h * w:
            raise ValueError((tuple(positions.shape), (t, h, w)))
        self.chunk += 1
        flist = _as_frame_list(frames)
        if not flist:
            raise RuntimeError('FrameDiffPixelSparseTracker.observe got an empty frame list')
        self._ensure(int(positions.max()) + 1)
        for ti in range(t):
            fr = flist[min(ti, len(flist) - 1)]
            sl = positions[ti * h * w:(ti + 1) * h * w]
            if self.prev_frame is None:
                raw = torch.zeros(h * w, dtype=torch.float32)
            else:
                raw = patch_l1_pixel(fr, self.prev_frame, h, w).clamp(0, 1)
            raw_max = float(raw.max().item()) if raw.numel() else 0.0
            m = sparse_excess_from_raw(raw, self.quantile)
            self.score[sl] = m
            self.n_frames += 1
            self.n_scored += int(m.numel())
            self.n_positive += int((m > 0).sum().item())
            self.sum_m += float(m.sum().item())
            if raw_max > self.max_m:
                self.max_m = raw_max
            self.prev_frame = np.asarray(fr).copy()

    def membership(self, positions):
        pos = positions.detach().cpu().long().view(-1)
        out = torch.zeros(pos.numel(), dtype=torch.float32)
        if pos.numel() == 0 or self.score is None:
            return out
        n = self.score.shape[0]
        ok = (pos >= 0) & (pos < n)
        if not bool(ok.any()):
            return out
        out[ok] = self.score[pos[ok]]
        return out

    def stats(self):
        n_as = int((self.score > 0).sum().item()) if self.score is not None else 0
        mean_m = (self.sum_m / self.n_scored) if self.n_scored else 0.0
        return dict(
            n_proto=0,
            n_main=1 if n_as else 0,
            n_assigned=int(self.score.numel()) if self.score is not None else 0,
            n_member=n_as,
            main_ids=sorted(self.main_ids()),
            subject_mode='frame_diff_pixel_sparse',
            n_frames=self.n_frames,
            n_scored=self.n_scored,
            n_positive=self.n_positive,
            n_clipped=self.n_clipped,
            mean_m=mean_m,
            max_m_raw=self.max_m,
            frac_positive=(self.n_positive / self.n_scored) if self.n_scored else 0.0,
            sparse_quantile=self.quantile,
        )


class SubjectXKeycosSparseTracker:
    """Combine sparse visual-feature novelty with a YOLO+OCR subject mask.

        m_j = m_nov * (0.5 + 0.5 * m_subj)

    ``m_nov`` is ``key_cosine_novelty_sparse`` (top-25% changing cells, else 0).
    ``m_subj`` is the YOLO+OCR membership in [0, 1]. Static cells (m_nov=0) stay
    0 even if they sit on a subject; changing non-subject cells get half the
    bonus of changing subject/OCR cells. Online, previous frame only; no
    future leakage. Pass ``yolo_tracker`` in tests; production builds a
    YoloOcrSubjectTracker.
    """

    def __init__(self, yolo_tracker=None, **yolo_kwargs):
        self.nov = KeyCosineNoveltySparseTracker()
        if yolo_tracker is not None:
            self.subj = yolo_tracker
        else:
            from yolo_subject import YoloOcrSubjectTracker
            self.subj = YoloOcrSubjectTracker(**yolo_kwargs)
        self.n_positive = 0
        self.sum_m = 0.0
        self.max_m = 0.0
        self.n_scored = 0
        self.n_frames = 0
        self.chunk = -1

    def main_ids(self):
        return self.subj.main_ids() if hasattr(self.subj, 'main_ids') else set()

    def observe(self, positions, feat, thw, frames=None):
        if frames is None:
            raise RuntimeError('SubjectXKeycosSparseTracker.observe needs frames=')
        self.chunk += 1
        self.nov.observe(positions, feat, thw, frames=None)
        self.subj.observe(positions, feat, thw, frames=frames)
        pos = positions.detach().cpu().long().view(-1)
        if pos.numel() == 0:
            return
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        # accumulate combined m over this chunk (may be 1 or 2 visual frames)
        m = self.membership(pos)
        self.n_frames += max(t, 1)
        self.n_scored += int(m.numel())
        self.n_positive += int((m > 0).sum().item())
        self.sum_m += float(m.sum().item())
        mx = float(m.max().item()) if m.numel() else 0.0
        if mx > self.max_m:
            self.max_m = mx

    def membership(self, positions):
        m_nov = self.nov.membership(positions)
        m_subj = self.subj.membership(positions)
        return (m_nov * (0.5 + 0.5 * m_subj)).clamp(0.0, 1.0)

    def stats(self):
        mean_m = (self.sum_m / self.n_scored) if self.n_scored else 0.0
        d = dict(
            n_proto=0,
            n_main=1 if self.n_positive else 0,
            n_assigned=self.n_scored,
            n_member=self.n_positive,
            main_ids=sorted(self.main_ids()) if self.main_ids() else [],
            subject_mode='subject_x_keycos_sparse',
            n_frames=self.n_frames,
            n_scored=self.n_scored,
            n_positive=self.n_positive,
            mean_m=mean_m,
            max_m=self.max_m,
            frac_positive=(self.n_positive / self.n_scored) if self.n_scored else 0.0,
            sparse_quantile=0.75,
        )
        nov_st = self.nov.stats()
        d['nov_frac_positive'] = nov_st.get('frac_positive')
        d['nov_mean_m'] = nov_st.get('mean_m')
        d['nov_max_m_raw'] = nov_st.get('max_m_raw')
        if hasattr(self.subj, 'stats'):
            sub = self.subj.stats()
            for k in ('yolo_forwards', 'yolo_ms_avg', 'ocr_forwards', 'ocr_ms_avg', 'ocr_boxes_kept', 'detected_names', 'weights', 'ocr_model'):
                if k in sub:
                    d[k] = sub[k]
        return d



def stack_subject_bonus(u, member, alpha=DEFAULT_ALPHA):
    """s = u + alpha * mu * m, with mu the per-head mean of max(u, 0). Same tensor as u when the bonus is identically zero."""
    if u.ndim != 2:
        raise ValueError(tuple(u.shape))
    if member.ndim != 1 or member.shape[0] != u.shape[1]:
        raise ValueError((tuple(member.shape), tuple(u.shape)))
    if u.numel() == 0 or float(alpha) == 0.0:
        return u
    m = member.to(device=u.device, dtype=u.dtype).reshape(1, -1)
    if not bool(torch.any(m != 0)):
        return u
    mu = u.detach().clamp_min(0).mean(dim=1, keepdim=True)
    if float(mu.abs().sum()) == 0.0:
        return u
    return u + (float(alpha) * mu) * m


def RETSC(ru, lv, NKV):
    """Score of the tokens leaving the recent window. ``score`` returns u_j (ru) unchanged.

    ``recent`` is the token position (keeps the newest). ``rand`` is a uniform draw, one per head.
    ``subject`` is u_j plus the subject bonus. NKV is the head count of ru.
    """
    mode = RETS['mode']
    if mode == 'recent':
        return lv[None].expand(NKV, -1).float()
    if mode == 'rand':
        return torch.rand(NKV, len(lv), device=ru.device, dtype=ru.dtype)
    if mode == 'score':
        return ru
    if mode == 'subject':
        if float(RETS['alpha']) == 0.0 or ru.numel() == 0:
            return ru
        tr = RETS.get('tracker')
        if tr is None:
            raise RuntimeError("retention mode 'subject' needs RETS['tracker']")
        if RETS.get('_lv') is not lv:
            RETS['_lv'] = lv
            RETS['_m'] = tr.membership(lv)
        return stack_subject_bonus(ru, RETS['_m'], RETS['alpha'])
    raise ValueError(f'unknown retention mode {mode!r} (expected score, rand, recent, subject)')


def make_observe(ids, VCc, grid, vtok, tracker, spatial_merge=2, frames_of=None):
    """observe(k, a, b) for the stream patch: visual tokens of chunk k, in absolute positions, go into ``tracker``.

    If ``frames_of`` is given, it is called as frames_of(k) and the RGB frames are
    passed through to ``tracker.observe`` (needed by pixel-diff and subject-x modes).
    Existing callers that omit ``frames_of`` are unchanged and still pass only VCc features.
    """

    def observe(k, a, b):
        sl = ids[a:b]
        m = sl == vtok
        if not bool(m.any()):
            return
        mc = m.detach().cpu()
        feat = VCc[k].detach().float().cpu()
        pos = torch.arange(a, b)[mc]
        if feat.shape[0] != pos.numel():
            raise RuntimeError(f'chunk {k}: {feat.shape[0]} visual features vs {int(pos.numel())} video tokens')
        g = grid[k]
        thw = merged_thw(g.tolist() if hasattr(g, 'tolist') else g, int(pos.numel()), spatial_merge)
        if frames_of is None:
            tracker.observe(pos, feat, thw)
        else:
            tracker.observe(pos, feat, thw, frames=frames_of(k))

    return observe


def patch_stream_source(src):
    """stream100 source -> stream157. Same loop. Optional observe after each chunk; leaving score goes through RETSC.

    Fails if the two anchors in stream100 have moved, so a paper-path edit cannot be patched silently.
    """
    old_pop = "S['VC'].pop(k, None); L = b - a"
    old_cscr = 'cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)'
    if src.count(old_pop) != 1 or src.count(old_cscr) != 1 or src.count('def stream100') != 1:
        raise RuntimeError('stream100 anchors moved; subject patch was not applied')
    src = src.replace('def stream100', 'def stream157', 1)
    src = src.replace(old_pop, old_pop + "\n        if RETS.get('observe'): RETS['observe'](k, a, b)", 1)
    src = src.replace(old_cscr, 'cscr = torch.cat([oscr[j], RETSC(ruse[j][:, :nf], lv, NKV)], 1)', 1)
    if "RETS.get('observe')" not in src or 'RETSC(' not in src or 'ruse[j][:, :nf]], 1)' in src:
        raise RuntimeError('subject patch incomplete')
    return src


def retain_indices(u, member, cap, alpha=DEFAULT_ALPHA):
    """Per-head top-``cap`` under the stacked score. The cap is the memory budget; the bonus only changes the order."""
    s = stack_subject_bonus(u, member, alpha)
    if cap <= 0 or u.shape[1] == 0:
        return torch.zeros(u.shape[0], 0, dtype=torch.long), s
    k = min(int(cap), u.shape[1])
    return s.topk(k, dim=1).indices, s


def membership_from_ctok(tracker, ctok):
    """Subject membership for every candidate column, shape (H, N).

    ``ctok`` is the per-head token-position table used at eviction. Heads may
    keep different stored tokens, so membership is looked up per column.
    """
    if ctok.ndim != 2:
        raise ValueError(tuple(ctok.shape))
    H, N = ctok.shape
    device = ctok.device
    if N == 0:
        return torch.zeros(H, 0, dtype=torch.float32, device=device)
    flat = ctok.reshape(-1).detach().cpu().long()
    uniq, inv = torch.unique(flat, return_inverse=True)
    m = tracker.membership(uniq).to(dtype=torch.float32)
    return m[inv].view(H, N).to(device=device)


def band_rerank_score(u, member, cap, head_frac=DEFAULT_HEAD_FRAC, band_lambda=DEFAULT_BAND_LAMBDA):
    """Per-head adaptive band scores ``s_j``.

    ``u`` is (H, N), ``member`` is (N,) or (H, N) in [0, 1], ``cap`` is C.
    Protected head (``u_j >= tau_head``): ``s_j = u_j``.
    Contested gray band (``tau_C - delta_h <= u_j < tau_head``):
        ``s_j = u_j + delta_h * m_j``, with ``delta_h = max(0, lambda * (tau_head - tau_C))``.
    Deep tail (``u_j < tau_C - delta_h``): ``s_j = u_j``.

    When the bonus is identically zero (``band_lambda`` 0, all-zero membership,
    or N <= C), the same tensor ``u`` is returned.
    """
    if u.ndim != 2:
        raise ValueError(tuple(u.shape))
    H, N = u.shape
    cap = int(cap)
    if member.ndim == 1:
        if member.shape[0] != N:
            raise ValueError((tuple(member.shape), tuple(u.shape)))
        m = member.to(device=u.device, dtype=u.dtype).reshape(1, -1)
    elif member.ndim == 2:
        if tuple(member.shape) != (H, N):
            raise ValueError((tuple(member.shape), tuple(u.shape)))
        m = member.to(device=u.device, dtype=u.dtype)
    else:
        raise ValueError(tuple(member.shape))
    empty_meta = dict(
        delta_h=torch.zeros(H, device=u.device, dtype=u.dtype),
        tau_C=torch.zeros(H, device=u.device, dtype=u.dtype),
        tau_head=torch.zeros(H, device=u.device, dtype=u.dtype),
        k_head=0,
        identity=True,
    )
    if u.numel() == 0 or cap <= 0 or N <= cap or float(band_lambda) == 0.0:
        return u, empty_meta
    if not bool(torch.any(m != 0)):
        return u, empty_meta
    k_head = int(math.floor(float(head_frac) * cap))
    k_head = max(0, min(k_head, cap, N))
    tau_C = u.topk(cap, dim=1).values[:, -1]
    if k_head < 1:
        tau_head = tau_C
        delta = torch.zeros(H, device=u.device, dtype=u.dtype)
    else:
        tau_head = u.topk(k_head, dim=1).values[:, -1]
        delta = (float(band_lambda) * (tau_head - tau_C)).clamp_min(0)
    if not bool((delta > 0).any()):
        return u, dict(delta_h=delta, tau_C=tau_C, tau_head=tau_head, k_head=k_head, identity=True)
    lo = (tau_C - delta).unsqueeze(1)
    hi = tau_head.unsqueeze(1)
    gray = (u >= lo) & (u < hi)
    s = torch.where(gray, u + delta.unsqueeze(1) * m, u)
    return s, dict(delta_h=delta, tau_C=tau_C, tau_head=tau_head, k_head=k_head, identity=False, gray=gray)


def select_band_rerank(u, member, cap, head_frac=DEFAULT_HEAD_FRAC, band_lambda=DEFAULT_BAND_LAMBDA):
    """Keep exactly ``cap`` entries: protect the top ``floor(head_frac*C)`` by ``u_j``,
    fill the rest by band-reranked ``s_j``. Returns ``(indices, s, meta)``.
    """
    H, N = u.shape if u.ndim == 2 else (0, 0)
    cap = int(cap)
    device = u.device
    s, meta = band_rerank_score(u, member, cap, head_frac=head_frac, band_lambda=band_lambda)
    if cap <= 0 or N == 0:
        empty = torch.zeros(H, 0, dtype=torch.long, device=device)
        return empty, s, meta
    k = min(cap, N)
    if N <= cap:
        ki = torch.arange(N, device=device)[None].expand(H, -1)
        return ki, s, meta
    k_head = int(meta.get('k_head', int(math.floor(float(head_frac) * cap))))
    k_head = max(0, min(k_head, k))
    # Always keep the protected head by u_j so a gray-band bonus cannot demote them.
    if k_head <= 0:
        ki = s.topk(k, dim=1).indices
    elif k_head >= k:
        ki = u.topk(k, dim=1).indices
    else:
        prot = u.topk(k_head, dim=1).indices
        blocked = torch.zeros(H, N, dtype=torch.bool, device=device)
        blocked.scatter_(1, prot, True)
        fill = s.masked_fill(blocked, torch.finfo(s.dtype).min if s.dtype.is_floating_point else -2**31)
        rest = fill.topk(k - k_head, dim=1).indices
        ki = torch.cat([prot, rest], dim=1)
    meta = dict(meta)
    base = u.topk(k, dim=1).indices
    # per-head overlap with paper top-C
    base_mask = torch.zeros(H, N, dtype=torch.bool, device=device)
    keep_mask = torch.zeros(H, N, dtype=torch.bool, device=device)
    base_mask.scatter_(1, base, True)
    keep_mask.scatter_(1, ki, True)
    overlap = (base_mask & keep_mask).sum(dim=1)
    meta['n_swap'] = int((k - overlap).sum().item())
    meta['n_kept'] = int(H * k)
    meta['base_indices'] = base
    return ki, s, meta


def make_select_band_rerank(RETS):
    """kv_select hook: (cscr, ctok, cap) -> indices (H, C)."""

    def hook(cscr, ctok, cap):
        cap = int(cap)
        H, N = cscr.shape
        device = cscr.device
        if cap <= 0:
            return torch.zeros(H, 0, dtype=torch.long, device=device)
        if N <= cap:
            return torch.arange(N, device=device)[None].expand(H, -1)
        tr = RETS.get('tracker')
        if tr is None:
            raise RuntimeError("band_rerank kv_select needs RETS['tracker']")
        member = membership_from_ctok(tr, ctok)
        ki, s, meta = select_band_rerank(
            cscr, member, cap,
            head_frac=float(RETS.get('head_frac', DEFAULT_HEAD_FRAC)),
            band_lambda=float(RETS.get('band_lambda', DEFAULT_BAND_LAMBDA)),
        )
        st = RETS.setdefault('kv_stats', {})
        st['algo'] = st.get('algo', 'band_rerank')
        st['n_evict'] = st.get('n_evict', 0) + 1
        dh = meta['delta_h'].detach().float().cpu()
        st['sum_delta'] = float(st.get('sum_delta', 0.0) + float(dh.sum().item()))
        st['n_delta'] = int(st.get('n_delta', 0) + int(dh.numel()))
        st['mean_delta_h'] = (st['sum_delta'] / st['n_delta']) if st['n_delta'] else 0.0
        st['n_swap'] = int(st.get('n_swap', 0) + int(meta.get('n_swap', 0)))
        st['n_kept'] = int(st.get('n_kept', 0) + int(meta.get('n_kept', 0)))
        st['swap_frac'] = (st['n_swap'] / st['n_kept']) if st['n_kept'] else 0.0
        if 'gray' in meta:
            st['n_gray'] = int(st.get('n_gray', 0) + int(meta['gray'].sum().item()))
        return ki

    return hook


def _band_rerank_unit_tests(cases, check):
    """CPU checks for the adaptive band-rerank rule. No GPU, no checkpoint."""
    # Construct a 1-head pool where ranks and the gray band are obvious.
    # u descending: 10,9,8,7,6,  5,4,3,  2,1,0,-1
    # C=8, floor(0.8*C)=6, tau_head=5th? Wait 6-th largest = 5? 
    # values: idx 0..11
    # 0:10, 1:9, 2:8, 3:7, 4:6, 5:5, 6:4, 7:3, 8:2, 9:1, 10:0, 11:-1
    # C=8, tau_C = 8th largest = 3 (idx 7)
    # k_head=6, tau_head = 6th largest = 5 (idx 5)
    # delta = 0.85 * (5-3) = 1.70
    # gray: 3-1.70=1.30 <= u < 5  -> u in {4, 3, 2} -> idx 6,7,8
    # tail: u < 1.30 -> idx 9,10,11 (1, 0, -1)
    # protected: u >= 5 -> idx 0..5
    u = torch.tensor([[10., 9., 8., 7., 6., 5., 4., 3., 2., 1., 0., -1.]])
    C = 8
    k_head = 6
    # m=0 is bitwise identity
    z = torch.zeros(12)
    s0, meta0 = band_rerank_score(u, z, C, 0.8, 0.85)
    check('band_rerank m=0 returns the same tensor as u', s0 is u)
    ki0, s0b, m0b = select_band_rerank(u, z, C, 0.8, 0.85)
    check('band_rerank m=0 keeps paper top-C', set(ki0[0].tolist()) == set(u.topk(C, dim=1).indices[0].tolist()), ki0.tolist())
    sL, metaL = band_rerank_score(u, torch.ones(12), C, 0.8, 0.0)
    check('band_rerank band_lambda=0 returns the same tensor as u', sL is u)
    kiL, _, _ = select_band_rerank(u, torch.ones(12), C, 0.8, 0.0)
    check('band_rerank band_lambda=0 keeps paper top-C', set(kiL[0].tolist()) == set(range(8)))

    # Subject in the gray band at u=2 (idx 8) should be able to enter top-C,
    # swapping out the cutoff token at u=3 (idx 7) if that token has m=0.
    # s_8 = 2 + 1.70*1 = 3.70, which beats u=3 (idx 7). Protected stay.
    member = torch.zeros(12)
    member[8] = 1.0
    s, meta = band_rerank_score(u, member, C, 0.8, 0.85)
    check('band_rerank does not mutate u_j', torch.equal(u, torch.tensor([[10., 9., 8., 7., 6., 5., 4., 3., 2., 1., 0., -1.]])))
    check('band_rerank delta_h is lambda times (tau_head-tau_C)', abs(float(meta['delta_h'][0]) - 0.85 * (5.0 - 3.0)) < 1e-5, float(meta['delta_h'][0]))
    check('band_rerank protected scores stay equal to u_j', torch.equal(s[0, :6], u[0, :6]))
    check('band_rerank deep tail scores stay equal to u_j', torch.equal(s[0, 9:], u[0, 9:]))
    check('band_rerank gray subject is boosted', float(s[0, 8]) == float(2.0 + 0.85 * 2.0) or abs(float(s[0, 8]) - (2.0 + 0.85 * 2.0)) < 1e-5, float(s[0, 8]))
    check('band_rerank gray non-subject is unchanged', abs(float(s[0, 6]) - 4.0) < 1e-6 and abs(float(s[0, 7]) - 3.0) < 1e-6)

    ki, s2, meta2 = select_band_rerank(u, member, C, 0.8, 0.85)
    check('band_rerank preserves exact budget C', ki.shape == (1, C), tuple(ki.shape))
    kept = set(ki[0].tolist())
    prot = set(range(k_head))  # idx 0..5, the top 6 by u
    check('band_rerank preserves the top floor(0.8*C) tokens by u_j', prot.issubset(kept), kept)
    check('band_rerank deep tail never enters top-C', kept.isdisjoint({9, 10, 11}), kept)
    check('band_rerank swaps the gray subject into the store', 8 in kept, kept)
    check('band_rerank evicts a gray non-subject at the cutoff to make room', 7 not in kept, kept)
    check('over_base_max equivalent: kept width equals C', ki.shape[1] == C)

    # A deep-tail subject (idx 10, u=0) with m=1 still cannot reach tau_C:
    # s = 0 + 1.70 < 3. Must not enter.
    member_t = torch.zeros(12)
    member_t[10] = 1.0
    ki_t, _, _ = select_band_rerank(u, member_t, C, 0.8, 0.85)
    check('band_rerank deep-tail subject never enters top-C', 10 not in set(ki_t[0].tolist()), ki_t.tolist())
    check('band_rerank deep-tail-only membership leaves paper top-C unchanged', set(ki_t[0].tolist()) == set(range(8)))

    # Two heads: bonus on head 0 only, head 1 membership zero -> head 1 bitwise paper.
    u2 = u.repeat(2, 1)
    mem2 = torch.zeros(2, 12)
    mem2[0, 8] = 1.0
    ki2, s2h, _ = select_band_rerank(u2, mem2, C, 0.8, 0.85)
    check('band_rerank is per-head: zero-membership head matches paper top-C', set(ki2[1].tolist()) == set(range(8)), ki2[1].tolist())
    check('band_rerank is per-head: subject head still preserves the protected set', set(range(6)).issubset(set(ki2[0].tolist())))
    check('band_rerank two-head budget is C on every head', ki2.shape == (2, C))

    # N <= C: keep everyone
    u_small = torch.tensor([[3., 1., 2.]])
    ki_s, s_s, _ = select_band_rerank(u_small, torch.tensor([1., 1., 1.]), 8, 0.8, 0.85)
    check('band_rerank N<=C keeps all columns', set(ki_s[0].tolist()) == {0, 1, 2} and s_s is u_small)

    # cap 0
    ki_z, _, _ = select_band_rerank(u, torch.ones(12), 0, 0.8, 0.85)
    check('band_rerank cap 0 returns no indices', ki_z.shape == (1, 0))

    # hook with a stub tracker, lambda 0 -> paper indices
    class _T:
        def membership(self, pos):
            return torch.ones(pos.numel(), dtype=torch.float32)

    RETS_b = {'tracker': _T(), 'head_frac': 0.8, 'band_lambda': 0.0, 'kv_stats': {}}
    hook = make_select_band_rerank(RETS_b)
    ctok = torch.arange(12)[None]
    ki_h = hook(u, ctok, C)
    check('band_rerank hook with band_lambda=0 matches paper top-C', set(ki_h[0].tolist()) == set(range(8)), ki_h.tolist())
    check('band_rerank hook records evict stats', RETS_b['kv_stats'].get('n_evict') == 1, RETS_b['kv_stats'])
    # swap fraction must be 0 when lambda=0
    check('band_rerank hook lambda=0 has zero swap_frac', RETS_b['kv_stats'].get('swap_frac', 1) == 0.0, RETS_b['kv_stats'])

    RETS_b2 = {'tracker': _T(), 'head_frac': 0.8, 'band_lambda': 0.85, 'kv_stats': {}}
    # tracker returns 1 everywhere, including tail. Protected still preserved; tail still out.
    ki_all = make_select_band_rerank(RETS_b2)(u, ctok, C)
    kept_all = set(ki_all[0].tolist())
    check('band_rerank hook all-ones membership preserves protected head', set(range(6)).issubset(kept_all), kept_all)
    check('band_rerank hook all-ones membership keeps deep tail out', kept_all.isdisjoint({9, 10, 11}), kept_all)
    check('band_rerank hook all-ones membership preserves budget', len(kept_all) == C)



def _key_cosine_novelty_unit_tests(cases, check):
    """CPU checks for the online VCc-feature novelty tracker. No GPU, no weights."""
    tr = KeyCosineNoveltyTracker()
    h = w = 2
    d = 4
    def e(i):
        v = torch.zeros(d)
        v[i] = 1.0
        return v
    # one frame of all e0
    f0 = e(0).view(1, 1, d).expand(h, w, d).contiguous().reshape(h * w, d)
    pos0 = torch.arange(0, h * w)
    tr.observe(pos0, f0, (1, h, w))
    m0 = tr.membership(pos0)
    check('key_cosine first frame has m_j = 0 (no previous frame)', float(m0.sum()) == 0.0, m0.tolist())
    check('key_cosine first-frame values are in [0, 1]', bool((m0 >= 0).all() and (m0 <= 1).all()))

    # identical second frame: novelty ~ 0
    pos1 = torch.arange(100, 100 + h * w)
    tr.observe(pos1, f0.clone(), (1, h, w))
    m1 = tr.membership(pos1)
    check('key_cosine identical next frame has near-zero novelty', float(m1.max()) < 1e-5, m1.tolist())

    # orthogonal features: cos=0, 1-cos=1
    f2 = e(1).view(1, 1, d).expand(h, w, d).contiguous().reshape(h * w, d)
    pos2 = torch.arange(200, 200 + h * w)
    tr.observe(pos2, f2, (1, h, w))
    m2 = tr.membership(pos2)
    check('key_cosine orthogonal frame has m_j ~= 1', bool(torch.allclose(m2, torch.ones(h * w), atol=1e-5)), m2.tolist())
    check('key_cosine scores stay in [0, 1]', bool((m2 >= 0).all() and (m2 <= 1).all()))

    # a two-frame chunk in one observe: frame 0 vs prev (e1) -> 1; frame 1 vs frame 0 (same e0) -> 0
    # prev is currently e1 (f2). chunk frames: e0, e0
    f3 = torch.cat([f0, f0], 0)
    pos3 = torch.arange(300, 300 + 2 * h * w)
    tr.observe(pos3, f3, (2, h, w))
    m3a = tr.membership(pos3[:h * w])
    m3b = tr.membership(pos3[h * w:])
    check('key_cosine two-frame chunk: first frame vs previous chunk is scored', bool(torch.allclose(m3a, torch.ones(h * w), atol=1e-5)), m3a.tolist())
    check('key_cosine two-frame chunk: second frame uses only the first frame of this chunk', float(m3b.max()) < 1e-5, m3b.tolist())

    # unobserved positions stay 0
    check('key_cosine unobserved positions are 0', float(tr.membership(torch.tensor([9000, -1])).sum()) == 0.0)
    st = tr.stats()
    check('key_cosine stats report a non-constant signal', st['n_positive'] > 0 and st['max_m_raw'] > 0.5, st)
    check('key_cosine stats subject_mode tag', st['subject_mode'] == 'key_cosine_novelty')

    # empty observe
    tr2 = KeyCosineNoveltyTracker()
    tr2.observe(torch.zeros(0, dtype=torch.long), torch.zeros(0, d), (1, 1, 1))
    check('key_cosine empty observe leaves membership empty-safe', float(tr2.membership(torch.tensor([0])).sum()) == 0.0)

    try:
        KeyCosineNoveltyTracker().observe(torch.arange(3), torch.zeros(4, 2), (1, 2, 2))
        check('key_cosine observe rejects a position/feature mismatch', False)
    except ValueError:
        check('key_cosine observe rejects a position/feature mismatch', True)

    # make_observe wires VCc features (not dummy zeros) into the tracker
    ids = torch.cat([torch.tensor([1, 7]), torch.full((h * w,), 9), torch.tensor([8])])
    feat_a = f0.clone()
    feat_b = f2.clone()
    VCc = {0: feat_a, 1: feat_b}
    grid = torch.tensor([[1, h, w], [1, h, w]])
    tr3 = KeyCosineNoveltyTracker()
    obs = make_observe(ids, VCc, grid, vtok=9, tracker=tr3, spatial_merge=2)
    obs(0, 0, 2 + h * w)
    obs(1, 0, 2 + h * w)
    vis0 = torch.arange(2, 2 + h * w)
    vis1 = vis0  # same absolute positions reused in this tiny fake; second observe overwrites
    # In this constructed ids both chunks occupy the same absolute visual positions.
    # After chunk 1 (orthogonal to chunk 0's stored prev), those positions should be ~1.
    m_vis = tr3.membership(vis0)
    check('make_observe feeds VCc features to key_cosine and marks novelty', bool(torch.allclose(m_vis, torch.ones(h * w), atol=1e-5)), m_vis.tolist())
    check('make_observe does not rewrite the visual features', torch.equal(VCc[0], feat_a) and torch.equal(VCc[1], feat_b))

    # band_rerank invariants still hold with a soft novelty vector
    u = torch.tensor([[10., 9., 8., 7., 6., 5., 4., 3., 2., 1., 0., -1.]])
    C = 8
    nov = torch.zeros(12)
    nov[8] = 0.7
    ki, _, _ = select_band_rerank(u, nov, C, 0.8, 0.85)
    kept = set(ki[0].tolist())
    check('band_rerank + soft novelty preserves top floor(0.8*C) by u_j', set(range(6)).issubset(kept), kept)
    check('band_rerank + soft novelty keeps exact budget C', ki.shape == (1, C))
    check('band_rerank + soft novelty keeps deep tail out', kept.isdisjoint({9, 10, 11}), kept)



def _key_cosine_novelty_sparse_unit_tests(cases, check):
    """CPU checks for the sparse (top-25% excess) VCc novelty tracker. No GPU, no weights."""
    h = w = 4
    d = 4
    ncell = h * w

    def e(i):
        v = torch.zeros(d)
        v[i] = 1.0
        return v

    def grid_of(idx):
        return e(idx).view(1, 1, d).expand(h, w, d).contiguous().reshape(ncell, d)

    tr = KeyCosineNoveltySparseTracker()
    f0 = grid_of(0)
    pos0 = torch.arange(0, ncell)
    tr.observe(pos0, f0, (1, h, w))
    m0 = tr.membership(pos0)
    check('key_cosine_sparse first frame has m_j = 0 (no previous frame)', float(m0.abs().sum()) == 0.0, m0.tolist())
    check('key_cosine_sparse first-frame values are in [0, 1]', bool((m0 >= 0).all() and (m0 <= 1).all()))

    # identical next frame: raw ~ 0, excess is 0
    pos1 = torch.arange(100, 100 + ncell)
    tr.observe(pos1, f0.clone(), (1, h, w))
    m1 = tr.membership(pos1)
    check('key_cosine_sparse identical next frame has all-zero m_j', float(m1.abs().sum()) == 0.0, m1.tolist())

    # uniform orthogonal change: raw is constantly 1, p75 >= 1-1e-6 -> all zeros
    tr_c = KeyCosineNoveltySparseTracker()
    tr_c.observe(pos0, f0, (1, h, w))
    f_all1 = grid_of(1)
    pos_c = torch.arange(200, 200 + ncell)
    tr_c.observe(pos_c, f_all1, (1, h, w))
    mc = tr_c.membership(pos_c)
    check('key_cosine_sparse constant raw frame (all 1-cos=1) returns all zeros', float(mc.abs().sum()) == 0.0, mc.tolist())

    # Varied frame: 12 cells stay e0 (raw=0), 4 cells go to e1 (raw=1).
    # p75 of 12 zeros + 4 ones (linear quantile) is 0.25, so 12 cells stay
    # strictly 0 and the 4 novel cells map to 1.
    tr_v = KeyCosineNoveltySparseTracker()
    tr_v.observe(pos0, f0, (1, h, w))
    f_var = f0.clone()
    f_var[12:] = e(1)
    pos_v = torch.arange(300, 300 + ncell)
    tr_v.observe(pos_v, f_var, (1, h, w))
    mv = tr_v.membership(pos_v)
    n_zero = int((mv == 0.0).sum().item())
    n_pos = int((mv > 0.0).sum().item())
    check('key_cosine_sparse varied frame: ~75% of cells are strictly 0', n_zero == 12, {'n_zero': n_zero, 'm': mv.tolist()})
    check('key_cosine_sparse varied frame: top ~25% are in (0, 1]', n_pos == 4 and bool(((mv[12:] > 0) & (mv[12:] <= 1)).all()), mv[12:].tolist())
    check('key_cosine_sparse varied frame: max m_j <= 1', float(mv.max()) <= 1.0, float(mv.max()))
    check('key_cosine_sparse varied frame: routine cells stay exactly 0', float(mv[:12].abs().sum()) == 0.0, mv[:12].tolist())
    st = tr_v.stats()
    check('key_cosine_sparse stats subject_mode tag', st['subject_mode'] == 'key_cosine_novelty_sparse', st)
    # frac_positive is cumulative over all observed frames, including the all-zero first frame (16 + 16 cells, 4 positive -> 0.125).
    check('key_cosine_sparse frac_positive is far below the dense ~0.999 regime', st['frac_positive'] < 0.3 and st['n_positive'] == 4, st)
    check('key_cosine_sparse empty observe is safe', True)
    tr_e = KeyCosineNoveltySparseTracker()
    tr_e.observe(torch.zeros(0, dtype=torch.long), torch.zeros(0, d), (1, 1, 1))
    check('key_cosine_sparse empty observe leaves membership empty-safe', float(tr_e.membership(torch.tensor([0])).sum()) == 0.0)

    # band_rerank invariants at the Round-2 defaults head_frac=0.6, band_lambda=1.0
    u = torch.tensor([[15., 14., 13., 12., 11., 10., 9., 8., 7., 6., 5., 0., -5., -10.]])
    C = 10
    # k_head = floor(0.6*10)=6: protect indices 0..5.
    # tau_head=10, tau_C=6, delta_h=1.0*(10-6)=4; deep tail u < 6-4=2 -> indices 11,12,13.
    nov = torch.zeros(14)
    nov[10] = 0.9
    nov[11] = 1.0
    ki, _, _ = select_band_rerank(u, nov, C, 0.6, 1.0)
    kept = set(ki[0].tolist())
    check('band_rerank head_frac=0.6 preserves top floor(0.6*C) by u_j', set(range(6)).issubset(kept), kept)
    check('band_rerank head_frac=0.6 keeps exact budget C', ki.shape == (1, C), tuple(ki.shape))
    check('band_rerank head_frac=0.6 excludes deep tail', kept.isdisjoint({11, 12, 13}), kept)
    base = set(u.topk(C, dim=1).indices[0].tolist())
    ki_m0, _, _ = select_band_rerank(u, torch.zeros(14), C, 0.6, 1.0)
    check('band_rerank head_frac=0.6 with m=0 equals base top-C', set(ki_m0[0].tolist()) == base, set(ki_m0[0].tolist()))
    ki_l0, _, _ = select_band_rerank(u, nov, C, 0.6, 0.0)
    check('band_rerank head_frac=0.6 with band_lambda=0 equals base top-C', set(ki_l0[0].tolist()) == base, set(ki_l0[0].tolist()))




def _frame_diff_pixel_sparse_unit_tests(cases, check):
    """CPU checks for sparse patch-level L1 pixel novelty. No GPU, no weights."""
    # 8x8 RGB, 2x2 token grid -> 4x4 pixels per cell.
    H = W = 8
    h = w = 2
    ncell = h * w

    def solid(val):
        return np.full((H, W, 3), val, dtype=np.uint8)

    def with_cell(base, cy, cx, val):
        img = base.copy()
        y0, y1 = cy * 4, (cy + 1) * 4
        x0, x1 = cx * 4, (cx + 1) * 4
        img[y0:y1, x0:x1] = val
        return img

    # helper itself: 255 vs 0 in one cell -> raw 1, others 0
    raw = patch_l1_pixel(with_cell(solid(0), 1, 1, 255), solid(0), h, w)
    check('patch_l1_pixel scales mean abs / 255 into [0, 1]', float(raw[3]) == 1.0 and float(raw[:3].sum()) == 0.0, raw.tolist())
    z = patch_l1_pixel(solid(0), solid(0), h, w)
    check('patch_l1_pixel identical frames are 0', float(z.abs().sum()) == 0.0)

    tr = FrameDiffPixelSparseTracker()
    pos0 = torch.arange(0, ncell)
    # first frame: no previous -> 0
    dummy = torch.zeros(ncell, 4)
    tr.observe(pos0, dummy, (1, h, w), frames=solid(0)[None])
    m0 = tr.membership(pos0)
    check('frame_diff_sparse first frame has m_j = 0', float(m0.abs().sum()) == 0.0, m0.tolist())

    # identical next frame
    pos1 = torch.arange(100, 100 + ncell)
    tr.observe(pos1, dummy, (1, h, w), frames=solid(0)[None])
    m1 = tr.membership(pos1)
    check('frame_diff_sparse identical next frame has all-zero m_j', float(m1.abs().sum()) == 0.0, m1.tolist())

    # constant full-frame change 0->255: raw is all 1, p75>=1 -> all zeros
    tr_c = FrameDiffPixelSparseTracker()
    tr_c.observe(pos0, dummy, (1, h, w), frames=solid(0)[None])
    pos_c = torch.arange(200, 200 + ncell)
    tr_c.observe(pos_c, dummy, (1, h, w), frames=solid(255)[None])
    mc = tr_c.membership(pos_c)
    check('frame_diff_sparse constant raw (all cells 1) returns all zeros', float(mc.abs().sum()) == 0.0, mc.tolist())

    # varied: only bottom-right cell goes 0->255. 3 zeros + 1 one -> 75% zero, 25% positive.
    tr_v = FrameDiffPixelSparseTracker()
    tr_v.observe(pos0, dummy, (1, h, w), frames=solid(0)[None])
    pos_v = torch.arange(300, 300 + ncell)
    tr_v.observe(pos_v, dummy, (1, h, w), frames=with_cell(solid(0), 1, 1, 255)[None])
    mv = tr_v.membership(pos_v)
    n_zero = int((mv == 0.0).sum().item())
    n_pos = int((mv > 0.0).sum().item())
    check('frame_diff_sparse varied frame: ~75% of cells are strictly 0', n_zero == 3, {'n_zero': n_zero, 'm': mv.tolist()})
    check('frame_diff_sparse varied frame: top ~25% are in (0, 1]', n_pos == 1 and bool((mv[3] > 0) and (mv[3] <= 1)), mv.tolist())
    check('frame_diff_sparse max m_j <= 1', float(mv.max()) <= 1.0)
    st = tr_v.stats()
    check('frame_diff_sparse stats subject_mode tag', st['subject_mode'] == 'frame_diff_pixel_sparse', st)
    check('frame_diff_sparse frac_positive is far below the dense ~0.999 regime', st['frac_positive'] < 0.3 and st['n_positive'] == 1, st)
    try:
        FrameDiffPixelSparseTracker().observe(pos0, dummy, (1, h, w), frames=None)
        check('frame_diff_sparse observe without frames raises', False)
    except RuntimeError:
        check('frame_diff_sparse observe without frames raises', True)


class _FakeSubjTracker:
    """Test double: membership is a stored soft mask written in observe, no weights."""

    def __init__(self, mask_builder):
        self.mask_builder = mask_builder
        self.score = None
        self.n_obs = 0

    def main_ids(self):
        return {0}

    def observe(self, positions, feat, thw, frames=None):
        positions = positions.detach().cpu().long().view(-1)
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        m = self.mask_builder(t, h, w, frames)
        if self.score is None or self.score.shape[0] <= int(positions.max()):
            g = torch.zeros(int(positions.max()) + 1, dtype=torch.float32)
            if self.score is not None:
                g[: self.score.shape[0]] = self.score
            self.score = g
        self.score[positions] = m
        self.n_obs += 1

    def membership(self, positions):
        pos = positions.detach().cpu().long().view(-1)
        out = torch.zeros(pos.numel(), dtype=torch.float32)
        if self.score is None or pos.numel() == 0:
            return out
        ok = (pos >= 0) & (pos < self.score.shape[0])
        out[ok] = self.score[pos[ok]]
        return out

    def stats(self):
        return dict(yolo_forwards=self.n_obs)


def _subject_x_keycos_sparse_unit_tests(cases, check):
    """CPU checks for m_j = m_nov * (0.5 + 0.5*m_subj). Fake subject mask, no YOLO weights."""
    h = w = 4
    d = 4
    ncell = h * w

    def e(i):
        v = torch.zeros(d)
        v[i] = 1.0
        return v

    def grid_of(idx):
        return e(idx).view(1, 1, d).expand(h, w, d).contiguous().reshape(ncell, d)

    dummy_frames = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    # subject mask: last 8 cells are subject (bottom two rows)
    def mask_bottom(_, hh, ww, frames):
        m = torch.zeros(hh * ww)
        m[8:] = 1.0
        return m

    tr = SubjectXKeycosSparseTracker(yolo_tracker=_FakeSubjTracker(mask_bottom))
    f0 = grid_of(0)
    pos0 = torch.arange(0, ncell)
    tr.observe(pos0, f0, (1, h, w), frames=dummy_frames)
    m0 = tr.membership(pos0)
    check('subject_x first frame is 0 even on subject cells', float(m0.abs().sum()) == 0.0, m0.tolist())

    # identical features: m_nov=0, combined 0
    pos1 = torch.arange(100, 100 + ncell)
    tr.observe(pos1, f0.clone(), (1, h, w), frames=dummy_frames)
    m1 = tr.membership(pos1)
    check('subject_x identical frame is 0 even on subject cells', float(m1.abs().sum()) == 0.0, m1.tolist())

    # Varied: 12 cells stay e0 (raw_nov=0), 4 cells (indices 12-15, all subject) go to e1 (raw=1).
    # m_nov is 0 on 12 cells and 1 on 4 subject cells -> combined = 1.0 * 1.0 on those 4.
    tr_v = SubjectXKeycosSparseTracker(yolo_tracker=_FakeSubjTracker(mask_bottom))
    tr_v.observe(pos0, f0, (1, h, w), frames=dummy_frames)
    f_var = f0.clone(); f_var[12:] = e(1)
    pos_v = torch.arange(300, 300 + ncell)
    tr_v.observe(pos_v, f_var, (1, h, w), frames=dummy_frames)
    mv = tr_v.membership(pos_v)
    check('subject_x changing subject cells get full bonus m=m_nov', bool(torch.allclose(mv[12:], torch.ones(4), atol=1e-5)), mv[12:].tolist())
    check('subject_x routine cells stay 0', float(mv[:12].abs().sum()) == 0.0, mv[:12].tolist())

    # same novelty pattern but subject only on the first 8 cells (the 4 novel cells are non-subject)
    def mask_top(_, hh, ww, frames):
        m = torch.zeros(hh * ww)
        m[:8] = 1.0
        return m
    tr_n = SubjectXKeycosSparseTracker(yolo_tracker=_FakeSubjTracker(mask_top))
    tr_n.observe(pos0, f0, (1, h, w), frames=dummy_frames)
    tr_n.observe(pos_v, f_var, (1, h, w), frames=dummy_frames)
    mn = tr_n.membership(pos_v)
    check('subject_x changing non-subject cells get half bonus', bool(torch.allclose(mn[12:], torch.full((4,), 0.5), atol=1e-5)), mn[12:].tolist())
    check('subject_x static subject cells stay 0 (no novelty, no bonus)', float(mn[:12].abs().sum()) == 0.0, mn[:12].tolist())
    st = tr_n.stats()
    check('subject_x stats subject_mode tag', st['subject_mode'] == 'subject_x_keycos_sparse', st)
    check('subject_x frac_positive follows sparse novelty, not the dense subject mask', st['frac_positive'] < 0.3 and st['n_positive'] == 4, st)
    try:
        SubjectXKeycosSparseTracker(yolo_tracker=_FakeSubjTracker(mask_bottom)).observe(pos0, f0, (1, h, w), frames=None)
        check('subject_x observe without frames raises', False)
    except RuntimeError:
        check('subject_x observe without frames raises', True)



def _basis(d, i):
    e = torch.zeros(d)
    e[i] = 1.0
    return e


def _scene(h, w, blocks, d, noise, gen, t=1):
    """blocks: list of (y0, y1, x0, x1, basis index). Background is basis 0. Returns (t*h*w, d)."""
    frame = _basis(d, 0).view(1, 1, d).expand(h, w, d).contiguous()
    for y0, y1, x0, x1, bi in blocks:
        frame[y0:y1, x0:x1] = _basis(d, bi)
    frames = []
    for _ in range(t):
        frames.append(frame + noise * torch.randn(h, w, d, generator=gen))
    return torch.stack(frames, 0).reshape(t * h * w, d)


def _stream100_source():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'm100lib.py')
    text = open(path).read()
    start = text.index('def stream100(')
    end = text.index('\nclass Proj100')
    return text[start:end]


def _fake_stream_check(cases, check):
    """Run the real stream100 loop, patched, on a tiny CPU cache. No model and no dataset.

    Mode ``score``, and mode ``subject`` with alpha 0 (observe still runs), must match the unpatched
    loop bitwise. A large subject bonus must change which entries are kept, under the same budget.
    """
    import math
    src = _stream100_source()
    P, L, nC = 4, 8, 6
    NKV, D, DHEAD = 2, 4, 4
    total = P + L * nC
    spans = [(P + i * L, P + (i + 1) * L) for i in range(nC)]

    class _Layer:
        def __init__(self, seq):
            self.keys = torch.zeros(1, NKV, seq, D)
            self.values = torch.zeros(1, NKV, seq, D)

    class _Cache:
        def __init__(self, seq):
            self.layers = [_Layer(seq), _Layer(seq)]

    def fwd(S, a, b, cache, ks=()):
        add = b - a
        if cache is None:
            cache = _Cache(add)
            for lay in cache.layers:
                lay.keys = torch.randn(1, NKV, add, D)
                lay.values = torch.randn(1, NKV, add, D)
            return cache
        for lay in cache.layers:
            lay.keys = torch.cat([lay.keys, torch.randn(1, NKV, add, D)], 2)
            lay.values = torch.cat([lay.values, torch.randn(1, NKV, add, D)], 2)
        return cache

    def queries(H, li, pos, n=128):
        return torch.zeros(1, NKV, min(n, pos.shape[-1]), DHEAD)

    def att_(qv, K):
        n = K.shape[2]
        return torch.full((qv.shape[1], qv.shape[2], n), 1.0 / n)

    def build_S():
        return dict(spans=spans, P=P, pos=torch.zeros(3, 1, total), VC={})

    VCc = {k: torch.zeros(L, D) for k in range(nC)}
    nsched = [14] * nC
    nsec = [0] * nC
    base_ns = dict(torch=torch, math=math, fwd=fwd, queries=queries, att_=att_, FULL=[0, 1], NL=2, DEV='cpu', WN=10, CAP={'on': False, 'H': {}}, NKVH={'n': None})

    def run(fn, ns, seed=0, facl=(2, 0)):
        torch.manual_seed(seed)
        return fn(build_S(), seed, VCc, nsched, nsec, facl=list(facl))

    ns0 = dict(base_ns)
    exec(src, ns0)
    ref, lay_ref, st_ref = run(ns0['stream100'], ns0)
    check('fake stream budget holds', st_ref['over_base_max'] <= 0, st_ref['over_base_max'])
    check('fake stream keeps a partial store', 0 < lay_ref[0]['old'] < nC * L, lay_ref[0]['old'])

    patched = patch_stream_source(src)
    ns1 = dict(base_ns)
    ns1['RETS'] = RETS
    ns1['RETSC'] = RETSC
    exec(patched, ns1)
    saved = dict(RETS)
    try:
        RETS.clear()
        RETS.update(mode='score', alpha=DEFAULT_ALPHA, tracker=None, observe=None, _lv=None, _m=None)
        c_score, lay_score, st_score = run(ns1['stream157'], ns1)
        check('mode score matches stream100 keys', all(torch.equal(c_score.layers[i].keys, ref.layers[i].keys) and torch.equal(c_score.layers[i].values, ref.layers[i].values) for i in (0, 1)))
        check('mode score matches stream100 store size', [d['old'] for d in lay_score] == [d['old'] for d in lay_ref])

        tr = SubjectTracker()
        tr.protos.append(dict(id=1, vec=torch.ones(D), hits=tr.min_hits, support=4, last=0))
        tr.next_id = 2

        def observe(k, a, b):
            pos = torch.arange(a, b)
            tr._ensure(b)
            ids = torch.full((b - a,), -1, dtype=torch.int64)
            ids[(pos % 2) == 0] = 1
            tr.assign[pos] = ids

        RETS.update(mode='subject', alpha=0.0, tracker=tr, observe=observe, _lv=None, _m=None)
        c0, lay0, st0 = run(ns1['stream157'], ns1)
        check('subject alpha 0 matches stream100 keys', all(torch.equal(c0.layers[i].keys, ref.layers[i].keys) and torch.equal(c0.layers[i].values, ref.layers[i].values) for i in (0, 1)))
        check('subject alpha 0 budget', st0['over_base_max'] <= 0 and [d['old'] for d in lay0] == [d['old'] for d in lay_ref])
        check('observe ran during alpha 0', tr.assign is not None and int((tr.assign == 1).sum()) > 0)

        RETS.update(mode='subject', alpha=1000.0, tracker=tr, observe=observe, _lv=None, _m=None)
        c1, lay1, st1 = run(ns1['stream157'], ns1)
        check('subject bonus keeps the same store size', [d['old'] for d in lay1] == [d['old'] for d in lay_ref])
        check('subject bonus stays inside the budget', st1['over_base_max'] <= 0)
        check('subject bonus changes which entries are kept', not torch.equal(c1.layers[0].keys, ref.layers[0].keys))
        check('subject bonus keeps finite keys', bool(torch.isfinite(c1.layers[0].keys).all()))

        sizes = []
        for mode in ('score', 'rand', 'recent', 'subject'):
            RETS.update(mode=mode, alpha=DEFAULT_ALPHA, tracker=tr, observe=observe if mode == 'subject' else None, _lv=None, _m=None)
            _, lay_m, st_m = run(ns1['stream157'], ns1, seed=1)
            check(f'{mode} budget', st_m['over_base_max'] <= 0)
            sizes.append([d['old'] for d in lay_m])
        check('same budget across score, rand, recent, subject', all(s == sizes[0] for s in sizes), sizes)
    finally:
        RETS.clear()
        RETS.update(saved)


def self_check():
    """Case checks that do not need a GPU, a checkpoint, or a dataset. Raises on the first failure."""
    cases = []

    def check(name, cond, detail=None):
        if not cond:
            raise AssertionError(name if detail is None else f'{name}: {detail}')
        cases.append(name)

    check('merged grid prefers spatial merge', merged_thw((1, 16, 16), 64, 2) == (1, 8, 8))
    check('merged grid keeps raw grid when that is the token count', merged_thw((2, 4, 4), 32, 2) == (2, 4, 4))
    check('merged grid two frames', merged_thw((2, 8, 8), 32, 2) == (2, 4, 4))
    try:
        merged_thw((1, 3, 5), 7, 2)
        check('merged grid rejects a bad count', False)
    except ValueError:
        check('merged grid rejects a bad count', True)
    check('paper mode is the default', RETS['mode'] == 'score' and RETS['observe'] is None)
    here = os.path.dirname(os.path.abspath(__file__))
    m157 = open(os.path.join(here, 'm157.py')).read()
    for needle in ("('base', 'score')", "('Brand', 'rand')", "('Brec', 'recent')", "('Bsub', 'subject')", 'nsec = [0] * nC', 'patch_stream_source', 'score_eq_stream100', 'subject_alpha0_eq_stream100', 'same_store_size'):
        check(f'm157 keeps {needle}', needle in m157)
    check('m157 does not turn segments on', 'nsec = [1]' not in m157 and 'load_proj' not in m157)
    src = _stream100_source()
    check('stream100 still exposes the two patch anchors', "S['VC'].pop(k, None); L = b - a" in src and 'cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)' in src)
    patched = patch_stream_source(src)
    check('patch keeps a single observe hook and routes the leaving score through RETSC', patched.count("RETS.get('observe')") == 1 and patched.count('RETSC(') == 1)
    check('patch no longer writes the raw later-use row straight into cscr', 'ruse[j][:, :nf]], 1)' not in patched)

    g = torch.Generator().manual_seed(0)
    H = W = D = 8
    bg = _scene(H, W, [], D, 0.02, g, t=4)
    tr = SubjectTracker()
    for c in range(4):
        tr.observe(torch.arange(c * 100, c * 100 + H * W), bg[c * H * W:(c + 1) * H * W], (1, H, W))
    check('uniform frames create no main subject', tr.stats()['n_main'] == 0 and tr.stats()['n_member'] == 0, tr.stats())

    def block_positions(c, y0, y1, x0, x1, base=1000):
        pos = []
        for y in range(y0, y1):
            for x in range(x0, x1):
                pos.append(base + c * 100 + y * W + x)
        return pos

    tr = SubjectTracker()
    mem_after = []
    for c in range(4):
        feat = _scene(H, W, [(2, 5, 2, 5, 1)], D, 0.02, g)
        pos = torch.arange(1000 + c * 100, 1000 + c * 100 + H * W)
        tr.observe(pos, feat, (1, H, W))
        mem_after.append(int(tr.membership(torch.tensor(block_positions(c, 2, 5, 2, 5))).sum()))
    check('a subject is not main on its first sighting', mem_after[0] == 0, mem_after)
    check('a persistent 3x3 subject is kept after the second sighting', mem_after[1:] == [9, 9, 9], mem_after)
    bg_pos = [1000 + 3 * 100 + y * W + x for y in range(H) for x in range(W) if not (2 <= y < 5 and 2 <= x < 5)]
    check('background tokens of that chunk get no bonus', int(tr.membership(torch.tensor(bg_pos)).sum()) == 0)
    check('unobserved positions get no bonus', float(tr.membership(torch.tensor([3, 9000])).sum()) == 0.0)

    tr = SubjectTracker()
    for c in range(4):
        blocks = [(1, 4, 1, 4, 1)] + ([(1, 4, 5, 8, 2)] if c == 0 else [])
        tr.observe(torch.arange(c * 200, c * 200 + H * W), _scene(H, W, blocks, D, 0.02, g), (1, H, W))
    check('a one-off distractor never becomes main', int(tr.membership(torch.tensor([y * W + x + 5 for y in range(1, 4) for x in range(0, 3)])).sum()) == 0)
    check('the persistent subject still does', int(tr.membership(torch.tensor([y * W + x for y in range(1, 4) for x in range(1, 4)])).sum()) == 9)

    tr = SubjectTracker()
    for c in range(2):
        feat = _scene(H, W, [(0, 3, 0, 3, 1), (5, 8, 5, 8, 2)], D, 0.02, g)
        tr.observe(torch.arange(c * 300, c * 300 + H * W), feat, (1, H, W))
    check('two persistent subjects both stay main', tr.stats()['n_main'] == 2, tr.stats())
    ids = tr.assign[300:300 + H * W].unique().tolist()
    check('two subjects in one chunk do not share a track', len([i for i in ids if i >= 0]) == 2, ids)

    tr = SubjectTracker()
    for c, present in enumerate((True, False, True)):
        feat = _scene(H, W, [(2, 5, 2, 5, 1)] if present else [], D, 0.0, g)
        tr.observe(torch.arange(c * 400, c * 400 + H * W), feat, (1, H, W))
    back = [2 * 400 + y * W + x for y in range(2, 5) for x in range(2, 5)]
    gap = [1 * 400 + y * W + x for y in range(2, 5) for x in range(2, 5)]
    check('a subject that reappears after a gap keeps one track', tr.stats()['n_main'] == 1 and tr.stats()['n_proto'] == 1, tr.stats())
    check('the sightings are marked and the gap is not', int(tr.membership(torch.tensor(back)).sum()) == 9 and int(tr.membership(torch.tensor(gap)).sum()) == 0)

    # t = 2: the subject is invisible in the time average of appearance only if we failed to mix motion.
    # Frame content is built per-token below: background e0, and the second frame's 3x3 switches to e1.
    tr = SubjectTracker()
    for c in range(2):
        f0 = _basis(D, 0).view(1, 1, D).expand(H, W, D).contiguous()
        f1 = f0.clone()
        f1[2:5, 2:5] = _basis(D, 1)
        feat = torch.stack([f0, f1], 0).reshape(2 * H * W, D)
        tr.observe(torch.arange(c * 500, c * 500 + 2 * H * W), feat, (2, H, W))
    sub = [y * W + x for y in range(2, 5) for x in range(2, 5)]
    mem = tr.membership(torch.tensor([500 + i for i in sub] + [500 + H * W + i for i in sub]))
    check('both frames of a moving subject are marked', int(mem.sum()) == 18, int(mem.sum()))
    check('static background cells are not', int(tr.membership(torch.tensor([500 + y * W + x for y in range(H) for x in range(W) if (y, x) not in {(a, b) for a in range(2, 5) for b in range(2, 5)}])).sum()) == 0)

    tr = SubjectTracker(max_subjects=4)
    boxes = [(0, 4, 0, 4, 1), (0, 3, 6, 9, 2), (0, 3, 12, 15, 3), (6, 8, 0, 3, 4), (6, 8, 6, 8, 5)]
    HH = WW = 16
    for c in range(2):
        tr.observe(torch.arange(c * 1000, c * 1000 + HH * WW), _scene(HH, WW, boxes, 8, 0.0, g), (1, HH, WW))
    small = [1000 + y * WW + x for y in range(6, 8) for x in range(6, 8)]
    big = [1000 + y * WW + x for y in range(0, 4) for x in range(0, 4)]
    check('the smallest of five persistent subjects is past max_subjects', int(tr.membership(torch.tensor(small)).sum()) == 0, tr.stats())
    check('a larger persistent subject is kept', int(tr.membership(torch.tensor(big)).sum()) == 16)

    tr = SubjectTracker(max_proto=3)
    for c in range(10):
        blocks = [(0, 3, 0, 3, 1), (0, 3, 4, 7, 2 + c)]
        tr.observe(torch.arange(c * 200, c * 200 + H * W), _scene(H, W, blocks, 16, 0.0, g), (1, H, W))
    check('the bank stays capped', tr.stats()['n_proto'] <= 3, tr.stats())
    check('the persistent subject survives a flood of one-off blobs', int(tr.membership(torch.tensor([9 * 200 + y * W + x for y in range(0, 3) for x in range(0, 3)])).sum()) == 9, tr.stats())

    try:
        SubjectTracker().observe(torch.arange(3), torch.zeros(4, 2), (1, 2, 2))
        check('observe rejects a position/feature mismatch', False)
    except ValueError:
        check('observe rejects a position/feature mismatch', True)

    ids = torch.cat([torch.tensor([1, 7]), torch.full((H * W,), 9), torch.tensor([8])])
    feat = _scene(H, W, [(2, 5, 2, 5, 1)], D, 0.0, g)
    VCc = {0: feat.clone(), 1: feat.clone()}
    grid = torch.tensor([[1, H, W], [1, H, W]])
    tr = SubjectTracker()
    obs = make_observe(ids, VCc, grid, vtok=9, tracker=tr, spatial_merge=2)
    obs(0, 0, 2 + H * W)
    obs(1, 0, 2 + H * W)
    vis = torch.arange(2, 2 + H * W)
    check('make_observe ignores non-visual tokens and marks the subject', int(tr.membership(vis).sum()) == 9 and int(tr.membership(torch.tensor([0, 1, 2 + H * W])).sum()) == 0)
    saved_feat = VCc[0].clone()
    check('make_observe does not rewrite the visual features', torch.equal(VCc[0], saved_feat))

    u = torch.tensor([[10.0, 3.0, 2.9, 0.0], [0.0, 0.0, 0.0, 0.0]])
    member = torch.tensor([0.0, 0.0, 1.0, 1.0])
    u_before = u.clone()
    same = stack_subject_bonus(u, torch.zeros(4), 0.5)
    check('all-zero membership returns the same tensor', same is u)
    check('alpha 0 returns the same tensor', stack_subject_bonus(u, member, 0.0) is u)
    check('mode score returns the same tensor', RETSC(u, torch.arange(4), 2) is u)
    s = stack_subject_bonus(u, member, 0.5)
    mu = 15.9 / 4.0
    bonus = 0.5 * mu
    expect = torch.tensor([[10.0, 3.0, 2.9 + bonus, 0.0 + bonus], [0.0, 0.0, 0.0, 0.0]])
    check('bonus equals alpha times the per-head mean of max(u, 0)', torch.allclose(s, expect), s.tolist())
    check('non-subject entries stay bitwise equal to u_j', torch.equal(s[:, :2], u[:, :2]) and torch.equal(s[1], u[1]))
    check('subject entries with a positive scale increase', bool((s[0, 2:] > u[0, 2:]).all()))
    check('stacking does not mutate u_j', torch.equal(u, u_before))
    neg = torch.tensor([[-4.0, 5.0]])
    sn = stack_subject_bonus(neg, torch.tensor([1.0, 0.0]), 0.5)
    check('a negative later-use score still receives a non-negative bonus', float(sn[0, 0]) > float(neg[0, 0]) and torch.equal(sn[:, 1:], neg[:, 1:]))
    soft = stack_subject_bonus(torch.tensor([[4.0, 4.0]]), torch.tensor([0.5, 0.0]), 1.0)
    check('a soft membership scales the bonus', abs(float(soft[0, 0]) - 6.0) < 1e-5 and float(soft[0, 1]) == 4.0)
    empty = torch.zeros(2, 0)
    check('an empty leaving batch is unchanged', stack_subject_bonus(empty, torch.zeros(0), 0.5) is empty)

    idx_b, _ = retain_indices(u[:1], member, cap=2, alpha=0.5)
    idx_u, _ = retain_indices(u[:1], member, cap=2, alpha=0.0)
    check('same budget keeps exactly cap entries', idx_b.shape == (1, 2) and idx_u.shape == (1, 2))
    check('without the bonus the top two are the highest u_j', set(idx_u[0].tolist()) == {0, 1}, idx_u.tolist())
    check('the bonus swaps in the near-tie subject and leaves the zero-use subject out', set(idx_b[0].tolist()) == {0, 2}, idx_b.tolist())
    saved = dict(RETS)
    try:
        RETS['mode'] = 'nope'
        try:
            RETSC(u, torch.arange(4), 2)
            check('unknown retention mode raises', False)
        except ValueError:
            check('unknown retention mode raises', True)
        RETS['mode'] = 'recent'
        rec = RETSC(u, torch.tensor([4, 5, 6, 7]), 2)
        check('recent score is the token position on every head', torch.equal(rec, torch.tensor([[4.0, 5.0, 6.0, 7.0], [4.0, 5.0, 6.0, 7.0]])))
        RETS['mode'] = 'subject'
        RETS['alpha'] = 0.5
        RETS['tracker'] = None
        RETS['_lv'] = None
        try:
            RETSC(u, torch.arange(4), 2)
            check('subject mode without a tracker raises', False)
        except RuntimeError:
            check('subject mode without a tracker raises', True)
    finally:
        RETS.clear()
        RETS.update(saved)

    _band_rerank_unit_tests(cases, check)
    _key_cosine_novelty_unit_tests(cases, check)
    _key_cosine_novelty_sparse_unit_tests(cases, check)
    _frame_diff_pixel_sparse_unit_tests(cases, check)
    _subject_x_keycos_sparse_unit_tests(cases, check)
    _fake_stream_check(cases, check)
    from yolo_subject import self_check_yolo, self_check_yolo_ocr
    self_check_yolo(check)
    self_check_yolo_ocr(check)
    measured = dict(
        cases=len(cases),
        bonus_example=dict(u=[10.0, 3.0, 2.9, 0.0], member=[0, 0, 1, 1], alpha=0.5, mu=mu, scores=s[0].tolist(),
                           kept_with_bonus=idx_b[0].tolist(), kept_without_bonus=idx_u[0].tolist(), cap=2),
        lvbench='not_run',
    )
    return cases, measured


if __name__ == '__main__':
    import json
    names, measured = self_check()
    print(json.dumps(dict(pass_=True, n=len(names), measured=measured), indent=2))
