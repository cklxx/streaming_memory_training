"""ovo-157: same-budget subject bonus on top of Later-Use, full LVBench (103 videos, 1,549 q).

Four streams, one placement (m150 base / B1: m100lib.FACL, 8K per layer on average), no segment
section (nsec = 0). Only the retention score of entries leaving the recent window changes:

  base  = Later-Use (store), the paper score. Mode 'score': frozen later-use sum u_j, unchanged.
  Brand = Random. Mode 'rand': one uniform number per KV head when the entry leaves the window.
  Brec  = Recent. Mode 'recent': the token position (keeps the newest entries).
  Bsub  = Later-Use + subject bonus. Mode 'subject':

            s_j = u_j + alpha * mu_h * m_j

          m_j is 1 for a visual token of a main subject and 0 otherwise. mu_h is the mean of
          max(u, 0) on KV head h over the tokens leaving this step. alpha defaults to 0.5
          (--alpha). alpha 0 makes Bsub identical to base. Subjects are persistent compact
          regions of the chunk's own visual tokens (subject_score.SubjectTracker). The bonus
          is stacked on u_j; it does not replace it. Segment tokens are not used.

          --subject-mode yolo uses YOLO26m-seg masks. --subject-mode yolo_ocr unions
          those masks with RapidOCR text-detection boxes (subtitles / PPT / nameplates):
          m_j = max(m_yolo, m_ocr).
          --subject-mode key_cosine_novelty sets m_j to the online visual-feature
          novelty  clamp(1 - cos(feat_t, feat_{t-1}), 0, 1)  at the same spatial
          cell of VCc (previous frame only; first frame is 0). No YOLO/OCR.
          --subject-mode key_cosine_novelty_sparse starts from that same raw score,
          then keeps only the excess over the per-frame 75th percentile:
          m_j = clamp((raw_j - p75) / max(1e-6, 1-p75), 0, 1)  (all zeros if raw
          is constant or p75 >= 1-1e-6). Routine cells get 0; the top ~25%
          novel cells get m_j in (0, 1]. No YOLO/OCR; previous frame only.
          --subject-mode frame_diff_pixel_sparse is the same sparse excess, but raw
          is the patch-level mean L1 pixel difference vs the previous frame
          (mean abs / 255, in [0, 1]; first frame 0). No YOLO/OCR.
          --subject-mode subject_x_keycos_sparse multiplies sparse key-cosine
          novelty by a subject gate: m_j = m_nov * (0.5 + 0.5 * m_subj), where
          m_subj is the YOLO+OCR mask. Only the top-25% changing cells get a
          bonus; changing subject/OCR cells get 2x a changing background cell.

          --reuse-baselines DIR runs only Bsub and copies base/Brand/Brec logits and
          store sizes from a finished jsonl directory (same budget check still runs).

          --kv-algo {kv_merge,vnorm,ada_budget,temporal_cov} replaces Bsub with a
          domain-agnostic KV retention method (see kv_algo.py). The paper later-use
          score u_j is kept; only eviction / scoring / per-layer caps change. Total
          KV budget is exactly the same as base. base / Brand / Brec are not modified
          (hooks are off for those streams, and --reuse-baselines skips them).
          --kv-smoke-all with --smoke N runs base plus all four methods in one process.

          --score-mode band_rerank keeps the same subject masks (unsupervised / yolo
          / yolo_ocr) but replaces the alpha*mu bonus with the per-head adaptive
          band rule at eviction: protect the top floor(head_frac*C) by u_j, boost
          subject tokens only in the gray band by delta_h = max(0, band_lambda *
          (tau_head - tau_C)), and keep exact budget C. band_lambda 0 or m=0 is
          bitwise identical to base. Cannot be combined with --kv-algo. --alpha is
          ignored for the Bsub stream (RETSC stays the paper u_j).

stream157 is m100lib.stream100 with two hooks (subject_score.patch_stream_source): an optional
per-chunk observe, and RETSC for the leaving-token score. Mode 'score' returns u_j and does not
observe, so base is the paper store. When --kv-algo is set, kv_algo.patch_stream_kv adds
optional eviction hooks on top; they are enabled only for the Bsub (or named kv) stream.

Smoke (--smoke N): shortest video, N questions. On the first video of the process:
  stream157(mode=score) == stream100 bitwise (keys and values, every full-attention layer)
  stream157(mode=subject, alpha=0, observe on) == stream100 bitwise
  base / Brand / Brec / Bsub keep the same number of stored entries per layer (same budget).
  For ada_budget the per-layer sizes may differ; the total across store layers is identical.

    export SMT_ROOT=$PWD MEMC_MODEL=$PWD/models/Qwen3.5-2B
    export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    cd experiments/ovo_bench
    python subject_score.py          # CPU case checks, no checkpoint and no dataset
    python kv_algo.py                # CPU case checks for the four kv methods
    python m157.py --smoke 3         # shortest video, 3 questions, bitwise self-checks
    python m157.py --smoke 1 --kv-smoke-all
    python m157.py --part 0 --nparts 1
    python m157.py --part 0 --nparts 6 --kv-algo kv_merge --reuse-baselines results/r157_yolo_a01/lvb --outdir results/r157_kv_merge/lvb
    python m157.py --part 0 --nparts 2 --score-mode band_rerank --subject-mode yolo_ocr --reuse-baselines results/r157_yolo_a01/lvb --outdir results/r157_band_rerank_yolo_ocr/lvb
    python m157.py --part 0 --nparts 1 --score-mode band_rerank --subject-mode key_cosine_novelty --reuse-baselines results/r157_yolo_a01/lvb --outdir results/r157_band_rerank_keycos/lvb
    python m157.py --part 0 --nparts 1 --score-mode band_rerank --subject-mode key_cosine_novelty_sparse --head-frac 0.6 --band-lambda 1.0 --reuse-baselines results/r157_yolo_a01/lvb --outdir results/r157_band_rerank_keycos_sparse_h06/lvb
    python m157.py --part 0 --nparts 1 --score-mode band_rerank --subject-mode frame_diff_pixel_sparse --head-frac 0.6 --band-lambda 1.0 --reuse-baselines results/r157_yolo_a01/lvb --outdir results/r157_band_rerank_fdiff_sparse_h06/lvb
    python m157.py --part 0 --nparts 1 --score-mode band_rerank --subject-mode subject_x_keycos_sparse --head-frac 0.6 --band-lambda 1.0 --reuse-baselines results/r157_yolo_a01/lvb --outdir results/r157_band_rerank_subj_keycos_sparse_h06/lvb
    python an157.py                  # prints the table from results/r157/lvb
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subject_score as SUB
import kv_algo
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r157/lvb')
ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--alpha', type=float, default=SUB.DEFAULT_ALPHA)
ap.add_argument('--subject-mode', choices=['unsupervised', 'yolo', 'yolo_ocr', 'key_cosine_novelty', 'key_cosine_novelty_sparse', 'frame_diff_pixel_sparse', 'subject_x_keycos_sparse'], default='unsupervised')
ap.add_argument('--yolo-weights', default='/data02/later-use/models/yolo/yolo26m-seg.pt')
ap.add_argument('--yolo-conf', type=float, default=0.25)
ap.add_argument('--yolo-cover', type=float, default=0.25)
ap.add_argument('--ocr-model', default='/data02/later-use/models/ocr/PP-OCRv6_det_small.onnx')
ap.add_argument('--ocr-conf', type=float, default=0.5)
ap.add_argument('--ocr-cover', type=float, default=0.25)
ap.add_argument('--combined-max-frac', type=float, default=0.50)
ap.add_argument('--reuse-baselines', default='', help='Directory of finished jsonl (e.g. results/r157_yolo_a01/lvb). If set, only Bsub is run and base/Brand/Brec logits are copied.')
ap.add_argument('--kv-algo', choices=['base'] + list(kv_algo.ALGOS), default='base',
                help='Domain-agnostic KV retention method used for the Bsub slot. base (default) is Later-Use / subject bonus as before.')
ap.add_argument('--kv-merge-tau', type=float, default=kv_algo.DEFAULT_TAU)
ap.add_argument('--kv-cov-frac', type=float, default=kv_algo.DEFAULT_COV_FRAC)
ap.add_argument('--kv-ada-lo', type=float, default=kv_algo.DEFAULT_ADA_LO)
ap.add_argument('--kv-ada-hi', type=float, default=kv_algo.DEFAULT_ADA_HI)
ap.add_argument('--kv-smoke-all', action='store_true', help='With --smoke, run base plus all four kv methods in one process.')
ap.add_argument('--score-mode', choices=['subject_bonus', 'band_rerank'], default='subject_bonus',
                help='Bsub scoring rule. subject_bonus is the existing alpha*mu*m stack. band_rerank is the per-head adaptive gray-band rule (see subject_score.select_band_rerank).')
ap.add_argument('--head-frac', type=float, default=SUB.DEFAULT_HEAD_FRAC)
ap.add_argument('--band-lambda', type=float, default=SUB.DEFAULT_BAND_LAMBDA)
args = ap.parse_args()
if args.alpha < 0:
    raise SystemExit('alpha must be >= 0; alpha 0 keeps the paper later-use score')
if args.kv_smoke_all and not args.smoke:
    raise SystemExit('--kv-smoke-all requires --smoke N')
if args.kv_smoke_all and args.kv_algo != 'base':
    raise SystemExit('--kv-smoke-all cannot be combined with a single --kv-algo')
if args.kv_algo != 'base' and args.kv_smoke_all:
    raise SystemExit('internal flag conflict')
if args.head_frac <= 0 or args.head_frac > 1:
    raise SystemExit('head-frac must be in (0, 1]')
if args.band_lambda < 0:
    raise SystemExit('band-lambda must be >= 0')
if args.score_mode == 'band_rerank' and args.kv_algo != 'base':
    raise SystemExit('--score-mode band_rerank cannot be combined with --kv-algo')
if args.score_mode == 'band_rerank' and args.kv_smoke_all:
    raise SystemExit('--score-mode band_rerank cannot be combined with --kv-smoke-all')
sys.argv = [sys.argv[0]]
from m104lib import *
import m100lib, inspect
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
REUSE = args.reuse_baselines.strip()
if REUSE and not os.path.isabs(REUSE):
    REUSE = f'{B}/{REUSE}'
if REUSE and not os.path.isdir(REUSE):
    raise SystemExit(f'--reuse-baselines is not a directory: {REUSE}')
KV_ALGO = args.kv_algo
KV_SMOKE_ALL = bool(args.kv_smoke_all)
SCORE_MODE = args.score_mode
GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order:
    j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
# Load-balance is still longest-first greedy, so part 0/N + ... + (N-1)/N
# covers every video exactly once. Process shortest-first *within* each part
# so the first 10-20 jsonl land in ~15-20 minutes instead of waiting on the
# hour-long videos that used to lead every shard.
for j in range(args.nparts):
    assign[j].sort(key=lambda v: (need[v], v))
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
FBASE = list(m100lib.FACL)
_vcfg = getattr(model.config, 'vision_config', None)
MERGE = int(getattr(_vcfg, 'spatial_merge_size', 2) if _vcfg is not None else 2)
NEED_SUBJECT = (not KV_SMOKE_ALL) and KV_ALGO == 'base'
if KV_SMOKE_ALL:
    VARS = [('base', 'score')] + [(name, 'score') for name in kv_algo.ALGOS]
elif KV_ALGO != 'base':
    VARS = [('Bsub', 'score')] if REUSE else [('base', 'score'), ('Brand', 'rand'), ('Brec', 'recent'), ('Bsub', 'score')]
else:
    VARS = [('Bsub', 'subject')] if REUSE else [('base', 'score'), ('Brand', 'rand'), ('Brec', 'recent'), ('Bsub', 'subject')]
NEED_FRAMES = NEED_SUBJECT and args.subject_mode in ('yolo', 'yolo_ocr', 'frame_diff_pixel_sparse', 'subject_x_keycos_sparse')
_src = SUB.patch_stream_source(inspect.getsource(m100lib.stream100))
if KV_ALGO != 'base' or KV_SMOKE_ALL or SCORE_MODE == 'band_rerank':
    _src = kv_algo.patch_stream_kv(_src)
m100lib.RETS = SUB.RETS; m100lib.RETSC = SUB.RETSC
exec(_src, m100lib.__dict__); stream157 = m100lib.stream157
assert SUB.RETS['mode'] == 'score'
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
def _eq(a, b):
    return bool(all(torch.equal(a.layers[li].keys, b.layers[li].keys) and torch.equal(a.layers[li].values, b.layers[li].values) for li in FULL))
def _same_budget(lay_a, lay_b, algo):
    if lay_a is None or lay_b is None:
        return False
    if algo == 'ada_budget':
        return sum(lay_a) == sum(lay_b)
    return list(lay_a) == list(lay_b)
def _enable_kv(name, mode):
    """Hooks on only for the kv method stream; paper / Brand / Brec stay hook-free."""
    kv_algo.clear_hooks(SUB.RETS)
    use = None
    if KV_SMOKE_ALL and name in kv_algo.ALGOS:
        use = name
    elif (not KV_SMOKE_ALL) and KV_ALGO != 'base' and name == 'Bsub':
        use = KV_ALGO
    if use:
        kv_algo.enable(SUB.RETS, use, SUB.RETSC, tau=args.kv_merge_tau, cov_frac=args.kv_cov_frac,
                       ada_lo=args.kv_ada_lo, ada_hi=args.kv_ada_hi)
    if SCORE_MODE == 'band_rerank' and name == 'Bsub':
        if use:
            raise RuntimeError('band_rerank cannot share the Bsub stream with a kv-algo')
        SUB.RETS['head_frac'] = float(args.head_frac)
        SUB.RETS['band_lambda'] = float(args.band_lambda)
        SUB.RETS['kv_algo'] = 'band_rerank'
        SUB.RETS['kv_stats'] = {
            'algo': 'band_rerank', 'n_evict': 0, 'sum_delta': 0.0, 'n_delta': 0,
            'n_swap': 0, 'n_kept': 0, 'n_gray': 0, 'mean_delta_h': 0.0, 'swap_frac': 0.0,
        }
        SUB.RETS['kv_select'] = SUB.make_select_band_rerank(SUB.RETS)
        use = 'band_rerank'
    return use
def load_baseline(v):
    fp = f'{REUSE}/{v}.jsonl'
    if not os.path.exists(fp):
        raise SystemExit(f'reuse-baselines missing {fp}')
    qs_lg, vrow = {}, None
    for line in open(fp):
        r = json.loads(line)
        if r.get('kind') == 'q':
            qs_lg[r['id']] = r['lg']
        elif r.get('kind') == 'video':
            vrow = r
    if vrow is None:
        raise SystemExit(f'reuse-baselines has no video row in {fp}')
    return qs_lg, vrow
def make_subject_tracker():
    if args.subject_mode == 'yolo':
        from yolo_subject import YoloSubjectTracker
        return YoloSubjectTracker(args.yolo_weights, conf=args.yolo_conf, cover_thr=args.yolo_cover, device='cuda:0')
    if args.subject_mode == 'yolo_ocr':
        from yolo_subject import YoloOcrSubjectTracker
        return YoloOcrSubjectTracker(
            args.yolo_weights, conf=args.yolo_conf, cover_thr=args.yolo_cover, device='cuda:0',
            ocr_model=args.ocr_model, ocr_conf=args.ocr_conf, ocr_cover=args.ocr_cover,
            combined_max_frac=args.combined_max_frac,
        )
    if args.subject_mode == 'key_cosine_novelty':
        return SUB.KeyCosineNoveltyTracker()
    if args.subject_mode == 'key_cosine_novelty_sparse':
        return SUB.KeyCosineNoveltySparseTracker()
    if args.subject_mode == 'frame_diff_pixel_sparse':
        return SUB.FrameDiffPixelSparseTracker()
    if args.subject_mode == 'subject_x_keycos_sparse':
        from yolo_subject import YoloOcrSubjectTracker
        yolo = YoloOcrSubjectTracker(
            args.yolo_weights, conf=args.yolo_conf, cover_thr=args.yolo_cover, device='cuda:0',
            ocr_model=args.ocr_model, ocr_conf=args.ocr_conf, ocr_cover=args.ocr_cover,
            combined_max_frac=args.combined_max_frac,
        )
        return SUB.SubjectXKeycosSparseTracker(yolo_tracker=yolo)
    return SUB.SubjectTracker()
def make_observe(tr, S, frames_arr, VCc):
    def _frames_of(k, _arr=frames_arr):
        if _arr is None:
            raise RuntimeError('observe needs video frames, but the frame array was released')
        return _arr[2*k:2*k+2]
    if args.subject_mode in ('yolo', 'yolo_ocr'):
        from yolo_subject import make_observe_yolo
        return make_observe_yolo(S['ids'], _frames_of, S['grid'], VTOK, tr, MERGE)
    if args.subject_mode in ('frame_diff_pixel_sparse', 'subject_x_keycos_sparse'):
        return SUB.make_observe(S['ids'], VCc, S['grid'], VTOK, tr, MERGE, frames_of=_frames_of)
    return SUB.make_observe(S['ids'], VCc, S['grid'], VTOK, tr, MERGE)
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC)
    frames_arr = V.arr if NEED_FRAMES else None
    V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {'prep': 0.0}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {'segments': 0, 'alpha': args.alpha, 'subject_mode': args.subject_mode, 'score_mode': SCORE_MODE, 'head_frac': args.head_frac, 'band_lambda': args.band_lambda, 'kv_algo': KV_ALGO if not KV_SMOKE_ALL else 'all'}; LAY = {}; OVR = {}; KVSTAT = {}
    if REUSE:
        SM['reused_baselines'] = REUSE
        base_lg, base_v = load_baseline(v)
        if int(base_v.get('nC', -1)) != int(nC):
            raise SystemExit(f'reuse-baselines nC mismatch for {v}: {base_v.get("nC")} vs {nC}')
        for i in qs:
            if i not in base_lg:
                raise SystemExit(f'reuse-baselines missing question {i} in {v}')
            for name in ('base', 'Brand', 'Brec'):
                for k in range(4):
                    key = f'{name}@o{k}'
                    if key not in base_lg[i]:
                        raise SystemExit(f'reuse-baselines missing {key} for {v} q {i}')
                    LG[i][key] = base_lg[i][key]
        opl = base_v.get('old_per_layer') or {}
        for name in ('base', 'Brand', 'Brec'):
            if name not in opl:
                raise SystemExit(f'reuse-baselines missing old_per_layer.{name} for {v}')
            LAY[name] = opl[name]
            tim[f'stream_{name}'] = 0.0
        ovr0 = (base_v.get('smoke') or {}).get('over_base_max') or {}
        for name in ('base', 'Brand', 'Brec'):
            OVR[name] = ovr0.get(name, 0)
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    subj = None
    with torch.no_grad():
        for name, mode in VARS:
            _alpha = 0.0 if (SCORE_MODE == 'band_rerank' and name == 'Bsub') else args.alpha
            SUB.RETS.update(mode=mode, alpha=_alpha, tracker=None, observe=None, _lv=None, _m=None)
            used = _enable_kv(name, mode)
            tr = None
            if mode == 'subject':
                tr = make_subject_tracker()
                SUB.RETS['tracker'] = tr
                SUB.RETS['observe'] = make_observe(tr, S, frames_arr, VCc)
            t1 = time.time(); cache, lay, st = stream157(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
            tim[f'stream_{name}'] = round(time.time() - t1, 1); LAY[name] = [d['old'] for d in lay]; OVR[name] = st['over_base_max']
            if used:
                KVSTAT[name] = dict(SUB.RETS.get('kv_stats') or {})
                KVSTAT[name]['kv_algo'] = used
            if name == 'Bsub' and mode == 'subject':
                subj = tr.stats(); subj['alpha'] = 0.0 if SCORE_MODE == 'band_rerank' else args.alpha; subj['merge'] = MERGE; subj['subject_mode'] = args.subject_mode; subj['score_mode'] = SCORE_MODE; subj['head_frac'] = args.head_frac; subj['band_lambda'] = args.band_lambda
            if FIRST[0] and name == 'base':
                ref, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
                SM['score_eq_stream100'] = _eq(cache, ref); del ref; torch.cuda.empty_cache()
                if NEED_SUBJECT:
                    SUB.RETS.update(mode='subject', alpha=0.0, _lv=None, _m=None)
                    kv_algo.clear_hooks(SUB.RETS)
                    tr0 = SUB.SubjectTracker(); SUB.RETS['tracker'] = tr0
                    SUB.RETS['observe'] = SUB.make_observe(S['ids'], VCc, S['grid'], VTOK, tr0, MERGE)
                    c0, _, st0 = stream157(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
                    # cache is the mode-score stream. It matches stream100 when the check above passed, so this is the alpha-0 bitwise check.
                    SM['subject_alpha0_eq_stream100'] = _eq(c0, cache); SM['subject_alpha0_budget'] = st0['over_base_max']
                    SM['alpha0_saw_tokens'] = tr0.stats()['n_assigned']
                    SUB.RETS.update(mode='score', alpha=args.alpha, tracker=None, observe=None, _lv=None, _m=None)
                    del c0; torch.cuda.empty_cache()
            for i in qs:
                for k in range(4): LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
            del cache; torch.cuda.empty_cache()
        if KV_SMOKE_ALL:
            SM['same_store_size'] = bool('base' in LAY and all(_same_budget(LAY[n], LAY['base'], n) for n in kv_algo.ALGOS))
        else:
            cmp_algo = KV_ALGO if KV_ALGO != 'base' else 'subject'
            if 'base' in LAY and 'Bsub' in LAY:
                SM['same_store_size'] = _same_budget(LAY['Bsub'], LAY['base'], cmp_algo)
                if KV_ALGO == 'base' and 'Brand' in LAY and 'Brec' in LAY:
                    SM['same_store_size'] = bool(SM['same_store_size'] and LAY['Brand'] == LAY['base'] and LAY['Brec'] == LAY['base'])
            else:
                sizes = [LAY[n] for n in ('base', 'Brand', 'Brec', 'Bsub') if n in LAY]
                SM['same_store_size'] = bool(len(sizes) >= 2 and all(s == sizes[0] for s in sizes))
        SM['over_base_max'] = OVR
        SM['old_sum'] = {n: sum(v) for n, v in LAY.items()}
        SM['kv_stats'] = KVSTAT
        if FIRST[0]:
            if KV_SMOKE_ALL:
                SM['pass'] = bool(SM.get('score_eq_stream100') and SM['same_store_size'] and all(x <= 0 for x in OVR.values()))
            elif REUSE:
                SM['pass'] = bool(SM['same_store_size'] and OVR.get('Bsub', 0) <= 0)
            elif KV_ALGO != 'base':
                SM['pass'] = bool(SM.get('score_eq_stream100') and SM['same_store_size'] and all(x <= 0 for x in OVR.values()))
            else:
                SM['pass'] = bool(SM['score_eq_stream100'] and SM['subject_alpha0_eq_stream100'] and SM['same_store_size'] and all(x <= 0 for x in OVR.values()))
            print('CHECK', json.dumps(SM, default=str), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, subject=subj, smoke=SM, kv_algo=SM['kv_algo'], kv_stats=KVSTAT, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_, default=str) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    names = [n for n, _ in VARS]
    if REUSE:
        for n in ('base', 'Brand', 'Brec'):
            if n not in names:
                names = [n] + names if n == 'base' else names + [n]
        if 'Bsub' not in names:
            names.append('Bsub')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n in names if all((n + '@o0') in r['lg'] for r in rows)}, 'subject', subj, 'kv', {k: {kk: vv for kk, vv in d.items() if kk in ('algo', 'n_merged', 'n_prepare', 'last_caps', 'mean_delta_h', 'swap_frac', 'n_swap', 'n_kept', 'n_evict')} for k, d in KVSTAT.items()}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, 'alpha', args.alpha, 'merge', MERGE, 'subject_mode', args.subject_mode, 'score_mode', SCORE_MODE, 'head_frac', args.head_frac, 'band_lambda', args.band_lambda, 'reuse', REUSE or False, 'kv_algo', 'all' if KV_SMOKE_ALL else KV_ALGO, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE157', flush=True); sys.stdout.flush(); os._exit(0)
