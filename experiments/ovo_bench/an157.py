"""ovo-157 analysis -> results/r157/an157_out.md when result files exist.

Same-budget comparison only: Later-Use (store) = base, Random = Brand, Recent = Brec,
and Bsub = Later-Use + subject bonus, or a --kv-algo method when the jsonl records one.
Every row vs base, video-clustered bootstrap (10,000, seed 0).
Prints nothing numeric when results/r157/lvb has no jsonl yet.
"""
import os, sys, json, glob, collections
B = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench'
# Optional custom result dir (e.g. results/r157_yolo). Default remains results/r157.
# Accept either the parent (.../r157_yolo) or the lvb subdir (.../r157_yolo/lvb).
_arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('AN157_RESULTS', f'{B}/results/r157')
if not os.path.isabs(_arg):
    _arg = os.path.join(B, _arg)
R = os.path.abspath(_arg)
if os.path.basename(R) == 'lvb':
    R = os.path.dirname(R)
files = sorted(glob.glob(f'{R}/lvb/*.jsonl'))
if not files:
    print(f'NO_RESULTS {R}/lvb: LVBench comparison has not been run. See m157.py. CPU case checks: python subject_score.py')
    sys.exit(0)
import numpy as np
Q, V = {}, {}
for f in files:
    for line in open(f):
        x = json.loads(line)
        if x.get('kind') == 'q': Q[x['id']] = x
        elif x.get('kind') == 'video': V[x['video']] = x
if not Q:
    print(f'NO_QUESTIONS in {len(files)} files under {R}/lvb')
    sys.exit(0)
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]; am = lambda v: int(np.argmax(v))
KV_LAB = {
    'kv_merge': 'Later-Use + Key-merge',
    'vnorm': 'Later-Use × ||V||',
    'ada_budget': 'Later-Use + adaptive budget',
    'temporal_cov': 'Later-Use + temporal coverage',
    'visual_shared': 'Later-Use + visual-only shared KV',
}
kv_seen = []
for x in V.values():
    a = x.get('kv_algo') or (x.get('smoke') or {}).get('kv_algo')
    if a and a not in ('base', 'all') and a not in kv_seen:
        kv_seen.append(a)
bsub_lab = 'Later-Use + subject bonus'
if len(kv_seen) == 1:
    bsub_lab = KV_LAB.get(kv_seen[0], f'Later-Use + {kv_seen[0]}')
elif len(kv_seen) > 1:
    bsub_lab = 'Later-Use + kv-algo (' + ', '.join(kv_seen) + ')'
ROWS = [('base', 'Later-Use (store)'), ('Brand', 'Random'), ('Brec', 'Recent'), ('Bsub', bsub_lab)]
# kv-smoke-all writes method names as logit keys instead of Bsub
smoke_keys = [k for k in KV_LAB if any(f'{k}@o0' in (Q[i].get('lg') or {}) for i in ids)]
if smoke_keys and not any(f'Bsub@o0' in (Q[i].get('lg') or {}) for i in ids):
    ROWS = [('base', 'Later-Use (store)')] + [(k, KV_LAB[k]) for k in smoke_keys]
need = [f'{k}@o{o}' for k, _ in ROWS for o in range(4)]
missing = [i for i in ids if any(s not in Q[i]['lg'] for s in need)]
if missing:
    raise SystemExit(f'missing scores for {len(missing)} questions (first id {missing[0]})')
def ok(i, k, o):
    v = Q[i]['lg'][f'{k}@o{o}']; return int(am(v) == (Q[i]['gt'] - o) % len(v))
def vec(k, OR): return np.array([np.mean([ok(i, k, o) for o in OR]) for i in ids])
def boot(d, n=10000):
    u = sorted(set(vid)); ix = {w: [j for j, z in enumerate(vid) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
title = 'ovo-157 same-budget subject bonus'
if kv_seen:
    title = 'ovo-157 same-budget kv retention (' + ', '.join(kv_seen) + ')'
elif smoke_keys:
    title = 'ovo-157 same-budget kv retention smoke (' + ', '.join(smoke_keys) + ')'
P(f'# {title} (an157.py)\n')
P(f'Questions {len(ids)}; videos {len(V)}. Numbers below are counted from {R}/lvb only.\n')
for nm, OR in (('original option order', [0]), ('mean of 4 cyclic orders', [0, 1, 2, 3])):
    b0 = vec('base', OR); P(f'## {nm}\n')
    P('| read | correct | accuracy | difference vs Later-Use (store) [95% interval] |')
    P('|---|---:|---:|---|')
    for k, lab in ROWS:
        x = vec(k, OR); d = '–' if k == 'base' else fm(boot(x - b0))
        P(f'| {lab} | {x.sum():.1f} | {100 * x.sum() / len(ids):.2f}% | {d} |')
    P('')
sm = [x.get('smoke') for x in V.values() if x.get('smoke')]
P('Smoke check on the first video of a job: ' + json.dumps(sm[:1]))
if V:
    med = sorted(V)[len(V) // 2]
    P('Stored entries per layer on one video (' + med + '): ' + json.dumps(V[med].get('old_per_layer')))
    subs = [x.get('subject') for x in V.values() if x.get('subject')]
    P('Subject tracker on the last finished video: ' + json.dumps(subs[-1] if subs else None))
    kvs = [x.get('kv_stats') or (x.get('smoke') or {}).get('kv_stats') for x in V.values()]
    kvs = [s for s in kvs if s]
    if kvs:
        P('KV-algo stats on the last finished video: ' + json.dumps(kvs[-1], default=str))
P(f'Total single-video time {sum(x.get("total", 0.0) for x in V.values()) / 3600:.2f} hours')
os.makedirs(R, exist_ok=True)
open(f'{R}/an157_out.md', 'w').write('\n'.join(OUT) + '\n')
print('\n'.join(OUT))
