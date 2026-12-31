"""Step 4, offline Ear-SAAD development only. Python 3.9+.
Place beside cca_pilot.py and residual_cnn.py. No outer test evaluation.
Rank-2 regularized CCA initialization followed by joint neural fine tuning.
All fits are participant-specific. Reduced montages use preselected channels,
so report these as exploratory inner validation only.
"""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from cca_pilot import features, fit, compare, KEEP, W

SHIFTS = (13, 31, 53, 79, 103)


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


class DualStream(nn.Module):
    """Full 9-tap multichannel EEG FIR and shared 5-tap speech FIR.
    Each output component has a learned residual tanh nonlinearity.
    Same speech transform for both speakers. No speaker-specific intercept.
    """
    def __init__(self, a, b, s):
        super().__init__()
        self.eeg = nn.Parameter(tensor(a))
        self.audio = nn.Parameter(tensor(b))
        self.gain = nn.Parameter(torch.zeros(len(s)))
        self.log_weight = nn.Parameter(tensor(np.log(np.maximum(s, 1e-10))))

    def forward(self, x, q):
        # x: [batch,40,9*C], q: [batch,40,2,5*features]
        z = x @ self.eeg
        z = z + self.gain * torch.tanh(z)
        h = q @ self.audio
        def norm(y):
            return F.normalize(y - y.mean(dim=1, keepdim=True), dim=1, eps=1e-6)
        corr = (norm(z).unsqueeze(2) * norm(h)).sum(1)
        scores = (corr * self.log_weight.softmax(0)).sum(-1)
        return scores[:, 0] - scores[:, 1]


def train_fold(tr, valid, rank, epochs, seed):
    torch.manual_seed(seed)
    x = np.vstack([t[0] for t in tr])
    y = np.vstack([q[:, c] for _, q, c in tr])
    a, b, s = fit(x, y)
    # Global per-view scales preserve CCA correlations, including missing zeros.
    sx, sy = np.sqrt(np.mean(x**2)), np.sqrt(np.mean(y**2))
    if min(sx, sy) <= 0 or not np.isfinite([sx, sy]).all():
        raise ValueError('Empty or nonfinite training data')
    a, b, s = a[:, :rank], b[:, :rank], s[:rank]
    a = a * sx / np.maximum((x @ a).std(0), 1e-12)
    b = b * sy / np.maximum((y @ b).std(0), 1e-12)
    net = DualStream(a, b, s)
    def pack(t):
        X, Q, c = t
        if len(X) % W or len(X) != len(Q):
            raise ValueError('Misaligned trial')
        return (tensor(X / sx).reshape(-1, W, X.shape[-1]),
                tensor(Q / sy).reshape(-1, W, 2, Q.shape[-1]),
                torch.full((len(X)//W,), 1.0 if c == 0 else -1.0))
    X, Q, labels = [torch.cat(parts) for parts in zip(*(pack(t) for t in tr))]
    vx, vq, sign = pack(valid)
    with torch.no_grad():
        initial = net(vx, vq) * sign
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    def loss(d):
        return F.softplus(-d).mean()   # binary cross entropy, attended first
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(32):
            optimizer.zero_grad()
            objective = loss(net(X[idx], Q[idx]) * labels[idx])
            if not torch.isfinite(objective):
                raise ValueError('Nonfinite objective')
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    with torch.no_grad():
        out = net(vx, vq)
        if not torch.isfinite(out).all() or not torch.allclose(
                out, -net(vx, vq.flip(2)), atol=1e-5):
            raise RuntimeError('Nonfinite score or candidate swap failed')
        margin = out * sign
        def acc(z):
            return 100 * (z > 0).double().mean().item()
        shifted = np.mean([acc(net(vx, vq.roll(k, dims=0)) * sign) for k in SHIFTS])
        return dict(accuracy_pct=acc(margin), cca_pct=acc(initial),
                    train_pct=acc(net(X, Q)*labels), shifted_pct=shifted,
                    margin=margin.mean().item(), ties=int((margin == 0).sum()),
                    params=sum(p.numel() for p in net.parameters()),
                    gain_abs=net.gain.abs().mean().item())


def smoke():
    rng = np.random.default_rng(2026)
    trials = []
    for i in range(5):
        e = rng.normal(size=(4080, 2))
        c = i % 2
        raw = rng.normal(size=(len(e), 4))
        raw[3:, 0] += 2 * e[:-3, c]
        if i == 4:
            raw[:, 3] = 0
        x = np.hstack([np.roll(raw, -j, axis=0) for j in range(9)])[KEEP]
        trials.append((x, features(e, 'both'), c))
    r = train_fold(trials[:4], trials[4], 2, 3, 2026)
    if r['accuracy_pct'] < 85 or abs(r['shifted_pct']-50) > 15 or r['gain_abs'] == 0:
        raise RuntimeError(str(r))
    print('PASS synthetic held-out trial, speaker swap, shift and parameter update', flush=True)


def run(args, subject, count, root):
    from cnn.pilot import montage
    from src.dataset_utils import load_subject
    from src.linear_aad import prepare_trial, reconstruct_fold
    data = load_subject(subject)
    if int(data['fs']) != 20 or len(data['eegTrials']) != 6:
        raise ValueError('Expected 20 Hz and six trials')
    names = list(montage(subject, 1, count))
    print('Subject', subject, names, '| trial 1 reserved', flush=True)
    trials, audio, missing = [], [], []
    for i in range(1, 6):
        x, e, c, lags = prepare_trial(data, i, selected_channel_names=names,
                                      lag_start_ms=0, lag_end_ms=400)
        x, e = np.asarray(x, float), np.asarray(e, float)
        if (x.shape != (12000, 9*count) or e.shape != (12000, 2)
                or not np.array_equal(lags, np.arange(9)) or c not in (0, 1)
                or not np.isfinite(x).all() or not np.isfinite(e).all()
                or not np.any(x[KEEP])):
            raise ValueError(f'Check subject {subject}, trial {i+1}')
        raw = data['eegTrials'][i][:, [list(data['channels']).index(n) for n in names]]
        bad = [n for n, good in zip(names, np.isfinite(raw).any(0)) if not good]
        if bad:
            print('Trial', i+1, 'fully missing:', bad, '| using repository preprocessing')
        missing.append(';'.join(bad))
        trials.append((x[KEEP], e[KEEP], int(c), lags))
        audio.append(e)
    rows = []
    for j, (_, e, c, _) in enumerate(trials):
        p = np.asarray(reconstruct_fold(trials, j)[0]).reshape(-1, 1)
        if not np.isfinite(p).all() or not p.std() or len(p) != len(e):
            raise ValueError('Invalid linear prediction')
        baseline = 100 * compare(p, e[:, :, None], np.ones(1), c)[0]
        for kind in args.features:
            batch = [(t[0], features(v, kind), t[2]) for t, v in zip(trials, audio)]
            seed = args.seed + subject*100 + j
            r = train_fold(batch[:j]+batch[j+1:], batch[j], args.rank, args.epochs, seed)
            rows.append(dict(subject=subject, channels=count, outer=1, validation=j+2,
                             feature=kind, rank=args.rank, epochs=args.epochs, seed=seed,
                             montage=';'.join(names), missing_val=missing[j], windows=len(e)//W,
                             linear_pct=baseline, delta_pp=r['accuracy_pct']-baseline,
                             vs_cca_pp=r['accuracy_pct']-r['cca_pct'], **r))
        print(f'Validation trial {j+2} complete', flush=True)
    df = pd.DataFrame(rows)
    path = root / f's{subject:02d}_c{count:02d}.csv'
    df.to_csv(path, index=False)
    print(df.groupby('feature')[['linear_pct','cca_pct','accuracy_pct','delta_pp',
                                'vs_cca_pp','shifted_pct']].mean().round(3).to_string())
    print(path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--subjects', nargs='+', type=int, choices=range(1,16), default=[3])
    parser.add_argument('--channels', nargs='+', type=int, choices=[2,4,6,8,19], default=[4])
    parser.add_argument('--features', nargs='+', choices=['both','envelope','onset_proxy'],
                        default=['both','onset_proxy'])
    parser.add_argument('--rank', type=int, choices=[1,2,4], default=2)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        smoke()
        if not args.smoke:
            from src.dataset_utils import RESULTS_DIR
            root = Path(RESULTS_DIR) / 'dual_stream' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            root.mkdir(parents=True)
            print('Inner validation only. Results:', root)
            for subject in args.subjects:
                for count in args.channels:
                    run(args, subject, count, root)
            print('Complete. Trial 1 was not evaluated.')
