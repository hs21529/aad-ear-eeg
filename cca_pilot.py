"""Ear-SAAD development only. Run from repo root: python -m cca_pilot"""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

W = 40  # 2 seconds at 20 Hz
RIDGE = 0.1  # relative to mean variance of each view
KEEP = slice(W, -W)  # common complete windows, no zero-padded EEG or audio edges


def features(e, kind):
    onset = np.maximum(np.diff(e, axis=0, prepend=e[:1]), 0)
    streams = {'envelope': [e], 'onset_proxy': [onset], 'both': [e, onset]}[kind]
    # Construct past audio context separately within each trial. First window trimmed.
    return np.stack([np.roll(a, j, axis=0) for a in streams for j in range(5)], -1)[KEEP]


def whiten(cov):
    eig, vec = np.linalg.eigh(cov)
    scale = eig.mean()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training covariance")
    return (vec / np.sqrt(np.maximum(eig, 0) + RIDGE * scale)) @ vec.T


def fit(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    a, b = whiten(x.T @ x), whiten(y.T @ y)
    u, s, vt = np.linalg.svd(a @ (x.T @ y) @ b, full_matrices=False)
    return a @ u[:, :4], b @ vt.T[:, :4], s[:4]


def unit(x):
    z = x.reshape(-1, W, x.shape[-1])
    z = z - z.mean(1, keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def score(z, q, weights):
    return np.sum(unit(z) * unit(q) * weights, axis=(1, 2))


def compare(z, q, weights, col):
    diff = score(z, q[:, col], weights) - score(z, q[:, 1-col], weights)
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite decision")
    # Preserve all scheduled windows. Ties count as unsuccessful and are also reported.
    return np.mean(diff > 0), np.mean(diff), int(np.sum(diff == 0))


def check():
    rng = np.random.default_rng(2026)
    e = rng.normal(size=(4000, 2))
    eeg = np.roll(e[:, 0], 3) + 0.1 * rng.normal(size=len(e))
    x = np.column_stack([np.roll(eeg, -k) for k in range(9)])[KEEP]
    q = features(e, 'envelope')[:, :, :1]
    a, b, w = fit(x[:2000], q[:2000, 0])
    z, y = x[2000:] @ a, q[2000:] @ b
    result = compare(z, y, w, 0)
    if np.argmax(abs(a[:, 0])) != 3 or result[0] < .95:
        raise RuntimeError('Synthetic lag recovery failed')
    if not np.allclose(result, compare(z, y[:, ::-1], w, 1)):
        raise RuntimeError('Speaker swap failed')
    if compare(z, np.roll(y, 400, axis=0), w, 0)[0] > .8:
        raise RuntimeError('Synthetic shift control failed')
    print('PASS synthetic lag, candidate swap and shifted speech')


def run(subject, count):
    from cnn.pilot import montage
    from src.dataset_utils import load_subject, RESULTS_DIR
    from src.linear_aad import prepare_trial, reconstruct_fold
    from src.evaluation_utils import evaluate_reconstruction
    d = load_subject(subject)
    if int(d['fs']) != 20 or len(d['eegTrials']) != 6:
        raise ValueError('Expected six trials at 20 Hz')
    names = list(montage(subject, 1, count))
    print('Subject', subject, names, '| trial 1 reserved', flush=True)
    trials, audio = [], []
    for i in range(1, 6):  # zero-based indices for trials 2 to 6
        x, e, c, lags = prepare_trial(d, i, selected_channel_names=names,
                                      lag_start_ms=0, lag_end_ms=400)
        x, e = np.asarray(x, float), np.asarray(e, float)
        if (x.shape != (12000, count*9) or e.shape != (12000, 2)
                or c not in (0, 1) or not np.array_equal(lags, np.arange(9))
                or not np.isfinite(x).all() or not np.isfinite(e).all()):
            raise ValueError(f'Check inputs for trial {i+1}')
        raw = d['eegTrials'][i][:, [list(d['channels']).index(n) for n in names]]
        bad = (~np.isfinite(raw)).sum(0)
        if np.any(bad):
            print('Missing samples by electrode, trial', i+1, bad)
        if np.any(bad == len(raw)):
            missing = [
                names[k] for k in np.where(bad == len(raw))[0]
            ]
            print(f"WARNING: Trial {i+1} fully missing: {missing}")

        if not np.any(x[KEEP]):
            raise ValueError(f'No usable EEG in trial {i+1}.')
        trials.append((x[KEEP], e[KEEP], int(c), lags))
        audio.append(e)
    rows = []
    for j, (x, e, col, _) in enumerate(trials):
        train = [i for i in range(5) if i != j]
        xt = np.vstack([trials[i][0] for i in train])
        def record(model, kind, z, q, w):
            acc, margin, ties = compare(z, q, w, col)
            if not np.allclose((acc, margin, ties), compare(z, q[:, ::-1], w, 1-col)):
                raise RuntimeError('Candidate swap failed')
            shifted = np.mean([compare(z, np.roll(q, k*W, axis=0), w, col)[0]
                               for k in (13, 31, 53, 79, 103)])
            rows.append(dict(subject=subject, channels=count, montage=';'.join(names),
                             outer=1, validation=j+2, model=model, feature=kind,
                             windows=len(z)//W, ties=ties, accuracy_pct=100*acc,
                             shifted_pct=100*shifted, margin=margin))
        for kind in ('envelope', 'onset_proxy', 'both'):
            views = [features(v, kind) for v in audio]
            if kind != 'both':
                batch = [(t[0], v[:, :, 0], t[2], t[3]) for t, v in zip(trials, views)]
                pred = np.asarray(reconstruct_fold(batch, j)[0]).reshape(-1, 1)
                record('linear', kind, pred, views[j][:, :, :1], np.ones(1))
                if j == 0 and kind == 'envelope':
                    out = evaluate_reconstruction(pred[:, 0], e, attended_column=col,
                        fs=20, decision_window_seconds=2, legacy_behavior=False)
                    if np.size(out.get('attended_correlations')) != len(e)//W:
                        print('WARNING: check attended_correlations export in src/evaluation_utils.py')
            yt = np.vstack([views[i][:, trials[i][2]] for i in train])
            a, b, weights = fit(xt, yt)
            for r in (2, 4):
                record('cca'+str(r), kind, x @ a[:, :r], views[j] @ b[:, :r],
                       weights[:r] / max(weights[:r].sum(), 1e-12))
    df = pd.DataFrame(rows)
    df['delta_pp'] = df.accuracy_pct - df.groupby('validation').accuracy_pct.transform('first')
    root = Path(RESULTS_DIR) / 'cca_pilot'
    root.mkdir(parents=True, exist_ok=True)
    path = root / f's{subject:02d}_c{count}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
    df.to_csv(path, index=False)
    print(df.groupby(['model','feature'])[['accuracy_pct','delta_pp','shifted_pct','ties']].mean().round(3))
    print(path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subjects', nargs='+', type=int, default=[3], choices=range(1,16))
    parser.add_argument('--channels', nargs='+', type=int, default=[19,4], choices=[2,4,6,8,19])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        check()
        if not args.smoke:
            for subject in args.subjects:
                for count in args.channels:
                    run(subject, count)
