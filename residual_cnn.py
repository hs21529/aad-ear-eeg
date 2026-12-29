"""Ear-SAAD development pilot. Place beside cnn_lab.py and run python -m residual_cnn.
Fixed epochs, no validation-based checkpoint selection. Reduced montages may have
used inner validation data. This is a diagnostic, not an outer-test estimate.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn

WINDOW = 40  # 2 seconds at 20 Hz
LAGS = 9     # EEG at t through t+400 ms


class ResidualCNN(nn.Module):
    """p0 is the precomputed frozen linear branch. x is [windows,40,C*9]."""
    def __init__(self, channels, hidden, scale, identity=False):
        super().__init__()
        self.channels = channels
        self.conv = nn.Conv1d(channels, hidden, LAGS)
        self.act = nn.Identity() if identity else nn.Tanh()
        self.out = nn.Conv1d(hidden, 1, 1, bias=False)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        nn.init.zeros_(self.out.weight)
        self.scale = float(scale)

    def forward(self, x, p0):
        # Each row is already lagged by prepare_trial. Never lag it twice.
        h = self.conv(x.reshape(-1, self.channels, LAGS))
        return p0 + self.scale * self.out(self.act(h)).reshape_as(p0)


def corr(x, y):
    x = x - x.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    return nn.functional.cosine_similarity(x, y, dim=-1, eps=1e-8)


def pack(X, env, pred, rms):
    def blocks(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32).reshape(-1, WINDOW)
    return (torch.tensor(X/rms, dtype=torch.float32).reshape(-1, WINDOW, X.shape[1]),
            blocks(pred), blocks(env[:, 0]), blocks(env[:, 1]))


def fit(train, args, seed):
    x, p, a, u = train
    torch.manual_seed(seed)
    model = ResidualCNN(args.channels, args.filters, p.std(unbiased=False), args.identity)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    with torch.no_grad():
        if not torch.equal(model(x[:2], p[:2]), p[:2]):
            raise RuntimeError("Initial prediction differs from linear.")
    for epoch in range(args.epochs):
        for i in torch.randperm(len(p)).split(32):
            optimizer.zero_grad(set_to_none=True)
            z = model(x[i], p[i])
            loss = -corr(z, a[i]).mean()
            if args.loss == "contrastive":
                loss = loss + corr(z, u[i]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(net, data):
    x, p, _, _ = data
    return torch.cat([net(xx, pp) for xx, pp in zip(x.split(64), p.split(64))])


def smoke(args):
    # Known nonlinear target and independent distractor. No project files needed.
    rng = np.random.default_rng(42)
    def make(n):
        X = rng.normal(size=(n*WINDOW, args.channels*LAGS))
        p = X[:, 0]
        e = np.column_stack((p + 2*np.tanh(X[:, 4]), rng.normal(size=len(p))))
        return pack(X, e, p, 1.)
    train, valid = make(256), make(64)
    args.epochs, args.lr = 15, .01
    net = fit(train, args, 42)
    z = predict(net, valid)
    before = corr(valid[1], valid[2]).mean().item()
    after = corr(z, valid[2]).mean().item()
    print(f"Synthetic attended correlation: {before:.4f} -> {after:.4f}")
    if not np.isfinite(after) or after <= before:
        raise RuntimeError("Synthetic recovery failed. Check defaults and environment.")
    print("PASS: exact linear initialization and synthetic learning.")


def run(args):
    from cnn.pilot import montage
    from src.dataset_utils import RESULTS_DIR, load_subject
    from src.linear_aad import prepare_trial, reconstruct_fold
    from src.evaluation_utils import evaluate_reconstruction
    data = load_subject(args.subject)
    if int(data['fs']) != 20 or len(data['eegTrials']) != 6:
        raise ValueError("Expected 6 trials at 20 Hz.")
    names = list(montage(args.subject, args.outer, args.channels))
    print("Channels", names, "| reserved trial", args.outer, flush=True)
    ids = [i for i in range(1, 7) if i != args.outer]
    trials = []
    for i in ids:
        t = prepare_trial(data, i-1, selected_channel_names=names,
                          lag_start_ms=0, lag_end_ms=400)
        X, e, c, lags = t
        if (X.shape != (12000, 9*args.channels) or e.shape != (12000, 2)
                or c not in (0, 1) or not np.array_equal(lags, np.arange(9))
                or not np.isfinite(X).all() or not np.isfinite(e).all()):
            raise ValueError(f"Unexpected trial {i}. Check preparation and lags.")
        trials.append(t)
    root = Path(RESULTS_DIR) / "cnn" / "residual_pilot"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
    rows = []
    print("CSV", path, flush=True)
    for j, v in enumerate(ids):
        tr = [t for k,t in enumerate(trials) if k != j]
        # Use the same decoder as cnn_lab. For training predictions, append a
        # prediction-only copy of each training trial as the excluded last row.
        # The four fitting trials are identical for every call.
        def frozen(t):
            return np.asarray(reconstruct_fold(tr+[t], len(tr))[0]).reshape(-1)
        def ordered(t):
            return t[1][:, [int(t[2]), 1-int(t[2])]]
        X = np.vstack([t[0] for t in tr])
        rms = np.sqrt(np.mean(X.astype(float)**2))
        p = np.concatenate([frozen(t) for t in tr])
        if not np.isfinite([rms, p.std()]).all() or min(rms, p.std()) <= 0:
            raise ValueError("Degenerate training EEG or linear prediction.")
        train = pack(X, np.vstack([ordered(t) for t in tr]), p, rms)
        p0, e, c = reconstruct_fold(trials, j)
        p0 = np.asarray(p0).reshape(-1)
        valid = pack(trials[j][0], ordered(trials[j]), p0, rms)
        net = fit(train, args, args.seed+100*args.subject+10*args.outer+v)
        def accuracy(z):
            return float(evaluate_reconstruction(z, e, attended_column=c, fs=20,
                decision_window_seconds=2, legacy_behavior=False)['accuracy'])
        z = predict(net, valid)
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite prediction")
        def margin(y, d):
            return float((corr(y, d[2])-corr(y, d[3])).mean())
        linear, residual = accuracy(p0), accuracy(z.numpy().ravel())
        row = dict(vars(args), validation=v, montage=';'.join(names),
                   linear_acc2=linear, residual_acc2=residual, delta_pp=100*(residual-linear),
                   linear_margin=margin(valid[1], valid), residual_margin=margin(z, valid),
                   train_linear_margin=margin(train[1], train),
                   train_residual_margin=margin(predict(net, train), train),
                   correction_sd_ratio=float((z-valid[1]).std()/train[1].std()),
                   linear_coefficients=X.shape[1],
                   trainable=sum(w.numel() for w in net.parameters()))
        with path.open('x' if not rows else 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not rows:
                writer.writeheader()
            writer.writerow(row)
        rows.append(row)
        print(f"Trial {v} | linear {linear:.2%} | residual {residual:.2%} | "
              f"change {row['delta_pp']:+.2f} pp", flush=True)
    a, b = [np.mean([r[k] for r in rows]) for k in ('linear_acc2','residual_acc2')]
    print(f"Inner validation | linear {a:.2%} | residual {b:.2%} | change {100*(b-a):+.2f} pp")
    print("No outer evaluation performed.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='synthetic check only')
    parser.add_argument('--subject', type=int, choices=range(1,16), default=3)
    parser.add_argument('--outer', type=int, choices=range(1,7), default=1)
    parser.add_argument('--channels', type=int, choices=[2,4,6,8,19], default=4)
    parser.add_argument('--filters', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--loss', choices=['contrastive','attended'], default='contrastive')
    parser.add_argument('--identity', action='store_true', help='linear correction control')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if min(args.filters, args.epochs, args.lr) <= 0:
        parser.error("Use positive filters, epochs and learning rate")
    torch.set_num_threads(1)
    smoke(args) if args.smoke else run(args)
