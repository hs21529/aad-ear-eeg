"""20 Hz envelope reconstruction. One output per time sample."""
import numpy as np
import torch
from torch import nn

WIDTH = 20
BATCH = 256
RATES = (0.0001, 0.001)
PATIENCE = 5
MAX_EPOCHS = 100


def windows(x):
    # A separate call for each trial. Never read the start of the next trial.
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) < WIDTH or not np.isfinite(x).all():
        raise ValueError("Expected finite EEG [samples, channels]")
    padded = np.pad(x, ((0, WIDTH - 1), (0, 0)))
    return torch.from_numpy(padded).unfold(0, WIDTH, 1).unsqueeze(1)


def build_model(channels, F1, D, F2):
    if F2 != F1 * D:
        raise ValueError("Check CNN_BUDGETS: expected F2 = F1 * D")
    return nn.Sequential(
        nn.Conv2d(1, F1, (1, 3), padding=(0, 1), bias=False),
        nn.BatchNorm2d(F1),
        nn.Conv2d(F1, F2, (channels, 1), groups=F1, bias=False),
        nn.BatchNorm2d(F2), nn.ELU(),
        nn.AvgPool2d((1, 2)), nn.Dropout2d(0.2),
        nn.Conv2d(F2, F2, (1, 3), padding=(0, 1), groups=F2, bias=False),
        nn.Conv2d(F2, F2, 1, bias=False),
        nn.BatchNorm2d(F2), nn.ELU(),
        nn.AvgPool2d((1, 2)), nn.Dropout2d(0.2),
        nn.Flatten(), nn.Linear(F2 * 5, 1, bias=False), nn.Flatten(0, 1)
    )


def negative_pearson(pred, target):
    if pred.ndim != 1 or pred.shape != target.shape or pred.numel() < 2:
        raise ValueError("Expected matching vectors [batch], at least two samples")
    a = pred - pred.mean()
    b = target - target.mean()
    return -torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-8)


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(1024)]).cpu().numpy()


def fit(train, budget, rate, seed, epochs, valid=None, score=None):
    """Each trial is (X, envelopes, attended_column). No validation = fixed refit."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    x = torch.cat([t[0] for t in train])
    y = torch.tensor(np.concatenate([e[:, col] for _, e, col in train]),
                     dtype=torch.float32)
    if len(x) != len(y) or not torch.isfinite(y).all() or y.std() == 0:
        raise ValueError("Check training targets and EEG alignment")
    net = build_model(x.shape[2], **budget)
    # Explicit L2 on convolution and output weights only.
    weights = [p for p in net.parameters() if p.ndim > 1]
    opt = torch.optim.NAdam(net.parameters(), lr=rate)
    history = []
    best = -np.inf
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(y), generator=generator)
        for idx in order.split(BATCH):
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = negative_pearson(net(x[idx]), y[idx])
            loss = loss + 1e-8 * sum(p.square().sum() for p in weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            opt.step()
        if valid is None:
            continue
        # A fixed training trial is a low-cost diagnostic, never a selection score.
        tr, ta = score(net, train[0])
        vr, va = score(net, valid)
        history.append(dict(epoch=epoch, train_probe_r=tr, train_probe_acc2=ta,
                            val_r=vr, val_acc2=va))
        if vr > best:
            best, best_epoch = vr, epoch
        if epoch - best_epoch >= PATIENCE:
            break
    # Never expose the last early-stopped weights as the best weights.
    if valid is not None:
        return history, best_epoch
    return net.eval()
