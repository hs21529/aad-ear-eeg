"""Development only. Run with python -m part_d.pilot from the repo root."""
import argparse
import time
from datetime import datetime
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
from src.dataset_utils import RESULTS_DIR, AROUND_EAR_NAMES, load_subject
from src.experiment_utils import CNN_BUDGETS, CNN_INPUT_SAMPLES, PRIMARY_WINDOW_S, RANDOM_SEED
from src.linear_aad import prepare_trial
from src.evaluation_utils import evaluate_reconstruction
from .model import fit, predict, windows, WIDTH, MAX_EPOCHS, RATES


def montage(subject, outer, count):
    if count == 19:
        names = list(AROUND_EAR_NAMES)
    else:
        path = (RESULTS_DIR / "greedy_selection" / "selection_2s_v1" / "folds"
                / f"subject_{subject:02d}_fold_{outer:02d}.csv")
        df = pd.read_csv(path)
        rows = df[(df.subject == subject) & (df.outer_fold == outer)
                  & (df.channel_count == count) & (df.decision_window_s == 2)
                  & (df.selection_window_s == 2)]
        if len(rows) != 1:
            raise ValueError(f"Expected one 2s row in {path}, found {len(rows)}")
        names = [s.strip() for s in rows.selected_channels.iloc[0].split(";")]
    if len(names) != count or len(set(names)) != count or not set(names) <= set(AROUND_EAR_NAMES):
        raise ValueError(f"Bad montage {names}")
    return names

# Optional CNN-specific EEG input scaling
def scale_cnn_input(x, scaling):

    x = np.asarray(x)

    if x.ndim != 2:
        raise ValueError(
            "Expected EEG with shape (samples, channels)"
        )

    if not np.isfinite(x).all():
        raise ValueError(
            "CNN input contains NaN or infinite values"
        )

    if scaling == "original":
        return x

    if scaling == "unit_rms":

        n_samples, n_channels = x.shape

        scaling_factor = np.sqrt(
            n_samples * n_channels
        )

        scaled_x = x * scaling_factor

        rms = np.sqrt(
            np.mean(scaled_x ** 2)
        )

        if not np.isclose(
            rms,
            1.0,
            rtol=1e-4,
            atol=1e-6
        ):
            raise ValueError(
                f"Unexpected scaled EEG RMS: {rms}"
            )

        return scaled_x

    raise ValueError(
        f"Unknown CNN input scaling: {scaling}"
    )

def prepare(data, i, names, scaling="original"):
    x, e, col, lags = prepare_trial(data, i, selected_channel_names=names,
                                    lag_start_ms=0, lag_end_ms=0)
    e = np.asarray(e, dtype=float)
    if (not np.array_equal(lags, [0]) or x.shape != (12000, len(names))
            or e.shape != (12000, 2) or col not in (0, 1)
            or not np.isfinite(e).all() or not np.any(x)):
        raise ValueError(f"Unexpected trial {i+1}: {x.shape}, {e.shape}, {col}, {lags}")
    # Record original EEG magnitude
    original_sd = x.std()

    # Apply optional CNN-specific scaling
    x = scale_cnn_input(x, scaling)

    # Verify final CNN input magnitude
    final_sd = x.std()

    final_rms = np.sqrt(
        np.mean(x ** 2)
    )

    print(
        f"Trial {i+1}: "
        f"EEG {x.shape}, "
        f"original SD={original_sd:.6f}, "
        f"final SD={final_sd:.6f}, "
        f"RMS={final_rms:.6f}, "
        f"attended column={col}"
    )

    return windows(x), e, col


def score(net, trial):
    x, e, col = trial
    p = predict(net, x).astype(float)
    if p.shape != (len(e),) or not np.isfinite(p).all() or p.std() == 0:
        raise ValueError("Collapsed, nonfinite or misaligned prediction")
    r = np.corrcoef(p, e[:, col])[0, 1]
    result = evaluate_reconstruction(p, e, attended_column=col, fs=20,
                                     decision_window_seconds=2, legacy_behavior=False)
    acc = float(result["accuracy"])
    if not np.isfinite(r) or not 0 <= acc <= 1:
        raise ValueError("Invalid correlation or accuracy")
    return float(r), acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, default=1, choices=range(1, 16))
    parser.add_argument("--outer-fold", type=int, default=1, choices=range(1, 7))
    parser.add_argument("--channels", type=int, default=4, choices=[2,4,6,8,19])
    parser.add_argument("--budget", choices=["low","medium","high"], default="low")
    parser.add_argument("--mode", choices=["check","smoke","tune"], default="check")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--scaling", choices=["original", "unit_rms"], default="original", help="CNN-specific EEG input scaling")
    parser.add_argument("--resume", type=Path, help="Existing pilot folder with matching settings")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data = load_subject(args.subject)
    if (int(data["fs"]) != 20 or len(data["eegTrials"]) != 6
            or CNN_INPUT_SAMPLES != WIDTH or PRIMARY_WINDOW_S != 2):
        raise ValueError("Expected 20 Hz, six trials, 20 input samples and 2s decisions")
    names = montage(args.subject, args.outer_fold, args.channels)
    print("Channels", names, "| reserved trial", args.outer_fold)
    print("CNN input scaling:", args.scaling)
    dev = {
        i: prepare(
            data,
            i - 1,
            names,
            scaling=args.scaling
        )
        for i in range(1, 7)
        if i != args.outer_fold
    }
    first = next(iter(dev.values()))
    # Check both attended-column conventions against the current evaluator.
    for col in (0, 1):
        result = evaluate_reconstruction(first[1][:, col], first[1], attended_column=col,
                                         fs=20, decision_window_seconds=2, legacy_behavior=False)
        print("Identity check", col, result["accuracy"])
        if not np.isclose(result["accuracy"], 1):
            raise ValueError("Inspect constant/tied envelopes or label mapping before training")
    if args.mode == "check":
        return
    root = RESULTS_DIR / "cnn" / "part_d"
    folder = args.resume or (root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + args.mode))
    signature = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name("model.py")):
        signature.update(path.read_bytes())
    for x, e, col in dev.values():
        signature.update(x[:,0,:,0].numpy().tobytes())
        signature.update(e.tobytes())
        signature.update(bytes([int(col)]))
    settings = {
        k: v for k, v in vars(args).items()
        if k != "resume"
    }
    settings.update(selected_channels=";".join(names), torch=str(torch.__version__),
                    signature=signature.hexdigest(), **CNN_BUDGETS[args.budget])
    meta = pd.DataFrame([settings]).to_csv(index=False, lineterminator="\n")
    if args.resume:
        if folder.resolve().parent != root.resolve() or (folder/"settings.csv").read_text() != meta:
            raise ValueError("Wrong resume directory, changed settings, code or development data")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"settings.csv").write_text(meta)
    print("Output", folder, flush=True)
    smoke = args.mode == "smoke"
    rows = []
    for v in list(dev)[:1] if smoke else list(dev):
        ids = [i for i in dev if i != v]
        train = [dev[i] for i in ids]
        seed = args.seed + 100*args.subject + 10*args.outer_fold + v
        for rate in ([0.001] if smoke else RATES):
            done = folder / f"done_{v}_{rate}.csv"
            if done.exists():
                rows.append(pd.read_csv(done).iloc[0].to_dict())
                print("Resumed", done.name, flush=True)
                continue
            start = time.perf_counter()
            history, epoch = fit(train, CNN_BUDGETS[args.budget], rate, seed,
                                 2 if smoke else MAX_EPOCHS, dev[v], score)
            seconds = time.perf_counter() - start
            pd.DataFrame(history).to_csv(folder / f"val{v}_lr{rate}.csv", index=False)
            best = history[epoch-1]
            rows.append(dict(validation=v, train_probe=ids[0], seed=seed, rate=rate,
                             seconds=seconds, epochs_run=len(history), **best))
            tmp = done.with_suffix(".tmp")
            pd.DataFrame([rows[-1]]).to_csv(tmp, index=False)
            tmp.replace(done)
            pd.DataFrame(rows).to_csv(folder / "fits.csv", index=False)
            print(f"Val {v} lr={rate} best epoch={epoch} r={best['val_r']:.4f} "
                  f"2s={best['val_acc2']:.2%} elapsed={seconds:.1f}s", flush=True)
    if smoke:
        return
    summary = pd.DataFrame(rows).groupby("rate").agg(
        mean_r=("val_r","mean"), mean_acc2=("val_acc2","mean"),
        refit_epochs=("epoch","median"), folds=("validation","nunique"))
    summary = summary.sort_values("mean_r", ascending=False, kind="stable")
    summary.to_csv(folder / "tuning.csv")
    print(summary)
    print("First row gives refit settings. No outer evaluation performed.")


if __name__ == "__main__":
    main()
