"""Train one model per forecast lead time and evaluate it on the test period.

    python train.py --data-dir . --models Proposed --horizons 24 240
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from data_pipeline import N_STATIONS, SUBSETS, WINDOW, build_dataset, forecast_origins
from models import MODELS

HORIZONS = [1, 8, 16, 24, 48, 72, 120, 168, 240]
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
PATIENCE = 10
CLIP_NORM = 5.0


class Samples:
    """Windows gathered on demand from the hourly series."""

    def __init__(self, data, horizon, name, device):
        self.origins = torch.as_tensor(forecast_origins(data, horizon, name), device=device)
        self.horizon = horizon
        self.groups = torch.as_tensor(data.groups, device=device)
        self.steps = torch.arange(-WINDOW + 1, 1, device=device)
        self.pm = torch.tensor(data.pm, device=device)
        self.met = torch.tensor(data.met, device=device)
        low, high = data.pm_range
        target = (data.observed - low) / (high - low)
        self.target = torch.as_tensor(target, dtype=torch.float32, device=device)

    def __len__(self):
        return len(self.origins)

    def batches(self, size, generator=None):
        n = len(self)
        order = torch.arange(n) if generator is None else torch.randperm(n, generator=generator)
        for chunk in order.split(size):
            if generator is not None and len(chunk) < 2:    # batch norm needs two samples
                continue
            origin = self.origins[chunk.to(self.origins.device)]
            hours = origin[:, None] + self.steps
            pm = self.pm[hours][:, :, self.groups].permute(0, 2, 3, 1)
            yield pm, self.met[hours], self.target[origin + self.horizon]


def masked_mae(prediction, target):
    """MAE over the stations that were actually observed at the target hour."""
    valid = ~torch.isnan(target)
    return (prediction[valid] - target[valid]).abs().mean()


@torch.no_grad()
def predict(model, samples, amp):
    model.eval()
    outputs, targets = [], []
    for pm, met, target in samples.batches(256):
        with amp():
            outputs.append(model(pm, met).float())
        targets.append(target)
    return torch.cat(outputs), torch.cat(targets)


def fit(model, train, val, seed, amp):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, waited = np.inf, None, 0
    history = {"train": [], "val": []}
    for _ in range(MAX_EPOCHS):
        model.train()
        losses = []
        for pm, met, target in train.batches(BATCH_SIZE, generator):
            optimizer.zero_grad()
            with amp():
                prediction = model(pm, met)
            loss = masked_mae(prediction.float(), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            losses.append(loss.item())
        val_loss = masked_mae(*predict(model, val, amp)).item()
        history["train"].append(float(np.mean(losses)))
        history["val"].append(val_loss)
        if val_loss < best_loss:
            best_loss, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited == PATIENCE:
                break
    model.load_state_dict(best_state)
    return history


def station_metrics(prediction, observed):
    """Equations (17)-(19), (22) and (23) for each station, in ug/m3."""
    rows = []
    for s in range(N_STATIONS):
        valid = ~np.isnan(observed[:, s])
        y, error = observed[valid, s], prediction[valid, s] - observed[valid, s]
        rmse, mae, spread = np.sqrt(np.mean(error ** 2)), np.mean(np.abs(error)), np.ptp(y)
        rows.append({"station": s + 1, "n": int(valid.sum()),
                     "R2": float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)),
                     "RMSE": float(rmse), "MAE": float(mae),
                     "NRMSE": float(rmse / spread), "NMAE": float(mae / spread)})
    return rows


def persistence(data, horizon):
    """The last value of the input window, carried forward to t + H."""
    origins = forecast_origins(data, horizon, "test")
    low, high = data.pm_range
    return data.pm[origins] * (high - low) + low, data.observed[origins + horizon]


def run(name, horizon, data, seed, device, amp, weights_path=None):
    if name == "Persistence":
        return {"stations": station_metrics(*persistence(data, horizon))}
    torch.manual_seed(seed)
    train, val, test = (Samples(data, horizon, s, device) for s in SUBSETS)
    model = MODELS[name]().to(device)
    history = fit(model, train, val, seed, amp)
    if weights_path:
        torch.save(model.state_dict(), weights_path)
    low, high = data.pm_range
    prediction, target = (x.cpu().numpy() * (high - low) + low for x in predict(model, test, amp))
    return {"samples": [len(train), len(val), len(test)], "history": history,
            "stations": station_metrics(prediction, target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--models", nargs="+", default=["Persistence", *MODELS])
    parser.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    parser.add_argument("--max-gap", type=int, default=24, help="longest gap (h) that is forward-filled")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-weights", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="bfloat16 autocast, faster on recent CPUs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    threads = torch.get_num_threads()
    data = build_dataset(args.data_dir, args.max_gap)
    torch.set_num_threads(threads)      # Numba's parallel DTW changes the shared OpenMP setting
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for horizon in args.horizons:
        for name in args.models:
            path = out / f"{name}_h{horizon}_gap{args.max_gap}_seed{args.seed}.json"
            if path.exists():
                continue
            result = run(name, horizon, data, args.seed, device, amp,
                         path.with_suffix(".pt") if args.save_weights else None)
            path.write_text(json.dumps({"model": name, "horizon": horizon, "max_gap": args.max_gap,
                                        "seed": args.seed, **result}, indent=1))
            mean_r2 = np.mean([row["R2"] for row in result["stations"]])
            epochs = len(result["history"]["val"]) if "history" in result else 0
            print(f"{name:12s} H={horizon:<4d} epochs={epochs:<4d} mean R2 = {mean_r2:.3f}", flush=True)


if __name__ == "__main__":
    main()
