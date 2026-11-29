"""Train the three Midterm models with extra seeds (same recipe as notebooks/01_midterm_baseline.ipynb).
Usage: python train_seeds.py 43 44        (env: DATASEC_ROOT, CKPT_DIR, CACHE_DIR)
Differences from the Colab run: audio is read with soundfile, resampled once and cached as int16 (speed); log-Mel is computed on the GPU."""
import os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
import datasec_lib as L
from datasec_lib import CFG, DEVICE, ROOT, N_SAMPLES

DATA_ROOT = Path(os.environ["DATASEC_ROOT"]); CKPT = Path(os.environ.get("CKPT_DIR", ROOT / "checkpoints_local"))
CACHE = Path(os.environ.get("CACHE_DIR", ROOT / "results" / "_wave_cache")); CKPT.mkdir(exist_ok=True, parents=True); CACHE.mkdir(exist_ok=True, parents=True)
idx = pd.read_csv(ROOT / "splits/index.csv"); idx["path"] = [str(DATA_ROOT / p.split("DATASEC/")[1]) for p in idx.path]
classes = sorted(idx.label.unique()); c2i = {c: i for i, c in enumerate(classes)}
split = {n: idx[idx.sample_id.isin(set(pd.read_csv(ROOT / f"splits/split_{n}.csv").sample_id))].reset_index(drop=True) for n in ("train", "val", "test")}

def wave(sid, path):
    f = CACHE / f"{sid}.npy"
    if f.exists():
        try: return np.load(f)
        except Exception: pass                      # partial file from an interrupted run
    w = (L.load_wav(path)[0].numpy() * 32767).clip(-32768, 32767).astype(np.int16); np.save(str(f) + '.tmp.npy', w); os.replace(str(f) + '.tmp.npy', f); return w

W = {}
t0 = time.time()
for n in ("train", "val"):
    W[n] = [wave(int(r.sample_id), r.path) for r in split[n].itertuples()]
print("waveforms cached", round(time.time() - t0), "s", flush=True)
Y = {n: np.array([c2i[c] for c in split[n].label]) for n in ("train", "val")}
logmel = L.LogMel().to(DEVICE)

def batch(ws, train, rng):
    out = np.zeros((len(ws), N_SAMPLES), np.float32)
    for i, w in enumerate(ws):
        T = len(w)
        if T >= N_SAMPLES:
            s = rng.randint(0, T - N_SAMPLES + 1) if train else (T - N_SAMPLES) // 2
            out[i] = w[s:s + N_SAMPLES]
        else: out[i, :T] = w
    return torch.from_numpy(out / 32768.0).to(DEVICE)

def f1m(y, p, k=22):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k); tp = np.diag(cm); den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp); ok = den > 0
    return float((2 * tp[ok] / den[ok]).mean())

@torch.no_grad()
def predict(model, ws):
    model.eval(); P = []; rng = np.random.RandomState(0)
    for s in range(0, len(ws), 64):
        x = logmel(batch(ws[s:s + 64], False, rng))          # log-Mel in fp32, outside autocast (as in training)
        with torch.autocast(DEVICE, enabled=(DEVICE == "cuda")):
            P.append(model(x).float().argmax(1).cpu().numpy())
    return np.concatenate(P)

def train(name, seed):
    L.seed_everything(seed); rng = np.random.RandomState(seed)
    model = L.MODELS[name](22).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG["epochs"]); scaler = torch.amp.GradScaler(enabled=(DEVICE == "cuda"))
    best, bad, hist, t0 = -1, 0, [], time.time(); ckpt = CKPT / f"{name}_seed{seed}.pt"; n = len(W["train"])
    for ep in range(CFG["epochs"]):
        model.train(); perm = rng.permutation(n); tl = 0
        for s in range(0, n, CFG["batch_size"]):
            ii = perm[s:s + CFG["batch_size"]]
            x = logmel(batch([W["train"][i] for i in ii], True, rng)); y = torch.from_numpy(Y["train"][ii]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=(DEVICE == "cuda")): loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(ii)
        sched.step(); p = predict(model, W["val"]); f1 = f1m(Y["val"], p)
        hist.append(dict(epoch=ep, train_loss=tl / n, val_acc=float((p == Y["val"]).mean()), val_macro_f1=f1))
        print(f"[{name} s{seed}] ep{ep:02d} loss {tl/n:.3f} val_F1 {f1:.3f}", flush=True)
        if f1 > best: best, bad = f1, 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    pd.DataFrame(hist).to_csv(ROOT / f"results/tables/{name}_seed{seed}_history.csv", index=False)
    return time.time() - t0, best

if __name__ == "__main__":
    log = []
    for seed in map(int, sys.argv[1:]):
        for name in L.MODELS:
            if (CKPT / f"{name}_seed{seed}.pt").exists() and (ROOT / f"results/tables/{name}_seed{seed}_history.csv").exists(): continue
            t, b = train(name, seed); log.append(dict(model=name, seed=seed, train_time_s=round(t), best_val_macro_f1=round(b, 4)))
            pd.DataFrame(log).to_csv(ROOT / f"results/tables/extra_seeds_train_log_{'_'.join(sys.argv[1:])}.csv", index=False)
