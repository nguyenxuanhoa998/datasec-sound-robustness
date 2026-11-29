"""Train the three Midterm models locally (same recipe as notebooks/01_midterm_baseline.ipynb).
Usage: python train_seeds.py 43 44                  baseline, extra seeds            -> {model}_seed{s}.pt
       python train_seeds.py --local 42             local control for RQ2 (seed 42)  -> {model}_local_seed42.pt
       python train_seeds.py --specaug 42 43 44     RQ2: SpecAugment during training -> {model}_specaug_seed{s}.pt
       python train_seeds.py --hier 42 43 44     RQ3: multi-task 22 classes + 40 leaf categories -> {model}_hier_seed{s}.pt
Environment: DATASEC_ROOT, CKPT_DIR, CACHE_DIR.
Differences from the Colab run: audio is read with soundfile, resampled once and cached as int16 (speed); log-Mel is computed on the GPU.
SpecAugment (training only, on the normalised log-Mel, fill value 0 = clip mean): 2 frequency masks of width U{0..16} Mel bins and
2 time masks of width U{0..40} frames, drawn per clip. These values were fixed before any evaluation and were not tuned."""
import os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
import datasec_lib as L
from datasec_lib import CFG, DEVICE, ROOT, N_SAMPLES

VARIANT = "hier" if "--hier" in sys.argv else ("specaug" if "--specaug" in sys.argv else ("local" if "--local" in sys.argv else "baseline"))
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
# RQ3 leaf categories: "class/subclass" where a class has sub-folders, otherwise "class/" (12 classes without + 28 subclasses = 40)
leaf_of = idx.label + "/" + idx.subclass.fillna(""); LEAVES = sorted(leaf_of.unique()); l2i = {c: i for i, c in enumerate(LEAVES)}
id2leaf = dict(zip(idx.sample_id, leaf_of.map(l2i)))
Z = {n: np.array([id2leaf[i] for i in split[n].sample_id]) for n in ("train", "val")}
N_OUT = 22 + len(LEAVES) if VARIANT == "hier" else 22      # hier: first 22 logits = macro head, remaining = leaf head (shared backbone)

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
            P.append(model(x).float()[:, :22].argmax(1).cpu().numpy())
    return np.concatenate(P)

SPEC = dict(n_freq=2, F=16, n_time=2, T=40)

def spec_augment(x, rng):                       # x: (B, 1, 128, 345); separate generator, so crops and batch order equal the baseline's
    x = x.clone(); B, _, M, N = x.shape
    for b in range(B):
        for _ in range(SPEC["n_freq"]):
            w = rng.randint(0, SPEC["F"] + 1); f0 = rng.randint(0, M - w + 1); x[b, :, f0:f0 + w, :] = 0
        for _ in range(SPEC["n_time"]):
            w = rng.randint(0, SPEC["T"] + 1); t0 = rng.randint(0, N - w + 1); x[b, :, :, t0:t0 + w] = 0
    return x

def tag(seed):
    if VARIANT == "hier": return f"hier_seed{seed}"
    return f"specaug_seed{seed}" if VARIANT == "specaug" else (f"local_seed{seed}" if VARIANT == "local" else f"seed{seed}")

def train(name, seed):
    L.seed_everything(seed); rng = np.random.RandomState(seed); aug_rng = np.random.RandomState(10000 + seed)
    if DEVICE == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = L.MODELS[name](N_OUT).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG["epochs"]); scaler = torch.amp.GradScaler(enabled=(DEVICE == "cuda"))
    best, bad, hist, t0 = -1, 0, [], time.time(); ckpt = CKPT / f"{name}_{tag(seed)}.pt"; n = len(W["train"])
    for ep in range(CFG["epochs"]):
        model.train(); perm = rng.permutation(n); tl = 0
        for s in range(0, n, CFG["batch_size"]):
            ii = perm[s:s + CFG["batch_size"]]
            x = logmel(batch([W["train"][i] for i in ii], True, rng)); y = torch.from_numpy(Y["train"][ii]).to(DEVICE)
            if VARIANT == "specaug": x = spec_augment(x, aug_rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=(DEVICE == "cuda")):
                out = model(x); loss = F.cross_entropy(out[:, :22], y)
                if VARIANT == "hier": loss = loss + F.cross_entropy(out[:, 22:], torch.from_numpy(Z["train"][ii]).to(DEVICE))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(ii)
        sched.step(); p = predict(model, W["val"]); f1 = f1m(Y["val"], p)
        hist.append(dict(epoch=ep, train_loss=tl / n, val_acc=float((p == Y["val"]).mean()), val_macro_f1=f1))
        print(f"[{name} {tag(seed)}] ep{ep:02d} loss {tl/n:.3f} val_F1 {f1:.3f}", flush=True)
        if f1 > best: best, bad = f1, 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    pd.DataFrame(hist).to_csv(ROOT / f"results/tables/{name}_{tag(seed)}_history.csv", index=False)
    peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else float("nan")
    return time.time() - t0, best, len(hist), peak

if __name__ == "__main__":
    log = []; seeds = [int(a) for a in sys.argv[1:] if not a.startswith("--")]
    for seed in seeds:
        for name in L.MODELS:
            if (CKPT / f"{name}_{tag(seed)}.pt").exists() and (ROOT / f"results/tables/{name}_{tag(seed)}_history.csv").exists(): continue
            t, b, ep, peak = train(name, seed)
            log.append(dict(model=name, variant=VARIANT, seed=seed, train_time_s=round(t), epochs=ep, best_val_macro_f1=round(b, 4), peak_train_vram_MiB=round(peak)))
            pd.DataFrame(log).to_csv(ROOT / f"results/tables/train_log_{VARIANT}_{'_'.join(map(str, seeds))}.csv", index=False)
    print("ALL DONE", VARIANT, seeds, flush=True)
