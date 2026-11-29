"""Exact-copy check: does a block of 2048 consecutive int16 samples of a DataSEC clip appear inside a DataSED recording?"""
import glob, os, time
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
REPO = str(Path(__file__).resolve().parents[1])
SEC = os.environ['DATASEC_ROOT']; SED = os.environ['DATASED_ROOT']     # class folders / folder with SED_wav and SED_ground_truth
idx = pd.read_csv(REPO + '/splits/index.csv')
split = {}
for n in ('train', 'val', 'test'):
    split.update({i: n for i in pd.read_csv(f'{REPO}/splits/split_{n}.csv').sample_id})
V = 2048
anchors = {}   # key -> list of (sample_id, verification block, anchor offset)
usable = 0; t0 = time.time()
for r in idx.itertuples():
    x = sf.read(SEC + '/' + r.path.split('DATASEC/')[1], dtype='int16', always_2d=True)[0][:, 0]
    if len(x) < V + 8: continue
    got = 0
    for frac in (0.25, 0.5, 0.75):                                   # three blocks per clip
        s = int(frac * (len(x) - V)); blk = x[s:s + V]
        p = int(np.argmax(np.abs(blk[:V - 8].astype(np.int32))))
        a = blk[p:p + 4]
        if np.abs(a.astype(np.int32)).max() < 200 or len(set(a.tolist())) < 3: continue
        key = np.frombuffer(a.tobytes(), dtype=np.int64)[0]
        anchors.setdefault(int(key), []).append((r.sample_id, blk.copy(), p)); got += 1
    usable += got > 0
keys = np.sort(np.fromiter(anchors.keys(), dtype=np.int64))
print('DataSEC clips with a usable block', usable, 'of', len(idx), '| anchors', len(keys), round(time.time() - t0), 's', flush=True)
hits = []
for f in sorted(glob.glob(SED + '/SED_wav/*.wav')):
    y = sf.read(f, dtype='int16', always_2d=True)[0]
    for ch in range(y.shape[1]):
        c = np.ascontiguousarray(y[:, ch])
        for off in range(4):
            m = (len(c) - off) // 4
            k = c[off:off + 4 * m].view(np.int64)
            pos = np.searchsorted(keys, k); pos[pos == len(keys)] = 0
            for j in np.nonzero(keys[pos] == k)[0]:
                at = off + 4 * int(j)
                for sid, blk, p in anchors[int(k[j])]:
                    s = at - p
                    if s >= 0 and s + V <= len(c) and np.array_equal(c[s:s + V], blk):
                        hits.append((os.path.basename(f), ch, s / 44100, sid))
h = pd.DataFrame(hits, columns=['sound_name', 'channel', 'time_s', 'sample_id']).drop_duplicates(['sound_name', 'sample_id'])
h['split'] = h.sample_id.map(split); h['label'] = h.sample_id.map(idx.set_index('sample_id').label)
os.makedirs(REPO + '/results/tables', exist_ok=True)
h.to_csv(REPO + '/results/tables/rq5_exact_copies_datasec_in_datased.csv', index=False)
print('matches (file, clip) pairs', len(h), '| DataSEC clips', h.sample_id.nunique(), '| DataSED files', h.sound_name.nunique())
print(h.drop_duplicates('sample_id').split.value_counts().to_dict()); print(h.label.value_counts().head(10).to_dict()); print(round(time.time() - t0), 's')
