import os
import re
import datetime
from glob import glob

import numpy as np
import torch
from torch.utils.data import Dataset
import rasterio
from rasterio.enums import Resampling


IMG_SIZE = 128
MAX_SEQ_LEN = 30
S2_BANDS = ['B02', 'B03', 'B04', 'B08']
S1_POLS = ['VV', 'VH']
N_S2 = len(S2_BANDS)
N_S1 = len(S1_POLS)
TOTAL_CHANNELS = N_S2 + N_S1


def normalise(arr):
    arr = np.nan_to_num(arr, nan=0., posinf=0., neginf=0.)
    if arr.max() == arr.min():
        return np.zeros_like(arr)
    p2, p98 = np.percentile(arr, [2, 98])
    arr = np.clip(arr, p2, p98)
    return ((arr - arr.min()) / (arr.max() - arr.min() + 1e-8)).astype(np.float32)


def load_tif_resized(path, size=IMG_SIZE):
    if path is None or not os.path.exists(path):
        return np.zeros((size, size), dtype=np.float32)
    try:
        with rasterio.open(path) as src:
            arr = src.read(1, out_shape=(size, size),
                           resampling=Resampling.bilinear).astype(np.float32)
        return normalise(arr)
    except Exception:
        return np.zeros((size, size), dtype=np.float32)


def parse_s1_filename(fname):
    m = re.search(r'_(\d{8})T\d{6}_', fname)
    if not m:
        return None, None
    raw = m.group(1)
    date = f'{raw[:4]}-{raw[4:6]}-{raw[6:8]}'
    pol = None
    for p in ['VH', 'VV']:
        if fname.upper().endswith(f'_{p}.TIF'):
            pol = p
            break
    return date, pol


def parse_s2_filename(fname):
    band = None
    for b in ['B02', 'B03', 'B04', 'B08', 'B11', 'B12']:
        if b.upper() in fname.upper():
            band = b
            break
    date = None
    m = re.search(r'(\d{4})-(\d{2})-(\d{2})', fname)
    if m:
        date = f'{m.group(1)}-{m.group(2)}-{m.group(3)}'
    else:
        m2 = re.search(r'(\d{8})', fname)
        if m2:
            d = m2.group(1)
            date = f'{d[:4]}-{d[4:6]}-{d[6:8]}'
    return date, band


def scan_sequences(data_root):
    seq_ids = sorted([
        d for d in os.listdir(data_root)
        if d.isdigit() and os.path.isdir(os.path.join(data_root, d))
    ])
    seq_file_map = {}
    for sid in seq_ids:
        sf = os.path.join(data_root, sid)
        tifs = glob(os.path.join(sf, '*.tif'))
        s1_map, s2_map = {}, {}
        for fpath in tifs:
            fname = os.path.basename(fpath)
            if fname.startswith('S1') or '_corrected_' in fname:
                date, pol = parse_s1_filename(fname)
                if date and pol:
                    s1_map.setdefault(date, {})[pol] = fpath
            elif any(b.upper() in fname.upper() for b in ['B02', 'B03', 'B04', 'B08', 'B11', 'B12']):
                date, band = parse_s2_filename(fname)
                if band:
                    key = date if date else 'series'
                    s2_map.setdefault(key, {})[band] = fpath
        seq_file_map[sid] = {'S1': s1_map, 'S2': s2_map}
    return seq_ids, seq_file_map


def build_aligned_sequences(seq_ids, seq_file_map, data_root, min_timesteps=2):
    sequences = []
    for sid in seq_ids:
        s1_map = seq_file_map[sid]['S1']
        s2_map = seq_file_map[sid]['S2']
        s1_dates = sorted(s1_map.keys())
        s2_real = sorted(k for k in s2_map if re.match(r'\d{4}-\d{2}-\d{2}', k))
        has_series = 'series' in s2_map
        if not s1_dates:
            continue
        ref_dates = s1_dates
        aligned, s2_refs, s1_refs = [], [], []
        for d in ref_dates:
            if d in s2_map:
                s2_ref = d
            else:
                s2_ref = None
                best_delta = 999
                try:
                    d_dt = datetime.date.fromisoformat(d)
                    for sd in s2_real:
                        delta = abs((datetime.date.fromisoformat(sd) - d_dt).days)
                        if delta < best_delta:
                            best_delta = delta
                            s2_ref = sd
                    if best_delta > 15:
                        s2_ref = 'series' if has_series else None
                except ValueError:
                    s2_ref = 'series' if has_series else None
            aligned.append(d)
            s1_refs.append(d)
            s2_refs.append(s2_ref)
        if len(aligned) < min_timesteps:
            continue
        sequences.append({
            'seq_id': sid,
            'folder': os.path.join(data_root, sid),
            'dates': aligned,
            'labels': [0] * len(aligned),
            's1_refs': s1_refs,
            's2_refs': s2_refs,
            's1_map': s1_map,
            's2_map': s2_map,
        })
    return sequences


def load_frame(s1_map, s2_map, s1_ref, s2_ref):
    s2_channels = []
    s2_entry = s2_map.get(s2_ref, {}) if s2_ref else {}
    for b in S2_BANDS:
        fp = s2_entry.get(b)
        s2_channels.append(load_tif_resized(fp) if fp else
                           np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32))
    s1_channels = []
    s1_entry = s1_map.get(s1_ref, {}) if s1_ref else {}
    for p in S1_POLS:
        fp = s1_entry.get(p)
        s1_channels.append(load_tif_resized(fp) if fp else
                           np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32))
    return np.stack(s2_channels + s1_channels, axis=-1)


def sequence_to_tensor(seq):
    T = len(seq['dates'])
    frames = [
        load_frame(seq['s1_map'], seq['s2_map'],
                   seq['s1_refs'][t], seq['s2_refs'][t])
        for t in range(T)
    ]
    seq_arr = np.stack(frames, 0)
    lbl_arr = np.array(seq.get('labels', [0] * T), dtype=np.int64)

    if T < MAX_SEQ_LEN:
        pad = MAX_SEQ_LEN - T
        seq_arr = np.pad(seq_arr, ((0, pad), (0, 0), (0, 0), (0, 0)))
        lbl_arr = np.pad(lbl_arr, (0, pad), constant_values=-100)
        mask = np.zeros(MAX_SEQ_LEN, dtype=np.float32)
        mask[:T] = 1.
    else:
        seq_arr = seq_arr[:MAX_SEQ_LEN]
        lbl_arr = lbl_arr[:MAX_SEQ_LEN]
        mask = np.ones(MAX_SEQ_LEN, dtype=np.float32)

    seq_t = torch.from_numpy(seq_arr).permute(0, 3, 1, 2).float()
    lbl_t = torch.from_numpy(lbl_arr).long()
    mask_t = torch.from_numpy(mask).float()
    return seq_t, lbl_t, mask_t


class FloodSequenceDataset(Dataset):
    def __init__(self, sequences, max_len=MAX_SEQ_LEN, augment=False):
        self.sequences = sequences
        self.max_len = max_len
        self.augment = augment

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        T = len(seq['dates'])
        frames = [
            load_frame(seq['s1_map'], seq['s2_map'],
                       seq['s1_refs'][t], seq['s2_refs'][t])
            for t in range(T)
        ]
        seq_arr = np.stack(frames, 0)
        lbl_arr = np.array(seq.get('labels', [0] * T), dtype=np.int64)

        if T < self.max_len:
            pad = self.max_len - T
            seq_arr = np.pad(seq_arr, ((0, pad), (0, 0), (0, 0), (0, 0)))
            lbl_arr = np.pad(lbl_arr, (0, pad), constant_values=-100)
            mask = np.zeros(self.max_len, dtype=np.float32)
            mask[:T] = 1.
        else:
            seq_arr = seq_arr[:self.max_len]
            lbl_arr = lbl_arr[:self.max_len]
            mask = np.ones(self.max_len, dtype=np.float32)

        seq_t = torch.from_numpy(seq_arr).permute(0, 3, 1, 2).float()
        lbl_t = torch.from_numpy(lbl_arr).long()
        mask_t = torch.from_numpy(mask).float()

        if self.augment and np.random.rand() > 0.5:
            seq_t = torch.flip(seq_t, dims=[-1])

        return seq_t, lbl_t, mask_t
