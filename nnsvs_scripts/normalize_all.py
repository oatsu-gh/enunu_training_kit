#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
stage 1 の正規化 (nnsvs.bin.fit_scaler + nnsvs.bin.preprocess_normalize) を 1 process で行う。

nnsvs の script を 24 回 (scaler 6 + normalize 18) 起動すると torch の import と
worker の起動だけで約 2 分かかるため、同じ計算をまとめて行う。出力は bit 一致する。

- scaler: in は MinMaxScaler、out は StandardScaler。train set の *feats.npy を
  `find` と同じ順 (readdir 順) で partial_fit する。out_acoustic は in_acoustic の
  休符 (in_rest_idx 列 <= 0) の frame だけを使う。llsm の out_acoustic は std の下限 1e-3。
- normalize: 各 set の *-feats.npy を変換 (StandardScaler は ±clip で clip)、*-wave.npy は複製。
"""

import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

TYPES = ('timelag', 'duration', 'acoustic', 'postfilter')
SCORE_SIDECAR = 'score_features.yaml'  # = nnsvs.score_features.SIDECAR


def feats_in_find_order(in_dir: Path) -> list[Path]:
    """`find in_dir -name "*feats.npy"` と同じ順の file (直下のみ)。"""
    return [in_dir / e.name for e in os.scandir(in_dir) if e.name.endswith('feats.npy')]


def fit_scaler(
    paths: list[Path],
    inout: str,
    external: Path | None = None,
    min_std: float | None = None,
    in_rest_idx: int = 0,
) -> StandardScaler | MinMaxScaler:
    """nnsvs.bin.fit_scaler と同じ計算。"""
    if external is not None:
        scaler = joblib.load(external)
    else:
        scaler = MinMaxScaler() if inout == 'in' else StandardScaler()
    for path in paths:
        c = np.load(path)
        if 'out_acoustic/' in str(path):
            in_feats = np.load(str(path).replace('out_acoustic/', 'in_acoustic/'))
            c = c[in_feats[:, in_rest_idx] <= 0]
        scaler.partial_fit(c)
    if min_std is not None and isinstance(scaler, StandardScaler):
        scaler.scale_ = np.maximum(np.asarray(scaler.scale_), min_std)
        scaler.var_ = scaler.scale_**2
    return scaler


def normalize_file(
    path: Path, out_dir: Path, scaler: StandardScaler | MinMaxScaler, clip: float
) -> None:
    """nnsvs.bin.preprocess_normalize の 1 file 分 (-wave.npy は複製)。"""
    if path.name.endswith('-wave.npy'):
        np.save(out_dir / path.stem, np.load(path), allow_pickle=False)
        return
    x = np.load(path)
    y = scaler.transform(x)
    if isinstance(scaler, StandardScaler):
        y = np.clip(y, -clip, clip)
    assert x.dtype == y.dtype
    np.save(out_dir / path.stem, y, allow_pickle=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('org_dir', type=Path)
    parser.add_argument('norm_dir', type=Path)
    parser.add_argument('--train_set', default='train_no_dev')
    parser.add_argument('--sets', nargs='+', default=['train_no_dev', 'dev', 'eval'])
    parser.add_argument('--base_norm_dir', type=Path, default=None)
    parser.add_argument('--llsm', action='store_true', help='out_acoustic の std 下限 1e-3')
    parser.add_argument('--clip', type=float, default=10.0)
    parser.add_argument('--num_threads', type=int, default=4)
    args = parser.parse_args(argv)

    args.norm_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for inout in ('in', 'out'):
        for typ in TYPES:
            name = f'{inout}_{typ}'
            train_dir = args.org_dir / args.train_set / name
            if not train_dir.is_dir():
                continue
            external = None
            if args.base_norm_dir is not None:
                external = args.base_norm_dir / f'{name}_scaler.joblib'
            min_std = 1e-3 if args.llsm and name == 'out_acoustic' else None
            scaler = fit_scaler(feats_in_find_order(train_dir), inout, external, min_std)
            scaler_path = args.org_dir / f'{name}_scaler.joblib'
            joblib.dump(scaler, scaler_path)
            shutil.copy(scaler_path, args.norm_dir / scaler_path.name)
            print(f'{scaler_path} -> {args.norm_dir / scaler_path.name}')
            for s in args.sets:
                in_dir, out_dir = args.org_dir / s / name, args.norm_dir / s / name
                out_dir.mkdir(parents=True, exist_ok=True)
                files = [
                    p for p in in_dir.glob('*.npy') if p.name.endswith(('-feats.npy', '-wave.npy'))
                ]
                jobs += [(p, out_dir, scaler) for p in files]
                if (in_dir / SCORE_SIDECAR).exists():
                    shutil.copy(in_dir / SCORE_SIDECAR, out_dir / SCORE_SIDECAR)
                elif (out_dir / SCORE_SIDECAR).exists():
                    (out_dir / SCORE_SIDECAR).unlink()
    with ThreadPoolExecutor(args.num_threads) as ex:
        list(ex.map(lambda a: normalize_file(*a, args.clip), jobs))
    print(f'normalized {len(jobs)} files')


if __name__ == '__main__':
    main()
