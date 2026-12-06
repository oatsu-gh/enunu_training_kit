#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
model config の hed 依存の値 (in_dim, in_lf0_idx) を dump と hed から求め、hydra の override として出力する。

- in_dim: netG.in_dim を dump の入力次元に合わせ、netG 以下の in_dim のうち
  [netG.in_dim, netG.in_dim + 128) にある値 (入力特徴量 + lf0 / mgc など) を同じだけずらす。
  1026 (encoder.out_dim + 2) や 60 (mgc) などの hed に依存しない値は変えない。
- in_lf0_idx: hed の CQS のうち /E: の音高 (current note pitch) の index。
  netG.in_lf0_idx と同じ値の in_lf0_idx をすべて置き換え、data.in_lf0_idx も出力する。
- in_ph_start_idx / in_ph_end_idx は nnsvs が hed から自動算出する (null にしておく)。

usage: python utils/model_dim_overrides.py <model.yaml> <dump_in_dir> [--question_path <hed>]
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from nnmnkwii.io import hts

# hed に依存する in_dim の範囲 (netG.in_dim からの差)
MAX_OFFSET = 128


def get_in_lf0_idx(question_path: str | Path) -> int:
    """hed から current note pitch (CQS の /E:(\\NOTE)) の入力特徴量 index を求める。"""
    binary_dict, numeric_dict = hts.load_question_set(str(question_path), append_hat_for_LL=False)
    for i, (_, regex) in enumerate(numeric_dict.values()):
        if regex.pattern.startswith('/E:') and '[A-Z]' in regex.pattern:
            return len(binary_dict) + i
    raise ValueError(f'current note pitch (/E:) の CQS が {question_path} にありません')


def get_dump_in_dim(dump_in_dir: str | Path) -> int:
    """dump の入力特徴量の次元を返す。"""
    path = next(Path(dump_in_dir).glob('*-feats.npy'), None)
    if path is None:
        raise FileNotFoundError(f'{dump_in_dir} に *-feats.npy がありません')
    return int(np.load(path, mmap_mode='r').shape[1])


def _walk(node: object, path: str):  # noqa: ANN202
    """(key path, key, value) を再帰的に列挙する。"""
    if isinstance(node, dict):
        for k, v in node.items():
            yield f'{path}.{k}', k, v
            yield from _walk(v, f'{path}.{k}')


def get_overrides(model: dict, in_dim: int, in_lf0_idx: int | None) -> list[str]:
    """model config を dump の次元と hed に合わせる hydra override を返す。"""
    net_g = model['netG']
    overrides = []
    base = net_g.get('in_dim')
    if isinstance(base, int):
        delta = in_dim - base
        for path, key, value in _walk(net_g, 'model.netG'):
            in_range = isinstance(value, int) and base <= value < base + MAX_OFFSET
            if key == 'in_dim' and in_range and delta != 0:
                overrides.append(f'{path}={value + delta}')
    old_lf0 = net_g.get('in_lf0_idx')
    if in_lf0_idx is not None and isinstance(old_lf0, int):
        for path, key, value in _walk(net_g, 'model.netG'):
            if key == 'in_lf0_idx' and value == old_lf0 and value != in_lf0_idx:
                overrides.append(f'{path}={in_lf0_idx}')
        overrides.append(f'data.in_lf0_idx={in_lf0_idx}')
    # netG 自身の in_dim / in_lf0_idx を先頭に出す (ログの読みやすさのため)
    return sorted(overrides, key=lambda s: s.count('.'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_yaml', type=Path)
    parser.add_argument('dump_in_dir', type=Path)
    parser.add_argument('--question_path', type=Path, default=None)
    args = parser.parse_args()
    if not args.model_yaml.exists():
        return  # nnsvs 同梱の config などは対象外
    model = yaml.safe_load(args.model_yaml.read_text(encoding='utf-8'))
    in_lf0_idx = get_in_lf0_idx(args.question_path) if args.question_path else None
    print(' '.join(get_overrides(model, get_dump_in_dim(args.dump_in_dir), in_lf0_idx)))


if __name__ == '__main__':
    main()
