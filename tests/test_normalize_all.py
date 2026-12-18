"""nnsvs_scripts/normalize_all.py が nnsvs の fit_scaler + preprocess_normalize と bit 一致するか。"""

import subprocess
import sys
from pathlib import Path

import numpy as np

KIT_ROOT = Path(__file__).resolve().parents[1]
SETS = ('train_no_dev', 'dev')


def _make_dump(org: Path) -> None:
    rng = np.random.default_rng(0)
    for s in SETS:
        for k in range(3):
            n = 50 + 10 * k
            for name, dim in (('in_acoustic', 5), ('out_acoustic', 4)):
                d = org / s / name
                d.mkdir(parents=True, exist_ok=True)
                x = rng.standard_normal((n, dim)).astype(np.float32)
                if name == 'out_acoustic':
                    x[:, 3] = 0.5  # std 0 -> min_std
                np.save(d / f'u{k}-feats.npy', x)
            np.save(
                org / s / 'out_acoustic' / f'u{k}-wave.npy',
                rng.standard_normal(100).astype(np.float32),
            )


def _nnsvs(module: str, cwd: Path, *args: str) -> None:
    cmd = [sys.executable, '-m', f'nnsvs.bin.{module}', *args, 'hydra.run.dir=.', 'verbose=0']
    subprocess.run(cmd, check=True, cwd=cwd, capture_output=True)


def test_normalize_all_matches_nnsvs(tmp_path: Path) -> None:
    org = tmp_path / 'org'
    _make_dump(org)
    subprocess.run(
        [
            sys.executable,
            str(KIT_ROOT / 'nnsvs_scripts' / 'normalize_all.py'),
            str(org),
            str(tmp_path / 'new'),
            '--sets',
            *SETS,
            '--llsm',
        ],
        check=True,
        capture_output=True,
    )
    ref = tmp_path / 'ref'
    for inout, typ in (('in', 'acoustic'), ('out', 'acoustic')):
        name = f'{inout}_{typ}'
        train = org / 'train_no_dev' / name
        lst = tmp_path / f'{name}.txt'
        # feature_generation.sh と同じく find の順
        find = subprocess.run(
            ['find', str(train), '-name', '*feats.npy'], check=True, capture_output=True, text=True
        )
        lst.write_text(find.stdout)
        cls = 'MinMaxScaler' if inout == 'in' else 'StandardScaler'
        scaler = tmp_path / f'{name}_scaler.joblib'
        extra = ['min_std=1e-3'] if name == 'out_acoustic' else []
        _nnsvs(
            'fit_scaler',
            tmp_path,
            f'list_path={lst}',
            f'scaler._target_=sklearn.preprocessing.{cls}',
            f'out_path={scaler}',
            *extra,
        )
        assert scaler.read_bytes() == (tmp_path / 'new' / scaler.name).read_bytes()
        for s in SETS:
            _nnsvs(
                'preprocess_normalize',
                tmp_path,
                f'in_dir={org / s / name}',
                f'scaler_path={scaler}',
                f'out_dir={ref / s / name}',
                'num_workers=1',
            )
    ref_files = sorted(p.relative_to(ref) for p in ref.rglob('*.npy'))
    assert len(ref_files) == 2 * 3 * 2 + 2 * 3
    for rel in ref_files:
        assert (ref / rel).read_bytes() == (tmp_path / 'new' / rel).read_bytes(), rel
