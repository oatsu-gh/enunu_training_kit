"""utils/select_lf0_epoch.py の test。"""

import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
import torch
import yaml
from hydra.utils import instantiate
from nnsvs.train_util import recalibrate_batch_norm
from omegaconf import OmegaConf
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils import select_lf0_epoch as sel

KIT_ROOT = Path(__file__).resolve().parents[1]
IN_DIM, SIZES = 6, [4, 1, 1, 3]  # 入力: 0 = 休符、5 = 楽譜の lf0


def _model_config() -> dict[str, Any]:
    def ffconvlstm(in_dim: int, out_dim: int) -> dict[str, Any]:
        return {
            '_target_': 'nnsvs.model.FFConvLSTM',
            'in_dim': in_dim,
            'ff_hidden_dim': 4,
            'conv_hidden_dim': 4,
            'lstm_hidden_dim': 4,
            'num_lstm_layers': 1,
            'dropout': 0.0,
            'out_dim': out_dim,
        }

    lf0_params = {
        'in_lf0_min': 5.0,
        'in_lf0_max': 6.0,
        'out_lf0_mean': 5.5,
        'out_lf0_scale': 0.2,
    }
    net_g = {
        '_target_': 'nnsvs.acoustic_models.NPSSMDNMultistreamParametricModel',
        'in_dim': IN_DIM,
        'out_dim': sum(SIZES),
        'stream_sizes': SIZES,
        'reduction_factor': 4,
        'in_rest_idx': 0,
        'in_lf0_idx': 5,
        'out_lf0_idx': 4,
        'vuv_model_bap_conditioning': False,
        'vuv_model_mgc_conditioning': True,
        'lf0_model': {
            '_target_': 'nnsvs.acoustic_models.BiLSTMResF0NonAttentiveDecoder',
            'in_dim': IN_DIM,
            'out_dim': 1,
            'ff_hidden_dim': 8,
            'conv_hidden_dim': 8,
            'lstm_hidden_dim': 4,
            'num_lstm_layers': 1,
            'decoder_layers': 1,
            'decoder_hidden_dim': 8,
            'prenet_layers': 0,
            'reduction_factor': 4,
            'downsample_by_conv': True,
            'in_lf0_idx': 5,
            'out_lf0_idx': 0,
            **lf0_params,
        },
        'mgc_model': ffconvlstm(IN_DIM + 1, SIZES[0]),
        'bap_model': ffconvlstm(IN_DIM + 1, SIZES[3]),
        'vuv_model': ffconvlstm(IN_DIM + SIZES[0] + 1, 1),
        **lf0_params,
    }
    return {'stream_sizes': SIZES, 'num_windows': 1, 'netG': net_g}


def _make_inputs(root: Path) -> tuple[Path, Path]:
    """学習済み model の exp dir と、正規化済み特徴量の dump を作る。"""
    exp, norm = root / 'exp', root / 'norm'
    exp.mkdir()
    config = _model_config()
    (exp / 'model.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    for epoch in (1, 2, 3):
        torch.manual_seed(epoch)
        model = instantiate(OmegaConf.create(config).netG)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                torch.nn.init.constant_(m.weight, 1.0)
                m.register_buffer('running_var', torch.full((m.num_features,), 1e4))
        checkpoint = {'state_dict': model.state_dict(), 'epoch': epoch}
        for name in (f'epoch{epoch:04d}', 'latest'):
            torch.save(checkpoint, exp / f'{name}.pth')

    rng = np.random.default_rng(0)
    for split, num in [('train_no_dev', 4), ('dev', 5)]:
        for d in ('in_acoustic', 'out_acoustic'):
            (norm / split / d).mkdir(parents=True)
        for i in range(num):
            n = 700 + i if i else 100  # 最初の発話は短いので使わない
            x = rng.random((n, IN_DIM)).astype(np.float32)
            x[:, 0] = np.arange(n) < 50
            x[:, 5] = 0.4 + 0.1 * (np.arange(n) // 150 % 2)  # 0.75 s ごとに 173 cent の跳躍
            y = rng.normal(size=(n, sum(SIZES))).astype(np.float32)
            y[:, 4] = (
                2.5 + np.sin(2 * np.pi * 6 * np.arange(n) / sel.FS) * 0.1
            )  # 楽譜から大きく外す
            y[:, 5] = 1.0
            for d, v in (('in_acoustic', x), ('out_acoustic', y)):
                np.save(norm / split / d / f'song__seg{i:02d}-feats.npy', v)
    in_org = np.tile(np.array([[0.0], [1.0]]), (1, IN_DIM))
    in_org[:, 5] += 5  # 楽譜の lf0 は 5-6
    joblib.dump(MinMaxScaler().fit(in_org), norm / 'in_acoustic_scaler.joblib')
    out_scaler = StandardScaler().fit(rng.random((5, sum(SIZES))))
    out_scaler.mean_ = np.r_[np.zeros(4), 5.5, 0.5, np.zeros(3)]
    out_scaler.scale_ = np.r_[np.ones(4), 0.2, 0.5, np.ones(3)]
    joblib.dump(out_scaler, norm / 'out_acoustic_scaler.joblib')
    return exp, norm


def _run(*args: object) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, KIT_ROOT / 'utils' / 'select_lf0_epoch.py', *args, '--device', 'cpu']
    return subprocess.run(list(map(str, cmd)), check=False, capture_output=True, text=True)


def test_select_lf0_epoch(tmp_path: Path) -> None:
    exp, norm = _make_inputs(tmp_path)
    before = {p.name for p in exp.iterdir()}
    result = _run(exp, norm, '--num_seeds', 1, '--num_bn_batches', 2, '--num_candidates', 2)
    assert result.returncode == 0, result.stderr
    report = (exp / 'lf0_epoch_select.md').read_text(encoding='utf-8')
    assert 'dev 4 区間 x 1 seed' in report
    paths = sorted(exp.glob('lf0_epoch*.pth'))
    assert 1 <= len(paths) <= 2
    assert {p.name for p in exp.iterdir()} - before == {
        'lf0_epoch_select.md',
        *(p.name for p in paths),
    }

    base = torch.load(exp / 'latest.pth')['state_dict']
    model = instantiate(OmegaConf.load(exp / 'model.yaml').netG)
    for path in paths:
        assert f'`{path.name}`' in report
        checkpoint = torch.load(path, weights_only=True)
        epoch = checkpoint['lf0_epoch']
        assert (checkpoint['epoch'], path.name) == (3, f'lf0_epoch{epoch:04d}.pth')
        lf0 = torch.load(exp / f'epoch{epoch:04d}.pth')['state_dict']
        for k, v in checkpoint['state_dict'].items():
            if 'running_' in k or 'num_batches' in k:
                continue
            assert torch.equal(v, (lf0 if k.startswith('lf0_model.') else base)[k])
        # すべての BatchNorm の統計が、その checkpoint の重みでの取り直しと一致する
        model.load_state_dict(checkpoint['state_dict'])
        batches = sel.load_batches(norm / 'train_no_dev', 2)
        assert recalibrate_batch_norm(model, batches, torch.device('cpu')) > 0
        for k, v in model.state_dict().items():
            torch.testing.assert_close(checkpoint['state_dict'][k], v, msg=k)


def test_keep_batch_norm_statistics(tmp_path: Path) -> None:
    """既定では、学習時に全データで取った checkpoint の BatchNorm の統計を変えない。"""
    exp, norm = _make_inputs(tmp_path)
    result = _run(exp, norm, '--num_seeds', 1, '--num_candidates', 1)
    assert result.returncode == 0, result.stderr
    (path,) = exp.glob('lf0_epoch*.pth')
    checkpoint = torch.load(path, weights_only=True)
    lf0 = torch.load(exp / f'epoch{checkpoint["lf0_epoch"]:04d}.pth')['state_dict']
    base = torch.load(exp / 'latest.pth')['state_dict']
    for k, v in checkpoint['state_dict'].items():
        assert torch.equal(v, (lf0 if k.startswith('lf0_model.') else base)[k]), k


def test_no_lf0_model(tmp_path: Path) -> None:
    config = {'stream_sizes': [4], 'netG': {'_target_': 'nnsvs.model.FFConvLSTM'}}
    (tmp_path / 'model.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    with pytest.raises(SystemExit, match='lf0_model を持たない'):
        sel.load_model(tmp_path, 'latest.pth')


def test_find_epochs(tmp_path: Path) -> None:
    for name in ('epoch0010', 'epoch0020', 'lf0_epoch0010', 'epoch0010_postnet', 'latest'):
        (tmp_path / f'{name}.pth').touch()
    assert list(sel.find_epochs(tmp_path, None)) == [10, 20]
    with pytest.raises(SystemExit, match='epoch \\[30\\]'):
        sel.find_epochs(tmp_path, [10, 30])
    with pytest.raises(SystemExit, match='2 つ以上'):
        sel.find_epochs(tmp_path, [10])


def _metrics(**kwargs: float) -> dict[str, float]:
    base = {'off': 20, 'off50': 10, 'shape': 0.7, 'over': 80, 'prep': 60, 'scoop': 80}
    return base | {'scoop_r': 0.5, 'vib': 30, 'depth': 40, 'vib_f1': 0.8} | kwargs


def test_selection_rule() -> None:
    gt = _metrics(shape=1, scoop_r=1, vib_f1=1)
    metrics = {
        10: _metrics(off=25, shape=0.9),  # 音痴。場所の基準の最良にも使わない
        20: _metrics(shape=0.65),  # 場違い
        30: _metrics(shape=0.67),
        40: _metrics(over=60, scoop=120),  # 大きさがずれる
        50: _metrics(shape=0.69, over=70),
    }
    results = sel.compare(metrics, gt)
    assert [r.epoch for r in results if not r.stable] == [10]
    assert [r.epoch for r in results if r.eligible] == [30, 40, 50]
    selected = sel.select(results, 3)
    assert selected == [30, 50, 40]
    table = sel.make_table(results, gt, selected).split('\n')
    assert table[2].startswith('| GT |')
    assert table[3].startswith('| 10 |') and table[3].endswith('| x | o |  |')
    assert table[4].endswith('| o | x |  |')
    assert table[5].endswith('| o | o | 1 |')
    assert len({line.count('|') for line in table}) == 1

    assert sel.select(sel.compare({10: metrics[10]}, gt), 3) == []
