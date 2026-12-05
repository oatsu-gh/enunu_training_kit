"""nnsvs_scripts / utils の Python スクリプトの smoke test。"""

import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from nnsvs.util import get_world_stream_info
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils import edit_packed_model_config

KIT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = KIT_ROOT / 'nnsvs_scripts'


def _run(script: str, *args: str | Path) -> str:
    cmd = [sys.executable, str(SCRIPTS / script), *map(str, args)]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize('scaler_cls', [StandardScaler, MinMaxScaler])
def test_scaler_joblib2npy(tmp_path: Path, scaler_cls: type) -> None:
    path = tmp_path / 'out_acoustic_scaler.joblib'
    joblib.dump(scaler_cls().fit(np.random.default_rng(0).random((10, 4))), path)
    _run('scaler_joblib2npy.py', path, tmp_path / 'npy')
    assert len(list((tmp_path / 'npy').glob('*.npy'))) == (
        3 if scaler_cls is StandardScaler else 2
    )


def test_scaler_joblib2npy_voc(tmp_path: Path) -> None:
    # static_only 特徴量 (prepare_voc_features.sh が --num_windows 1 を渡す)
    dim = sum(get_world_stream_info(48000, 59, num_windows=1))
    path = tmp_path / 'out_acoustic_scaler.joblib'
    joblib.dump(StandardScaler().fit(np.random.default_rng(0).random((10, dim))), path)
    stdout = _run('scaler_joblib2npy_voc.py', path, tmp_path / 'npy', '--num_windows', '1')
    assert 'out_lf0_mean' in stdout
    mean = np.load(tmp_path / 'npy' / 'in_vocoder_scaler_mean.npy')
    assert mean.shape == (dim,)


def test_clean_checkpoint_state(tmp_path: Path) -> None:
    src, dst = tmp_path / 'in.pth', tmp_path / 'out.pth'
    torch.save({'state_dict': {'w': torch.zeros(2)}, 'optimizer_state': {}}, src)
    _run('clean_checkpoint_state.py', src, dst)
    assert set(torch.load(dst, weights_only=False)) == {'state_dict'}


def test_edit_packed_model_config(tmp_path: Path) -> None:
    path = tmp_path / 'config.yaml'
    path.write_text('sample_rate: 48000\n', encoding='utf-8')
    text = edit_packed_model_config.main(path, KIT_ROOT / 'pyproject.toml')
    assert text.startswith('# ENUNU Training Kit version\netk_version: ')
    assert 'sample_rate: 48000' in text
