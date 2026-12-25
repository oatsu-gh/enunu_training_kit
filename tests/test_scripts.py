"""nnsvs_scripts / utils の Python スクリプトの smoke test。"""

import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
import yaml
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


@pytest.mark.parametrize('feature_type', ['llsm', 'world'])
def test_edit_packed_model_config_src_smoothing(tmp_path: Path, feature_type: str) -> None:
    path = tmp_path / 'config.yaml'
    path.write_text('sample_rate: 48000\n', encoding='utf-8')
    text = edit_packed_model_config.main(path, KIT_ROOT / 'pyproject.toml', feature_type)
    assert ('src_smoothing_cutoff: 10' in text) == (feature_type == 'llsm')
    config = yaml.safe_load(text)
    assert config.get('src_smoothing_cutoff') == (10 if feature_type == 'llsm' else None)


@pytest.mark.parametrize(
    ('synthesis', 'expected'), [('llsm_gv_wavehax', None), ('llsm_wavehax', 'none')]
)
def test_edit_packed_model_config_post_filter(
    tmp_path: Path, synthesis: str, expected: str | None
) -> None:
    path = tmp_path / 'config.yaml'
    path.write_text('sample_rate: 48000\n', encoding='utf-8')
    conf = KIT_ROOT / f'conf/synthesis/synthesis/{synthesis}.yaml'
    text = edit_packed_model_config.main(path, KIT_ROOT / 'pyproject.toml', 'llsm', conf)
    assert yaml.safe_load(text).get('post_filter_type') == expected


def _make_pack_inputs(root: Path) -> dict[str, str]:
    """pack_model.sh に渡す最小の exp / dump_norm / config.yaml を作る。"""
    rng = np.random.default_rng(0)
    norm, exp, dst = root / 'norm', root / 'exp', root / 'packed'
    norm.mkdir()
    dst.mkdir()
    scalers = {'timelag', 'duration', 'acoustic'}
    for typ in scalers:
        joblib.dump(MinMaxScaler().fit(rng.random((5, 3))), norm / f'in_{typ}_scaler.joblib')
        joblib.dump(StandardScaler().fit(rng.random((5, 3))), norm / f'out_{typ}_scaler.joblib')
    for name in ('timelag', 'duration', 'acoustic', 'nucleus_timing'):
        (exp / name).mkdir(parents=True)
        torch.save(
            {'state_dict': {'w': torch.zeros(2)}, 'optimizer_state': {}}, exp / name / 'latest.pth'
        )
        (exp / name / 'model.yaml').write_text('netG: {}\n', encoding='utf-8')
    for f in ('in_nucleus_timing_scaler.joblib', 'out_nucleus_timing_scaler.joblib'):
        joblib.dump(StandardScaler().fit(rng.random((5, 3))), exp / 'nucleus_timing' / f)
    (exp / 'nucleus_timing' / 'out_nucleus_timing_role_stats.json').write_text(
        '{}', encoding='utf-8'
    )
    (root / 'qst.hed').write_text('QS "x"\n', encoding='utf-8')
    (dst / 'config.yaml').write_text('sample_rate: 48000\n', encoding='utf-8')
    return {
        'PYTHON_EXE': sys.executable,
        'NNSVS_COMMON_ROOT': str(SCRIPTS),
        'question_path': str(root / 'qst.hed'),
        'dst_dir': str(dst),
        'dump_norm_dir': str(norm),
        'expdir': str(exp),
        'timelag_model': 'timelag',
        'duration_model': 'duration',
        'acoustic_model': 'acoustic',
        'nucleus_timing_model': 'nucleus_timing',
        'timelag_eval_checkpoint': 'latest.pth',
        'duration_eval_checkpoint': 'latest.pth',
        'acoustic_eval_checkpoint': 'latest.pth',
        'nucleus_timing_eval_checkpoint': 'latest.pth',
    }


@pytest.mark.parametrize('use_nucleus_timing', ['true', 'false'])
def test_pack_model_nucleus_timing(tmp_path: Path, use_nucleus_timing: str) -> None:
    env = _make_pack_inputs(tmp_path) | {'use_nucleus_timing': use_nucleus_timing}
    subprocess.run(
        ['bash', '-ec', '. "$NNSVS_COMMON_ROOT/pack_model.sh"'],
        check=True,
        env=env,
        capture_output=True,
    )
    dst = tmp_path / 'packed'
    config = (dst / 'config.yaml').read_text(encoding='utf-8')
    assert (dst / 'acoustic_model.pth').is_file()
    assert (dst / 'timelag_model.yaml').is_file()
    if use_nucleus_timing == 'true':
        files = {p.name for p in (dst / 'nucleus_timing').iterdir()}
        assert files == {
            'model.pth',
            'model.yaml',
            'in_nucleus_timing_scaler.joblib',
            'out_nucleus_timing_scaler.joblib',
            'out_nucleus_timing_role_stats.json',
        }
        assert 'nucleus_timing:\n    dir: nucleus_timing\n    checkpoint: model.pth' in config
    else:
        assert not (dst / 'nucleus_timing').exists()
        assert 'nucleus_timing' not in config
