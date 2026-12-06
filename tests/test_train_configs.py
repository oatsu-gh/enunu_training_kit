"""early stopping 付きの学習設定が nnsvs の hydra config として合成できるかの test。"""

from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize_config_module

KIT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((KIT_ROOT / 'config.yaml').read_text(encoding='utf-8'))


def _compose(module: str, conf_dir: str, overrides: list[str]):  # noqa: ANN202
    search = (KIT_ROOT / 'conf' / conf_dir).as_uri()
    with initialize_config_module(module, version_base=None):
        return compose('config', overrides=[f'hydra.searchpath=[{search}]', *overrides])


@pytest.mark.parametrize(
    ('module', 'conf_dir', 'key'),
    [
        ('nnsvs.bin.conf.train', 'train/timelag', 'timelag'),
        ('nnsvs.bin.conf.train', 'train/duration', 'duration'),
        ('nnsvs.bin.conf.train', 'train/nucleus_timing', 'nucleus_timing'),
    ],
)
def test_default_timing_train_config(module: str, conf_dir: str, key: str) -> None:
    overrides = [f'train={CONFIG[f"{key}_train"]}']
    if key == 'nucleus_timing':
        overrides += [
            f'model={CONFIG["nucleus_timing_model"]}',
            f'data={CONFIG["nucleus_timing_data"]}',
        ]
    config = _compose(module, conf_dir, overrides)
    assert config.train.early_stopping.patience == 150
    assert config.train.nepochs == 1000
    if key == 'nucleus_timing':
        assert config.train.feats_criterion == 'laplace'
        assert config.train.optim.optimizer.name == 'Adam'
        assert config.model.netG.out_dim == 2


def test_acoustic_train_config() -> None:
    # diffusion (既定): early stopping なし、非 diffusion (llsm など): patience 30
    config = _compose(
        'nnsvs.bin.conf.train_acoustic', 'train_acoustic', [f'train={CONFIG["acoustic_train"]}']
    )
    assert 'diff' in CONFIG['acoustic_model']
    assert not config.train.get('early_stopping')
    config = _compose(
        'nnsvs.bin.conf.train_acoustic',
        'train_acoustic',
        ['train=etk_acoustic_schedulefree_earlystop'],
    )
    assert config.train.early_stopping.patience == 30
