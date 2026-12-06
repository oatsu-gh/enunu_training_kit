"""early stopping 付きの学習設定が nnsvs の hydra config として合成できるかの test。"""

from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize_config_module

KIT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((KIT_ROOT / 'config.yaml').read_text(encoding='utf-8'))


@pytest.mark.parametrize(
    ('module', 'conf_dir', 'key', 'patience'),
    [
        ('nnsvs.bin.conf.train', 'train/timelag', 'timelag', 150),
        ('nnsvs.bin.conf.train', 'train/duration', 'duration', 150),
        ('nnsvs.bin.conf.train', 'train/nucleus_timing', 'nucleus_timing', 150),
        ('nnsvs.bin.conf.train_acoustic', 'train_acoustic', 'acoustic', None),
    ],
)
def test_default_train_config(module: str, conf_dir: str, key: str, patience: int | None) -> None:
    search = (KIT_ROOT / 'conf' / conf_dir).as_uri()
    overrides = [f'hydra.searchpath=[{search}]', f'train={CONFIG[f"{key}_train"]}']
    if key == 'nucleus_timing':
        overrides += [
            f'model={CONFIG["nucleus_timing_model"]}',
            f'data={CONFIG["nucleus_timing_data"]}',
        ]
    with initialize_config_module(module, version_base=None):
        config = compose('config', overrides=overrides)
    es = config.train.early_stopping
    assert es.patience > 0
    if patience is not None:
        assert es.patience == patience
    if key == 'nucleus_timing':
        assert config.train.feats_criterion == 'laplace'
        assert config.train.optim.optimizer.name == 'Adam'
        assert config.model.netG.out_dim == 2
