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
    else:
        # schedule-free: constant learning rate without a scheduler
        assert config.train.optim.lr_scheduler is None
    if key == 'timelag':
        assert config.train.early_stopping.get('metric') is None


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
    assert config.train.eval_epoch_interval == 10


@pytest.mark.parametrize(
    'name',
    sorted(p.stem for p in (KIT_ROOT / 'conf/train_acoustic/train').glob('*schedulefree*.yaml')),
)
def test_acoustic_schedulefree_batch_norm(name: str) -> None:
    # schedule-free の平均重みと BatchNorm の統計のずれを補正する
    config = _compose('nnsvs.bin.conf.train_acoustic', 'train_acoustic', [f'train={name}'])
    assert 'ScheduleFree' in config.train.optim.optimizer.name
    assert config.train.bn_recalibration_batches == 'all'
    assert config.train.dev_seed == 0
    assert config.train.dev_epoch_interval == 2
    assert config.train.prefetch_batches == 2
    assert config.train.compile_diffnet
    assert config.train.async_checkpoint
    assert config.train.async_eval
    assert config.train.empty_cuda_cache


@pytest.mark.parametrize(
    'name',
    sorted(
        p.stem
        for p in (KIT_ROOT / 'conf' / 'train_acoustic' / 'model').glob('etk_*.yaml')
        if 'embed_dim: 256' in p.read_text(encoding='utf-8')
    ),
)
def test_acoustic_phoneme_embedding(name: str) -> None:
    # in_ph_*_idx (null) を hed から求めて、phoneme embedding 付きの model を作れること
    import logging

    from hydra.utils import instantiate
    from nnsvs.phoneme_embedding import resolve_in_ph_indices
    from omegaconf import DictConfig, OmegaConf

    path = KIT_ROOT / 'conf' / 'train_acoustic' / 'model' / f'{name}.yaml'
    config = OmegaConf.load(path)
    assert isinstance(config, DictConfig)
    hed = str(KIT_ROOT / CONFIG['question_path'])
    assert resolve_in_ph_indices(config, hed, logging.getLogger(__name__)) is not None
    model = instantiate(config.netG)
    assert sum(p.numel() for p in model.parameters()) > 0
