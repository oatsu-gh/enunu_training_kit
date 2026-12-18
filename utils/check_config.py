#!/usr/bin/env python3
"""
config.yaml を学習の前に検証する (run.sh の最初に実行)。

- 重複キー、未知のキー (近い候補を表示)、型・範囲・選択肢の誤り、存在しない conf ファイル: エラー
- YAML 1.1 の真偽値表記 (yes / no / on / off など): 警告 (true / false と書くこと)

usage: python utils/check_config.py config.yaml
"""

import difflib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError
from yaml.resolver import BaseResolver

# 値の検査関数: 問題があればメッセージ、なければ None を返す
Check = Callable[[Any], str | None]


def _type(*types: type, nullable: bool = False) -> Check:
    def check(v: Any) -> str | None:  # noqa: ANN401
        if v is None and nullable:
            return None
        # bool は int の subclass なので数値として受け付けない
        if isinstance(v, bool) and bool not in types:
            return f'must be {"/".join(t.__name__ for t in types)}, got {v!r}'
        if not isinstance(v, types):
            return f'must be {"/".join(t.__name__ for t in types)}, got {v!r}'
        return None

    return check


def _num(lo: float | None = None, hi: float | None = None, *, integer: bool = False) -> Check:
    def check(v: Any) -> str | None:  # noqa: ANN401
        err = _type(int)(v) if integer else _type(int, float)(v)
        if err:
            return err
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            return f'must be in [{lo}, {hi}], got {v!r}'
        return None

    return check


def _choice(*choices: object) -> Check:
    def check(v: Any) -> str | None:  # noqa: ANN401
        return None if v in choices else f'must be one of {list(choices)}, got {v!r}'

    return check


def _range_pair(v: Any) -> str | None:  # noqa: ANN401
    if not (isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v)):
        return f'must be [min, max] (int), got {v!r}'
    return None if v[0] <= v[1] else f'min must be <= max, got {v!r}'


STR, OPT_STR, BOOL = _type(str), _type(str, nullable=True), _type(bool)
OPT_INT0 = _type(int, nullable=True)

SCHEMA: dict[str, Check | dict[str, Check]] = {
    'spk': STR,
    'tag': OPT_STR,
    'pretrained_expdir': OPT_STR,
    'db_root': STR,
    'out_dir': STR,
    'sample_rate': _choice(24000, 44100, 48000),
    'exclude_songs': _type(list, nullable=True),
    'list_by': _choice('song', 'segment'),
    'utaupy_table_path': STR,
    'question_path': STR,
    'segment_mode': _choice('rest', 'legacy'),
    'segment_rest': {
        'min_length': _num(0),
        'max_length': _num(0),
        'min_beats': _num(0),
        'min_silence': _num(0),
        'edge_pause': _num(0),
    },
    'max_pause_duration': _num(0),
    'max_segment_length': _num(0),
    'vowel_duration_check': _choice('strict', 'middle', 'lenient'),
    'timelag_label_filter': {
        'enable': BOOL,
        'offset_correction_mode': _choice('keep_global_median', 'segment', 'none'),
        'global_offset_correction': BOOL,
        'offset_correction_threshold': _num(0),
        'allowed_range': _range_pair,
        'allowed_range_rest': _range_pair,
    },
    'refine_label_boundary': {
        'enable': BOOL,
        'dry_run': BOOL,
        'threshold': lambda v: None if v == 'auto' else _num()(v),
        'search_ms': _num(0),
        'min_ratio': _num(0, 1),
        'growth_limit': _num(1),
        'fill_holes': _num(0, integer=True),
        'pau_vowel_energy_db': _num(0),
        'refine_v_pau': BOOL,
        'f0_scan_method': _choice('harvest', 'dio'),
        'harvest_chunk': _choice('none', 'scan', 'all'),
        'llsm_cache': BOOL,
        'num_workers': _num(1, integer=True),
        'top_n': _num(0, integer=True),
    },
    'feature_type': _choice('world', 'llsm'),
    'timelag_features': STR,
    'duration_features': STR,
    'acoustic_features': STR,
    'trajectory_smoothing': BOOL,
    'trajectory_smoothing_cutoff': _num(1),
    'train_num_workers': lambda v: None if v is None else _num(0, integer=True)(v),
    'cpu_threads': lambda v: None if v is None else _num(1, integer=True)(v),
    'feature_num_workers': lambda v: None if v is None else _num(1, integer=True)(v),
    **{
        f'{m}_{k}': STR
        for m in ('timelag', 'duration', 'acoustic', 'nucleus_timing', 'postfilter')
        for k in ('model', 'train', 'data')
    },
    'nucleus_timing_linear_consonant': BOOL,
    'nucleus_timing_offset_correction': _choice('song', 'utt', 'none'),
    **{
        f'{m}_hydra_optuna_sweeper_{k}': (OPT_STR if k == 'args' else _num(1, integer=True))
        for m in ('timelag', 'duration', 'acoustic')
        for k in ('args', 'n_trials')
    },
    'synthesis': STR,
    'use_nucleus_timing': BOOL,
    **{
        f'{m}_eval_checkpoint': STR
        for m in ('nucleus_timing', 'timelag', 'duration', 'acoustic', 'postfilter')
    },
    'dtype': _choice('int16', 'float32', 'float64'),
    'vocoder_model': STR,
    'vocoder_data': STR,
    'vocoder_discriminator': STR,
    'vocoder_train': STR,
    'pretrained_vocoder_checkpoint': OPT_STR,
    'vocoder_eval_checkpoint': OPT_STR,
    **{
        f'llsm_{k}': STR
        for k in (
            'acoustic_features',
            'acoustic_model',
            'acoustic_train',
            'acoustic_data',
            'synthesis',
            'vocoder_model',
            'vocoder_data',
            'vocoder_discriminator',
            'vocoder_train',
        )
    },
}

# conf ファイルの場所 (存在を確認する)。{} は値
CONF_FILES = {
    **{
        f'{m}_{k}': f'conf/train/{m}/{k}/{{}}.yaml'
        for m in ('timelag', 'duration', 'nucleus_timing')
        for k in ('model', 'train', 'data')
    },
    **{
        f'{p}acoustic_{k}': f'conf/train_acoustic/{k}/{{}}.yaml'
        for p in ('', 'llsm_')
        for k in ('model', 'train', 'data')
    },
    'llsm_acoustic_features': 'conf/prepare_features/acoustic/{}.yaml',
    'synthesis': 'conf/synthesis/synthesis/{}.yaml',
    'llsm_synthesis': 'conf/synthesis/synthesis/{}.yaml',
    'utaupy_table_path': '{}',
    'question_path': '{}',
}

YAML11_BOOLS = {'yes', 'no', 'on', 'off', 'y', 'n'}


class _StrictLoader(yaml.SafeLoader):
    """重複キーを拒否し、YAML 1.1 の真偽値表記を記録する SafeLoader。"""

    def __init__(self, stream: Any) -> None:  # noqa: ANN401
        super().__init__(stream)
        self.yaml11_bools: list[str] = []


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict:
    keys = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node)
        if key in keys:
            raise ConstructorError(None, None, f'duplicate key {key!r}', key_node.start_mark)
        keys.add(key)
    return loader.construct_mapping(node)


def _construct_bool(loader: _StrictLoader, node: yaml.ScalarNode) -> bool:
    if str(node.value).lower() in YAML11_BOOLS:
        line = node.start_mark.line + 1 if node.start_mark else '?'
        loader.yaml11_bools.append(f'line {line}: {node.value!r}')
    return loader.construct_yaml_bool(node)


_StrictLoader.add_constructor(BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
_StrictLoader.add_constructor('tag:yaml.org,2002:bool', _construct_bool)


def _unknown(key: str, known: list[str]) -> str:
    hint = difflib.get_close_matches(key, known, n=3, cutoff=0.6)
    return f'unknown key {key!r}' + (f' (did you mean {", ".join(hint)}?)' if hint else '')


def check_config(path_config: str | Path) -> tuple[list[str], list[str]]:
    """config を検証して (errors, warnings) を返す。"""
    path_config = Path(path_config)
    with open(path_config, encoding='utf-8') as f:
        loader = _StrictLoader(f)
        try:
            config = loader.get_single_data() or {}
        except yaml.YAMLError as e:
            return [str(e)], []
        finally:
            loader.dispose()
    warnings = [
        f'{b} is read as a boolean (YAML 1.1); write true / false' for b in loader.yaml11_bools
    ]
    if not isinstance(config, dict):
        return ['the top level must be a mapping'], warnings

    errors = []
    for key, value in config.items():
        spec = SCHEMA.get(key)
        if spec is None:
            errors.append(_unknown(key, list(SCHEMA)))
        elif isinstance(spec, dict):
            if value is None:
                continue
            if not isinstance(value, dict):
                errors.append(f'{key}: must be a mapping, got {value!r}')
                continue
            for k, v in value.items():
                if k not in spec:
                    errors.append(f'{key}.' + _unknown(k, list(spec)))
                elif err := spec[k](v):
                    errors.append(f'{key}.{k}: {err}')
        elif err := spec(value):
            errors.append(f'{key}: {err}')

    root = path_config.parent
    for key, pattern in CONF_FILES.items():
        value = config.get(key)
        if isinstance(value, str) and not (root / pattern.format(value)).exists():
            errors.append(f'{key}: {pattern.format(value)} does not exist')
    return errors, warnings


def main(path_config: str) -> None:
    errors, warnings = check_config(path_config)
    for w in warnings:
        print(f'WARNING ({path_config}): {w}')
    for e in errors:
        print(f'ERROR ({path_config}): {e}')
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'config.yaml')
