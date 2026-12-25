#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
packed_models に作成されたモデルの、config.yaml に独自項目を追記する。
"""

import tomllib
from pathlib import Path
from sys import argv

import yaml

SRC_SMOOTHING_CUTOFF_LLSM = 10


def get_etk_version(path_toml: Path) -> str:
    """
    ETKのバージョンを取得する。
    """
    with open(path_toml, 'rb') as f:
        toml_dict = tomllib.load(f)
    return toml_dict['project']['version']


def main(
    path_config_yaml: Path | str,
    path_pyproject_toml: Path | str,
    feature_type: str = 'world',
    path_synthesis_yaml: Path | str | None = None,
) -> str:
    """
    Args:
        path_config_yaml (Path|str): 追記する config.yaml のパス
        path_pyproject_toml (Path|str): pyproject.toml のパス
        feature_type (str): 音響特徴量の種類。llsm のときだけ src_smoothing_cutoff を追記する。
        path_synthesis_yaml (Path|str): conf/synthesis/synthesis/*.yaml のパス。
            post_filter_type が gv (nnsvs の既定) 以外なら追記する。
    """
    path_yaml = Path(path_config_yaml)
    path_pyproject_toml = Path(path_pyproject_toml)
    etk_version = get_etk_version(path_pyproject_toml)

    # 既存の yaml を読み込む。コメントを保持するために文字列として読み込む。
    with open(path_yaml, encoding='utf-8') as f:
        original_config_str = f.read().strip()

    # yaml に追記する文字列を作成する
    ## ETKのバージョン
    str_etk_version = '\n'.join(
        [
            '# ENUNU Training Kit version',
            f'etk_version: {etk_version}',
        ]
    )
    ## ENUNU拡張機能
    str_enunu_extensions = '\n'.join(
        [
            '# ENUNU extensions',
            'extensions:',
            '    ust_editor:',
            '    timing_editor:',
            '        - "%e/extensions/timing_repairer.py"',
            '        - "%e/extensions/velocity_applier.py"',
            '    acoustic_editor:',
        ]
    )
    ## llsm の src を推論時に low-pass する cutoff (Hz)。nnsvs の SPSVS が既定値として読む。
    ## diffusion が予測した src はフレームごとに揺れて、ノイズ感・水中感の原因になる。10 Hz でそれを除く。
    str_src_smoothing = '\n'.join(
        [
            '# Low-pass cutoff (Hz) for llsm src stream (0 disables).',
            '# Removes frame-wise jitter of diffusion-predicted src (noisy / "underwater" sound).',
            f'src_smoothing_cutoff: {SRC_SMOOTHING_CUTOFF_LLSM}',
        ]
    )
    # 結合
    parts = [str_etk_version, original_config_str]
    if feature_type == 'llsm':
        parts.append(str_src_smoothing)
    if path_synthesis_yaml is not None:
        with open(path_synthesis_yaml, encoding='utf-8') as f:
            post_filter_type = yaml.safe_load(f)['post_filter_type']
        if post_filter_type != 'gv':
            parts.append(f'post_filter_type: {post_filter_type}')
    parts.append(str_enunu_extensions)
    new_config_str = '\n\n'.join(parts)
    new_config_str += '\n'  # 最後に改行を追加

    # 既存の yaml に追記する
    with open(path_yaml, 'w', encoding='utf-8') as f:
        f.writelines(new_config_str)
    return new_config_str


if __name__ == '__main__':
    # run_common_steps_devs.sh から呼び出される想定
    args = argv[1:]
    _ = main(
        path_config_yaml=Path(args[0]),
        path_pyproject_toml=Path(args[1]),
        feature_type=args[2] if len(args) > 2 else 'world',
        path_synthesis_yaml=args[3] if len(args) > 3 else None,
    )
    print(f'Edited {args[0]}. ETK version added from {args[1]}.')
