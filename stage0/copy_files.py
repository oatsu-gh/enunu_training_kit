#!/usr/bin/env python3
# Copyright (c) 2021-2025 oatsu
"""
歌唱DBから必要そうなファイルを全てコピーする。
USTとMusicXMLとLABとWAVとINI
"""

import shutil
from glob import glob
from os import makedirs
from os.path import expanduser, join
from pathlib import Path
from sys import argv

import yaml
from tqdm import tqdm


def copy_target_files(db_root: str | Path, out_dir: str | Path, ext: str) -> None:
    """
    拡張子を指定して、ファイルを複製する。
    """
    target_files = glob(f'{db_root}/**/*.{ext}', recursive=True)
    if len(target_files) != 0:
        makedirs(join(out_dir, ext), exist_ok=True)
        print(f'Copying {ext} files')
        for path in tqdm(target_files):
            shutil.copy2(path, join(out_dir, ext))


def make_gitignore(out_dir: str | Path) -> None:
    """
    {out_dir}/.gitignoreファイルを作る。
    """
    makedirs(f'{out_dir}', exist_ok=True)
    with open(f'{out_dir}/.gitignore', 'w', encoding='utf-8') as f:
        f.write('*\n')


def main(path_config_yaml: str | Path) -> None:
    """
    設定ファイルを読み取って、使いそうなファイルを複製する。
    """
    # 設定ファイルを読み取る
    with open(path_config_yaml, encoding='utf-8') as fy:
        config = yaml.safe_load(fy)
    # 歌唱DBのパスを取得
    db_root = expanduser(config['db_root']).strip('"')
    # ファイルのコピー先を取得
    out_dir = config['out_dir'].strip('"')

    make_gitignore(out_dir)
    # 移動元と移動先を標準出力
    print(f'Copy files from "{db_root}" to "{out_dir}"')
    # ファイルをコピー
    target_extensions = ('wav', 'xml', 'musicxml', 'ust', 'ini', 'lab')
    for ext in target_extensions:
        copy_target_files(db_root, out_dir, ext)


if __name__ == '__main__':
    main(argv[1].strip('"'))
