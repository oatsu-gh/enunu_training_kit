#!/usr/bin/env python3
# Copyright (c) 2022 oatsu
"""
指定したwavファイルまたは
指定したフォルダあるwavファイルを
時間方向に反転して上書きする。
"""

import warnings
from glob import glob
from os.path import isfile, join, splitext
from pathlib import Path

from tqdm import tqdm

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    import pydub


def reverse_wavfile(path_in: str | Path, path_out: str | Path) -> None:
    """
    指定したWAVファイルを時間方向に反転して出力する。
    """
    # 拡張子に対応した形式で音声ファイルを読みとる。
    ext_in = splitext(path_in)[1].strip('.')
    sound = pydub.AudioSegment.from_file(path_in, format=ext_in)
    # 反転して保存
    ext_out = splitext(path_out)[1].strip('.')
    sound.reverse().export(path_out, format=ext_out)


def main() -> None:
    """
    一括変換する。
    """
    path = input('Select WAV directory or WAV file: ').strip('"')

    # 指定したパスがファイルなら1要素のリストにする。
    # 指定したパスがフォルダなら再帰的に検索してリストにする。
    wav_files = [path] if isfile(path) else glob(join(path, '**', '*.wav'), recursive=True)

    # 全ファイルを反転して上書き
    for path_wav in tqdm(wav_files):
        reverse_wavfile(path_wav, path_wav)


if __name__ == '__main__':
    main()
