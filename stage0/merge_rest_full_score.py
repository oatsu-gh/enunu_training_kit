#!/usr/bin/env python3
# Copyright (c) 2021-2025 oatsu
"""
フルラベル中の休符を結合して上書きする。
いったんSongオブジェクトを経由するので、
utaupyの仕様に沿ったフルラベルになってしまうことに注意。
"""

from glob import glob
from pathlib import Path
from sys import argv

import utaupy
import yaml
from tqdm.contrib.concurrent import process_map
from utaupy.hts import Song
from utaupy.label import Label


def merge_rests_full(song: Song) -> Song:
    """
    フルラベル用

    Songオブジェクト内で休符 (sil, pau) が連続するときに結合する。
    転調したり拍子やテンポが変わっていない場合のみ結合する。

    [sil][m][a][pau][sil][pau][k][a] -> [pau][m][a][pau][k][a] にする
    """
    new_song = Song()

    for phoneme in song.all_phonemes:
        if phoneme.identity == 'sil':
            phoneme.identity = 'pau'
    first_note = song[0]
    new_song.append(first_note)

    prev_note = first_note
    for note in song[1:]:
        # 転調したり拍子やテンポが変わっていない場合のみ実行
        if all(
            (
                note.is_rest(),
                prev_note.is_rest(),
                note.beat == prev_note.beat,
                note.tempo == prev_note.tempo,
                note.key == prev_note.key,
                note.length != 'xx',
                prev_note.length != 'xx',
            )
        ):
            # 直前のノート(休符)の長さを延長する
            prev_note.length = int(prev_note.length) + int(note.length)
        # 拍子が変わっていたり、音符だった場合は普通に追加
        else:
            new_song.append(note)
            prev_note = note
    # データを補完
    new_song.autofill()

    return new_song


def merge_rests_mono(label: Label) -> Label:
    """
    モノラベルの休符を結合する。
    休符はすべてpauにする。
    """
    # 休符を全部pauにする
    for phoneme in label:
        if phoneme.symbol == 'sil':
            phoneme.symbol = 'pau'

    new_label = Label()
    prev_phoneme = label[0]
    new_label.append(prev_phoneme)
    for phoneme in label[1:]:
        if prev_phoneme.symbol == 'pau' and phoneme.symbol == 'pau':
            prev_phoneme.end += phoneme.end - phoneme.start
        else:
            new_label.append(phoneme)
            prev_phoneme = phoneme
    # 発声終了時刻を再計算(わずかにずれる可能性があるため)
    new_label.reload()

    return new_label


def _process_one_labfile(path_full: str) -> None:
    """1つのフルラベルファイルを処理（並列処理用）"""
    song = utaupy.hts.load(path_full).song
    song = merge_rests_full(song)
    song.reset_time()
    song.write(path_full, strict_sinsy_style=False, as_mono=False)


def main(path_config_yaml: str | Path) -> None:
    """
    musicxmlから生成されたラベルと、DBに同梱されていたラベルの、休符をすべて結合する。
    ついでにround版も作る。
    """
    with open(path_config_yaml, encoding='utf-8') as fy:
        config = yaml.safe_load(fy)
    out_dir = config['out_dir']

    # フルラベルを処理する。
    lab_files = glob(f'{out_dir}/full_score/*.lab')
    print('Merging rests of full-LAB files')
    # 並列処理
    process_map(_process_one_labfile, lab_files, colour='blue')


if __name__ == '__main__':
    main(argv[1].strip('"'))
