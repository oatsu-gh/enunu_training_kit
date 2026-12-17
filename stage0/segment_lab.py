#!/usr/bin/env python3
# Copyright (c) 2025 oatsu
"""
ラベルを休符で分割する。

最初に長い休符で分割したのち、そのあと一定の長さまたは休符の出現回数ごとに分割する。
"""

import itertools
from functools import partial
from os import makedirs
from pathlib import Path
from sys import argv

import utaupy
import yaml
from natsort import natsorted
from tqdm.contrib.concurrent import process_map
from utaupy.label import Label


def check_labfile_count_and_names(dirs: list[Path]) -> None:
    """指定したフォルダ内にあるラベルのファイル数やファイル名が一致するか確認する。

    dirs: ラベルファイルが格納されているフォルダのリスト
    """
    # 各フォルダのLABファイル一覧を取得する。2次元リスト。
    label_files = [natsorted(d.glob('*.lab')) for d in dirs]
    # ファイル数
    label_count = len(label_files[0])

    # ファイル数をチェック
    if not all(len(files) == label_count for files in label_files):
        raise ValueError('LABファイル数が一致しません。')

    # ファイル名をチェック
    for i in range(label_count):
        names = [files[i].stem for files in label_files]
        if len(set(names)) == 1:
            continue
        raise ValueError(f'ファイル名が一致しません: {names}')


def _segment_labels_at_pause(
    mono_score_label: Label,
    full_score_label: Label,
    mono_align_label: Label,
    full_align_label: Label,
    pauses: list[str],
) -> tuple[list[Label], list[Label], list[Label], list[Label]]:
    """休符直前でラベルを分割して、分割後のラベルのリストを返す。

    label: 分割対象のラベル
    """
    mono_score_segments = []
    full_score_segments = []
    mono_align_segments = []
    full_align_segments = []
    # 休符位置を確認
    pau_indices = [i for i, ph in enumerate(mono_score_label) if ph.symbol in pauses]
    # 休符直前～次の休符直前 でセグメントにする。最後の休符は無視される。
    for start_idx, end_idx in itertools.pairwise(pau_indices):
        mono_score_segments.append(mono_score_label[start_idx:end_idx])
        full_score_segments.append(full_score_label[start_idx:end_idx])
        mono_align_segments.append(mono_align_label[start_idx:end_idx])
        full_align_segments.append(full_align_label[start_idx:end_idx])
    return (mono_score_segments, full_score_segments, mono_align_segments, full_align_segments)


def split_label_objects(
    mono_score_label: Label,
    full_score_label: Label,
    mono_align_label: Label,
    full_align_label: Label,
    max_pause_duration: float,  # sec
    max_segment_length: float,  # sec
    pauses: list[str] | None = None,
    min_segment_length: float | None = None,  # sec
    split_pause_duration: float = 0.1,  # sec
) -> tuple[list[Label], list[Label], list[Label], list[Label]]:
    """ラベルを休符で分割する。

    休符の長さが max_pause_duration より長い場合は必ず分割し、その休符を除去する。
    min_segment_length を指定した場合は nnsvs (recipes/_common/no2 の segment_labels) と同様に、
    セグメントが min_segment_length 以上になったら split_pause_duration 以上の休符で分割する。
    最後のセグメントが短い場合は直前のセグメントに結合する。長さは nnsvs と同じく mono_align で測る。
    min_segment_length が None の場合は mono_score の長さで max_segment_length を超えないように
    結合する (旧挙動)。
    各セグメントは先頭の休符を含む。
    """
    # 休符扱いの音素一覧
    if pauses is None:
        pauses = ['pau', 'sil']

    # 秒を LAB の単位 (100ns) に換算する。
    max_pause_duration *= 1e7
    max_segment_length *= 1e7
    min_length = None if min_segment_length is None else min_segment_length * 1e7
    split_pause_duration *= 1e7

    # 各LABファイルの音素数が一致するか、最初と最後の音素が休符であるかを確認する。
    phoneme_counts = [
        len(mono_score_label),
        len(full_score_label),
        len(mono_align_label),
        len(full_align_label),
    ]
    if len(set(phoneme_counts)) != 1:
        error_msg = f'各ラベル内の音素数 ({", ".join(map(str, phoneme_counts))}) が一致しません。'
        raise ValueError(error_msg)
    if mono_score_label[0].symbol not in pauses:
        raise ValueError(f'最初の音素が休符ではありません: {mono_score_label[0].symbol}')
    if mono_score_label[-1].symbol not in pauses:
        raise ValueError(f'最後の音素が休符ではありません: {mono_score_label[-1].symbol}')

    # 毎休符で分割した (mono_score, full_score, mono_align, full_align) のリスト
    short_segments = list(
        zip(
            *_segment_labels_at_pause(
                mono_score_label, full_score_label, mono_align_label, full_align_label, pauses
            ),
            strict=True,
        )
    )

    def _length(seg: Label, skip_pause: bool = True) -> float:
        """セグメント長 [100ns]。skip_pause: 先頭の休符を除く"""
        if skip_pause and len(seg) > 0 and seg[0].symbol in pauses:
            seg = seg[1:]
        return sum(ph.duration for ph in seg)

    # 長さを測るラベル (0: mono_score, 2: mono_align)
    r = 0 if min_length is None else 2
    # 分割後のセグメント (4 種のラベルの組) のリスト
    segments: list[list[Label]] = []
    current: list[Label] = [Label() for _ in range(4)]
    current_after_long_pause = True
    for short in short_segments:
        pause_duration = short[r][0].duration
        current_length = _length(current[r])  # nnsvs の min_duration と比べる長さ
        short_length = _length(short[r], skip_pause=False)
        # 開始の休符が基準より長い場合は、休符を除去してセグメントを新規作成する。
        if pause_duration > max_pause_duration:
            new_seg, new_after_long_pause = [lab[1:] for lab in short], True
        # 十分な長さになった後の休符、または結合すると基準長を超える場合は、休符を残して新規作成する。
        elif (
            min_length is not None
            and current_length >= min_length
            and pause_duration >= split_pause_duration
        ) or _length(current[r], False) + short_length > max_segment_length:
            new_seg, new_after_long_pause = list(short), False
        # それ以外はセグメントを延長する。
        else:
            for lab, s in zip(current, short, strict=True):
                lab.extend(s)
            continue
        # セグメントが空の場合はセグメント追加をスキップする。
        if len(current[0]) > 0:
            segments.append(current)
        current, current_after_long_pause = new_seg, new_after_long_pause
    # 最後のセグメントを追加する。min_segment_length より短い場合は直前のセグメントに結合する。
    if (
        min_length is not None
        and segments
        and not current_after_long_pause
        and _length(current[r]) < min_length
        and _length(segments[-1][r], False) + _length(current[r], False) <= max_segment_length
    ):
        for lab, s in zip(segments[-1], current, strict=True):
            lab.extend(s)
    else:
        segments.append(current)

    l_mono_score_segments, l_full_score_segments, l_mono_align_segments, l_full_align_segments = (
        [seg[i] for seg in segments] for i in range(4)
    )

    # 各セグメントの音素数が一致しているか確認する。
    for mono_score_seg, full_score_seg, mono_align_seg, full_align_seg in zip(
        l_mono_score_segments,
        l_full_score_segments,
        l_mono_align_segments,
        l_full_align_segments,
        strict=False,
    ):
        len_mono_score_seg = len(mono_score_seg)
        len_full_score_seg = len(full_score_seg)
        len_mono_align_seg = len(mono_align_seg)
        len_full_align_seg = len(full_align_seg)

        # 4種類のセグメントの音素数が一致しない場合はエラー
        if not (
            len_mono_score_seg == len_full_score_seg == len_mono_align_seg == len_full_align_seg
        ):
            error_msg = f'音素数が一致しません: {len_mono_score_seg}, {len_full_score_seg}, {len_mono_align_seg}, {len_full_align_seg}'
            raise ValueError(error_msg)
        if len_mono_score_seg <= 1:
            raise ValueError(f'音素数が少なすぎます: {len_mono_score_seg}')

    return (
        l_mono_score_segments,
        l_full_score_segments,
        l_mono_align_segments,
        l_full_align_segments,
    )


def _process_one_song(
    song_paths_tuple: tuple[Path, Path, Path, Path], config: dict, output_dirs: list[Path]
) -> None:
    """1曲分のラベル分割処理（並列処理用）"""
    (orig_mono_score_path, orig_full_score_path, orig_mono_align_path, orig_full_align_path) = (
        song_paths_tuple
    )

    # LABファイルを読み取ってLabelオブジェクトを作成する。
    in_mono_score_lab = utaupy.label.load(orig_mono_score_path)
    in_full_score_lab = utaupy.label.load(orig_full_score_path)
    in_mono_align_lab = utaupy.label.load(orig_mono_align_path)
    in_full_align_lab = utaupy.label.load(orig_full_align_path)

    # Labelオブジェクトを分割してセグメント化する
    mono_score_segments, full_score_segments, mono_align_segments, full_align_segments = (
        split_label_objects(
            in_mono_score_lab,
            in_full_score_lab,
            in_mono_align_lab,
            in_full_align_lab,
            max_pause_duration=config['max_pause_duration'],
            max_segment_length=config['max_segment_length'],
            min_segment_length=config.get('min_segment_length'),
            split_pause_duration=config.get('split_pause_duration', 0.1),
        )
    )

    # セグメントを保存する。その際、ファイル名は元のファイル名にセグメント番号を付加する。
    for idx, (mono_score_seg, full_score_seg, mono_align_seg, full_align_seg) in enumerate(
        zip(
            mono_score_segments,
            full_score_segments,
            mono_align_segments,
            full_align_segments,
            strict=False,
        )
    ):
        str_idx = str(idx).zfill(2)
        segment_name = f'{orig_mono_score_path.stem}__seg{str_idx}.lab'
        mono_score_seg.write(output_dirs[0] / segment_name)
        full_score_seg.write(output_dirs[1] / segment_name)
        mono_align_seg.write(output_dirs[2] / segment_name)
        full_align_seg.write(output_dirs[3] / segment_name)


def main(path_config_yaml: str | Path) -> None:
    """全体の処理をする。

    ラベルの読み取り → 分割 → 保存
    """
    with open(path_config_yaml, encoding='utf-8') as fy:
        config = yaml.safe_load(fy)
    out_dir = Path(config['out_dir'])

    # 入力ファイル
    in_mono_score_round_dir = out_dir / 'mono_score_round'
    in_full_score_round_dir = out_dir / 'full_score_round'
    in_mono_align_round_dir = out_dir / 'mono_align_round'
    in_full_align_round_dir = out_dir / 'full_align_round'

    # LABファイル数とファイル名が揃っているか点検する。
    check_labfile_count_and_names(
        [
            in_mono_score_round_dir,
            in_full_score_round_dir,
            in_mono_align_round_dir,
            in_full_align_round_dir,
        ]
    )

    # 各フォルダのLABファイル一覧を取得する。
    in_mono_score_round_lab_files = natsorted(in_mono_score_round_dir.glob('*.lab'))
    in_full_score_round_lab_files = natsorted(in_full_score_round_dir.glob('*.lab'))
    in_mono_align_round_lab_files = natsorted(in_mono_align_round_dir.glob('*.lab'))
    in_full_align_round_lab_files = natsorted(in_full_align_round_dir.glob('*.lab'))

    # 出力ディレクトリをリストにまとめる。
    out_mono_score_round_seg_dir = out_dir / 'mono_score_round_seg'
    out_full_score_round_seg_dir = out_dir / 'full_score_round_seg'
    out_mono_align_round_seg_dir = out_dir / 'mono_align_round_seg'
    out_full_align_round_seg_dir = out_dir / 'full_align_round_seg'
    output_dirs = [
        out_mono_score_round_seg_dir,
        out_full_score_round_seg_dir,
        out_mono_align_round_seg_dir,
        out_full_align_round_seg_dir,
    ]
    # 出力フォルダを作成する
    for path in output_dirs:
        makedirs(path, exist_ok=True)

    print('Segmenting LAB files')

    # 曲ごとのパス組み合わせを作成
    song_paths = list(
        zip(
            in_mono_score_round_lab_files,
            in_full_score_round_lab_files,
            in_mono_align_round_lab_files,
            in_full_align_round_lab_files,
            strict=False,
        )
    )

    # 並列処理用の関数を作成
    process_func = partial(_process_one_song, config=config, output_dirs=output_dirs)

    # 並列処理で実行
    process_map(process_func, song_paths, colour='blue')


if __name__ == '__main__':
    if len(argv) == 1:
        main(Path('config.yaml'))
    else:
        main(Path(argv[1].strip('"')))
