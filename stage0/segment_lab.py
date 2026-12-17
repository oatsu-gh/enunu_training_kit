#!/usr/bin/env python3
# Copyright (c) 2025 oatsu
"""
ラベルを休符で分割する。

- segment_mode: rest (既定) は 1 拍以上の休符の中央で、目標の長さになるように分割する。
- segment_mode: legacy は長い休符で分割したのち、休符の直前で一定の長さごとに分割する。
"""

import itertools
import re
from functools import partial
from os import makedirs
from pathlib import Path
from sys import argv

import utaupy
import yaml
from natsort import natsorted
from tqdm.contrib.concurrent import process_map
from utaupy.label import Label, Phoneme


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


def _check_labels(
    mono_score_label: Label,
    full_score_label: Label,
    mono_align_label: Label,
    full_align_label: Label,
    pauses: list[str],
) -> None:
    """各ラベルの音素数が一致し、最初と最後の音素が休符であることを確認する。"""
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


def _length(seg: Label) -> float:
    """セグメント長 [100ns]"""
    return sum(ph.duration for ph in seg)


def _to_tuple(
    segments: list[list[Label]],
) -> tuple[list[Label], list[Label], list[Label], list[Label]]:
    """(4 種のラベルの組) のリストを、ラベルの種類ごとのリストにして検査する。"""
    for seg in segments:
        lengths = [len(lab) for lab in seg]
        # 4種類のセグメントの音素数が一致しない場合はエラー
        if len(set(lengths)) != 1:
            raise ValueError(f'音素数が一致しません: {lengths}')
        if lengths[0] <= 1:
            raise ValueError(f'音素数が少なすぎます: {lengths[0]}')
    mono_score, full_score, mono_align, full_align = (
        [seg[i] for seg in segments] for i in range(4)
    )
    return mono_score, full_score, mono_align, full_align


TEMPO_PATTERN = re.compile(r'/E:[^/]*?~([0-9.]+)!')
FRAME = 50000  # 5 ms [100ns]


def _tempos(full_score_label: Label, default: float = 120.0) -> list[float]:
    """フルラベルの E 欄 (e5) から各音素のテンポを取る。xx は直前の値を使う。"""
    found = [TEMPO_PATTERN.search(ph.symbol or '') for ph in full_score_label]
    # 先頭の xx は最初に見つかったテンポにする
    tempo = next((float(m.group(1)) for m in found if m), default)
    tempos = []
    for m in found:
        if m:
            tempo = float(m.group(1))
        tempos.append(tempo)
    return tempos


def _part(ph: Phoneme, start: float, end: float) -> Phoneme:
    """音素の一部分 (start - end) を同じ記号で作る。"""
    new = Phoneme()
    new.start, new.end, new.symbol = start, end, ph.symbol
    return new


def _keep(duration: float, limit: float) -> int:
    """休符のうち segment の端に残す長さ [100ns] (5 ms 単位、1 frame 以上)"""
    return max(FRAME, int(min(duration, limit) // FRAME * FRAME))


def split_label_objects_at_rests(
    mono_score_label: Label,
    full_score_label: Label,
    mono_align_label: Label,
    full_align_label: Label,
    min_length: float = 3.0,  # sec
    max_length: float = 12.0,  # sec
    min_beats: float = 1.0,
    min_silence: float = 0.1,  # sec
    edge_pause: float = 0.5,  # sec
    max_pause_duration: float = 4.0,  # sec
    pauses: list[str] | None = None,
) -> tuple[list[Label], list[Label], list[Label], list[Label]]:
    """ラベルを休符の途中 (中央) で分割する (segment_mode: rest)。

    候補は楽譜で min_beats 拍以上 (60 / tempo 秒) かつ録音 (mono_align) で min_silence 秒以上の
    休符。前から順に、歌唱部分 (端の休符を除く) が min_length 以上になった最初の候補で切る。
    max_pause_duration より長い休符では必ず切る。最後の segment が短い場合は直前に結合する
    (結合後が max_length 以下のとき)。max_length を超える segment は、録音で min_silence 以上の
    短い休符のうち中央に近いもので切る (候補がなければ切らない)。
    切った休符は前後の segment の端に半分ずつ (最大 edge_pause 秒) 残すので、子音・語尾・ブレスの
    コンテキストは落ちない。
    """
    if pauses is None:
        pauses = ['pau', 'sil']
    _check_labels(mono_score_label, full_score_label, mono_align_label, full_align_label, pauses)
    n = len(mono_align_label)
    align, score = mono_align_label, mono_score_label
    tempos = _tempos(full_score_label)
    # 録音で無音の休符 (両端を除く)
    silent = [
        i
        for i in range(1, n - 1)
        if score[i].symbol in pauses and align[i].duration >= min_silence * 1e7
    ]
    # min_beats 拍以上の休符 (分割候補)
    primary = [i for i in silent if score[i].duration >= min_beats * 60 / tempos[i] * 1e7]
    forced = {i for i in primary if align[i].duration > max_pause_duration * 1e7}

    def content(a: int, b: int) -> float:
        """休符 a と b の間の歌唱部分の長さ [100ns]"""
        return align[b].start - align[a].end

    cuts: list[int] = []
    prev = 0
    for i in primary:
        if i in forced or content(prev, i) >= min_length * 1e7:
            cuts.append(i)
            prev = i
    # 最後の segment が短い場合は直前と結合する
    if (
        cuts
        and cuts[-1] not in forced
        and content(cuts[-1], n - 1) < min_length * 1e7
        and content(cuts[-2] if len(cuts) > 1 else 0, n - 1) <= max_length * 1e7
    ):
        cuts.pop()

    # max_length を超える segment は録音で無音の短い休符で切る
    def split_long(a: int, b: int) -> list[int]:
        if content(a, b) <= max_length * 1e7:
            return []
        inner = [i for i in silent if a < i < b]
        if not inner:
            return []
        center = (align[a].end + align[b].start) / 2
        c = min(inner, key=lambda i: abs((align[i].start + align[i].end) / 2 - center))
        return [*split_long(a, c), c, *split_long(c, b)]

    bounds = [0, *cuts, n - 1]
    bounds = [0] + [c for a, b in itertools.pairwise(bounds) for c in [*split_long(a, b), b]]

    # segment を作る。境界の休符は前後に半分ずつ (最大 edge_pause) 残す。
    labels = (mono_score_label, full_score_label, mono_align_label, full_align_label)
    segments = []
    for a, b in itertools.pairwise(bounds):
        seg = []
        for lab in labels:
            pa, pb = lab[a], lab[b]
            limit_a = pa.duration if a == 0 else pa.duration / 2
            limit_b = pb.duration if b == n - 1 else pb.duration / 2
            head = _part(pa, pa.end - _keep(limit_a, edge_pause * 1e7), pa.end)
            tail = _part(pb, pb.start, pb.start + _keep(limit_b, edge_pause * 1e7))
            new = Label()
            new.extend([head, *lab[a + 1 : b], tail])
            seg.append(new)
        segments.append(seg)
    return _to_tuple(segments)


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
) -> tuple[list[Label], list[Label], list[Label], list[Label]]:
    """ラベルを休符の直前で分割する (segment_mode: legacy)。

    休符の長さが max_pause_duration より長い場合は必ず分割し、その休符を除去する。
    それ以外は mono_score の長さで max_segment_length を超えないように結合する。
    各セグメントは先頭の休符を含み、末尾の休符を含まない。
    """
    # 休符扱いの音素一覧
    if pauses is None:
        pauses = ['pau', 'sil']

    # 秒を LAB の単位 (100ns) に換算する。
    max_pause_duration *= 1e7
    max_segment_length *= 1e7

    _check_labels(mono_score_label, full_score_label, mono_align_label, full_align_label, pauses)

    # 毎休符で分割した (mono_score, full_score, mono_align, full_align) のリスト
    short_segments = list(
        zip(
            *_segment_labels_at_pause(
                mono_score_label, full_score_label, mono_align_label, full_align_label, pauses
            ),
            strict=True,
        )
    )

    # 分割後のセグメント (4 種のラベルの組) のリスト
    segments: list[list[Label]] = []
    current: list[Label] = [Label() for _ in range(4)]
    for short in short_segments:
        pause_duration = short[0][0].duration
        # 開始の休符が基準より長い場合は、休符を除去してセグメントを新規作成する。
        if pause_duration > max_pause_duration:
            new_seg = [lab[1:] for lab in short]
        # 結合すると基準長を超える場合は、休符を除去せずにセグメントを新規作成する。
        elif _length(current[0]) + _length(short[0]) > max_segment_length:
            new_seg = list(short)
        # それ以外はセグメントを延長する。
        else:
            for lab, s in zip(current, short, strict=True):
                lab.extend(s)
            continue
        # セグメントが空の場合はセグメント追加をスキップする。
        if len(current[0]) > 0:
            segments.append(current)
        current = new_seg
    # 最後のセグメントを追加する
    segments.append(current)

    return _to_tuple(segments)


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
    labels = (in_mono_score_lab, in_full_score_lab, in_mono_align_lab, in_full_align_lab)
    if config.get('segment_mode', 'rest') == 'rest':
        opts = config.get('segment_rest') or {}
        segments = split_label_objects_at_rests(
            *labels,
            min_length=float(opts.get('min_length', 3.0)),
            max_length=float(opts.get('max_length', 12.0)),
            min_beats=float(opts.get('min_beats', 1.0)),
            min_silence=float(opts.get('min_silence', 0.1)),
            edge_pause=float(opts.get('edge_pause', 0.5)),
            max_pause_duration=config['max_pause_duration'],
        )
    else:
        segments = split_label_objects(
            *labels,
            max_pause_duration=config['max_pause_duration'],
            max_segment_length=config['max_segment_length'],
        )
    mono_score_segments, full_score_segments, mono_align_segments, full_align_segments = segments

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
