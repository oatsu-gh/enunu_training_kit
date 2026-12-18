#!/usr/bin/env python3
# Copyright (c) 2021-2025 oatsu
"""
各種ラベルが正常かチェックして、
timelag とか duration とか acoustic の学習用フォルダにコピーする。
あと音声ファイルを切断する。

timelag 用データは nnsvs (recipes/_common/no2/utils/finalize_lab.py) と同様に、
音符の開始位置だけを残し、楽譜の offset を補正して (既定: DB 中央値からの残差だけ)、
許容範囲外の timelag を除外する。
有効な音符が少ない segment は全 model の学習から除外する。
"""

import warnings
from functools import partial
from glob import glob
from os import makedirs
from os.path import basename, expanduser, splitext
from pathlib import Path
from shutil import copy
from sys import argv

import numpy as np
import utaupy as up
import yaml
from natsort import natsorted
from nnmnkwii.io import hts
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    from pydub import AudioSegment


def lab_shift_score(path_lab: str | Path, offset: int) -> None:
    """
    楽譜ラベルを音声 (offset で切り出した) の時刻にそろえる。先頭の音素の開始は 0 にする。
    nnsvs の util.shift_score と同じ。先頭の音素が音声より前に終わる場合は自身の先頭でそろえる
    (楽譜と音声のずれが消えるので、main で警告して学習から除外する)。
    ファイルは上書きする。
    """
    label = up.label.load(path_lab)
    if score_ends_before_audio(label, offset):
        offset = label[0].start
    for phoneme in label:
        phoneme.start -= offset
        phoneme.end -= offset
    label[0].start = 0
    label.write(path_lab)


def score_ends_before_audio(label: up.label.Label, offset: int) -> bool:
    """楽譜の先頭の音素が音声の開始 (offset) 以前に終わるか。lab_shift_score のフォールバック条件。"""
    return label[0].end - offset <= 0


def lab_fix_offset(path_lab: str | Path) -> None:
    """
    ラベルの開始時刻をゼロにする。(音声を切断したため。)
    ファイルは上書きする。
    offset: 最初に余裕をどのくらい持たせるか[100ns]
    """
    label = up.label.load(path_lab)
    # どのくらいずらすか
    dt = label[0].start
    for phoneme in label:
        phoneme.start -= dt
        phoneme.end -= dt
    label.write(path_lab)


def _is_silence(context: str) -> bool:
    return '-sil' in context or '-pau' in context


def _trim_sil_and_pau(lab: hts.HTSLabelFile) -> hts.HTSLabelFile:
    """先頭と末尾の休符を除く"""
    forward, backward = 0, len(lab) - 1
    while forward < backward and _is_silence(lab.contexts[forward]):
        forward += 1
    while backward > forward and _is_silence(lab.contexts[backward]):
        backward -= 1
    return lab[forward : backward + 1]


def _remove_sil_and_pau(lab: hts.HTSLabelFile) -> hts.HTSLabelFile:
    newlab = hts.HTSLabelFile()
    for line in lab:
        if not _is_silence(line[-1]):
            newlab.append(line, strict=False)
    return newlab


def _get_note_indices(lab: hts.HTSLabelFile) -> list[int]:
    """楽譜ラベルで開始時刻が変わる音素 (音符の先頭) の index"""
    starts = lab.start_times
    return [0] + [i for i in range(1, len(lab)) if starts[i] != starts[i - 1]]


def _mean_offset(
    lab_align: hts.HTSLabelFile, lab_score: hts.HTSLabelFile, median: bool = False
) -> int:
    """音符開始時刻の平均 (median: 中央値) のずれ [100ns] (5 ms 単位に丸める)"""
    note_indices = _get_note_indices(lab_score)
    onset_align = np.asarray(lab_align.start_times)[note_indices]
    onset_score = np.asarray(lab_score.start_times)[note_indices]
    lag = onset_align - onset_score
    return int(round((np.median(lag) if median else lag.mean()) / 50000) * 50000)


def filter_timelag_labels(
    lab_align: hts.HTSLabelFile,
    lab_score: hts.HTSLabelFile,
    offset: int,
    allowed_range: list[int],
    allowed_range_rest: list[int],
    center: int = 0,
) -> tuple[hts.HTSLabelFile, hts.HTSLabelFile, int, int]:
    """timelag 用に音符の先頭だけを残し、楽譜を offset だけずらして、許容範囲外を除く。

    nnsvs の finalize_lab.py と同じ処理。allowed_range は |timelag - center| [frame (5 ms)] の
    範囲。center [100ns] は外れ値の判定だけに使う (学習の目標は変えない)。
    returns: (align, score, 有効な音符数, 全音符数)
    """
    lab_align = _trim_sil_and_pau(lab_align)
    lab_score = _trim_sil_and_pau(lab_score)
    note_indices = _get_note_indices(lab_score)
    lab_score.start_times = list(np.asarray(lab_score.start_times) + offset)
    lab_score.end_times = list(np.asarray(lab_score.end_times) + offset)
    onset_align = np.asarray(lab_align.start_times)[note_indices]
    onset_score = np.asarray(lab_score.start_times)[note_indices]
    valid = []
    for idx, a, b in zip(note_indices, onset_align, onset_score, strict=True):
        lag = abs(a - b - center) / 50000
        lo, hi = allowed_range_rest if _is_silence(lab_score.contexts[idx]) else allowed_range
        if lo <= lag <= hi:
            valid.append(idx)
    return lab_align[valid], lab_score[valid], len(valid), len(note_indices)


def prepare_data_for_timelag_models(
    full_align_round_seg_files: list,
    full_score_round_seg_files: list,
    timelag_dir: str | Path,
    out_dir: str | Path,
    filter_config: dict,
) -> list[str]:
    """
    timelag モデル用にラベルファイルを用意する。

    filter_config['enable'] が true のときは nnsvs と同様に音符の先頭だけを残し、
    楽譜の offset 補正 (filter_config['offset_correction_mode']) と外れ値の除外をする。
    false のときは全音素をそのまま複製する (旧挙動)。
    returns: 有効な音符が少なく学習から除外する segment 名のリスト
    """
    label_phone_align_dir = f'{timelag_dir}/label_phone_align'
    label_phone_score_dir = f'{timelag_dir}/label_phone_score'
    makedirs(label_phone_align_dir, exist_ok=True)
    makedirs(label_phone_score_dir, exist_ok=True)

    if not filter_config.get('enable', True):
        print('Copying full_align_round_seg and full_score_round_seg files')
        for path_align, path_score in tqdm(
            zip(full_align_round_seg_files, full_score_round_seg_files, strict=True)
        ):
            copy(path_align, f'{label_phone_align_dir}/{basename(path_align)}')
            copy(path_score, f'{label_phone_score_dir}/{basename(path_score)}')
        return []

    mode = str(filter_config.get('offset_correction_mode', 'keep_global_median'))
    if mode not in ('segment', 'keep_global_median', 'none'):
        raise ValueError(f'Unknown offset_correction_mode: {mode}')
    threshold = float(filter_config.get('offset_correction_threshold', 0.01))
    use_global = bool(filter_config.get('global_offset_correction', False))
    allowed_range = filter_config.get('allowed_range', [-20, 19])
    allowed_range_rest = filter_config.get('allowed_range_rest', [-40, 39])

    pairs = [
        (hts.load(path_align), hts.load(path_score))
        for path_align, path_score in zip(
            full_align_round_seg_files, full_score_round_seg_files, strict=True
        )
    ]
    # segment ごとの offset (音符開始のずれの平均) と、その DB 全体の中央値
    seg_offsets = [_mean_offset(_trim_sil_and_pau(a), _trim_sil_and_pau(s)) for a, s in pairs]
    db_median = int(round(float(np.median(seg_offsets)) / 50000) * 50000)
    # 曲全体の offset と中央値 (休符を除く)
    global_offsets: dict[str, int] = {}
    global_medians: dict[str, int] = {}
    for path_align in natsorted(glob(f'{out_dir}/full_align_round/*.lab')):
        songname = splitext(basename(path_align))[0]
        lab_align = _remove_sil_and_pau(hts.load(path_align))
        lab_score = _remove_sil_and_pau(hts.load(f'{out_dir}/full_score_round/{songname}.lab'))
        global_offsets[songname] = _mean_offset(lab_align, lab_score)
        global_medians[songname] = _mean_offset(lab_align, lab_score, median=True)

    black_list = []
    n_valid_total, n_total = 0, 0
    print(
        f'Filtering timelag labels (offset_correction_mode: {mode}, '
        f'DB median offset: {db_median * 1e-7:.3f} s)'
    )
    for path_align, (lab_align, lab_score), seg_offset in tqdm(
        zip(full_align_round_seg_files, pairs, seg_offsets, strict=True)
    ):
        name = splitext(basename(path_align))[0]
        songname = name.rsplit('__seg', 1)[0]
        global_offset = global_offsets[songname]
        # offset: 楽譜に足す補正量、center: 外れ値判定の中心 (補正後に残る系統的なずれ)
        if mode == 'keep_global_median':
            # nnsvs と同じ。DB 中央値からの残差だけ補正し、歌い手の先行 (中央値) は残す
            offset, center = seg_offset - db_median, db_median
        elif mode == 'segment' and abs(global_offset * 1e-7) > threshold:
            # nnsvs の旧既定。segment ごとの平均を補正する (歌い手の先行も消える)
            offset, center = (global_offset if use_global else seg_offset), 0
        else:
            offset, center = 0, global_medians[songname]
        lab_align, lab_score, n_valid, n_notes = filter_timelag_labels(
            lab_align, lab_score, offset, allowed_range, allowed_range_rest, center
        )
        n_valid_total += n_valid
        n_total += n_notes
        if n_valid < 2 or n_valid < n_notes / 2:
            print(f'{name} is excluded from training due to incomplete data.')
            black_list.append(name)
            continue
        with open(f'{label_phone_align_dir}/{name}.lab', 'w', encoding='utf-8') as f:
            f.write(str(lab_align))
        with open(f'{label_phone_score_dir}/{name}.lab', 'w', encoding='utf-8') as f:
            f.write(str(lab_score))
    print(
        f'Timelag: {n_total - n_valid_total}/{n_total} notes are excluded, '
        f'{len(black_list)} segments are excluded from training.'
    )
    return black_list


def prepare_data_for_duration_models(
    full_align_round_seg_files: list, duration_dir: str | Path
) -> None:
    """
    durationモデル用にラベルファイルを複製する。
    """
    label_phone_align_dir = f'{duration_dir}/label_phone_align'
    makedirs(label_phone_align_dir, exist_ok=True)

    # 手動設定したフルラベルファイルを複製
    print('Copying full_align_round_seg files')
    for path_lab_in in tqdm(full_align_round_seg_files):
        path_lab_out = f'{label_phone_align_dir}/{basename(path_lab_in)}'
        copy(path_lab_in, path_lab_out)
        lab_fix_offset(path_lab_out)


def _segment_one_wav(
    path_wav: str | Path, acoustic_wav_dir: str | Path, full_align_round_seg_files: list
) -> None:
    """1つのWAVファイルを処理（並列処理用）"""
    songname = splitext(basename(path_wav))[0]

    # 対応するセグメントファイルを取得
    corresponding_full_align_round_seg_files = [
        path for path in full_align_round_seg_files if f'{songname}__seg' in path
    ]

    # 音声ファイルを読み取る
    wav = AudioSegment.from_file(path_wav, format='wav')
    for path_lab in corresponding_full_align_round_seg_files:
        label = up.label.load(path_lab)
        # 切断時刻を取得
        t_start_ms = round(label[0].start / 10000)
        t_end_ms = round(label[-1].end / 10000)
        # 切り出す
        wav_slice = wav[t_start_ms:t_end_ms]
        # outdir/songname_segx.wav
        path_wav_seg_out = f'{acoustic_wav_dir}/{splitext(basename(path_lab))[0]}.wav'
        wav_slice.export(path_wav_seg_out, format='wav')


def prepare_data_for_acoustic_models(
    full_align_round_seg_files: list,
    full_score_round_seg_files: list,
    wav_files: list,
    acoustic_dir: str,
) -> None:
    """
    acousticモデル用に音声ファイルとラベルファイルを複製する。
    """
    wav_dir = f'{acoustic_dir}/wav'
    label_phone_align_dir = f'{acoustic_dir}/label_phone_align'
    label_phone_score_dir = f'{acoustic_dir}/label_phone_score'
    # 出力先フォルダを作成
    makedirs(wav_dir, exist_ok=True)
    makedirs(label_phone_align_dir, exist_ok=True)
    makedirs(label_phone_score_dir, exist_ok=True)

    # wavファイルを分割して保存する
    print('Split wav files (parallel)')
    # 並列用に引数を部分適用
    func = partial(
        _segment_one_wav,
        acoustic_wav_dir=wav_dir,
        full_align_round_seg_files=full_align_round_seg_files,
    )
    # 並列処理で実行
    process_map(func, wav_files, colour='blue')

    # 手動設定したフルラベルファイルを複製
    print('Copying full_align_round_seg files')
    for path_lab_in in tqdm(full_align_round_seg_files):
        path_lab_out = f'{label_phone_align_dir}/{basename(path_lab_in)}'
        copy(path_lab_in, path_lab_out)
        lab_fix_offset(path_lab_out)

    # 楽譜から生成したフルラベルファイルを複製する。
    # 音声の切り出し位置 (align の先頭) にそろえる (score 自身の先頭でそろえると、先頭の休符の
    # 長さの差だけ全音符がずれる)
    print('Copying full_score_round_seg files')
    for path_align, path_lab_in in tqdm(
        zip(full_align_round_seg_files, full_score_round_seg_files, strict=True)
    ):
        path_lab_out = f'{label_phone_score_dir}/{basename(path_lab_in)}'
        copy(path_lab_in, path_lab_out)
        lab_shift_score(path_lab_out, up.label.load(path_align)[0].start)


def cut_llsm_cache(
    full_align_round_seg_files: list, song_cache_dir: str | Path, out_dir: str | Path
) -> int:
    """
    refine_label_boundary が保存した曲単位の F0 (correct_vuv 前) と HNR ({song}.npz) を
    segment の範囲 (音声の切り出しと同じ) で切り出して {out_dir}/{segment}.npz に保存する。
    stage 1 (llsm) はこれを使い、harvest と HNR を計算し直さない。
    returns: 保存した segment 数
    """
    makedirs(out_dir, exist_ok=True)
    songs: dict[str, dict] = {}
    count = 0
    for path_lab in full_align_round_seg_files:
        name = splitext(basename(path_lab))[0]
        song = name.rsplit('__seg', 1)[0]
        if song not in songs:
            path_npz = Path(song_cache_dir) / f'{song}.npz'
            songs[song] = dict(np.load(path_npz)) if path_npz.exists() else {}
        cache = songs[song]
        if not cache:
            continue
        label = up.label.load(path_lab)
        frame = round(cache['frame_period'] * 1e4)  # 100 ns
        start, end = label[0].start // frame, label[-1].end // frame + 1
        np.savez(
            Path(out_dir) / f'{name}.npz',
            **{**cache, 'f0': cache['f0'][start:end], 'hnr': cache['hnr'][start:end]},
        )
        count += 1
    return count


def main(path_config_yaml: str | Path) -> None:
    """
    フォルダを指定して全体の処理をやる
    """
    with open(path_config_yaml, encoding='utf-8') as fy:
        config = yaml.safe_load(fy)
    out_dir = expanduser(config['out_dir'])

    full_align_round_seg_files = natsorted(glob(f'{out_dir}/full_align_round_seg/*.lab'))
    full_score_round_seg_files = natsorted(glob(f'{out_dir}/full_score_round_seg/*.lab'))
    wav_files = natsorted(glob(f'{out_dir}/wav/*.wav', recursive=True))

    # 楽譜の先頭の音素が音声の開始以前に終わる segment は、lab_shift_score が楽譜自身の先頭で
    # そろえるため楽譜と音声のずれ (lag) が消える。timelag の目標として不正なので除外する
    # (学習 list は全 model 共通なので、black_list と同じく全 model から除外する)
    kept = []
    for path_align, path_score in zip(
        full_align_round_seg_files, full_score_round_seg_files, strict=True
    ):
        if score_ends_before_audio(up.label.load(path_score), up.label.load(path_align)[0].start):
            name = splitext(basename(path_align))[0]
            print(
                f'WARNING: {name}: the first score phoneme ends before the audio starts; '
                'excluded from training (the score-audio lag would be lost).'
            )
        else:
            kept.append((path_align, path_score))
    full_align_round_seg_files = [a for a, _ in kept]
    full_score_round_seg_files = [s for _, s in kept]

    # フルラベルをtimelag用のフォルダに保存する。
    print('Preparing data for timelag models')
    timelag_dir = f'{out_dir}/timelag'
    black_list = prepare_data_for_timelag_models(
        full_align_round_seg_files,
        full_score_round_seg_files,
        timelag_dir,
        out_dir,
        config.get('timelag_label_filter') or {'enable': False},
    )
    # 有効な音符が少ない segment は全 model の学習から除外する (nnsvs と同じ)
    if black_list:
        excluded = {f'{name}.lab' for name in black_list}
        full_align_round_seg_files = [
            p for p in full_align_round_seg_files if basename(p) not in excluded
        ]
        full_score_round_seg_files = [
            p for p in full_score_round_seg_files if basename(p) not in excluded
        ]

    # フルラベルのオフセット修正をして、duration用のフォルダに保存する。
    print('Preparing data for duration models')
    duration_dir = f'{out_dir}/duration'
    prepare_data_for_duration_models(full_align_round_seg_files, duration_dir)

    # フルラベルのオフセット修正をして、acoustic用のフォルダに保存する。
    # wavファイルをlabファイルのセグメントに合わせて切断
    # wavファイルの前後にどのくらい余白を設けるか
    print('Preparing data for acoustic models')
    acoustic_dir = f'{out_dir}/acoustic'
    prepare_data_for_acoustic_models(
        full_align_round_seg_files, full_score_round_seg_files, wav_files, acoustic_dir
    )
    # llsm: 曲単位の F0・HNR (refine_label_boundary) を segment ごとに切り出す
    if Path(f'{out_dir}/llsm_cache').is_dir():
        print('Cutting the llsm F0 / HNR cache into segments')
        n = cut_llsm_cache(
            full_align_round_seg_files, f'{out_dir}/llsm_cache', f'{acoustic_dir}/llsm_cache'
        )
        print(f'{n} segments')


if __name__ == '__main__':
    if len(argv) == 1:
        main('config.yaml')
    else:
        main(argv[1].strip('"'))
