#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
nucleus timing 用に、曲単位で録音ずれを補正した label を作る。

nnsvs.bin.prepare_nucleus_timing の offset 補正は utt 単位だが、ETK の utt は曲の segment なので、
segment ごとの歌い癖まで補正されてしまう。また segment の label は score と align を
それぞれの先頭時刻で 0 にそろえているため、segment 先頭の休符のずれ (直前の音符の終わりのずれ) が
後続のすべての音符のずれに加わる。

そこで、曲全体の時刻を持つ data/full_{score,align}_round_seg から次のように label を作り、
prepare_nucleus_timing に --no_offset_correction で渡す。

- 曲ごとの補正量 = 曲の母音のずれ (align - score) の中央値 - train 全体の中央値 (frame 単位に丸める)
- score: segment 先頭を 0 にする (data/acoustic/label_phone_score と同じ)
- align: score と同じ基準 (score の segment 先頭) で 0 にそろえ、補正量を引く。
  先頭の音素の開始は score と同じ 0 に固定する (nnsvs と同じく utt の先頭は推論時に固定)

usage: python utils/nucleus_timing_song_offset.py --data_dir data --out_dir data/nucleus_timing
"""

import argparse
from pathlib import Path

import numpy as np
from nnmnkwii.io import hts
from nnsvs.nucleus_timing import MS, _notes, get_roles


def song_name(utt: str) -> str:
    """segment 名 (<song>__segNN) から曲名を返す。"""
    return utt.rsplit('__seg', 1)[0]


def vowel_lags(score: hts.HTSLabelFile, align: hts.HTSLabelFile) -> np.ndarray:
    """歌唱音符の母音 (nucleus) の開始時刻のずれ (align - score) [ms] を返す。"""
    note_indices, roles = get_roles(score)
    sung = [n for _, n, _ in _notes(note_indices, roles) if score.contexts[n].startswith('v@')]
    s = np.asarray(score.start_times, dtype=np.float64)
    g = np.asarray(align.start_times, dtype=np.float64)
    return (g - s)[sung] / MS


def shift_label(label: hts.HTSLabelFile, origin: int, delta: int) -> hts.HTSLabelFile:
    """label の時刻から origin と delta を引く。先頭の音素の開始は 0 に固定する。"""
    starts = [int(t) - origin - delta for t in label.start_times]
    starts[0] = 0
    ends = [*starts[1:], int(label.end_times[-1]) - origin - delta]
    out = hts.HTSLabelFile()
    for start, end, context in zip(starts, ends, label.contexts, strict=True):
        out.append((start, end, context), strict=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', type=Path, default=Path('data'))
    parser.add_argument('--out_dir', type=Path, default=Path('data/nucleus_timing'))
    parser.add_argument('--train_set', default='train_no_dev')
    parser.add_argument('--splits', nargs='+', default=['train_no_dev', 'dev', 'eval'])
    parser.add_argument('--frame_period', type=float, default=5)
    args = parser.parse_args()
    shift = args.frame_period * MS

    lists = {s: (args.data_dir / 'list' / f'{s}.list').read_text().split() for s in args.splits}
    labels, lags = {}, {}
    for utt in dict.fromkeys(u for v in lists.values() for u in v):
        score = hts.load(str(args.data_dir / 'full_score_round_seg' / f'{utt}.lab'))
        align = hts.load(str(args.data_dir / 'full_align_round_seg' / f'{utt}.lab'))
        assert score.contexts == align.contexts, utt
        labels[utt] = (score, align)
        lags[utt] = vowel_lags(score, align)

    global_median = float(np.median(np.concatenate([lags[u] for u in lists[args.train_set]])))
    songs: dict[str, list[str]] = {}
    for utt in labels:
        songs.setdefault(song_name(utt), []).append(utt)
    rows = ['song\tmedian_vowel_lag_ms\toffset_ms\tsegments\tnotes']
    delta = {}
    for song, utts in songs.items():
        song_lags = np.concatenate([lags[u] for u in utts])
        median = float(np.median(song_lags)) if len(song_lags) > 0 else global_median
        delta[song] = int(round((median - global_median) * MS / shift) * shift)
        rows.append(f'{song}\t{median:.1f}\t{delta[song] / MS:.1f}\t{len(utts)}\t{len(song_lags)}')

    for kind in ['label_phone_score', 'label_phone_align']:
        (args.out_dir / kind).mkdir(parents=True, exist_ok=True)
    for utt, (score, align) in labels.items():
        origin = int(score.start_times[0])
        out_score = shift_label(score, origin, 0)
        out_align = shift_label(align, origin, delta[song_name(utt)])
        (args.out_dir / 'label_phone_score' / f'{utt}.lab').write_text(str(out_score))
        (args.out_dir / 'label_phone_align' / f'{utt}.lab').write_text(str(out_align))
    (args.out_dir / 'song_offsets_by_song.tsv').write_text('\n'.join(rows) + '\n')
    print(f'global median vowel lag: {global_median:.1f} ms, songs: {len(songs)}')


if __name__ == '__main__':
    main()
