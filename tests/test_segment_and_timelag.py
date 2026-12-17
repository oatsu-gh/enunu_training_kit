"""segment 分割 (nnsvs 相当の粒度) と timelag データの絞り込みの test。"""

from nnmnkwii.io import hts
from utaupy.label import Label, Phoneme

from stage0.finalize_lab_and_wav import filter_timelag_labels
from stage0.segment_lab import split_label_objects


def _label(items: list[tuple[str, float]]) -> Label:
    """(音素, 長さ [s]) のリストから Label を作る。"""
    label, t = Label(), 0
    for symbol, dur in items:
        ph = Phoneme()
        ph.start, ph.end, ph.symbol = t, t + round(dur * 1e7), symbol
        label.append(ph)
        t = ph.end
    return label


# 3 s のフレーズを 0.5 s の休符で 5 回並べ、6 s の休符 (除去される) の後に 1 フレーズ
PHRASE = [('k', 0.1), ('a', 2.9)]
ITEMS = [('pau', 0.5)] + ([*PHRASE, ('pau', 0.5)]) * 4 + PHRASE + [('pau', 6.0)]
ITEMS += [*PHRASE, ('pau', 0.5)]


def _split(min_segment_length: float | None, items: list = ITEMS) -> list[Label]:
    labels = [_label(items) for _ in range(4)]
    return split_label_objects(
        *labels,
        max_pause_duration=4,
        max_segment_length=30,
        min_segment_length=min_segment_length,
    )[2]


def _lengths(segments: list[Label]) -> list[float]:
    return [round((seg[-1].end - seg[0].start) * 1e-7, 1) for seg in segments]


def test_split_like_nnsvs() -> None:
    # 5 s 以上になった時点の休符で分割する。長い休符で区切られた segment は結合しない。
    assert _lengths(_split(5)) == [7.0, 7.0, 3.5, 3.0]
    # 短い最後の segment は直前に結合する。
    assert _lengths(_split(5, [('pau', 0.5)] + ([*PHRASE, ('pau', 0.5)]) * 3)) == [10.5]


def test_split_old_behavior() -> None:
    # min_segment_length: null は 30 s まで結合する (旧挙動)
    assert _lengths(_split(None)) == [17.5, 3.0]


def _hts(items: list[tuple[int, int, str]]) -> hts.HTSLabelFile:
    lab = hts.HTSLabelFile()
    for s, e, c in items:
        lab.append((s, e, c), strict=False)
    return lab


def test_filter_timelag_labels() -> None:
    ms = 10000  # 1 ms [100ns]
    p, a, k = 'xx-pau+xx', 'xx-a+xx', 'xx-k+xx'
    # 楽譜: pau | k a (同じ開始時刻) | a | a | pau
    score = _hts(
        [
            (0, 100 * ms, p),
            (100 * ms, 300 * ms, k),
            (100 * ms, 300 * ms, a),
            (300 * ms, 500 * ms, a),
            (500 * ms, 700 * ms, a),
            (700 * ms, 900 * ms, p),
        ]
    )
    # 録音: 3 番目の音符だけ 300 ms 遅れる (許容範囲 95 ms 外)
    align = _hts(
        [
            (0, 80 * ms, p),
            (80 * ms, 110 * ms, k),
            (110 * ms, 300 * ms, a),
            (300 * ms, 800 * ms, a),
            (800 * ms, 850 * ms, a),
            (850 * ms, 900 * ms, p),
        ]
    )
    lab_align, lab_score, n_valid, n_notes = filter_timelag_labels(
        align, score, 0, [-20, 19], [-40, 39]
    )
    # 音符の先頭 (k, a, a) のうち外れ値の 1 つを除く。先頭と末尾の休符も除く。
    assert (n_valid, n_notes) == (2, 3)
    assert list(lab_score.start_times) == [100 * ms, 300 * ms]
    assert list(lab_align.start_times) == [80 * ms, 300 * ms]
