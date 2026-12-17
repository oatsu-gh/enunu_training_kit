"""segment 分割と timelag データの絞り込みの test。"""

from nnmnkwii.io import hts
from utaupy.label import Label, Phoneme

from stage0.finalize_lab_and_wav import filter_timelag_labels, score_ends_before_audio
from stage0.segment_lab import split_label_objects, split_label_objects_at_rests


def _label(items: list[tuple[str, float]]) -> Label:
    """(音素, 長さ [s]) のリストから Label を作る。"""
    label, t = Label(), 0
    for symbol, dur in items:
        ph = Phoneme()
        ph.start, ph.end, ph.symbol = t, t + round(dur * 1e7), symbol
        label.append(ph)
        t = ph.end
    return label


PHRASE = [('k', 0.1), ('a', 2.9)]


def _lengths(segments: list[Label]) -> list[float]:
    return [round((seg[-1].end - seg[0].start) * 1e-7, 1) for seg in segments]


def test_split_at_rests() -> None:
    # テンポ 120 (1 拍 0.5 s)。0.6 s の休符は候補、0.2 s の休符は長すぎる segment のときだけ使う
    items = [('pau', 1.0), *PHRASE, ('pau', 0.6), *PHRASE, ('pau', 0.2), *PHRASE]
    items += [('pau', 0.6), *PHRASE, ('pau', 1.0)]
    mono = _label(items)
    full = _label([(f'x-{ph}+x/E:xx~120!1@xx', d) for ph, d in items])
    labels = [mono, full, _label(items), _label(items)]
    segs = split_label_objects_at_rests(*labels, min_length=3, max_length=12)
    # 休符の中央で切り、端に半分 (最大 0.5 s) ずつ残す
    assert _lengths(segs[2]) == [3.8, 6.8, 3.8]
    assert all(seg[0].symbol == 'pau' and seg[-1].symbol == 'pau' for seg in segs[0])
    assert all(seg[0].symbol.startswith('x-pau') for seg in segs[1])
    segs = split_label_objects_at_rests(*labels, min_length=3, max_length=5)
    assert _lengths(segs[2]) == [3.8, 3.4, 3.4, 3.8]


def test_split_legacy() -> None:
    # 3 s のフレーズを 0.5 s の休符で 5 回並べ、6 s の休符 (除去される) の後に 1 フレーズ
    items = [('pau', 0.5)] + ([*PHRASE, ('pau', 0.5)]) * 4 + PHRASE + [('pau', 6.0)]
    items += [*PHRASE, ('pau', 0.5)]
    labels = [_label(items) for _ in range(4)]
    segs = split_label_objects(*labels, max_pause_duration=4, max_segment_length=30)
    assert _lengths(segs[2]) == [17.5, 3.0]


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


def test_score_ends_before_audio() -> None:
    score = _label([('pau', 1.0), ('a', 1.0)])
    # 音声の開始 (0.5 s) より後に楽譜の先頭の休符が終わる: 通常
    assert not score_ends_before_audio(score, 5_000_000)
    # 先頭の休符が音声の開始以前に終わる: lab_shift_score がフォールバックする
    assert score_ends_before_audio(score, 10_000_000)
