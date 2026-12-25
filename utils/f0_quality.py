#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
歌声の F0 の「安定感」と「表現力」を、音符と音符の切り替わりごとに GT と比べて測る。

単位は cent、r = F0 - 楽譜の音高 (20 Hz のローパス後)。GT が有声の部分だけを使う。

安定感 (音痴でないか。GT の歌唱自身の値以下なら十分)
  off     音符中央の |r| の平均
  off50   |r| > 50 cent の音符の割合 (%)
表現力 (大きさは GT と同じくらい、場所の一致は 1 に近いほど良い)
  shape   音符の切り替わりの -150〜+200 ms の r の形の相関 (場違いな抑揚は低くなる)
  over    オーバーシュート、prep: 切り替わり直前の逆向きの動き (準備音)
  scoop   しゃくり: 休符・無声の後の入りが音符中央より低い量、scoop_r: 音符ごとの GT との相関
  vib     500 ms 以上の音符でビブラートのある割合 (%)、depth: その振幅、vib_f1: 有無の一致 (F1)
"""

from typing import NamedTuple

import numpy as np
from nnsvs.pitch import lowpass_filter

FS = 200  # frame / s
CENT = 1200 / np.log(2)
PRE, POST = 30, 40  # 切り替わりの前後の窓 (frame)
MIN_NOTE, MIN_VIBRATO = 30, 100  # 測る音符と、ビブラートを測る音符の最短の長さ (frame)
METRICS = ('off', 'off50', 'shape', 'over', 'prep', 'scoop', 'scoop_r', 'vib', 'depth', 'vib_f1')
Metrics = dict[str, float]


class Change(NamedTuple):
    """楽譜の音高が 80 cent 以上変わる箇所。"""

    prev: int  # 前の切り替わりの frame
    t: int
    following: int  # 次の切り替わりの frame
    before: float  # 前後の楽譜の音高 (log F0)
    after: float


class Rows(NamedTuple):
    """1 区間の値。軸 1 は (予測, GT)。"""

    notes: np.ndarray  # (N, 2, 4): 音符中央、しゃくり、ビブラートの有無、振幅
    changes: np.ndarray  # (B, 2, 2): オーバーシュート、準備音
    shapes: np.ndarray  # (B,): 形の相関


def _notes(score: np.ndarray, voiced: np.ndarray) -> list[tuple[int, int, bool]]:
    """楽譜の音高が一定の有声区間の (開始, 終了, 直前の 100 ms が無声か)。"""
    pitch = np.cumsum(np.r_[0, np.abs(np.diff(score)) * CENT > 30])
    edges = np.flatnonzero(np.diff(np.r_[0, voiced.astype(int), 0])).reshape(-1, 2)
    notes = []
    for start, end in edges:
        if end - start < MIN_NOTE:
            continue
        head = not voiced[max(start - 20, 0) : start].any()
        cuts = np.flatnonzero(np.diff(pitch[start:end])) + 1 + start
        for s, e in zip([start, *cuts], [*cuts, end], strict=True):
            if e - s >= MIN_NOTE:
                notes.append((int(s), int(e), head and s == start))
    return notes


def _vibrato(r: np.ndarray) -> tuple[float, float]:
    """(ビブラートの有無, 振幅)。4.5-8 Hz に集中した 20 cent 以上の揺れをビブラートとする。"""
    n = len(r)
    t = np.arange(n)
    window = np.hanning(n)
    n_fft = max(n, 512)
    x = (r - np.polyval(np.polyfit(t, r, 1), t)) * window
    power = 2 * np.abs(np.fft.rfft(x, n_fft)) ** 2 / (n_fft * np.sum(window**2))
    freq = np.fft.rfftfreq(n_fft, 1 / FS)
    band = (freq >= 4.5) & (freq <= 8)
    peak = freq[band][np.argmax(power[band])]
    near = power[np.abs(freq - peak) <= 1].sum()
    depth = np.sqrt(2 * near)
    regular = near >= 0.5 * power[(freq >= 2) & (freq <= 15)].sum()
    return float(depth >= 20 and regular), float(depth)


def _note_values(r: np.ndarray, start: int, end: int, head: bool) -> list[float]:
    n = end - start
    center = float(np.median(r[start + int(0.3 * n) : start + int(0.7 * n) + 1]))
    scoop = center - float(r[start + 2 : start + 10].mean()) if head else np.nan
    # 音符の両端 (遷移) を除いて測る
    vibrato = _vibrato(r[start + 16 : end - 12]) if n >= MIN_VIBRATO else (np.nan, np.nan)
    return [center, scoop, *vibrato]


def _pitch_changes(score: np.ndarray) -> list[Change]:
    steps = np.flatnonzero(np.abs(np.diff(score)) * CENT > 30) + 1
    if len(steps) == 0:
        return []
    found = []
    for group in np.split(steps, np.flatnonzero(np.diff(steps) > 5) + 1):
        start, end = int(group[0]), int(group[-1])
        before, after = float(score[start - 1]), float(score[end])
        if abs(after - before) * CENT >= 80:
            found.append(((start + end) // 2, before, after))
    times = [0, *(t for t, _, _ in found), len(score)]
    return [
        Change(times[i], t, times[i + 2], before, after)
        for i, (t, before, after) in enumerate(found)
    ]


def _accent(lf0: np.ndarray, change: Change) -> list[float]:
    """切り替わりの (オーバーシュート, 準備音)。"""
    prev, t, following, before, after = change
    sign = np.sign(after - before)
    over = (sign * (lf0[t : min(following, t + PRE)] - after)).max()
    prep = -(sign * (lf0[max(prev, t - PRE) : t] - before)).min()
    return [float(over * CENT), float(prep * CENT)]


def measure(lf0: np.ndarray, gt: np.ndarray, score: np.ndarray, voiced: np.ndarray) -> Rows:
    """1 区間の値。lf0 (予測)、gt、score は log F0、voiced は GT の有声。"""
    pair = [lowpass_filter(f.astype(np.float64), FS, cutoff=20) for f in (lf0, gt)]
    residual = [(f - score) * CENT for f in pair]
    notes = [[_note_values(r, *note) for r in residual] for note in _notes(score, voiced)]
    changes, shapes = [], []
    for change in _pitch_changes(score):
        t = change.t
        start, end = max(t - PRE, 0), min(t + POST, len(score))
        use = voiced[start:end]
        if end - start < 40 or use.mean() < 0.8 or not voiced[max(t - 6, 0) : t + 7].all():
            continue
        x, y = ((v := r[start:end][use]) - v.mean() for r in residual)
        shapes.append(float(np.sum(x * y) / np.sqrt(np.sum(x**2) * np.sum(y**2) + 1e-9)))
        changes.append([_accent(f, change) for f in pair])
    return Rows(
        np.array(notes, dtype=float).reshape(-1, 2, 4),
        np.array(changes, dtype=float).reshape(-1, 2, 2),
        np.array(shapes, dtype=float),
    )


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    """外れ値の影響を抑えるため ±600 cent に制限した相関。"""
    use = np.isfinite(x) & np.isfinite(y)
    if use.sum() < 2:
        return 0.0
    x, y = x[use].clip(-600, 600), y[use].clip(-600, 600)
    if min(x.std(), y.std()) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def summarize(rows: list[Rows]) -> tuple[Metrics, Metrics]:
    """全区間をまとめた (予測の指標, GT の指標)。"""
    notes = np.concatenate([r.notes for r in rows])
    changes = np.concatenate([r.changes for r in rows])
    if len(notes) == 0 or len(changes) == 0:
        raise ValueError('評価できる音符 (150 ms 以上) か、有声のままの音高の変化がありません')
    shape = float(np.concatenate([r.shapes for r in rows]).mean())
    scoops, vib = notes[:, :, 1], notes[:, :, 2]
    both = np.sum((vib[:, 0] == 1) & (vib[:, 1] == 1))
    f1 = 2 * both / max(np.sum(vib == 1), 1) if np.any(vib == 1) else 1.0

    def metrics(i: int) -> Metrics:
        center = np.abs(notes[:, i, 0])
        has_vib = vib[:, i] == 1
        known = np.isfinite(vib[:, i])
        scoop = scoops[np.isfinite(scoops[:, i]), i]
        values = (
            center.mean(),
            100 * np.mean(center > 50),
            1.0 if i else shape,
            changes[:, i, 0].mean(),
            changes[:, i, 1].mean(),
            np.median(scoop) if len(scoop) else 0.0,
            1.0 if i else _corr(scoops[:, 0], scoops[:, 1]),
            100 * np.mean(has_vib[known]) if known.any() else 0.0,
            notes[has_vib, i, 3].mean() if has_vib.any() else 0.0,
            1.0 if i else f1,
        )
        return dict(zip(METRICS, map(float, values), strict=True))

    return metrics(0), metrics(1)


def is_stable(m: Metrics, gt: Metrics) -> bool:
    """楽譜からのずれが、GT の歌唱自身のずれ以下か。"""
    return m['off'] <= gt['off'] and m['off50'] <= gt['off50']


def expression_error(m: Metrics, gt: Metrics) -> float:
    """
    表現力の GT からのずれ (0 が GT と同じ)。

    切り替わり・しゃくり・ビブラートごとに「大きさの相対誤差」と「場所の不一致」を平均し、3 つを平均する。
    """

    def size(key: str) -> float:
        return abs(m[key] - gt[key]) / max(abs(gt[key]), 20)

    groups = (
        (size('over'), size('prep'), 1 - m['shape']),
        (size('scoop'), 1 - m['scoop_r']),
        (size('vib'), size('depth'), 1 - m['vib_f1']),
    )
    return float(np.mean([np.mean(g) for g in groups]))
