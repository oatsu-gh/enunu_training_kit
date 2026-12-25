"""utils/f0_quality.py の test。"""

import numpy as np
import pytest

from utils import f0_quality as q

N = 1200
T = np.arange(N) / q.FS
SCORE = 5.5 + (np.arange(N) // 200 % 2) * 200 / q.CENT  # 1 s ごとに 200 cent の跳躍
VOICED = (np.arange(N) >= 40) & ((np.arange(N) < 600) | (np.arange(N) >= 640))


def _lf0(vibrato: float = 0, accent: float = 0, offset: float = 0) -> np.ndarray:
    """楽譜に、ビブラート (cent)・切り替わりの直後の行き過ぎ (cent)・ずれ (cent) と、しゃくりを足す。"""
    residual = vibrato * np.sin(2 * np.pi * 6 * T) + offset
    for t in range(200, N, 200):
        sign = np.sign(SCORE[t] - SCORE[t - 1])
        residual[t : t + 20] += sign * accent * np.hanning(20)
    for start, depth in ((40, 100), (640, 50)):  # しゃくり
        residual[start : start + 20] -= depth * np.linspace(1, 0, 20)
    return SCORE + residual / q.CENT


def _summarize(lf0: np.ndarray, gt: np.ndarray) -> tuple[q.Metrics, q.Metrics]:
    return q.summarize([q.measure(lf0, gt, SCORE, VOICED)])


def test_same_as_gt() -> None:
    gt = _lf0(vibrato=40, accent=80)
    m, ref = _summarize(gt, gt)
    assert m == pytest.approx(ref)
    assert set(m) == set(q.METRICS)
    assert q.expression_error(m, ref) == pytest.approx(0, abs=1e-6)
    assert m['vib'] == 100
    assert m['depth'] == pytest.approx(40, rel=0.15)
    assert m['over'] > 60


def test_expression_and_stability() -> None:
    gt = _lf0(vibrato=40, accent=80, offset=20)
    flat, ref = _summarize(_lf0(offset=20), gt)
    assert flat['vib'] == 0
    assert flat['over'] < ref['over']
    weak, _ = _summarize(_lf0(vibrato=40, accent=40, offset=20), gt)
    assert 0 < q.expression_error(weak, ref) < q.expression_error(flat, ref)
    # 大きさが同じでも、逆向きの (場違いな) 抑揚は shape が下がる
    wrong, _ = _summarize(_lf0(vibrato=40, accent=-80, offset=20), gt)
    assert wrong['shape'] < 0.5 < weak['shape']

    assert q.is_stable(weak, ref)
    off, _ = _summarize(_lf0(vibrato=40, accent=80, offset=-70), gt)
    assert off['off50'] == 100
    assert not q.is_stable(off, ref)


def test_no_notes() -> None:
    rows = q.measure(SCORE, SCORE, SCORE, np.zeros(N, dtype=bool))
    with pytest.raises(ValueError, match='音符'):
        q.summarize([rows])
