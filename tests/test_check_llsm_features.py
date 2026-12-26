"""utils/check_llsm_features.py の test。"""

import numpy as np
import pytest

pytest.importorskip('pyllsm2')

from utils import check_llsm_features as c

FS = 48000


def test_unvoiced_rates_and_warnings() -> None:
    phones = np.array(['a'] * 10 + ['n'] * 10 + ['s'] * 10 + ['pau'] * 10, dtype=object)
    vuv = np.r_[np.ones(10), np.zeros(4), np.ones(6), np.zeros(20)]
    rates = c.unvoiced_rates([(vuv, phones)])
    assert rates == pytest.approx({'母音': 0, '鼻音・流音・半母音': 40, '無声子音': 100})
    assert c.warnings(rates) == ['鼻音・流音・半母音']


def test_waveform_match() -> None:
    n = 40
    rng = np.random.default_rng(0)
    t = np.arange(n * 240) / FS
    x = np.sin(2 * np.pi * 200 * t) + 0.3 * np.sin(2 * np.pi * 600 * t)
    assert (
        c.waveform_match(x, 0.5 * np.roll(x, 48), n, FS)[10:-10].min() > 0.99
    )  # 音量と 1 ms のずれは無視
    assert c.waveform_match(x, rng.normal(size=len(x)), n, FS)[5:-5].mean() < 0.5


def test_waveform_match_near_silence() -> None:
    x = np.r_[np.random.default_rng(0).normal(size=4800), np.full(4800, 1e-9)]
    assert np.isfinite(c.waveform_match(x, x, 40, FS)).all()
