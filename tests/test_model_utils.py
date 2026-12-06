"""utils/model_dim_overrides.py と utils/nucleus_timing_song_offset.py の test。"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from nnmnkwii.io import hts

from utils import model_dim_overrides as mdo
from utils import nucleus_timing_song_offset as ntso

KIT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = KIT_ROOT / 'conf' / 'train_acoustic' / 'model'
SEC = 10_000_000


def test_get_in_lf0_idx() -> None:
    assert mdo.get_in_lf0_idx(KIT_ROOT / 'hed' / 'jp_etk_002.hed') == 264
    assert mdo.get_in_lf0_idx(KIT_ROOT / 'hed' / 'jp_etk_001.hed') == 240


@pytest.mark.parametrize('path', sorted(MODEL_DIR.glob('etk_*.yaml')), ids=lambda p: p.stem)
def test_etk_models_match_default_hed(path: Path) -> None:
    # 既定の hed (jp_etk_002、入力 282 次元) では override 不要 (data.in_lf0_idx のみ)
    model = yaml.safe_load(path.read_text(encoding='utf-8'))
    assert mdo.get_overrides(model, 282, 264) == ['data.in_lf0_idx=264']


def test_get_overrides_shift() -> None:
    model = yaml.safe_load(
        (MODEL_DIR / 'etk_acoustic_nnsvs_world_multi_ar_f0_diff_mgcbap.yaml').read_text()
    )
    overrides = dict(o.split('=') for o in mdo.get_overrides(model, 258, 240))
    assert overrides['model.netG.in_dim'] == '258'
    assert overrides['model.netG.mgc_model.in_dim'] == '259'  # (x, lf0)
    assert overrides['model.netG.lf0_model.in_lf0_idx'] == '240'
    assert overrides['data.in_lf0_idx'] == '240'
    # hed に依存しない次元 (mgc 60、bap 5) は変えない
    assert all(int(v) > 200 for k, v in overrides.items() if k.endswith('in_dim'))


def _label(
    notes: list[tuple[float, float, list[str]]], lag: float = 0.0, lag0: float = 0.0
) -> str:
    """(start, end, [kinds]) の音符列から label を作る。align は母音の開始を lag [s] ずらす。"""
    lines = []
    for i, (start, end, kinds) in enumerate(notes):
        t = start + (lag0 if i == 0 else 0.0)
        for kind in kinds:
            if kind == 'v' and i > 0:
                t = start + lag
            lines.append([t, kind])
        lines[-1].append(end + (lag if i < len(notes) - 1 else 0.0))
    out = []
    for i, line in enumerate(lines):
        end = line[2] if len(line) == 3 else lines[i + 1][0]
        out.append(f'{round(float(line[0]) * SEC)} {round(float(end) * SEC)} {line[1]}@xx-{i}')
    return '\n'.join(out) + '\n'


def test_nucleus_timing_song_offset(tmp_path: Path) -> None:
    # 曲 a: 母音が 50 ms 遅れ、seg01 の先頭の休符は 100 ms 遅れる。曲 b: ずれなし
    def seg(t0: float) -> list:
        return [
            (t0, t0 + 1, ['p']),
            (t0 + 1, t0 + 2, ['c', 'v']),
            (t0 + 2, t0 + 3, ['v']),
            (t0 + 3, t0 + 4, ['p']),
        ]

    utts = {
        'a__seg00': (seg(0), 0.05, 0.0),
        'a__seg01': (seg(10), 0.05, 0.1),
        'b__seg00': (seg(0), 0.0, 0.0),
    }
    for kind in ['full_score_round_seg', 'full_align_round_seg', 'list']:
        (tmp_path / kind).mkdir()
    for utt, (notes, lag, lag0) in utts.items():
        (tmp_path / 'full_score_round_seg' / f'{utt}.lab').write_text(_label(notes))
        (tmp_path / 'full_align_round_seg' / f'{utt}.lab').write_text(_label(notes, lag, lag0))
    for s in ['train_no_dev', 'dev', 'eval']:
        (tmp_path / 'list' / f'{s}.list').write_text('\n'.join(utts) + '\n')
    out = tmp_path / 'nucleus_timing'
    cmd = [sys.executable, str(KIT_ROOT / 'utils' / 'nucleus_timing_song_offset.py')]
    subprocess.run([*cmd, '--data_dir', str(tmp_path), '--out_dir', str(out)], check=True)

    rows = [
        r.split('\t') for r in (out / 'song_offsets_by_song.tsv').read_text().split('\n')[1:-1]
    ]
    assert {r[0]: float(r[2]) for r in rows} == {'a': 0.0, 'b': -50.0}
    for utt in utts:
        score = hts.load(str(out / 'label_phone_score' / f'{utt}.lab'))
        align = hts.load(str(out / 'label_phone_align' / f'{utt}.lab'))
        assert score.start_times[0] == align.start_times[0] == 0
        # 曲単位の補正後はすべての母音のずれが全体の中央値 (50 ms) になる (seg01 の先頭のずれは残らない)
        np.testing.assert_allclose(ntso.vowel_lags(score, align), 50.0)
