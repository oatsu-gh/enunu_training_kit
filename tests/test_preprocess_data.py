"""Stage 0 (preprocess_data.py) の smoke test。小さな歌唱 DB を作って全工程を通す。"""

import json
import wave
from pathlib import Path

import numpy as np
import pytest
import yaml

import preprocess_data

KIT_ROOT = Path(__file__).resolve().parents[1]
N_SONGS = 6  # dev / eval / train に 1 つ以上ずつ割り振られる最小数
SR = 48000
# (歌詞, 音素, 長さ [s])。テンポ 120 で 480 tick = 0.5 s
NOTES = [('R', ['pau'], 0.5), ('あ', ['a'], 0.5), ('か', ['k', 'a'], 0.5), ('R', ['pau'], 0.5)]
UST_HEADER = '[#VERSION]\nUST Version1.2\n[#SETTING]\nTempo=120.00\nTracks=1\nMode2=True\n'


def _write_song(db_dir: Path, name: str) -> None:
    ust = UST_HEADER
    for i, (lyric, _, _) in enumerate(NOTES):
        ust += f'[#{i:04}]\nLength=480\nLyric={lyric}\nNoteNum=60\n'
    (db_dir / f'{name}.ust').write_text(ust + '[#TRACKEND]\n', encoding='cp932')

    lines, t = [], 0
    for _, phonemes, dur in NOTES:
        # 子音は 0.1 s、残りを母音にする
        durs = [dur] if len(phonemes) == 1 else [0.1, dur - 0.1]
        for ph, d in zip(phonemes, durs, strict=True):
            lines.append(f'{t} {t + round(d * 1e7)} {ph}')
            t += round(d * 1e7)
    (db_dir / f'{name}.lab').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    n = int(SR * 2.5)
    # 弱い雑音: 純音だと llsm の HNR が inf になり閾値を求められない
    noise = 0.003 * np.random.default_rng(0).standard_normal(n)
    x = ((0.3 * np.sin(2 * np.pi * 261.6 * np.arange(n) / SR) + noise) * 32767).astype(np.int16)
    with wave.open(str(db_dir / f'{name}.wav'), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())


@pytest.fixture
def config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_dir = tmp_path / 'singing_database'
    db_dir.mkdir()
    for i in range(N_SONGS):
        _write_song(db_dir, f'song{i}')
    config = yaml.safe_load((KIT_ROOT / 'config.yaml').read_text(encoding='utf-8'))
    config['utaupy_table_path'] = str(KIT_ROOT / config['utaupy_table_path'])
    config['question_path'] = str(KIT_ROOT / config['question_path'])
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    # ログを kit 内ではなく tmp_path に書く
    monkeypatch.setattr(preprocess_data, '__file__', str(tmp_path / 'preprocess_data.py'))
    return path


def test_preprocess_data(config_path: Path) -> None:
    preprocess_data.main(config_path)
    data = config_path.parent / 'data'
    utt = (data / 'list' / 'utt_list.txt').read_text().split()
    assert len(utt) == N_SONGS
    for name in ('dev.list', 'eval.list', 'train_no_dev.list'):
        assert (data / 'list' / name).read_text().split()
    for sub in ('timelag/label_phone_align', 'duration/label_phone_align', 'acoustic/wav'):
        assert len(list((data / sub).iterdir())) == N_SONGS


@pytest.mark.parametrize(('enable', 'dry_run'), [(True, True), (True, False), (False, False)])
def test_refine_label_boundary(config_path: Path, enable: bool, dry_run: bool) -> None:
    pytest.importorskip('pyllsm2')
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    assert config['refine_label_boundary']['enable']  # 既定 on
    config['refine_label_boundary'] |= {'enable': enable, 'dry_run': dry_run, 'num_workers': 1}
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    preprocess_data.main(config_path)
    data = config_path.parent / 'data'
    assert (data / 'refine_label_boundary.txt').exists() == enable
    assert (data / 'mono_align_round_orig').exists() == (enable and not dry_run)
    assert len((data / 'list' / 'utt_list.txt').read_text().split()) == N_SONGS
    if enable:  # stage 1 (llsm) が読む fit
        fit = json.loads((data / 'llsm_fit.json').read_text(encoding='utf-8'))
        assert fit['source'] == 'nnsvs.label_refine'
        assert len(fit['f0_range_margin']) == 2
