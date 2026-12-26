"""llsm 特徴量の点検表: 音素の種類ごとに、無声と判定された割合と、再合成した波形の一致度を出す。

有声の子音が無声と判定されると、学習でも合成でも雑音になる。スペクトル誤差の平均では見えないため、
学習の前にこの表で確かめる。

usage: python utils/check_llsm_features.py dump/<spk>/org data/acoustic/label_phone_align
           [--sets train_no_dev dev eval] [--num-resynth 40]
出力: <org>/llsm_check.txt と llsm_check.json

- 無声率 (%): 全発話。
- 一致度: num_resynth 発話を特徴量から llsm (wavehax なし) で合成し、25 ms ごとに ±4 ms ずらした
  中で最も高い相互相関 (1 = 同じ形)。無声の音は雑音で作り直すため、低くて正常。
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from nnmnkwii.io import hts
from nnsvs import llsm
from scipy.signal import butter, sosfiltfilt

FRAME_PERIOD = 5  # ms
WIN, LAG = 0.025, 0.004  # 一致度の窓とずらす範囲 (秒)
CLASSES = {
    '母音': sorted(llsm.VOWELS - {'N'}),
    '鼻音・流音・半母音': ['N', 'm', 'n', 'r', 'w', 'y'],
    '有声の破裂・摩擦': ['b', 'd', 'g', 'j', 'z'],
    '無声子音': sorted(llsm.UNVOICED_CONSONANTS),
}
# 無声率がこれを超えたら警告する (%)。kodoku の試聴で、鼻音・流音・半母音の無声率が 30 % 以上の歌手は
# 大きく劣化し、12 % 以下では気にならなかった
WARN = {'母音': 10.0, '鼻音・流音・半母音': 15.0, '有声の破裂・摩擦': 30.0}


def waveform_match(ref: np.ndarray, y: np.ndarray, num_frames: int, fs: int) -> np.ndarray:
    """Frame ごとの波形の一致度 (20 Hz 未満は除く)。"""
    hop, win, lag = (int(fs * t) for t in (FRAME_PERIOD / 1000, WIN, LAG))
    sos = butter(2, 20, 'high', fs=fs, output='sos')
    n = num_frames * hop
    a, b = (np.pad(sosfiltfilt(sos, v[:n]), (win, win + n - len(v[:n]))) for v in (ref, y))
    out = np.zeros(num_frames)
    for i in range(num_frames):
        s = win + i * hop - win // 2
        u, w = a[s : s + win], b[s - lag : s + win + lag]
        power = np.maximum(np.convolve(w**2, np.ones(win), 'valid'), 0)  # 丸め誤差の負の値を除く
        out[i] = (np.correlate(w, u, 'valid') / np.sqrt(power * (u @ u) + 1e-12)).max()
    return out


def class_masks(phones: np.ndarray) -> dict[str, np.ndarray]:
    """音素の種類ごとの frame の mask。"""
    return {k: np.isin(phones, v) for k, v in CLASSES.items()}


def unvoiced_rates(items: Iterable[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """(vuv, 音素) の列から、音素の種類ごとの無声率 (%)。frame がない種類は含めない。"""
    count = {k: np.zeros(2) for k in CLASSES}
    for vuv, phones in items:
        for k, m in class_masks(phones).items():
            count[k] += (vuv[m] <= 0.5).sum(), m.sum()
    return {k: 100 * float(a / b) for k, (a, b) in count.items() if b}


def warnings(rates: dict[str, float]) -> list[str]:
    """無声率が高い種類の名前。"""
    return [k for k, th in WARN.items() if rates.get(k, 0) > th]


def load(feats: Path, label_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """特徴量と frame ごとの音素。"""
    x = np.load(feats, mmap_mode='r')
    labels = hts.load(str(label_dir / f'{feats.name.removesuffix("-feats.npy")}.lab'))
    return x, llsm.phones_per_frame(labels, len(x), FRAME_PERIOD)


def resynth_match(files: list[Path], label_dir: Path) -> dict[str, float]:
    """音素の種類ごとの、llsm で再合成した波形の一致度の平均。"""
    vals: dict[str, list[np.ndarray]] = {k: [] for k in CLASSES}
    for f in files:
        x, phones = load(f, label_dir)
        wave = np.load(str(f).replace('-feats.npy', '-wave.npy')).astype(np.float64)
        fs = round(len(wave) / len(x) / FRAME_PERIOD) * 1000
        y = llsm.synthesize_streams(*llsm.split_features(np.array(x)), fs, psdres_sampling=False)
        m = waveform_match(wave, y, len(x), fs)
        for k, mask in class_masks(phones).items():
            vals[k].append(m[mask])
    return {k: float(np.concatenate(v).mean()) for k, v in vals.items() if sum(map(len, v))}


def main() -> None:
    """点検表を作る。"""
    ap = argparse.ArgumentParser()
    ap.add_argument('org_dir', type=Path)
    ap.add_argument('label_dir', type=Path)
    ap.add_argument('--sets', nargs='+', default=['train_no_dev', 'dev', 'eval'])
    ap.add_argument('--num-resynth', type=int, default=40)
    a = ap.parse_args()
    files = [
        f for s in a.sets for f in sorted((a.org_dir / s / 'out_acoustic').glob('*-feats.npy'))
    ]
    if not files:
        raise SystemExit(f'no features in {a.org_dir}')

    songs: dict[
        str, list[tuple[np.ndarray, np.ndarray]]
    ] = {}  # 曲 (segment 名の __segNN より前) ごと
    for f in files:
        x, phones = load(f, a.label_dir)
        songs.setdefault(f.name.split('__seg')[0], []).append(
            (np.array(x[:, llsm.STREAM_SIZES[0] + 1]), phones)
        )
    rates = unvoiced_rates(i for v in songs.values() for i in v)
    by_song = {k: unvoiced_rates(v) for k, v in songs.items()}
    pick = np.random.default_rng(0).permutation(len(files))[: a.num_resynth]
    match = resynth_match([files[i] for i in sorted(pick)], a.label_dir) if len(pick) else {}

    lines = [f'llsm の特徴量の点検: {len(files)} 発話 (一致度は {len(pick)} 発話)', '']
    lines += ['無声率 %  一致度  音素の種類']
    lines += [f'{r:7.1f}  {match.get(k, float("nan")):6.3f}  {k}' for k, r in rates.items()]
    bad = {s: w for s, r in by_song.items() if (w := warnings(r))}
    if w := warnings(rates):
        lines += ['', f'WARNING: 無声率が高い: {", ".join(w)}。雑音として学習されるおそれがある']
        lines += [
            '  acoustic の設定の vuv_voiced_phone_hnr_threshold を下げるか、ラベルの境界を確かめる'
        ]
    if bad:
        worst = sorted(bad, key=lambda s: -max(by_song[s][k] / WARN[k] for k in bad[s]))[:10]
        lines += [
            '',
            f'無声率が高い曲 ({len(bad)} / {len(songs)} 曲、高い順に 10 曲まで。全曲は llsm_check.json)',
        ]
        lines += [
            f'  {s}: ' + ', '.join(f'{k} {by_song[s][k]:.0f} %' for k in bad[s]) for s in worst
        ]
    text = '\n'.join(lines)
    print(text)
    (a.org_dir / 'llsm_check.txt').write_text(text + '\n', encoding='utf-8')
    report = {'unvoiced_rate': rates, 'match': match, 'songs': by_song}
    (a.org_dir / 'llsm_check.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
