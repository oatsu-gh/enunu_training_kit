#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
acoustic model の lf0_model に使う epoch の候補を、推論した F0 の評価で選ぶ (音声合成なし)。

F0 の自然さは dev loss では選べず、音色と最良の epoch も違う。lf0_model は teacher forcing で
他の stream と独立に学習されるので、重みだけを別の epoch に差し替えられる。

1. exp_dir の epochXXXX.pth ごとに lf0_model の重みを読み、BatchNorm の統計を取り直して
   (schedule-free optimizer の平均重みとずれているため) dev の区間の lf0 を推論する。
2. GT が有声で楽譜が休符でないフレームの F0 RMSE と、5-8 Hz (ビブラート帯) パワーの GT 比を求める。
3. F0 RMSE が最良の epoch と有意差のない (区間の paired bootstrap の 95% 区間が 0 を含む) epoch から、
   パワー比が 1 に近い順に候補を選ぶ。
4. 候補ごとに「音色は base (latest.pth)、lf0_model だけその epoch、BatchNorm 補正済み」の
   lf0_epochXXXX.pth と、表 lf0_epoch_select.md を出力する。

NOTE: 評価量 (--num_utts, --num_seeds) が多いほど小さい RMSE の差も有意になり、候補が減る。候補が
1 つのときは、表のパワー比も見て --num_utts などを変えるか、ほかの epoch も試聴する。

最後は試聴で決め、config.yaml の acoustic_eval_checkpoint に lf0_epochXXXX.pth を書く (stage 6 / 99)。
nnsvs.train_util.recalibrate_batch_norm のある nnsvs が必要。

usage: python utils/select_lf0_epoch.py <exp_dir> <dump_norm_dir>
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from hydra.utils import instantiate
from nnsvs.pitch import lowpass_filter
from nnsvs.train_util import recalibrate_batch_norm
from omegaconf import OmegaConf

FS = 200  # frame / s
CENT = 1200 / np.log(2)
VIBRATO_BAND = (5.0, 8.0)  # Hz
MIN_VOICED = int(0.6 * FS)  # ビブラートを測る有声区間の最短フレーム数
MIN_FRAMES = 3 * FS  # 評価区間と、BatchNorm 用の切り出しの長さ
PREFIX = 'lf0_model.'

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class Utterance:
    x: torch.Tensor  # 正規化済みの入力 (T, D)
    lf0: np.ndarray  # GT
    score_lf0: np.ndarray
    voiced: np.ndarray  # GT が有声かつ楽譜が休符でない


@dataclass
class Result:
    epoch: int
    rmse: float  # cent
    power_ratio: float
    diff: float  # 最良の epoch との RMSE の差と 95% 区間
    diff_low: float
    diff_high: float

    @property
    def eligible(self) -> bool:
        return self.diff_low <= 0


def load_model(exp_dir: Path, base: str) -> tuple[Any, dict[str, Any], int]:
    """(model, base の checkpoint, 出力特徴量の lf0 の index) を返す。"""
    config: Any = OmegaConf.load(exp_dir / 'model.yaml')
    if 'lf0_model' not in config.netG:
        raise SystemExit(f'ERROR: {config.netG._target_} は lf0_model を持たないので対象外です')
    if config.stream_sizes[1] != 1:
        raise SystemExit('ERROR: lf0 に動的特徴量 (delta) がある model には対応していません')
    checkpoint = torch.load(exp_dir / base, map_location='cpu', mmap=True, weights_only=False)
    model = instantiate(config.netG)
    model.load_state_dict(checkpoint['state_dict'])
    model._set_lf0_params()  # 残差 F0 用の scaler の値を lf0_model に渡す
    return model.eval(), checkpoint, int(config.stream_sizes[0])


def list_utts(dump_dir: Path) -> list[str]:
    """MIN_FRAMES 以上の発話名。"""
    paths = sorted((dump_dir / 'in_acoustic').glob('*-feats.npy'))
    names = [p.name for p in paths if len(np.load(p, mmap_mode='r')) >= MIN_FRAMES]
    if not names:
        raise SystemExit(f'ERROR: {dump_dir} に {MIN_FRAMES / FS:g} 秒以上の区間がありません')
    return names


def load_utterances(dump_norm_dir: Path, model: Any, lf0_idx: int, num: int) -> list[Utterance]:  # noqa: ANN401
    """Dev から等間隔に最大 num 区間を読む。"""
    in_scaler = joblib.load(dump_norm_dir / 'in_acoustic_scaler.joblib')
    out_scaler = joblib.load(dump_norm_dir / 'out_acoustic_scaler.joblib')
    dev = dump_norm_dir / 'dev'
    names = list_utts(dev)
    utts = []
    for i in np.unique(np.linspace(0, len(names) - 1, num).round().astype(int)):
        x = np.load(dev / 'in_acoustic' / names[i]).astype(np.float32)
        y = np.load(dev / 'out_acoustic' / names[i])
        n = min(len(x), len(y)) // model.reduction_factor * model.reduction_factor
        x_org = (x[:n] - in_scaler.min_) / in_scaler.scale_
        y_org = y[:n] * out_scaler.scale_ + out_scaler.mean_
        voiced = (y_org[:, lf0_idx + 1] > 0.5) & (x_org[:, model.in_rest_idx] <= 0.5)
        if voiced.any():
            score_lf0 = x_org[:, model.in_lf0_idx]
            utts.append(Utterance(torch.from_numpy(x[:n]), y_org[:, lf0_idx], score_lf0, voiced))
    return utts


def load_batches(train_dir: Path, num: int, batch_size: int = 16) -> list[Batch]:
    """学習データから無作為に切り出した (in_feats, out_feats, lengths) の mini-batch。"""
    rng = np.random.default_rng(0)
    names = list_utts(train_dir)
    batches = []
    for _ in range(num):
        xs, ys = [], []
        for name in rng.choice(names, batch_size):
            x, y = (
                np.load(train_dir / f'{d}_acoustic' / name, mmap_mode='r') for d in ('in', 'out')
            )
            start = rng.integers(0, min(len(x), len(y)) - MIN_FRAMES, endpoint=True)
            xs.append(x[start : start + MIN_FRAMES].astype(np.float32))
            ys.append(y[start : start + MIN_FRAMES].astype(np.float32))
        lengths = torch.full((batch_size,), MIN_FRAMES)
        batches.append((torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), lengths))
    return batches


def vibrato_power(residual: np.ndarray, voiced: np.ndarray) -> float:
    """有声区間ごとの VIBRATO_BAND の分散 (直線成分除去、Hann 窓) の長さ重み和。"""
    edges = np.flatnonzero(np.diff(np.r_[0, voiced.astype(int), 0]))
    total = 0.0
    for start, end in edges.reshape(-1, 2):
        n = end - start
        if n < MIN_VOICED:
            continue
        t = np.arange(n)
        r = residual[start:end]
        r = r - np.polyval(np.polyfit(t, r, 1), t)
        window = np.hanning(n)
        spec = np.abs(np.fft.rfft(r * window)) ** 2 / np.sum(window**2)
        freq = np.fft.rfftfreq(n, 1 / FS)
        total += 2 * spec[(freq >= VIBRATO_BAND[0]) & (freq <= VIBRATO_BAND[1])].sum()
    return total


def f0_stats(lf0: np.ndarray, utt: Utterance) -> list[float]:
    """1 区間の (二乗誤差の和 [cent^2], フレーム数, 帯域パワー, GT の帯域パワー)。"""
    error = (lf0 - utt.lf0)[utt.voiced] * CENT
    power, power_gt = (
        vibrato_power((f - utt.score_lf0) * CENT, utt.voiced) for f in (lf0, utt.lf0)
    )
    return [float(np.sum(error**2)), len(error), power, power_gt]


@torch.no_grad()
def evaluate(
    lf0_model: Any,  # noqa: ANN401
    utts: list[Utterance],
    num_seeds: int,
    mean: float,
    scale: float,
    device: torch.device,
) -> np.ndarray:
    """区間ごとの f0_stats (num_seeds 回の推論の平均) (U, 4)。乱数は epoch 間で共通。"""
    stats = []
    for i, utt in enumerate(utts):
        torch.manual_seed(i)
        x = utt.x.expand(num_seeds, -1, -1).to(device)
        pred = lf0_model.inference(x, [x.shape[1]] * num_seeds)
        if isinstance(pred, tuple):  # MDN: (mu, sigma)
            pred = pred[0]
        lf0s = pred[..., 0].double().cpu().numpy() * scale + mean
        # 合成時と同じ 20 Hz のローパス
        stats.append(
            np.mean([f0_stats(lowpass_filter(f, FS, cutoff=20), utt) for f in lf0s], axis=0)
        )
    return np.array(stats)


def summarize(stats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """区間の軸 (-2) で集計した (F0 RMSE, 帯域パワーの GT 比)。"""
    se, n, power, power_gt = np.moveaxis(stats.sum(axis=-2), -1, 0)
    return np.sqrt(se / n), power / np.maximum(power_gt, 1e-12)


def compare(stats: dict[int, np.ndarray], num_bootstrap: int = 10000) -> list[Result]:
    """Epoch ごとの指標と、F0 RMSE が最良の epoch との差の 95% 区間 (区間の paired bootstrap)。"""
    metrics = {epoch: summarize(s) for epoch, s in stats.items()}
    best = min(metrics, key=lambda e: metrics[e][0])
    num_utts = len(stats[best])
    idx = np.random.default_rng(0).integers(0, num_utts, (num_bootstrap, num_utts))
    boot_best = summarize(stats[best][idx])[0]
    results = []
    for epoch, (rmse, ratio) in sorted(metrics.items()):
        diffs = summarize(stats[epoch][idx])[0] - boot_best
        low, high = np.percentile(diffs, [2.5, 97.5])
        diff = rmse - metrics[best][0]
        results.append(Result(epoch, *map(float, (rmse, ratio, diff, low, high))))
    return results


def select(results: list[Result], num_candidates: int) -> list[int]:
    """F0 RMSE が最良と有意差のない epoch を、帯域パワーの GT 比が 1 に近い順に選ぶ。"""
    eligible = [r for r in results if r.eligible]
    return [r.epoch for r in sorted(eligible, key=lambda r: abs(r.power_ratio - 1))][
        :num_candidates
    ]


def make_table(results: list[Result], selected: list[int]) -> str:
    """結果の markdown 表。"""
    lines = [
        '| lf0 epoch | F0 RMSE (cent) | 最良との差 [95%] | 5-8 Hz パワー GT 比 | 有意差なし | 候補 |',
        '|---:|---:|---:|---:|:---:|:---:|',
    ]
    for r in results:
        rank = str(selected.index(r.epoch) + 1) if r.epoch in selected else ''
        lines.append(
            f'| {r.epoch} | {r.rmse:.1f} | {r.diff:+.1f} [{r.diff_low:+.1f}, {r.diff_high:+.1f}]'
            f' | {r.power_ratio:.2f} | {"o" if r.eligible else "x"} | {rank} |'
        )
    return '\n'.join(lines)


def find_epochs(exp_dir: Path, epochs: list[int] | None) -> dict[int, Path]:
    """epochXXXX.pth の一覧 (epochs があればその epoch だけ)。"""
    found = {
        int(m[1]): p
        for p in sorted(exp_dir.glob('epoch*.pth'))
        if (m := re.fullmatch(r'epoch(\d+)\.pth', p.name))
    }
    if epochs is not None:
        if missing := set(epochs) - set(found):
            raise SystemExit(f'ERROR: checkpoint がありません: epoch {sorted(missing)}')
        found = {e: found[e] for e in sorted(epochs)}
    if len(found) < 2:
        raise SystemExit(f'ERROR: 比較には {exp_dir} に epochXXXX.pth が 2 つ以上必要です')
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('exp_dir', type=Path, help='acoustic model の exp dir')
    parser.add_argument('dump_norm_dir', type=Path, help='dump/<spk>/norm')
    parser.add_argument('--out_dir', type=Path, help='出力先 (省略時は exp_dir)')
    parser.add_argument('--base', default='latest.pth', help='lf0 以外に使う checkpoint')
    parser.add_argument('--epochs', type=int, nargs='+', help='評価する epoch (省略時はすべて)')
    parser.add_argument('--num_candidates', type=int, default=3)
    parser.add_argument('--num_utts', type=int, default=40, help='dev の評価区間の数')
    parser.add_argument('--num_seeds', type=int, default=3, help='区間ごとの推論回数')
    parser.add_argument('--num_bn_batches', type=int, default=20)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    out_dir = args.out_dir or args.exp_dir
    device = torch.device(args.device)

    checkpoints = find_epochs(args.exp_dir, args.epochs)
    model, base, lf0_idx = load_model(args.exp_dir, args.base)
    model.to(device)
    utts = load_utterances(args.dump_norm_dir, model, lf0_idx, args.num_utts)
    batches = load_batches(args.dump_norm_dir / 'train_no_dev', args.num_bn_batches)
    lf0_batches = [(x, y[..., lf0_idx : lf0_idx + 1], n) for x, y, n in batches]

    stats, lf0_states = {}, {}
    for epoch, path in checkpoints.items():
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)['state_dict']
        model.lf0_model.load_state_dict(
            {k.removeprefix(PREFIX): v for k, v in state.items() if k.startswith(PREFIX)}
        )
        recalibrate_batch_norm(model.lf0_model, lf0_batches, device)
        lf0_states[epoch] = {
            PREFIX + k: v.cpu().clone() for k, v in model.lf0_model.state_dict().items()
        }
        stats[epoch] = evaluate(
            model.lf0_model, utts, args.num_seeds, model.out_lf0_mean, model.out_lf0_scale, device
        )
        rmse, ratio = summarize(stats[epoch])
        print(
            f'epoch {epoch}: F0 RMSE {rmse:.1f} cent, 5-8 Hz power ratio {ratio:.2f}', flush=True
        )

    results = compare(stats)
    selected = select(results, args.num_candidates)
    table = make_table(results, selected)

    # lf0 以外の BatchNorm は teacher forcing の入力だけで決まるので、1 回の取り直しでよい
    recalibrate_batch_norm(model, batches, device)
    state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in selected:
        torch.save(
            {
                'state_dict': state | lf0_states[epoch],
                'epoch': base.get('epoch'),
                'lf0_epoch': epoch,
            },
            out_dir / f'lf0_epoch{epoch:04d}.pth',
        )
    report = f"""# lf0_model の epoch の候補

- 評価: dev {len(utts)} 区間 x {args.num_seeds} seed、BatchNorm は取り直し済み
- 規則: F0 RMSE が最良と有意差のない epoch を、5-8 Hz パワーの GT 比が 1 に近い順に選ぶ
- 候補: {', '.join(f'`lf0_epoch{e:04d}.pth`' for e in selected)} (lf0 以外は `{args.base}`)

{table}

試聴で 1 つに決めて、config.yaml の `acoustic_eval_checkpoint` に書く。
"""
    (out_dir / 'lf0_epoch_select.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
