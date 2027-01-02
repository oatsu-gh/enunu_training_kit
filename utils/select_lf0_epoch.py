#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
acoustic model の lf0_model に使う epoch の候補を、推論した F0 の評価で選ぶ (音声合成なし)。

F0 の自然さは dev loss では選べず、音色と最良の epoch も違う。lf0_model は teacher forcing で
他の stream と独立に学習されるので、重みだけを別の epoch に差し替えられる。

1. exp_dir の epochXXXX.pth ごとに lf0_model の重みを読み、BatchNorm の統計を取り直して
   (schedule-free optimizer の平均重みとずれているため) dev の区間の lf0 を推論する。
2. 音符と音符の切り替わりごとに、安定感と表現力を GT と比べる (指標は utils/f0_quality.py)。
3. 次の順で候補を選ぶ (試聴の順位と合うことを確かめた規則)。
   (1) 安定感: 楽譜からのずれが GT の歌唱自身のずれ以下 (音痴でない)
   (2) 場所: 切り替わりの形の相関が最良との差 SHAPE_TOLERANCE 以内 (場違いな抑揚がない)
   (3) 表現力: オーバーシュート・しゃくり・ビブラートなどの GT からのずれが小さい順
4. 候補ごとに「音色は base (latest.pth)、lf0_model だけその epoch」の
   lf0_epochXXXX.pth と、表 lf0_epoch_select.md を出力する。

最後は試聴で決め、config.yaml の acoustic_eval_checkpoint に lf0_epochXXXX.pth を書く (stage 6 / 99)。
nnsvs.train_util.recalibrate_batch_norm のある nnsvs が必要。

usage: python utils/select_lf0_epoch.py <exp_dir> <dump_norm_dir>
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from hydra.utils import instantiate
from nnsvs.train_util import recalibrate_batch_norm
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.f0_quality import (
    FS,
    METRICS,
    Metrics,
    Rows,
    expression_error,
    is_stable,
    measure,
    summarize,
)

SHAPE_TOLERANCE = 0.04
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
    metrics: Metrics
    error: float  # 表現力の GT からのずれ
    stable: bool
    placed: bool  # 切り替わりの形の相関が最良とほぼ同じ

    @property
    def eligible(self) -> bool:
        return self.stable and self.placed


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


@torch.no_grad()
def evaluate(
    lf0_model: Any,  # noqa: ANN401
    utts: list[Utterance],
    num_seeds: int,
    mean: float,
    scale: float,
    device: torch.device,
) -> list[Rows]:
    """区間・推論ごとの指標の元の値。乱数は epoch 間で共通。"""
    rows = []
    for i, utt in enumerate(utts):
        torch.manual_seed(i)
        x = utt.x.expand(num_seeds, -1, -1).to(device)
        pred = lf0_model.inference(x, [x.shape[1]] * num_seeds)
        if isinstance(pred, tuple):  # MDN: (mu, sigma)
            pred = pred[0]
        lf0s = pred[..., 0].double().cpu().numpy() * scale + mean
        rows += [measure(f, utt.lf0, utt.score_lf0, utt.voiced) for f in lf0s]
    return rows


def compare(metrics: dict[int, Metrics], gt: Metrics) -> list[Result]:
    """Epoch ごとに規則 (1) (2) を満たすかと、表現力のずれを求める。"""
    stable = {epoch: is_stable(m, gt) for epoch, m in metrics.items()}
    best_shape = max((m['shape'] for e, m in metrics.items() if stable[e]), default=np.inf)
    return [
        Result(
            epoch,
            m,
            expression_error(m, gt),
            stable[epoch],
            placed=m['shape'] >= best_shape - SHAPE_TOLERANCE,
        )
        for epoch, m in sorted(metrics.items())
    ]


def select(results: list[Result], num_candidates: int) -> list[int]:
    """規則を満たす epoch を、表現力のずれが小さい順に選ぶ。"""
    eligible = sorted((r for r in results if r.eligible), key=lambda r: r.error)
    return [r.epoch for r in eligible[:num_candidates]]


def make_table(results: list[Result], gt: Metrics, selected: list[int]) -> str:
    """結果の markdown 表。"""

    def cells(m: Metrics) -> str:
        return ' | '.join(f'{m[k]:.2f}' if abs(gt[k]) <= 1 else f'{m[k]:.1f}' for k in METRICS)

    lines = [
        f'| lf0 epoch | {" | ".join(METRICS)} | 表現力のずれ | 安定感 | 場所 | 候補 |',
        '|---:' * (len(METRICS) + 2) + '|:---:|:---:|:---:|',
        f'| GT | {cells(gt)} | 0 |  |  |  |',
    ]
    for r in results:
        rank = str(selected.index(r.epoch) + 1) if r.epoch in selected else ''
        marks = ' | '.join('o' if ok else 'x' for ok in (r.stable, r.placed))
        lines.append(f'| {r.epoch} | {cells(r.metrics)} | {r.error:.3f} | {marks} | {rank} |')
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
    parser.add_argument(
        '--num_bn_batches',
        type=int,
        default=0,
        help='BatchNorm の統計を取り直す mini-batch の数。0: checkpoint の統計を使う'
        ' (学習時に取り直していない古い checkpoint では 20 を指定する)',
    )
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

    metrics, lf0_states = {}, {}
    gt: Metrics = {}
    for epoch, path in checkpoints.items():
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)['state_dict']
        model.lf0_model.load_state_dict(
            {k.removeprefix(PREFIX): v for k, v in state.items() if k.startswith(PREFIX)}
        )
        recalibrate_batch_norm(model.lf0_model, lf0_batches, device)
        lf0_states[epoch] = {
            PREFIX + k: v.cpu().clone() for k, v in model.lf0_model.state_dict().items()
        }
        rows = evaluate(
            model.lf0_model, utts, args.num_seeds, model.out_lf0_mean, model.out_lf0_scale, device
        )
        metrics[epoch], gt = summarize(rows)
        print(
            f'epoch {epoch}: shape {metrics[epoch]["shape"]:.2f}, '
            f'expression error {expression_error(metrics[epoch], gt):.3f}',
            flush=True,
        )

    results = compare(metrics, gt)
    selected = select(results, args.num_candidates)
    table = make_table(results, gt, selected)
    if not selected:
        raise SystemExit(f'ERROR: 安定感の基準を満たす epoch がありません\n\n{table}')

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

- 評価: dev {len(utts)} 区間 x {args.num_seeds} seed
- 規則: 安定感 (off, off50 が GT 以下) と場所 (shape が最良との差 {SHAPE_TOLERANCE} 以内) を満たす
  epoch を、表現力のずれが小さい順に選ぶ。指標の意味は `utils/f0_quality.py` を参照
- 候補: {', '.join(f'`lf0_epoch{e:04d}.pth`' for e in selected)} (lf0 以外は `{args.base}`)

{table}

試聴で 1 つに決めて、config.yaml の `acoustic_eval_checkpoint` に書く。
"""
    (out_dir / 'lf0_epoch_select.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
