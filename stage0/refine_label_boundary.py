#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
学習前のラベル境界補正 (nnsvs.label_refine) と、llsm の V/UV 閾値・F0 margin の fit。

母音→無声子音、無声子音→母音、pau→母音 の境界を llsm の HNR の有声/無声の切替点に寄せる。
{out_dir}/mono_align_round/*.lab を上書きし、元のラベルは mono_align_round_orig に残す。
音域は full_score_round の楽譜から曲単位で求める (ノートの無い区間は無視)。

fit (補正前のラベルで 1 回だけ) は {out_dir}/llsm_fit.json に保存し、stage 1 の llsm の
V/UV と F0 margin (auto のとき) はこれを読む (nnsvs-fit-llsm-vuv を再実行しない)。
dry_run ではラベルを変えず、fit とレポート ({out_dir}/refine_label_boundary.{json,txt}) のみ。
"""

import json
import logging
import shutil
from pathlib import Path
from sys import argv

import yaml

KIT_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    'enable': True,
    'dry_run': False,
    'threshold': 'auto',  # HNR 閾値 [dB] (auto: DB 共通の vowel_fric_err)
    'search_ms': 200,
    'min_ratio': 0.3,
    'growth_limit': 2.0,
    'fill_holes': 3,
    'pau_vowel_energy_db': 6.0,
    'refine_v_pau': False,  # user の聴感で不採用 (元ラベルが最良)
    'f0_scan_method': 'harvest',  # margin fit 用の 1 回目の F0 (harvest | dio)
    'harvest_chunk': 'all',  # harvest を 30 s ずつ: none | scan (1 回目のみ) | all
    'llsm_cache': True,  # 曲単位の F0・HNR を {out_dir}/llsm_cache に保存し stage 1 で再利用
    'num_workers': 8,  # 空きメモリで自動制限 (harvest_chunk: all は 1 曲 1.5 GB、他は 3 GB)
    'top_n': 20,
}


def llsm_acoustic_config(config: dict) -> dict:
    """llsm の acoustic 設定 (percentile, correct_vuv など。無ければ空)。"""
    name = config.get('llsm_acoustic_features')
    path = KIT_ROOT / 'conf' / 'prepare_features' / 'acoustic' / f'{name}.yaml'
    if not name or not path.exists():
        return {}
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def main(path_config_yaml: str | Path) -> None:
    """config の refine_label_boundary に従って fit と補正をする。"""
    with open(path_config_yaml, encoding='utf-8') as fy:
        config = yaml.safe_load(fy)
    opts = {**DEFAULTS, **(config.get('refine_label_boundary') or {})}
    if not opts['enable']:
        return
    from nnsvs import label_refine  # optional (pyllsm2)

    out_dir = Path(config['out_dir'])
    lab_dir = out_dir / 'mono_align_round'
    orig_dir = out_dir / 'mono_align_round_orig'
    score_dir = out_dir / 'full_score_round'
    all_labs = sorted(lab_dir.glob('*.lab'))
    labs = [p for p in all_labs if (out_dir / 'wav' / f'{p.stem}.wav').exists()]
    if len(labs) < len(all_labs):
        logging.warning('labels without wav are not refined')
    wavs = [out_dir / 'wav' / f'{p.stem}.wav' for p in labs]
    cfg = label_refine.RefineConfig(
        search_ms=float(opts['search_ms']),
        min_ratio=float(opts['min_ratio']),
        growth_limit=float(opts['growth_limit']),
        fill_holes=int(opts['fill_holes']),
        pau_vowel_energy_db=float(opts['pau_vowel_energy_db']),
        refine_v_pau=bool(opts['refine_v_pau']),
    )
    ac = llsm_acoustic_config(config)
    fit = label_refine.FitConfig(
        sample_rate=int(config.get('sample_rate', 48000)),
        f0_scan_method=str(opts['f0_scan_method']),
        f0_extractor=str(ac.get('f0_extractor', 'harvest')),
        margin_percentile=tuple(ac.get('f0_margin_percentile', (1, 99))),
        vuv_percentile=float(ac.get('vuv_auto_percentile', 99.5)),
        correct_vuv=bool(ac.get('correct_vuv', False)),
        res_type=str(ac.get('res_type', 'scipy')),
        harvest_chunk=str(opts['harvest_chunk']),
    )
    if not opts['dry_run']:
        shutil.copytree(lab_dir, orig_dir, dirs_exist_ok=True)
    threshold = None if opts['threshold'] in (None, 'auto') else float(opts['threshold'])
    logging.info('Refining label boundaries in %s (dry_run: %s)', lab_dir, opts['dry_run'])
    rep = label_refine.refine_db(
        wavs,
        labs if opts['dry_run'] else [orig_dir / p.name for p in labs],
        None if opts['dry_run'] else lab_dir,
        cfg,
        fit,
        [score_dir / p.name for p in labs],
        threshold,
        int(opts['num_workers']),
        int(opts['top_n']),
        out_dir / 'llsm_fit.json',
        out_dir / 'llsm_cache' if opts['llsm_cache'] else None,
    )
    text = label_refine.format_report(rep)
    logging.info('\n%s', text)
    (out_dir / 'refine_label_boundary.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    (out_dir / 'refine_label_boundary.txt').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(argv[1].strip('"'))
