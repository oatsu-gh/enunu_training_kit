#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
学習前のラベル境界補正 (nnsvs.label_refine)。

母音→無声子音、無声子音→母音、pau→母音 の境界を llsm の HNR の有声/無声の切替点に寄せる。
{out_dir}/mono_align_round/*.lab を上書きし、元のラベルは mono_align_round_orig に残す。
dry_run ではレポートのみ出力する。レポートは {out_dir}/refine_label_boundary.{json,txt}。
既定 off (config の refine_label_boundary.enable)。
"""

import json
import logging
import shutil
from pathlib import Path
from sys import argv

import yaml

DEFAULTS = {
    'enable': False,
    'dry_run': False,
    'threshold': 'auto',  # HNR 閾値 [dB] (auto: DB 共通の fric_eer)
    'search_ms': 200,
    'min_ratio': 0.3,
    'growth_limit': 2.0,
    'fill_holes': 3,
    'pau_vowel_energy_db': 6.0,
    'refine_v_pau': False,
    'f0_floor': 70,
    'f0_ceil': 1200,
    'num_workers': 4,
    'top_n': 20,
}


def main(path_config_yaml: str | Path) -> None:
    """config の refine_label_boundary に従って補正する。"""
    with open(path_config_yaml, encoding='utf-8') as fy:
        config = yaml.safe_load(fy)
    opts = {**DEFAULTS, **(config.get('refine_label_boundary') or {})}
    if not opts['enable']:
        return
    from nnsvs import label_refine  # optional (pyllsm2)

    out_dir = Path(config['out_dir'])
    lab_dir = out_dir / 'mono_align_round'
    orig_dir = out_dir / 'mono_align_round_orig'
    labs = [
        p for p in sorted(lab_dir.glob('*.lab')) if (out_dir / 'wav' / f'{p.stem}.wav').exists()
    ]
    if len(labs) < len(list(lab_dir.glob('*.lab'))):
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
    if not opts['dry_run']:
        shutil.copytree(lab_dir, orig_dir, dirs_exist_ok=True)
    threshold = None if opts['threshold'] in (None, 'auto') else float(opts['threshold'])
    logging.info('Refining label boundaries in %s (dry_run: %s)', lab_dir, opts['dry_run'])
    rep = label_refine.refine_db(
        wavs,
        [orig_dir / p.name for p in labs] if not opts['dry_run'] else labs,
        None if opts['dry_run'] else lab_dir,
        cfg,
        threshold,
        int(config.get('sample_rate', 48000)),
        float(opts['f0_floor']),
        float(opts['f0_ceil']),
        int(opts['num_workers']),
        int(opts['top_n']),
    )
    text = label_refine.format_report(rep)
    logging.info('\n%s', text)
    (out_dir / 'refine_label_boundary.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    (out_dir / 'refine_label_boundary.txt').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(argv[1].strip('"'))
