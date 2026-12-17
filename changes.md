# enunu_training_kit 変更一覧 (main → dev)

- **比較元:** `origin/main` (`2bed477`)
- **比較先:** `dev` (`c3497cf`、19 commit)。未 commit の変更はありません。
- **記号:**
  - ⚠ 出力や動作、既定値が変わる変更
  - ➕ 追加 (既存の動作は変わらない)
  - ➖ 削除
  - 🔧 内部の修正 (仕様は変わらない)

## 1. 動作・既定値が変わる変更

|     | 変更                                            | commit                   | 影響                                                                                                                                                                                  |
| --- | ----------------------------------------------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ⚠   | timelag / duration の既定 train config を early stopping 付きにした | 3ab2f2e, 610cd02 | `config.yaml` の `timelag_train` / `duration_train` が `*_schedulefree_earlystop` (nepochs 1000、patience 150、`restore_best: true`) になった。学習は dev loss が止まった時点で終わり、`latest.pth` は `best_loss.pth` で上書きされる |
| ⚠   | 依存を `requirements.txt` から `pyproject.toml` に移した | ec0e4e4, 8372d96 | `requirements.txt` は削除。nnsvs は `oatsu-gh/nnsvs@dev` (`[llsm]` extra)、pyllsm2、wavehax が入る。parallel_wavegan は `oatsu-gh/ParallelWaveGAN@dev`、usfgan は `HN-UnifiedSourceFilterGAN@nnsvs-etk`、pysptk / nnmnkwii は `enunu-python312` fork (pkg_resources 除去)。`prepare_etk_dist.py` は pyproject.toml を読む。**環境の再構築が必要** (ruff 設定は `~/.config/ruff/ruff.toml` を継承し、line-length 99 / quote single の指定をやめた) |
| ⚠   | model config の hed 依存値を dump と hed から自動算出する | 371ba9c, 1180406, 6980a95 | `in_dim` と `in_lf0_idx` は `utils/model_dim_overrides.py` が学習時に dump から求めて override する。acoustic model の `in_ph_start_idx` / `in_ph_end_idx` は null で、nnsvs が hed から算出する。`in_ph_end_idx` は排他的な値 (102→103、106→107) で、これまでの値は 1 ずれていた。`embed_dim: null` の model は int のままにした (nnsvs が無条件に引くため)。embed 系の次元は 254→256。**既存 checkpoint とは model 形状が変わることがある** |
| ⚠   | nucleus timing の録音ずれ補正を曲単位にした      | acaf0b1                  | `nucleus_timing_offset_correction: song` (既定) は `utils/nucleus_timing_song_offset.py` で、曲の母音ずれの中央値から曲ごとに補正する。segment 単位 (nnsvs 既定) は `utt`、補正なしは `none`。segment ごとの歌い癖や、segment 先頭の休符のずれが後続に乗るのを避ける |
| ⚠   | stage 11 が generator 名に `wavehax` を含むと Wavehax を学習する | 39fe432          | それ以外は従来どおり uSFGAN。stage 99 / pack は `checkpoints/` 配下の checkpoint と llsm の `feature_type` も扱う                                                                      |
| ⚠   | bat が stage の失敗で止まる                      | ddde1ba                  | `01`〜`04` と `99` の bat は stage が失敗すると `:error` に飛び、`exit /b 1` する。従来は失敗しても次の stage に進んでいた。`.gitattributes` で `*.bat` を CRLF 固定にした           |
| ⚠   | llsm の学習データ作りに V/UV・F0 margin の fit を組み込んだ | 2253e76, ff4fe55 | `feature_generation.sh` / `feature_generation2.sh` が dump の前に `nnsvs-fit-llsm-vuv` を実行し、`<dump_org_dir>/llsm_fit.json` を作る。llsm の yaml は `vuv_hnr_threshold: auto`、`f0_range_margin: auto`、`f0_outlier_win: 7`、`f0_outlier_cent: 100` (F0 外れ値の median 置換)。out の scaler は `min_std=1e-3`。ff4fe55 は margin の percentile の説明を直した。**llsm は re-dump と再学習が必要** |
| ⚠   | `synthesis.sh` が `++synthesis.dtype` を渡す、`-m` で呼ぶ | 8372d96         | synthesis config に `dtype` がなく stage 6 が `Key 'dtype' is not in struct` で落ちていたのを直した。`nnsvs.bin.*` は `python -m` で呼ぶ                                                    |
| ⚠   | `generate.sh` を削除                             | 8372d96                  | nnsvs 側で `nnsvs-generate` が廃止されており、未使用だった                                                                                                                              |
| ⚠   | stage 0 のラベル境界補正 `refine_label_boundary` と、llsm の V/UV 閾値・F0 margin の fit の一本化 | c3497cf, 2cc8b31 | `config.yaml` の `refine_label_boundary.enable` (**既定 true**)。pyllsm2 が必要。compare_mono_align_and_mono_score の後で、補正前のラベルと楽譜 (`full_score_round`、曲単位の音域) から F0 margin と HNR 閾値 (fric_eer) を 1 回 fit して `{out_dir}/llsm_fit.json` に保存し、`mono_align_round` の 母音↔無声子音・pau→母音 の境界を HNR の有声・無声の切替点に寄せる (元ラベルは `mono_align_round_orig`、レポートは `{out_dir}/refine_label_boundary.{json,txt}`)。`dry_run: true` は fit と報告だけ。`f0_scan_method` (harvest / dio) は margin fit 用の 1 回目の F0。`num_workers` は空きメモリで制限 (1 曲 3 GB)。`refine_v_pau` は user の聴感で不採用 (既定 false)。stage 1 (llsm) の `feature_generation{,2}.sh` は `{out_dir}/llsm_fit.json` があれば `nnsvs-fit-llsm-vuv` を実行せず複製する。llsm yaml は `vuv_threshold_method: fric_eer`。**ラベルが変わるので全 model の再学習が必要** |

## 2. 追加機能

|     | 変更                                  | commit                   | 内容                                                                                                                                                                      |
| --- | ------------------------------------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ➕  | `feature_type: llsm` と Wavehax の学習経路 | 39fe432                  | `config.yaml` の `feature_type` (既定 `world`) を `llsm` にすると、`run.sh` が `llsm_*` の設定 (`llsm_acoustic_features` / `_model` / `_train` / `_data`、`llsm_synthesis`、`llsm_vocoder_*`) で acoustic・synthesis・vocoder の設定を上書きする。既定は psdres_stats 版 (src 233 次元)。追加したもの: `conf/prepare_features/acoustic/nnsvs_contrib_llsm_48k{,_psdres_stats}.yaml`、`etk_acoustic_nnsvs_llsm_*` model、`conf/train_wavehax/`、`train_wavehax.sh` (stage 14 も)、`nnsvs_scripts/nnsvs2wavehax.py`、synthesis 設定 `llsm_gv{,_wavehax}`、`world_gv_wavehax`。`pack_model.sh` と `prepare_voc_features.sh` も対応。postfilter (stage 7-8) は非対応 |
| ➕  | stage 5: nucleus timing の学習        | 3ab2f2e, acaf0b1         | timelag + duration の代わりに使える model。`train_nucleus_timing.sh`、`conf/train/nucleus_timing/`、`05_TRAIN_NUCLEUS_TIMING_MODEL.bat`。既定は Laplace 回帰 + 子音の log 長 (`nucleus_timing_linear_consonant: false`)。使うには `use_nucleus_timing: true` (既定 false)。timing 学習は nepochs 1000 + patience 150 の early stopping (既定 `etk_nucleus_timing_earlystop`)。synthesis でも timelag / duration の model は読み込まれる |
| ➕  | acoustic の early stopping train config | 3af98dd, 610cd02       | `etk_acoustic_schedulefree_earlystop` (nepochs 1000、patience 30、`restore_best: true`、checkpoint 間隔 50)。**非 diffusion の acoustic 専用** で、既定は llsm のみ (`llsm_acoustic_train`)。world の既定 (`etk_acoustic_diffusion_schedulefree`) は diffusion なので early stopping なし (dev loss と品質の相関が弱いため) |
| ➕  | `utils/model_dim_overrides.py`、`utils/nucleus_timing_song_offset.py` | 371ba9c, acaf0b1 | 上記の自動算出と曲単位補正の本体 |
| ➕  | `05_TRAIN_NUCLEUS_TIMING_MODEL.bat`、`prepare_etk_dist.py` の配布対象追加 | ddde1ba | stage 5 のみ実行する bat                                                                                                                                                  |
| ➕  | `run.sh` の `ETK_PYTHON`              | 8372d96                  | 同梱 Python 以外の Python を指定できる (未指定なら従来どおり)                                                                                                             |
| ➕  | Python 3.15 対応                       | 8372d96                  | NumPy 2 と audioop-lts を 3.13 以上で入れ、3.15 では tensorflow を入れない                                                                                                |

## 3. 削除

|     | 変更                  | commit  | 理由・代替                                     |
| --- | --------------------- | ------- | ---------------------------------------------- |
| ➖  | `requirements.txt`    | ec0e4e4 | `pyproject.toml` の `dependencies` に統一      |
| ➖  | `nnsvs_scripts/generate.sh` | 8372d96 | `nnsvs-generate` の廃止                  |

## 4. 内部の修正

|     | 変更                                                                         | commit                   |
| --- | ---------------------------------------------------------------------------- | ------------------------ |
| 🔧  | ruff / ty の指摘をすべて解消し、型注釈を付けた (stage0、utils、scripts、`prepare_etk_dist.py`)。`zip` は `strict=False` で従来の動作を維持 | f7c1054, 6672bd5 |
| 🔧  | `scaler_joblib2npy_voc` は NumPy 2.5 対応で `.item()` を使う                   | f7c1054                  |
| 🔧  | `nnsvs2usfgan.py` は `write_hdf5` に str を渡す                               | a7008bb                  |
| 🔧  | uSFGAN の schedulefree config から `resume` を削除                            | 9350395                  |
| 🔧  | smoke test を追加 (`tests/`: stage 0、scripts、train config、model dim、曲単位 offset) | f7c1054, 5194e9d |
