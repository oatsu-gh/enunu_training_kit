# enunu_training_kit 変更一覧 (main → dev)

- **比較元:** `origin/main` (`2bed477`)
- **比較先:** `dev`。未 commit の変更はありません。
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
| ⚠   | 学習を速くする (timing) | b891a2b, b780fa6, afe3ee2, e934076 | timelag / duration の schedulefree config は `use_detect_anomaly: false` (true は 3-6 倍遅い)。timelag model は nnsvs と同じ 32 x 3、dropout 0.5 (旧 256 x 2、0.6)。`config.yaml` の `train_num_workers` (空: 0) を timelag / duration / nucleus_timing / acoustic の DataLoader に渡す (Python 3.14 以降は worker を epoch ごとに forkserver で起動するため、2 では timelag smoke が 0.15 → 9 s/epoch に遅くなる) |
| ⚠   | segment を休符の中央で切るようにした | 0e5388b, a1128e2 | `segment_mode: rest` (既定)。楽譜で 1 拍 (60 / tempo 秒) 以上かつ録音で無音 (0.1 s 以上) の休符を候補に、歌唱部分が `segment_rest.min_length` (3 s) 以上になった最初の候補の中央で切る。短い最後の segment は直前に結合し、`max_length` (12 s) を超える segment だけ録音で無音の短い休符でも切る。切った休符は前後の端に最大 `edge_pause` (0.5 s) ずつ残す (子音・語尾・ブレスを落とさない)。リツ Ver2.0.2 で 1315 → 2295 segment (平均 7.7 s、最長 49.8 s)、batch 8 の 1 epoch は 142 → 252 step。`segment_mode: legacy` で旧挙動 |
| ⚠   | timelag の学習データを nnsvs の finalize_lab と同じにした、acoustic の楽譜ラベルを音声の先頭にそろえた | d1351a6, f4b322b, 0c846b2, 4146a65 | `timelag_label_filter.enable` (既定 true)。音符の先頭の音素だけを残し (従来は全音素で学習し、合成時は音符の先頭だけを予測していた)、楽譜の offset を `offset_correction_mode` (既定 `keep_global_median`: segment ごとのずれのうち DB 全体の中央値からの残差だけ補正し、歌い手の先行は残す。`segment` は nnsvs の旧既定、`none` は補正なし) で補正し、補正後に残る中央値から 95 ms (休符 195 ms) を超える timelag を除く。有効な音符が半分未満の segment は全 model の学習から除外する。acoustic の `label_phone_score` は自身の先頭ではなく音声の切り出し位置 (align の先頭) で 0 にそろえる (nnsvs f83b337 と同じ) |
| ⚠   | acoustic の world / melf0 model で phoneme embedding を有効にした | 058d9a9 | nnsvs dev と同じ `embed_dim: 256`、`in_ph_start_idx` / `in_ph_end_idx` は hed から自動。**既存 checkpoint とは model 形状が変わる** |
| ⚠   | dev / eval の分割を曲単位にした | f0c46eb | `list_by` (既定 `song`) を読むようにした (従来は設定を無視して segment 単位で、同じ曲の隣の segment が dev と train に分かれていた) |
| ⚠   | llsm の `prepare_static_features` に V/UV・F0 の設定を移植、`f0_margin_percentile: [1, 99]` を明記 | 5e71ed4 | V/UV 方式名は `vowel_fric_err` (旧名 `fric_eer`) |
| ⚠   | acoustic の学習を速くする (CPU の極端に遅い step、eval 間隔、CPU thread 数) | nnsvs 9c9001a, d879442, ebc6fe7, c0baa46 / d2b9dd4, 0582739 | **遅い step の原因**: CPU では可変長の packed LSTM が fused kernel を使えず時刻ごとの loop になり、15 x 1300 frame の batch で 1 step 数百 s (LSTM 単体で 40 倍遅い)。nnsvs の `run_packed_rnn` が CPU では系列ごとに LSTM を回す (出力は同じ、GPU は従来の packed のまま)。smoke の acoustic 1 epoch 1905 → 136 s。`config.yaml` の `cpu_threads` (空: 4) を `OMP_NUM_THREADS` / `MKL_NUM_THREADS` に渡す (torch は既定で全 core を使い、負荷の高い machine では 4 thread 9 s / 24 thread 400 s 超)。acoustic の train config は `eval_epoch_interval: 10` (eval_model の合成を 10 epoch ごと、dev loss は毎 epoch)。nnsvs の Dataset cache は `num_workers: 0` なら Manager ではなく通常の list。AR F0 decoder (zoneout 0) の teacher forcing は 1 回の fused LSTM (出力・勾配は同じ) |
| ⚠   | 学習前に `config.yaml` を検証する | 8864a17 | `run.sh` の最初に `utils/check_config.py`。未知のキー (近い候補を表示)、重複キー、型・範囲・選択肢の誤り、存在しない conf ファイル (model / train / data / synthesis / hed / table) で停止。`no` / `yes` / `on` / `off` など YAML 1.1 の真偽値は警告 |
| ⚠   | 楽譜の先頭の音素が音声の開始以前に終わる segment を学習から除外 | f606d9f | `lab_shift_score` が楽譜自身の先頭でそろえて lag が消えるため、警告して全 model から除外する (学習 list は共通)。リツ Ver2.0.2 では 0 件 |
| ⚠   | timelag model を VP 128 x 5 (kernel 5、dropout 0.3) にし、early stopping は dev loss (NLL) に戻す (RMSE ES + dropout 0.5 は nit で悪化、CV 母音 MAE 25.5→34) | d684032 | nnsvs 8905d85 と同じ判断。optimizer は RAdamScheduleFree のまま。**timelag は再学習が必要** |
| ⚠   | stage 0-1 のデータ作成を速くする (harvest の 30 s 分割、曲単位 F0・HNR の再利用) | a54f0bc, 963d930 / nnsvs 9ebca71, 0278acb | `refine_label_boundary.harvest_chunk` (既定 `all`: 2 回の harvest とも 30 s ずつ前後 1 s 付き、`scan`: 1 回目だけ、`none`: 従来の曲全体)。wav は 1 回だけ読み、energy も 30 s ずつ計算する。`llsm_cache` (既定 true) は曲単位の F0 (correct_vuv 前) と HNR を `data/llsm_cache` に保存し、`finalize_lab_and_wav` が segment ごとに `data/acoustic/llsm_cache` に切り出し、stage 1 (llsm yaml の `llsm_cache_dir`) は harvest と HNR を計算し直さない (無ければ従来どおり計算)。`num_workers` 既定 4 → 8 (`all` は 1 曲 1.5 GB で制限)。リツ Ver2.0.2 110 曲で stage 0+1 が 50.6 → 18.4 分 (stage 0 41.6 → 14.0、stage 1 9.0 → 4.4)、stage 0 の PSS ピーク 11.8 → 8.1 GB。従来比: V/UV 閾値 12.49 → 12.54 dB、補正後の境界 1.7 % が移動 (中央値 5 ms)、最終特徴量の V/UV 不一致 0.68 % (lf0 中央値 0.002 cent、p99 16 cent。大半は cache の F0 探索範囲が曲単位になるため)。**llsm は re-dump と再学習が必要** |

## 2. 追加機能

|     | 変更                                  | commit                   | 内容                                                                                                                                                                      |
| --- | ------------------------------------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ➕  | `feature_type: llsm` と Wavehax の学習経路 | 39fe432                  | `config.yaml` の `feature_type` (既定 `world`) を `llsm` にすると、`run.sh` が `llsm_*` の設定 (`llsm_acoustic_features` / `_model` / `_train` / `_data`、`llsm_synthesis`、`llsm_vocoder_*`) で acoustic・synthesis・vocoder の設定を上書きする。既定は psdres_stats 版 (src 233 次元)。追加したもの: `conf/prepare_features/acoustic/nnsvs_contrib_llsm_48k{,_psdres_stats}.yaml`、`etk_acoustic_nnsvs_llsm_*` model、`conf/train_wavehax/`、`train_wavehax.sh` (stage 14 も)、`nnsvs_scripts/nnsvs2wavehax.py`、synthesis 設定 `llsm_gv{,_wavehax}`、`world_gv_wavehax`。`pack_model.sh` と `prepare_voc_features.sh` も対応。postfilter (stage 7-8) は非対応 |
| ➕  | stage 5: nucleus timing の学習        | 3ab2f2e, acaf0b1         | timelag + duration の代わりに使える model。`train_nucleus_timing.sh`、`conf/train/nucleus_timing/`、`05_TRAIN_NUCLEUS_TIMING_MODEL.bat`。既定は Laplace 回帰 + 子音の log 長 (`nucleus_timing_linear_consonant: false`)。使うには `use_nucleus_timing: true` (既定 false)。timing 学習は nepochs 1000 + patience 150 の early stopping (既定 `etk_nucleus_timing_earlystop`)。synthesis でも timelag / duration の model は読み込まれる。stage 99 (`pack_model.sh`) は `use_nucleus_timing: true` のときだけ packed model に `nucleus_timing/` (model.pth・model.yaml・scaler 2 つ・role_stats json) と config.yaml の `nucleus_timing:` を加える (nnsvs 3b3546e 相当、false なら従来と同じ。`SPSVS` は自動で nucleus を選び、`timing_model=timelag_duration` で戻せる) |
| ➕  | acoustic の early stopping train config | 3af98dd, 610cd02       | `etk_acoustic_schedulefree_earlystop` (nepochs 1000、patience 30、`restore_best: true`、checkpoint 間隔 50)。**非 diffusion の acoustic 専用** で、既定は llsm のみ (`llsm_acoustic_train`)。world の既定 (`etk_acoustic_diffusion_schedulefree`) は diffusion なので early stopping なし (dev loss と品質の相関が弱いため) |
| ➕  | `utils/model_dim_overrides.py`、`utils/nucleus_timing_song_offset.py` | 371ba9c, acaf0b1 | 上記の自動算出と曲単位補正の本体 |
| ➕  | `05_TRAIN_NUCLEUS_TIMING_MODEL.bat`、`prepare_etk_dist.py` の配布対象追加 | ddde1ba | stage 5 のみ実行する bat                                                                                                                                                  |
| ➕  | `run.sh` の `ETK_PYTHON`              | 8372d96                  | 同梱 Python 以外の Python を指定できる (未指定なら従来どおり)                                                                                                             |
| ➕  | Python 3.15 対応                       | 8372d96                  | NumPy 2 と audioop-lts を 3.13 以上で入れ、3.15 では tensorflow を入れない                                                                                                |
| ➕  | llsm の diffusion acoustic model | afaf544 | `etk_acoustic_nnsvs_llsm_psdres_stats_multi_ar_f0_diff` (hmc と src を diffusion、src の denoiser は hmc と同じ容量)。`llsm_acoustic_train: etk_acoustic_diffusion_schedulefree` と組み合わせる |
| ➕  | llsm の src low-pass (`src_smoothing_cutoff: 10`) を既定で有効化 | (本 commit) | llsm の packed `config.yaml` に `src_smoothing_cutoff: 10` を書く (`utils/edit_packed_model_config.py`)。`conf/synthesis/synthesis/llsm_gv*.yaml` も同値。nnsvs の SPSVS / `nnsvs-synthesis` が読む (nnsvs master 6243c0e 以降が必要)。無効化は 0 |

## 3. 削除

|     | 変更                  | commit  | 理由・代替                                     |
| --- | --------------------- | ------- | ---------------------------------------------- |
| ➖  | `requirements.txt`    | ec0e4e4 | `pyproject.toml` の `dependencies` に統一      |
| ➖  | `nnsvs_scripts/generate.sh` | 8372d96 | `nnsvs-generate` の廃止                  |
| ➖  | `stage0/segment_lab_old.py`、`nnsvs_scripts/multidb_*.sh`、`train_acoustic_gan.sh`、`utils/{research_timelag,reverse_lab,reverse_wav}.py` | 簡素化 | どこからも参照されない。legacy 分割は `segment_lab.py` の `segment_mode: legacy` が担う |
| ➖  | nnsvs の CI 用 conf (`*_test.yaml`、`test_melf0`、`world_nit-song070`) と `RUNNING_TEST_RECIPES` 分岐 | 簡素化 | etk では使わない。`test.yaml` (動作確認用の小さな設定) は残した |

## 4. 内部の修正

|     | 変更                                                                         | commit                   |
| --- | ---------------------------------------------------------------------------- | ------------------------ |
| 🔧  | ruff / ty の指摘をすべて解消し、型注釈を付けた (stage0、utils、scripts、`prepare_etk_dist.py`)。`zip` は `strict=False` で従来の動作を維持 | f7c1054, 6672bd5 |
| 🔧  | `scaler_joblib2npy_voc` は NumPy 2.5 対応で `.item()` を使う                   | f7c1054                  |
| 🔧  | `nnsvs2usfgan.py` は `write_hdf5` に str を渡す                               | a7008bb                  |
| 🔧  | uSFGAN の schedulefree config から `resume` を削除                            | 9350395                  |
| 🔧  | smoke test を追加 (`tests/`: stage 0、scripts、train config、model dim、曲単位 offset) | f7c1054, 5194e9d |
| 🔧  | `check_lab`: 不正ラベルの判定を `!= 0` に、短音素の修正後の書き込みをループの外に | c5fb190 |
| 🔧  | stage0: `utaupy.hts.load` に str を渡す (ty) | 502855a |
| 🔧  | schedule-free の train config は `lr_scheduler: null` (旧 `ExponentialLR(gamma=1.0)`、nnsvs e4e17b4)。timelag / duration の weight_decay (0.01 / 0.001) は 2025-08 の未調整の暫定値と明記 | ddd28c3 |
| 🔧  | stage 1 の正規化を 1 process に (`nnsvs_scripts/normalize_all.py`)。nnsvs の fit_scaler 6 回 + preprocess_normalize 18 回の起動 (torch import、worker 起動で約 2 分) をなくした。出力は bit 一致 (`tests/test_normalize_all.py`) | fda29c9 |
| 🔧  | stage 1 の特徴量抽出の worker 数 `feature_num_workers` (空: 全 core) を空きメモリで制限 (1 worker 1 GB、llsm 実測 0.7-0.8 GB)。24 worker で 21 GB 使い OOM していた。nnsvs `prepare_features` の pool を 1 つにまとめた (nnsvs 222766a) | 56f705b |
