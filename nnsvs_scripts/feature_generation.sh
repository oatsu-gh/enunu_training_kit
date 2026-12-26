# NOTE: the script is supposed to be used called from nnsvs recipes.
# Please don't try to run the shell script directory.

if [ -z ${sample_rate+x} ]; then
    echo "ERROR: sampler_rate must be set explicitly. Please add 'sample_rate: <value>' to config.yaml."
    echo "e.g., sample_rate: 48000"
    exit -1
fi

if [[ -z ${trajectory_smoothing+x} ]]; then
    trajectory_smoothing=false
    trajectory_smoothing_cutoff=50
fi

# Feature extraction workers: feature_num_workers (empty: all cores), limited by the
# available memory (1 GB per worker; llsm uses about 0.8 GB)
feat_workers=${feature_num_workers:-$CPU_COUNT}

# LLSM: fit the V/UV threshold and the F0 search margin on the training set
# (used when vuv_hnr_threshold / f0_range_margin are "auto"; skipped otherwise)
llsm_fit_arg=""
if [[ ${acoustic_features} == *"llsm"* ]]; then
    llsm_fit_arg="acoustic.llsm_fit_json=$dump_org_dir/llsm_fit.json"
    mkdir -p $dump_org_dir
    if [ -d conf/prepare_features ]; then
        ext="--config-dir conf/prepare_features"
    else
        ext=""
    fi
    if [ -f $out_dir/llsm_fit.json ]; then
        # fitted once in stage 0 (refine_label_boundary, before the label refinement)
        xrun cp $out_dir/llsm_fit.json $dump_org_dir/llsm_fit.json
    else
        xrun $PYTHON_EXE -m nnsvs.bin.fit_llsm_vuv $ext \
            utt_list=data/list/$train_set.list out_dir=$dump_org_dir/$train_set/ \
            question_path=$question_path \
            timelag=$timelag_features duration=$duration_features acoustic=$acoustic_features \
            acoustic.sample_rate=$sample_rate \
            ${llsm_fit_arg} \
            ++max_workers=$feat_workers
    fi
fi

for s in ${datasets[@]}; do
    if [ -d conf/prepare_features ]; then
        ext="--config-dir conf/prepare_features"
    else
        ext=""
    fi
    xrun $PYTHON_EXE -m nnsvs.bin.prepare_features $ext \
        utt_list=data/list/$s.list out_dir=$dump_org_dir/$s/ \
        question_path=$question_path \
        timelag=$timelag_features duration=$duration_features acoustic=$acoustic_features \
        acoustic.sample_rate=$sample_rate \
        acoustic.trajectory_smoothing=${trajectory_smoothing} \
        ${llsm_fit_arg} \
        acoustic.trajectory_smoothing_cutoff=${trajectory_smoothing_cutoff} \
        ++max_workers=$feat_workers \
        ++gb_per_worker=1.0

done

# LLSM: report V/UV and the resynthesis per phoneme class ($dump_org_dir/llsm_check.txt)
if [[ ${acoustic_features} == *"llsm"* ]]; then
    $PYTHON_EXE $NNSVS_COMMON_ROOT/../utils/check_llsm_features.py $dump_org_dir \
        data/acoustic/label_phone_align --sets ${datasets[@]} ||
        echo "WARNING: check_llsm_features.py failed (the features are not affected)"
fi

# Compute normalization stats and apply normalization (nnsvs fit_scaler +
# preprocess_normalize in one process; same outputs, without 24 python/torch starts)
norm_ext=""
if [[ ${base_dump_norm_dir+x} && ! -z $base_dump_norm_dir ]]; then
    norm_ext="--base_norm_dir $base_dump_norm_dir"
fi
# LLSM: floor the std of near-constant (phase) dims
if [[ ${acoustic_features} == *"llsm"* ]]; then
    norm_ext="$norm_ext --llsm"
fi
xrun $PYTHON_EXE $NNSVS_COMMON_ROOT/normalize_all.py $dump_org_dir $dump_norm_dir \
    --train_set $train_set --sets ${datasets[@]} $norm_ext
