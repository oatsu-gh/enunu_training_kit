# NOTE: the script is supposed to be used called from run.sh (stage 5).
# Please don't try to run the shell script directory.
# Prepare data for and train the nucleus timing model (replaces timelag + duration).
# Ported from nnsvs/recipes/_common/spsvs/run_nucleus_timing.sh.

nucleus_timing_model=${nucleus_timing_model:-etk_nucleus_timing_vp_laplace}

# stage 0 outputs (data/acoustic/label_phone_{score,align}, data/list) are used
xrun $PYTHON_EXE -m nnsvs.bin.prepare_nucleus_timing \
    --question_path $question_path --dump_dir $dumpdir/$spk \
    --data_dir $out_dir/nucleus_timing \
    $([ "${nucleus_timing_linear_consonant:-false}" = true ] && echo --linear_consonant)

# model input dim depends on the hed file
nucleus_timing_in_dim=$($PYTHON_EXE -c "import sys, numpy as np; print(np.load(sys.argv[1]).shape[1])" \
    "$(ls $dump_norm_dir/$train_set/in_nucleus_timing/*-feats.npy | head -1)")

xrun $PYTHON_EXE -m nnsvs.bin.train --config-dir conf/train/nucleus_timing \
    model=$nucleus_timing_model \
    train=${nucleus_timing_train:-etk_nucleus_timing_earlystop} \
    data=${nucleus_timing_data:-etk_nucleus_timing} \
    model.netG.in_dim=$nucleus_timing_in_dim \
    data.train_no_dev.in_dir=$dump_norm_dir/$train_set/in_nucleus_timing/ \
    data.train_no_dev.out_dir=$dump_norm_dir/$train_set/out_nucleus_timing/ \
    data.dev.in_dir=$dump_norm_dir/$dev_set/in_nucleus_timing/ \
    data.dev.out_dir=$dump_norm_dir/$dev_set/out_nucleus_timing/ \
    data.in_scaler_path=$dump_norm_dir/in_nucleus_timing_scaler.joblib \
    data.out_scaler_path=$dump_norm_dir/out_nucleus_timing_scaler.joblib \
    train.out_dir=$expdir/$nucleus_timing_model \
    train.log_dir=tensorboard/${expname}_$nucleus_timing_model

# synthesis loads the scalers and role stats from the exp dir
cp -v $dump_norm_dir/*_nucleus_timing_scaler.joblib \
    $dump_norm_dir/out_nucleus_timing_role_stats.json $expdir/$nucleus_timing_model/
