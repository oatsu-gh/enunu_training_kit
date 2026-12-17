# NOTE: the script is supposed to be used called from run.sh (stage 5).
# Please don't try to run the shell script directory.
# Prepare data for and train the nucleus timing model (replaces timelag + duration).
# Ported from nnsvs/recipes/_common/spsvs/run_nucleus_timing.sh.

nucleus_timing_model=${nucleus_timing_model:-etk_nucleus_timing_vp_laplace}

# Recording offset correction: song (per song, ETK default), utt (per segment, nnsvs) or none
case ${nucleus_timing_offset_correction:-song} in
song)
    # labels corrected per song from data/full_{score,align}_round_seg (stage 0 outputs)
    xrun $PYTHON_EXE utils/nucleus_timing_song_offset.py --data_dir $out_dir --out_dir $out_dir/nucleus_timing
    offset_args="--label_dir $out_dir/nucleus_timing --no_offset_correction"
    ;;
utt) offset_args="--label_dir $out_dir/acoustic" ;;
none) offset_args="--label_dir $out_dir/acoustic --no_offset_correction" ;;
*)
    echo "ERROR: nucleus_timing_offset_correction must be song, utt or none"
    exit 1
    ;;
esac

xrun $PYTHON_EXE -m nnsvs.bin.prepare_nucleus_timing \
    --question_path $question_path --dump_dir $dumpdir/$spk \
    --list_dir $out_dir/list --data_dir $out_dir/nucleus_timing $offset_args \
    $([ "${nucleus_timing_linear_consonant:-false}" = true ] && echo --linear_consonant)

# model input dim depends on the hed file
nucleus_timing_in_dim=$($PYTHON_EXE -c "import sys, numpy as np; print(np.load(sys.argv[1]).shape[1])" \
    "$(ls $dump_norm_dir/$train_set/in_nucleus_timing/*-feats.npy | head -1)")

xrun $PYTHON_EXE -m nnsvs.bin.train --config-dir conf/train/nucleus_timing \
    model=$nucleus_timing_model \
    train=${nucleus_timing_train:-etk_nucleus_timing_earlystop} \
    data=${nucleus_timing_data:-etk_nucleus_timing} \
    data.num_workers=${train_num_workers:-0} \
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
