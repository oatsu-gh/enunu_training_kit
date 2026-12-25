# NOTE: This script is for development purpose. It is subject to change without any notice.
# NOTE: The script is supposed to be used called from nnsvs recipes.
# Please don't try to run the shell script directory.

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#   stage 1: Feature generation         #"
    echo "#                                       #"
    echo "========================================="
    . $NNSVS_COMMON_ROOT/feature_generation.sh
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#   stage 2: TRAIN time-lag model       #"
    echo "#                                       #"
    echo "========================================="
    . $NNSVS_COMMON_ROOT/train_timelag.sh
fi

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#   stage 3: TRAIN duration model       #"
    echo "#                                       #"
    echo "========================================="
    . $NNSVS_COMMON_ROOT/train_duration.sh
fi

if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#   stage 4: TRAIN acoustic model       #"
    echo "#                                       #"
    echo "========================================="
    . $NNSVS_COMMON_ROOT/train_acoustic.sh
fi

if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#   stage 5: TRAIN nucleus timing model #"
    echo "#                                       #"
    echo "========================================="
    . $NNSVS_COMMON_ROOT/train_nucleus_timing.sh
fi

if [ ${stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#   stage 6: SYNTHESIS waveforms        #"
    echo "#                                       #"
    echo "========================================="
    . $NNSVS_COMMON_ROOT/synthesis.sh
fi

if [ ${stage} -le 7 ] && [ ${stop_stage} -ge 7 ]; then
    echo "=============================================================#"
    echo "#                                                            #"
    echo "#   stage 7: PREPARE input/output features for post-filter   #"
    echo "#                                                            #"
    echo "=============================================================#"
    . $NNSVS_COMMON_ROOT/prepare_postfilter.sh
fi

if [ ${stage} -le 8 ] && [ ${stop_stage} -ge 8 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 8: TRAIN post-filter                              #"
    echo "#                                                           #"
    echo "============================================================="
    . $NNSVS_COMMON_ROOT/train_postfilter.sh
fi

if [ ${stage} -le 9 ] && [ ${stop_stage} -ge 9 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 9: PREPARE vocoder input/output features          #"
    echo "#                                                           #"
    echo "============================================================="
    . $NNSVS_COMMON_ROOT/prepare_voc_features.sh
fi

if [ ${stage} -le 10 ] && [ ${stop_stage} -ge 10 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 10: TRAIN Parallel WaveGAN vocoder                #"
    echo "#                                                           #"
    echo "============================================================="
    if [ ! -z ${pretrained_vocoder_checkpoint} ]; then
        extra_args="--resume $pretrained_vocoder_checkpoint"
    else
        extra_args=""
    fi
    # NOTE: copy normalization stats to expdir for convenience
    echo $dump_norm_dir/$train_set/in_vocoder
    mkdir -p $expdir/$vocoder_model
    cp -v $dump_norm_dir/in_vocoder*.npy $expdir/$vocoder_model
    xrun $PYTHON_EXE -m parallel_wavegan.bin.train --config conf/train_parallel_wavegan/${vocoder_model}.yaml \
        --train-dumpdir $dump_norm_dir/$train_set/in_vocoder \
        --dev-dumpdir $dump_norm_dir/$dev_set/in_vocoder/ \
        --outdir $expdir/$vocoder_model $extra_args
fi

if [ ${stage} -le 11 ] && [ ${stop_stage} -ge 11 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 11: TRAIN uSFGAN / Wavehax vocoder                #"
    echo "#                                                           #"
    echo "============================================================="
    # Wavehax if the generator config name contains "wavehax" (e.g. llsm), uSFGAN otherwise
    if [[ ${vocoder_model} == *"wavehax"* ]]; then
        . $NNSVS_COMMON_ROOT/train_wavehax.sh
    else
        . $NNSVS_COMMON_ROOT/train_usfgan.sh
    fi
fi

if [ ${stage} -le 12 ] && [ ${stop_stage} -ge 12 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 12: SYNTHESIZE waveforms from exracted features   #"
    echo "#                                                           #"
    echo "============================================================="
    . $NNSVS_COMMON_ROOT/anasyn.sh
fi

if [ ${stage} -le 13 ] && [ ${stop_stage} -ge 13 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 13: TRAIN SiFi-GAN vocoder                        #"
    echo "#                                                           #"
    echo "============================================================="
    . $NNSVS_COMMON_ROOT/train_sifigan.sh
fi

if [ ${stage} -le 14 ] && [ ${stop_stage} -ge 14 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 14: TRAIN Wavehax vocoder                         #"
    echo "#                                                           #"
    echo "============================================================="
    . $NNSVS_COMMON_ROOT/train_wavehax.sh
fi

# Optional: after stage 4, compare the epochs of lf0_model and write the candidates
# (lf0_epochXXXX.pth). Choose one by listening and set it as acoustic_eval_checkpoint.
if [ ${stage} -le 15 ] && [ ${stop_stage} -ge 15 ]; then
    echo "============================================================="
    echo "#                                                           #"
    echo "#   stage 15: SELECT lf0_model epochs (acoustic model)      #"
    echo "#                                                           #"
    echo "============================================================="
    xrun $PYTHON_EXE utils/select_lf0_epoch.py $expdir/$acoustic_model $dump_norm_dir
fi

if [ ${stage} -le 99 ] && [ ${stop_stage} -ge 99 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#   stage 99: Pack models for SVS       #"
    echo "#                                       #"
    echo "========================================="
    # PWG
    if [[ -z "${vocoder_eval_checkpoint}" && -f ${expdir}/${vocoder_model}/config.yml ]]; then
        vocoder_eval_checkpoint="$(ls -dt "$expdir/$vocoder_model"/*.pkl | head -1 || true)"
    # uSFGAN / Wavehax
    elif [[ -z "${vocoder_eval_checkpoint}" && -f ${expdir}/${vocoder_model}/config.yaml ]]; then
        vocoder_eval_checkpoint="$(ls -dt "$expdir/$vocoder_model"/*.pkl 2>/dev/null | head -1 || true)"
        # upstream wavehax saves checkpoints under checkpoints/
        if [ -z "${vocoder_eval_checkpoint}" ]; then
            vocoder_eval_checkpoint="$(ls -dt "$expdir/$vocoder_model"/checkpoints/*.pkl 2>/dev/null | head -1 || true)"
        fi
    fi
    # Determine the directory name of a packed model
    if [ -e "$vocoder_eval_checkpoint" ]; then
        # PWG's expdir or packed model's dir
        voc_dir=$(dirname $vocoder_eval_checkpoint)
        # upstream wavehax: config.yaml is one level up from checkpoints/
        if [ "$(basename $voc_dir)" = "checkpoints" ]; then
            voc_dir=$(dirname $voc_dir)
        fi
        # PWG's expdir
        if [ -e ${voc_dir}/config.yml ]; then
            voc_config=${voc_dir}/config.yml
            vocoder_config_name=$(basename $(grep config: ${voc_config} | awk '{print $2}'))
            vocoder_config_name=${vocoder_config_name/.yaml/}
        # uSFGAN
        elif [ -e ${voc_dir}/config.yaml ]; then
            voc_config=${voc_dir}/config.yaml
            vocoder_config_name=$(basename $(grep out_dir: ${voc_config} | awk '{print $2}'))
        # Packed model's dir
        elif [ -e ${voc_dir}/vocoder_model.yaml ]; then
            # NOTE: assuming PWG for now
            voc_config=${voc_dir}/vocoder_model.yaml
            vocoder_config_name=$(basename $(grep config: ${voc_config} | awk '{print $2}'))
            vocoder_config_name=${vocoder_config_name/.yaml/}
        else
            echo "ERROR: vocoder config is not found!"
            exit 1
        fi
        dst_dir=packed_models/${expname}_${timelag_model}_${duration_model}_${acoustic_model}_${vocoder_config_name}
    else
        dst_dir=packed_models/${expname}_${timelag_model}_${duration_model}_${acoustic_model}
    fi

    if [[ ${acoustic_features} == *"melf0"* ]]; then
        feature_type="melf0"
    elif [[ ${acoustic_features} == *"llsm"* ]]; then
        feature_type="llsm"
    else
        feature_type="world"
    fi

    # ----- original NNSVS scripts from here ------------------------------------------------
    # # Find settings needed for inference
    # local_config_path=conf/prepare_features/acoustic/${acoustic_features}.yaml
    # global_config_path=conf/prepare_features/acoustic/${acoustic_features}.yaml
    # if [ -e $local_config_path ]; then
    #     relative_f0=$(grep relative_f0 $local_config_path | awk '{print $2}')
    #     subphone_features=$(grep subphone_features $local_config_path | awk '{print $2}')
    #     use_world_codec=$(grep use_world_codec $local_config_path | awk '{print $2}')
    #     frame_period=$(grep frame_period $local_config_path | awk '{print $2}')
    #     elif [ -e $global_config_path ]; then
    #     relative_f0=$(grep relative_f0 $global_config_path | awk '{print $2}')
    #     subphone_features=$(grep subphone_features $global_config_path | awk '{print $2}')
    #     use_world_codec=$(grep use_world_codec $global_config_path | awk '{print $2}')
    #     frame_period=$(grep frame_period $global_config_path | awk '{print $2}')
    # else
    #     echo "config file not found: $local_config_path or $global_config_path"
    #     exit 1
    # fi
    # ----- original NNSVS scripts until here -----------------------------------------------
    # ----- ETK modified from here ------------------------------------------------
    # Find settings needed for inference
    local_config_path=conf/prepare_features/acoustic/${acoustic_features}.yaml
    if [ -e $local_config_path ]; then
        relative_f0=$(grep relative_f0 $local_config_path | awk '{print $2}')
        subphone_features=$(grep subphone_features $local_config_path | awk '{print $2}')
        use_world_codec=$(grep use_world_codec $local_config_path | awk '{print $2}')
        frame_period=$(grep frame_period $local_config_path | awk '{print $2}')
    else
        echo "config file not found: $local_config_path"
        exit 1
    fi
    # ----- ETK modified until here-----------------------------------------------

    mkdir -p $dst_dir
    # global config file
    cat >${dst_dir}/config.yaml <<EOL
# Global configs
sample_rate: ${sample_rate}
frame_period: ${frame_period}
log_f0_conditioning: true
use_world_codec: ${use_world_codec}
feature_type: ${feature_type}

# Model-specific synthesis configs
timelag:
    allowed_range: [-20, 20]
    allowed_range_rest: [-40, 40]
    force_clip_input_features: true
duration:
    force_clip_input_features: true
acoustic:
    subphone_features: ${subphone_features}
    force_clip_input_features: true
    relative_f0: ${relative_f0}
EOL

    . $NNSVS_COMMON_ROOT/pack_model.sh

    # Edit config.yaml for ENUNU --------------------------------
    $PYTHON_EXE utils/edit_packed_model_config.py ${dst_dir}/config.yaml ./pyproject.toml ${feature_type} \
        conf/synthesis/synthesis/${synthesis}.yaml
    # -----------------------------------------------------------
fi
