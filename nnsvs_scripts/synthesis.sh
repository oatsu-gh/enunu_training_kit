# NOTE: the script is supposed to be used called from nnsvs recipes.
# Please don't try to run the shell script directory.

if [ -d conf/synthesis ]; then
    ext="--config-dir conf/synthesis"
else
    ext=""
fi

if [ -z $timelag_eval_checkpoint ]; then
    timelag_eval_checkpoint=best_loss.pth
fi
if [ -z $duration_eval_checkpoint ]; then
    duration_eval_checkpoint=best_loss.pth
fi
if [ -z $acoustic_eval_checkpoint ]; then
    acoustic_eval_checkpoint=latest.pth
fi

if [ -z "${vocoder_eval_checkpoint}" ]; then
    if [ ! -z "${vocoder_model}" ]; then
        vocoder_eval_checkpoint="$(ls -dt "${expdir}/${vocoder_model}"/*.pkl 2>/dev/null | head -1 || true)"
    fi
fi
# upstream wavehax saves checkpoints under checkpoints/
if [ -z "${vocoder_eval_checkpoint}" ] && [ ! -z "${vocoder_model}" ]; then
    vocoder_eval_checkpoint="$(ls -dt "${expdir}/${vocoder_model}"/checkpoints/*.pkl 2>/dev/null | head -1 || true)"
fi

# Default vocoder without a neural vocoder checkpoint
if [[ ${acoustic_features} == *"llsm"* ]]; then
    default_vocoder=llsm
else
    default_vocoder=world
fi

if [ -z "${vocoder_eval_checkpoint}" ]; then
    dst_name=synthesis_${timelag_model}_${duration_model}_${acoustic_model}_${default_vocoder}
else
    if [ ! -z "${vocoder_model}" ]; then
        dst_name=synthesis_${timelag_model}_${duration_model}_${acoustic_model}_${vocoder_model}
    else
        vocoder_name=$(dirname ${vocoder_eval_checkpoint})
        vocoder_name=$(basename $vocoder_name)
        dst_name=synthesis_${timelag_model}_${duration_model}_${acoustic_model}_${vocoder_name}
    fi
fi

# Optional nucleus timing model (stage 5) instead of timelag + duration
# NOTE: timelag and duration models are still loaded by nnsvs.bin.synthesis
nucleus_timing_args=""
if [ "${use_nucleus_timing:-false}" = true ]; then
    nucleus_timing_args="+nucleus_timing.exp_dir=$expdir/$nucleus_timing_model +nucleus_timing.checkpoint=${nucleus_timing_eval_checkpoint:-latest.pth}"
    dst_name=${dst_name}_${nucleus_timing_model}
fi

for s in ${testsets[@]}; do
    for input in label_phone_score label_phone_align; do
        if [ $input = label_phone_score ]; then
            ground_truth_duration=false
        else
            ground_truth_duration=true
        fi
        
        xrun $PYTHON_EXE -m nnsvs.bin.synthesis $ext \
        synthesis=$synthesis \
        synthesis.sample_rate=$sample_rate \
        synthesis.qst=$question_path \
        synthesis.ground_truth_duration=$ground_truth_duration \
        timelag.checkpoint=$expdir/${timelag_model}/$timelag_eval_checkpoint \
        timelag.in_scaler_path=$dump_norm_dir/in_timelag_scaler.joblib \
        timelag.out_scaler_path=$dump_norm_dir/out_timelag_scaler.joblib \
        timelag.model_yaml=$expdir/${timelag_model}/model.yaml \
        duration.checkpoint=$expdir/${duration_model}/$duration_eval_checkpoint \
        duration.in_scaler_path=$dump_norm_dir/in_duration_scaler.joblib \
        duration.out_scaler_path=$dump_norm_dir/out_duration_scaler.joblib \
        duration.model_yaml=$expdir/${duration_model}/model.yaml \
        acoustic.checkpoint=$expdir/${acoustic_model}/$acoustic_eval_checkpoint \
        acoustic.in_scaler_path=$dump_norm_dir/in_acoustic_scaler.joblib \
        acoustic.out_scaler_path=$dump_norm_dir/out_acoustic_scaler.joblib \
        acoustic.model_yaml=$expdir/${acoustic_model}/model.yaml \
        vocoder.checkpoint=$vocoder_eval_checkpoint \
        utt_list=./data/list/$s.list \
        in_dir=data/acoustic/$input/ \
        out_dir=$expdir/$dst_name/$s/$input \
        ++synthesis.dtype=$dtype $nucleus_timing_args
    done
done
