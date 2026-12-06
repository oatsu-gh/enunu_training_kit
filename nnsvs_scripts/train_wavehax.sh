# NOTE: the script is supposed to be used called from run.sh (stage 11 or 14).
# Please don't try to run the shell script directory.
# Ported from nnsvs/recipes/_common/spsvs/train_wavehax.sh.

if [[ -z "${vocoder_model}" ]]; then
    echo "ERROR: vocoder_model is not specified."
    echo "Please specify a vocoder config name"
    echo "Note that conf/train_wavehax/generator/\${vocoder_model}.yaml must exist."
    exit 1
fi

if [[ ${acoustic_features} == *"melf0"* ]]; then
    feature_type="melf0"
elif [[ ${acoustic_features} == *"llsm"* ]]; then
    feature_type="llsm"
else
    feature_type="world"
fi

# feature_type must be in vocoder_data name
if [[ ${vocoder_data} != *${feature_type}* ]]; then
    echo "ERROR: feature_type (${feature_type}) is not in vocoder_data config name (${vocoder_data})"
    echo "Please check config.yaml and specify appropriate vocoder_data config."
    exit 1
fi

# Resume: upstream wavehax saves checkpoints under checkpoints/, the nnsvs fork directly in out_dir
extra_args=""
if [ ! -z "${pretrained_vocoder_checkpoint}" ]; then
    ckpt_basename=$(basename "${pretrained_vocoder_checkpoint}")
    if [[ "$ckpt_basename" =~ ^checkpoint-([0-9]+)steps\.pkl$ ]]; then
        resume_steps="${BASH_REMATCH[1]}"
    else
        echo "ERROR: pretrained_vocoder_checkpoint must be named checkpoint-<steps>steps.pkl (got: $ckpt_basename)"
        exit 1
    fi
    if [ ! -e "$expdir/$vocoder_model/checkpoint-${resume_steps}steps.pkl" ] &&
        [ ! -e "$expdir/$vocoder_model/checkpoints/checkpoint-${resume_steps}steps.pkl" ]; then
        echo "ERROR: checkpoint-${resume_steps}steps.pkl is not found in $expdir/$vocoder_model"
        echo "Resume only supports continuing training within the same experiment directory."
        exit 1
    fi
    extra_args="train.resume=${resume_steps}"
fi

# Re-convert stale dump_wavehax (older than the vocoder features or of another feature type)
stamp=dump_wavehax/stats/scaler.joblib
if [ -d dump_wavehax ]; then
    if [ ! -e $stamp ] || [ "$(cat dump_wavehax/feature_type 2>/dev/null)" != "$feature_type" ] ||
        [ -n "$(find $dump_norm_dir -name '*.npy' -path '*in_vocoder*' -newer $stamp | head -1)" ] ||
        [ $dump_norm_dir/out_acoustic_scaler.joblib -nt $stamp ]; then
        echo "WARN: dump_wavehax is stale (older than $dump_norm_dir or another feature type). Regenerating."
        rm -rf dump_wavehax
    fi
fi

# Convert NNSVS's data to wavehax's format
if [ ! -d dump_wavehax ]; then
    xrun $PYTHON_EXE $NNSVS_COMMON_ROOT/nnsvs2wavehax.py config.yaml dump_wavehax --feature_type $feature_type
    echo $feature_type >dump_wavehax/feature_type
fi

# NOTE: copy normalization stats to expdir for convenience
mkdir -p $expdir/$vocoder_model
cp -v $dump_norm_dir/in_vocoder*.npy $expdir/$vocoder_model

# NOTE: conf/train_wavehax/generator/${vocoder_model}.yaml must exist
cmdstr="$PYTHON_EXE -m wavehax.bin.train --config-dir conf/train_wavehax/ \
    data=$vocoder_data \
    discriminator=$vocoder_discriminator \
    train=$vocoder_train \
    generator=$vocoder_model \
    data.train_audio=dump_wavehax/scp/${spk}_sr${sample_rate}_train_no_dev.scp \
    data.train_feat=dump_wavehax/scp/${spk}_sr${sample_rate}_train_no_dev.list \
    data.valid_audio=dump_wavehax/scp/${spk}_sr${sample_rate}_dev.scp \
    data.valid_feat=dump_wavehax/scp/${spk}_sr${sample_rate}_dev.list \
    data.eval_audio=dump_wavehax/scp/${spk}_sr${sample_rate}_eval.scp \
    data.eval_feat=dump_wavehax/scp/${spk}_sr${sample_rate}_eval.list \
    data.stats=dump_wavehax/stats/scaler.joblib \
    out_dir=$expdir/$vocoder_model $extra_args"
echo $cmdstr
eval $cmdstr
