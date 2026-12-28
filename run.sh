#!/bin/bash

# Set bash to 'debug' mode, it will exit on :
# -e 'error', -u 'undefined variable', -o ... 'error in pipeline', -x 'print commands',
set -e
set -u
set -o pipefail

function xrun() {
    set -x
    $@
    set +x
}

# use embed python executional file
# NOTE: set ETK_PYTHON to use another Python (e.g. ETK_PYTHON=python bash run.sh)
PYTHON_EXE="${ETK_PYTHON:-./python-3.12.10-embed-amd64/python.exe}"
# PYTHON_EXE="python"
CONFIG_PATH="config.yaml"
CPU_COUNT=$(nproc)

script_dir=$(
    cd $(dirname ${BASH_SOURCE:-$0})
    pwd
)
NNSVS_COMMON_ROOT=./nnsvs_scripts # original: $NNSVS_ROOT/recipes/_common/spsvs
. $NNSVS_COMMON_ROOT/yaml_parser.sh || exit 1
# NNSVS_ROOT=/path/to/nnsvs
# NO2_ROOT=$NNSVS_ROOT/recipes/_common/no2
# . $NNSVS_ROOT/utils/yaml_parser.sh || exit 1;

# Validate config.yaml (unknown / duplicate keys, types, missing conf files)
$PYTHON_EXE utils/check_config.py $CONFIG_PATH || exit 1
eval $(parse_yaml $CONFIG_PATH "")

# feature_type: llsm overrides the acoustic / synthesis / vocoder settings with llsm_*
if [ "${feature_type:-world}" = llsm ]; then
    for key in acoustic_features acoustic_model acoustic_train acoustic_data synthesis \
        vocoder_model vocoder_data vocoder_discriminator vocoder_train; do
        llsm_key=llsm_$key
        printf -v "$key" "%s" "${!llsm_key}"
    done
elif [ "${feature_type:-world}" != world ]; then
    echo "ERROR: feature_type must be world or llsm (got: $feature_type)"
    exit 1
fi

# DataLoader workers of timelag / duration / nucleus_timing / acoustic training (empty: 0)
# NOTE: Python 3.14+ starts workers by forkserver at every epoch (about 4 s per loader),
# which makes the small timing models 10-60 times slower per epoch.
train_num_workers=${train_num_workers:-0}

# CPU threads per process (torch / numpy). torch uses all cores by default, and on a busy
# machine (other jobs, feature extraction workers) the threads spin-wait on each other:
# acoustic CPU step 9 s with 4 threads vs > 400 s with 24 (load 20+). OMP_NUM_THREADS wins.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${cpu_threads:-4}}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS}

# Unpacked cuDNN LSTM on CUDA (nnsvs.util.run_unpacked_lstm): same weights and output, but one
# kernel per layer instead of one per time step. Acoustic training on WSL2: 2.1 -> 0.56 s/step.
export NNSVS_UNPACKED_RNN=${NNSVS_UNPACKED_RNN:-1}

train_set="train_no_dev"
dev_set="dev"
eval_set="eval"
datasets=($train_set $dev_set $eval_set)
testsets=($dev_set $eval_set)

dumpdir=dump
dump_org_dir=$dumpdir/$spk/org
dump_norm_dir=$dumpdir/$spk/norm

stage=0
stop_stage=0

# . $NNSVS_ROOT/utils/parse_options.sh || exit 1;
. $NNSVS_COMMON_ROOT/parse_options.sh || exit 1

# exp name
if [ -z ${tag:=} ]; then
    expname=${spk}
else
    expname=${spk}_${tag}
fi
expdir=exp/$expname

if [ ${stage} -le -1 ] && [ ${stop_stage} -ge -1 ]; then
    if [ ! -e $db_root ]; then
        cat <<EOF
stage -1: Downloading

This recipe does not download the archive of singing voice database automatically to
provide you the opportunity to read the original license.

Please visit https://drive.google.com/drive/folders/1XA2cm3UyRpAk_BJb1LTytOWrhjsZKbSN
and read the term of services, and then download the singing voice database manually.
EOF
    fi
fi

# # NNSVS ORIGINAL STAGE 0 FROM HERE -------------------------------------------------------------------
# if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
#     echo "stage 0: Data preparation"
#     sh $NO2_ROOT/utils/data_prep.sh ./config.yaml ust
#     mkdir -p data/list

#     echo "train/dev/eval split"
#     # NOTE: 110 songs in total
#     find data/acoustic/ -type f -name "*.wav" -exec basename {} .wav \; \
# 	 | sort > data/list/utt_list.txt
#     # # 5 songs for dev/eval
#     grep -e ERROR data/list/utt_list.txt > data/list/$eval_set.list
#     grep -e Baptism data/list/utt_list.txt > data/list/$dev_set.list
#     # NOTE: exclude namine_ritsu_hana_seg12 to avoid alignment and audio length mitmatch. Probably a bug of data_prep.sh
#     grep -v -e ERROR -e Baptism -e namine_ritsu_hana_seg12 data/list/utt_list.txt > data/list/$train_set.list
# fi
# # NNSVS ORIGINAL STAGE 0 UNTIL HERE -------------------------------------------------------------------

# Enunu Training Kit Customized Stage 0 FROM HERE -------------------------------------------------------
# Prepare files in singing-database for training
if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
    echo "========================================="
    echo "#                                       #"
    echo "#  stage 0: Data preparation            #"
    echo "#                                       #"
    echo "========================================="
    rm -rf $out_dir
    rm -f preprocess_data.py.log
    $PYTHON_EXE preprocess_data.py $CONFIG_PATH || exit 1
    echo ""
fi
# Enunu Training Kit Customized STAGE 0 UNTIL HERE -------------------------------------------------------------------

# Run the rest of the steps
# Please check the script file for more details
. $NNSVS_COMMON_ROOT/run_common_steps_dev.sh

if [ ${stage} -le 101 ] && [ ${stop_stage} -ge 101 ]; then
    echo "stage 101: Feature generation"
    . $NNSVS_COMMON_ROOT/feature_generation2.sh
fi
