# #!/usr/bin/env bash
# set -uxo pipefail

# export VERL_HOME=${VERL_HOME:-"${HOME}/verl"}
# export TRAIN_FILE=${TRAIN_FILE:-"${VERL_HOME}/data/dapo-math-17k.parquet"}
# export TEST_FILE=${TEST_FILE:-"${VERL_HOME}/data/aime-2024.parquet"}
# export OVERWRITE=${OVERWRITE:-0}

# mkdir -p "${VERL_HOME}/data"

# if [ ! -f "${TRAIN_FILE}" ] || [ "${OVERWRITE}" -eq 1 ]; then
#   wget -O "${TRAIN_FILE}" "https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/main/data/dapo-math-17k.parquet?download=true"
# fi

# if [ ! -f "${TEST_FILE}" ] || [ "${OVERWRITE}" -eq 1 ]; then
#   wget -O "${TEST_FILE}" "https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024/resolve/main/data/aime-2024.parquet?download=true"
# fi

#!/usr/bin/env bash
set -uxo pipefail

export VERL_HOME=${VERL_HOME:-"${HOME}/verl"}
export TRAIN_FILE=${TRAIN_FILE:-"${VERL_HOME}/data/dapo-math-17k.parquet"}
export TEST_FILE=${TEST_FILE:-"${VERL_HOME}/data/aime-2024.parquet"}
export OVERWRITE=${OVERWRITE:-0}

export HF_MIRROR=${HF_MIRROR:-"https://hf-mirror.com"}

mkdir -p "${VERL_HOME}/data"

if [ ! -f "${TRAIN_FILE}" ] || [ "${OVERWRITE}" -eq 1 ]; then
  wget -c -O "${TRAIN_FILE}" \
    "${HF_MIRROR}/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/main/data/dapo-math-17k.parquet"
fi

if [ ! -f "${TEST_FILE}" ] || [ "${OVERWRITE}" -eq 1 ]; then
  wget -c -O "${TEST_FILE}" \
    "${HF_MIRROR}/datasets/BytedTsinghua-SIA/AIME-2024/resolve/main/data/aime-2024.parquet"
fi
