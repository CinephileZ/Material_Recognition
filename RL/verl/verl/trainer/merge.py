# export PYTHONPATH=.:$PYTHONPATH

from verl.model_merger.fsdp_model_merger import FSDPModelMerger
from verl.model_merger.base_model_merger import ModelMergerConfig

config = ModelMergerConfig(
    operation="merge",
    backend="fsdp",
    local_dir="./checkpoints/Verl/qwen3-vl-4b-rl-stage/global_step_100/actor",
    target_dir="./model_rl_100",
    hf_model_config_path = "./checkpoints/Verl/qwen3-vl-4b-rl-stage/global_step_100/actor/huggingface"
)

merger = FSDPModelMerger(config)
merger.merge_and_save()