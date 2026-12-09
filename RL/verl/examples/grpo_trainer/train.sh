set -x
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 
ENGINE=${1:-vllm}

GPU_NUM=6
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
NODE_NUM=1

TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-../data/material-cot/train.parquet}
VAL_DATA_PATH=${VAL_DATA_PATH:-../data/material-cot/validation.parquet}

PROJECT_NAME='Verl'
RUN_NAME='qwen3-vl-4b-rl'
MODEL_PATH=${MODEL_PATH:-../../SFT/LlamaFactory/saves/Qwen3-VL-4B-lora2}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-./checkpoints/Verl/qwen3-vl-4b-rl-stage}

RM_TYPE='vl'    # vl 用 Qwen3-VL-8B-Instruct，text 用 Qwen3-8B

temperature=1.0
INJECT_SYSTEM_PROMPT=${2:-true}

# TODO: Change these to your own WandB API key and entity
export WANDB_API_KEY='your_wandb_api_key_here'
export WANDB_ENTITY='your_wandb_entity_here'

HYDRA_FULL_ERROR=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$TRAIN_DATA_PATH" \
    data.val_files="$VAL_DATA_PATH" \
    data.train_batch_size=384  \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    +data.inject_system_prompt=${INJECT_SYSTEM_PROMPT} \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=2e-6 \
    actor_rollout_ref.actor.freeze_vision_tower=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=18 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=6 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=20 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.temperature=${temperature} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=20 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    algorithm.grpo_append_standard_answer=True \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$RUN_NAME \
    trainer.n_gpus_per_node=$GPU_NUM \
    trainer.nnodes=$NODE_NUM \
    trainer.save_freq=20 \
    trainer.default_local_dir="$CHECKPOINT_DIR" \
    trainer.test_freq=5 \
    trainer.total_epochs=5 \
    reward_model.reward_manager=batch \
    custom_reward_function.path=verl/utils/reward_score/reward_score_batch.py \
    custom_reward_function.name=compute_score_batch \
    +reward_model.reward_kwargs.max_workers=16 \
    +reward_model.reward_kwargs.rm_type=$RM_TYPE \
    +reward_model.reward_kwargs.rm_api_url='http://localhost:2232/v1/chat/completions' \
    +reward_model.reward_kwargs.rm_vl_model="${RM_VL_MODEL:-Qwen/Qwen3-VL-8B-Instruct}" \
    +reward_model.reward_kwargs.rm_text_model="${RM_TEXT_MODEL:-Qwen/Qwen3-8B}" \
    +reward_model.reward_kwargs.rm_timeout_s=60 \
    +reward_model.reward_kwargs.vl_rm_require_images=True \
    reward_model.launch_reward_fn_async=True
