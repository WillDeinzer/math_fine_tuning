import os
from typing import ClassVar, Optional
from pydantic import BaseModel

os.environ.setdefault("WANDB_PROJECT", "cs4650-math-finetuning")

MODEL_NAME = "Qwen/Qwen2.5-1.5B"

SEED = 42

TRAIN_PATH = "datasets/train.jsonl"
VAL_PATH = "datasets/val.jsonl"
TEST_PATHS = {
    "gsm8k": "datasets/gsm8k_test.jsonl",
    "math500": "datasets/math_500.jsonl",
}

SFT_EPOCH_ADAPTER_DIR = "/content/drive/MyDrive/math_finetuning/epoch_adapters"


def check_filled(config, allowed_none=()):
    missing = [k for k, v in config.model_dump().items() if v is None and k not in allowed_none]
    if missing:
        raise ValueError(f"{type(config).__name__}: fill in these values in config.py: {missing}")
    return config.model_dump()

class LoraHParams(BaseModel):
    r: Optional[int] = None
    lora_alpha: Optional[int] = None
    lora_dropout: Optional[float] = None
    target_modules: list[str] = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    def peft_kwargs(self):
        return check_filled(self)

class SFTLoraConfig(LoraHParams):
    r: int = 64
    lora_alpha: int = 64
    lora_dropout: float = 0.1


class GRPOLoraConfig(LoraHParams):
    r: Optional[int] = 32  
    lora_alpha: Optional[int] = 32
    lora_dropout: Optional[float] = 0.0


class TrainingArgumentsConfig(BaseModel):
    num_train_epochs: Optional[int] = None
    learning_rate: Optional[float] = None
    optim: Optional[str] = None
    weight_decay: Optional[float] = None
    max_grad_norm: Optional[float] = None
    lr_scheduler_type: Optional[str] = None
    warmup_steps: Optional[float] = None  # a value < 1 is a fraction of total steps
    per_device_train_batch_size: Optional[int] = None
    per_device_eval_batch_size: Optional[int] = None
    gradient_accumulation_steps: Optional[int] = None
    gradient_checkpointing: Optional[bool] = None
    fp16: Optional[bool] = None
    bf16: Optional[bool] = None
    logging_steps: Optional[int] = None

    save_strategy: str = "epoch"
    eval_strategy: str = "epoch"
    eval_on_start: bool = True
    save_only_model: bool = True
    gradient_checkpointing_kwargs: dict = {"use_reentrant": False}
    report_to: str = "wandb"
    seed: int = SEED

    ALLOWED_NONE: ClassVar[tuple] = ()

    def trainer_kwargs(self):
        return check_filled(self, self.ALLOWED_NONE)


class SFTTrainingConfig(TrainingArgumentsConfig):
    num_train_epochs: int = 3
    learning_rate: float = 1e-4
    optim: str = 'adamw_torch_fused'
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    warmup_steps: float = 0.03
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    fp16: bool = True
    bf16: bool = False
    logging_steps: int = 25
    run_name: str = "sft_lora_r64_v1"

    completion_only_loss: bool = True
    max_seq_length: int = 1024
    train_sampling_strategy: str = "group_by_length"
    packing: bool = False


class GRPOTrainingConfig(TrainingArgumentsConfig):
    num_train_epochs: int = 1               
    learning_rate: float = 1e-5             
    optim: str = "adamw_torch_fused"       
    weight_decay: float = 0.01              
    max_grad_norm: float = 1.0             
    lr_scheduler_type: str = "cosine"       
    warmup_steps: float = 0.0               
    per_device_train_batch_size: int = 8   
    per_device_eval_batch_size: int = 8     
    gradient_accumulation_steps: int = 4    
    gradient_checkpointing: bool = True    
    fp16: bool = False
    bf16: bool = True
    logging_steps: int = 5
    run_name: str = "grpo_lora_r32_v1"

    # Checkpoint every save_steps so a run that hits the 16h Slurm limit can resume (--resume_from_checkpoint)
    save_strategy: str = "steps"
    save_steps: int = 200
    save_total_limit: int = 3  # keep only the newest 3 checkpoints on disk
    save_only_model: bool = False  # resuming needs the optimizer, scheduler and RNG state too

    # GRPO-only (all FILL IN)
    num_generations: Optional[int] = 8
    max_completion_length: Optional[int] = 1024
    mask_truncated_completions: bool = True
    temperature: Optional[float] = 1.0
    beta: Optional[float] = 0.0
    loss_type: Optional[str] = "dapo"
    epsilon: Optional[float] = 0.2
    num_iterations: Optional[int] = 1
    scale_rewards: Optional[str] = "group"
    reward_weights: Optional[list[float]] = [1.0, 0.1]  # [correctness, format]: format is a small nudge, not equal credit
    use_vllm: Optional[bool] = True
    vllm_mode: Optional[str] = "colocate"  # "colocate" = vLLM shares the training GPU
    vllm_gpu_memory_utilization: Optional[float] = 0.3
    log_completions: Optional[bool] = True

    ALLOWED_NONE: ClassVar[tuple] = ("reward_weights",)
