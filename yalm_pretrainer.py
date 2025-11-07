import os
import sys
import math
import torch
import wandb
import logging
import datasets
import transformers

from torch import nn
from datasets import load_dataset

from transformers import set_seed
from transformers import PreTrainedTokenizerFast
from transformers import Trainer, TrainingArguments
from transformers import LlamaConfig, LlamaForCausalLM
from transformers import DataCollatorForLanguageModeling

logger = logging.getLogger(__name__)

def main():
    seed=101
    batch_size = 8
    context_size = 2048
    world_size = torch.cuda.device_count()

    set_seed(seed)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = logging.INFO
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    local_rank = int(os.environ["LOCAL_RANK"])
    master_process = local_rank == 0

    logger.info(f"Rank: {local_rank} | World Size: {world_size} | Context Size: {context_size}")

    tokenizer = PreTrainedTokenizerFast(tokenizer_file="tokenizer-yalm-130m.json")

    tokenizer.pad_token = "<|pad|>"
    tokenizer.eos_token = "<|eot|>"
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = context_size

    if master_process:
        logger.info(f"Tokenizer:\n{tokenizer}")
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    dataset_name = "kp7742/YALM-pretrain6-tok-42B"
    tok_pretrain_ds = load_dataset(dataset_name, split="train")
    tok_evaluate_ds = load_dataset(dataset_name, split="test")

    if master_process:
        logger.info(f"Batch Size: {batch_size}")

    # May able to use mix precision
    torch.set_float32_matmul_precision('high')

    # Apply custom weight inits
    def craft_init_weights(config):
        def init_weights(module):
            """Initialize the weights"""
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=config.initializer_range)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=config.initializer_range)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif str(module).startswith("LlamaRMSNorm"):
                    module.weight.data.fill_(1.0)

            # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
            #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
            #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
            #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
            #
            # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
            for name, p in module.named_parameters():
                if name == "o_proj.weight" or name == "down_proj.weight":
                    # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                    p.data.normal_(mean=0.0, std=(config.initializer_range / math.sqrt(2 * config.num_hidden_layers)))

        return init_weights

    # Setup custom config for model
    config = LlamaConfig()

    if torch.cuda.is_bf16_supported():
        config.dtype = torch.bfloat16

    config.use_cache = False
    config.hidden_act = "silu"
    config._attn_implementation = "flash_attention_2"

    config.head_dim = 256
    config.hidden_size = 512
    config.num_hidden_layers = 16
    config.num_attention_heads = 16
    config.num_key_value_heads = 2
    config.intermediate_size = 1536

    config.rope_theta = 10000.0
    config.initializer_range = 0.02
    config.tie_word_embeddings = True
    config.vocab_size = tokenizer.vocab_size
    config.max_position_embeddings = context_size

    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id

    if master_process:
        logger.info(config)

    model = LlamaForCausalLM(config)
    _ = model.apply(craft_init_weights(config))
    model = model.to(dtype=config.dtype)

    if master_process:
        model_size = sum(t.numel() for n, t in model.named_parameters() if t.requires_grad and "embed_tokens" not in n)
        total_model_size = sum(t.numel() for t in model.parameters() if t.requires_grad)
        logger.info(f"Model:\n{model}")
        logger.info(f"Model dtype: {model.dtype}")
        logger.info(f"Model size: {total_model_size}, {model_size} | {total_model_size/1000**2:.1f}M Total | {model_size/1000**2:.1f}M w/o Embd")

    learning_rate = 6e-3
    final_batch = 512 # 512 with 2048 context, ~1.05M
    micro_batch = int(final_batch / (batch_size * world_size))

    total_rows = 20480000 # ~42B tokens
    total_tokens = total_rows * context_size

    max_steps = int(total_rows // (batch_size * micro_batch * world_size))
    warmup_steps = int(max_steps * 0.1)
    decay_steps = warmup_steps
    stable_steps = max_steps - (warmup_steps + decay_steps)

    if master_process:
        peak = 165.2
        fbReq = 0.33 # estimated MFUs proportion
        modelPeak = (peak * fbReq) * world_size # estimated peak training FLOPs

        C = 6 * total_model_size * (total_rows * context_size)
        r = modelPeak * 1e12 # e12 because it's in tera-Flops
        T = C/r
        Tm = T / 60
        Th = Tm / 60
        Td = Th / 24

        logger.info(f"The estimated steps: {int(total_rows // (batch_size * micro_batch * world_size))}")
        logger.info(f"The estimated batch: {(context_size * batch_size * micro_batch * world_size)/1000**2:.2f}M")
        logger.info(f"The estimated tokens: {total_tokens/10**12:.2f}T | {total_tokens/10**9:.2f}B | {total_tokens/10**6:.2f}M")
        logger.info(f"The estimated runtime for {modelPeak:.2f}TFLOPS is {Tm:.2f} Mins | {Th:.2f} Hours | {Td:.2f} Days")
        logger.info(f"Steps: {max_steps}, {warmup_steps}, {stable_steps}, {decay_steps}")

    run_name = "YALM_130M_Run1"
    output_name = "YALM_130M"

    pre_training_args = TrainingArguments(
        seed=seed,
        run_name=run_name,
        output_dir=output_name,
        overwrite_output_dir=True,
        eval_strategy="steps",
        eval_steps=100,
        eval_on_start=True,
        num_train_epochs=1,
        dataloader_pin_memory=True,
        dataloader_num_workers=world_size,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=micro_batch,
        bf16=torch.cuda.is_bf16_supported(),
        torch_compile=True,
        torch_compile_backend="inductor",
        optim="adamw_torch_fused",
        learning_rate=learning_rate,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-08,
        max_grad_norm=1.0,
        lr_scheduler_type='warmup_stable_decay',
        lr_scheduler_kwargs={
            "warmup_type": "linear",
            "decay_type": "linear",
            "num_decay_steps": decay_steps,
            "min_lr_ratio": 0.0
        },
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        logging_dir=f"./{output_name}/logs",
        logging_strategy="steps",
        logging_steps=10,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=10,
        save_safetensors=True,
        gradient_checkpointing=False,
        report_to="wandb",
        ### For Distributed Training ###
        local_rank=local_rank,
        dataloader_drop_last=True,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=pre_training_args,
        processing_class=tokenizer,
        data_collator=data_collator,
        train_dataset=tok_pretrain_ds,
        eval_dataset=tok_evaluate_ds
    )

    if master_process:
        logger.info("*** Start training ***")
    
    train_result = trainer.train()
    
    if master_process:
        metrics = train_result.metrics
        metrics["train_samples"] = len(tok_pretrain_ds)
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    if master_process:
        logger.info("*** Start evaluation ***")

    metrics = trainer.evaluate()

    if master_process:
        metrics["perplexity"] = math.exp(metrics['eval_loss'])
        logger.info(f"Perplexity: {math.exp(metrics['eval_loss']):.2f}")
        metrics["eval_samples"] = len(tok_evaluate_ds)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)
        logger.info("*** Evaluation complete ***")

        logger.info("*** Saving model ***")
        trainer.save_model(f"{pre_training_args.output_dir}")
        tokenizer.save_pretrained(f"{pre_training_args.output_dir}")
        logger.info(f"Model saved to {pre_training_args.output_dir}")

        kwargs = {
            "model_name": output_name,
            "tags": ["yalm"],
        }

        trainer.create_model_card(**kwargs)

        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(pre_training_args.output_dir)

        trainer.push_to_hub(**kwargs)
        logger.info("*** Training complete ***")

if __name__ == "__main__":
    main()
