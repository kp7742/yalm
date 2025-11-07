import sys
import logging
import datasets
import multiprocessing

from psutil import virtual_memory

from trl import pack_dataset
from datasets import DatasetDict, load_dataset
from transformers import PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

def main():
    context_size = 2048
    dataset_path = "YALM-pretrain6-tok-42B"
    dataset_repo = "kp7742/YALM-pretrain6-62M"

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = logging.INFO
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)

    cpu_cores = multiprocessing.cpu_count()
    num_workers = int(cpu_cores) // 2
    logger.info(f"Using {multiprocessing.cpu_count()} CPU cores | {num_workers} Workers")

    ram_gb = virtual_memory().total / 1e9
    ram_avl = virtual_memory().available / 1e9
    logger.info(f"Your runtime has {ram_avl:.1f}/{ram_gb:.1f} gigabytes of available RAM")

    pretrain_ds = load_dataset(dataset_repo, split="train")
    logger.info(f"Train set:\n{pretrain_ds}")

    val_ds = load_dataset(dataset_repo, split="test")
    logger.info(f"Test set:\n{val_ds}")

    tokenizer = PreTrainedTokenizerFast(tokenizer_file="tokenizer-yalm-130m.json")

    tokenizer.pad_token = "<|pad|>"
    tokenizer.eos_token = "<|eot|>"
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = context_size

    logger.info(f"Tokenizer:\n{tokenizer}")

    def tokenize_train(batch):
        texts = [f"{s.strip()}{tokenizer.eos_token}" for s in batch['text']]
        return tokenizer(texts, max_length=context_size, padding=False, truncation=False, return_token_type_ids=False, return_overflowing_tokens=False, return_length=False)
    
    tok_train_ds = pretrain_ds.map(tokenize_train, batched=True, batch_size=1000, num_proc=num_workers, remove_columns=['text'])
    tok_train_ds

    map_kwargs = {
        "num_proc": num_workers,
        "batch_size": 1000
    }

    packed_dataset = pack_dataset(tok_train_ds, seq_length=context_size, strategy="bfd", map_kwargs=map_kwargs)

    def tokenize_validation(batch):
        texts = [f"{s.strip()}{tokenizer.eos_token}" for s in batch['text']]
        return tokenizer(texts, max_length=context_size, padding='max_length', truncation=True, return_token_type_ids=False, return_overflowing_tokens=False, return_length=False)
    
    tok_validation_ds = val_ds.map(tokenize_validation, batched=True, batch_size=1000, num_proc=num_workers, remove_columns=['text'])

    yalm_pretrain = DatasetDict({
        "train": packed_dataset.select_columns(['input_ids', 'attention_mask']),
        "test": tok_validation_ds
    })

    logger.info(f"Final Processed Dataset:\n{yalm_pretrain}")

    yalm_pretrain.save_to_disk(dataset_path)

if __name__ == "__main__":
    main()
