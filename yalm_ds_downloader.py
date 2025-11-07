import os
import time
import shutil
import random
import multiprocessing
from argparse import ArgumentParser
from multiprocessing import Pool

from tqdm import tqdm
from datasets import (
    load_dataset,
    load_from_disk,
    Dataset,
    concatenate_datasets,
    IterableDataset,
)

# Dataset ratios
english_ratio, hindi_ratio, math_ratio, code_ratio = 0.65, 0.15, 0.10, 0.10


# Checks if a sample has a 'text' key and its content is not empty.
def is_not_empty(sample: dict) -> bool:
    return sample.get("text") and len(sample["text"]) > 0


def _download_shard_worker(args):
    """
    Worker function to download and convert a single shard of an IterableDataset.
    It takes a tuple of arguments to be compatible with `multiprocessing.Pool.map`.
    """
    worker_id, num_proc, iterable_ds, samples_to_take, cache_dir, ds_name = args

    # Each worker gets its own shard of the dataset
    shard = iterable_ds.shard(num_shards=num_proc, index=worker_id)

    # Define a generator that includes a tqdm progress bar
    def generator():
        pbar = tqdm(
            total=samples_to_take,
            desc=f"Worker {worker_id:02d} [{ds_name}]",
            position=worker_id,
            leave=False,
        )
        # Take the specified number of samples for this worker
        count = 0
        for sample in shard:
            if count >= samples_to_take:
                break
            yield sample
            pbar.update(1)
            count += 1
        pbar.close()

    # Each worker writes to a unique temporary directory to avoid conflicts
    generator_cache_dir = os.path.join(cache_dir, f"generator_{ds_name}_{worker_id}")
    saved_shard_path = os.path.join(cache_dir, f"saved_shard_{ds_name}_{worker_id}")

    # Convert the generator to a map-style Dataset, which is saved to disk
    ds = Dataset.from_generator(generator, cache_dir=generator_cache_dir)
    ds.save_to_disk(saved_shard_path, num_proc=1)

    # Clean up the generator cache
    try:
        shutil.rmtree(generator_cache_dir)
    except OSError as e:
        print(f"Error removing final shard directory {generator_cache_dir}: {e}")

    return saved_shard_path


def parallel_stream_and_convert(
    iterable_ds: IterableDataset, total_size: int, cache_dir: str, num_proc: int, ds_name: str
):
    """
    Downloads a dataset from a stream in parallel using multiple processes
    and converts it to a map-style (standard) Dataset.
    """
    # Fallback to single-process for num_proc=1 or for small datasets
    if num_proc <= 1:
        print(f"Downloading {ds_name} using a single process...")

        def single_proc_generator():
            yield from tqdm(iterable_ds.take(total_size), total=total_size, leave=False, desc=f"Downloading {ds_name}")
        
        return Dataset.from_generator(single_proc_generator, cache_dir=os.path.join(cache_dir, f"{ds_name}_temp"))

    print(f"\nStarting parallel download for {ds_name} with {num_proc} workers...")

    # For IterableDataset, .take() must be applied before .shard() for correct sharding behavior.
    # We take the total amount needed, then shard it. Each worker will still iterate its part.
    # The number of samples per worker is a guide for the progress bar, not a hard limit in the stream.
    sharded_iterable_ds = iterable_ds.take(total_size)
    
    samples_per_worker = total_size // num_proc
    worker_samples = [samples_per_worker] * num_proc
    remainder = total_size % num_proc
    for i in range(remainder):
        worker_samples[i] += 1
    
    worker_args = [
        (i, num_proc, sharded_iterable_ds, worker_samples[i], cache_dir, ds_name)
        for i in range(num_proc)
    ]

    # Use a multiprocessing Pool to download shards in parallel
    with Pool(processes=num_proc) as pool:
        shard_dirs = pool.map(_download_shard_worker, worker_args)
    
    print(f"\nAll workers finished for {ds_name}. Concatenating final shards...")

    # Load all the processed shards from disk
    shards = [load_from_disk(shard_dir) for shard_dir in shard_dirs]

    # Concatenate them into a single final dataset
    final_ds = concatenate_datasets(shards)
    
    return final_ds, shard_dirs


# Dataset download functions
def download_english_dataset(args, train_size, test_size):
    if os.path.isdir(f"{args.save_dir}/english"):
        print("English dataset already exists. Skipping download.")
        return
    try:
        total_size = train_size + test_size
        print(f"--- Preparing English Dataset ({total_size:,} samples) ---")
        english_ds = load_dataset("openbmb/Ultra-FineWeb", split="en", streaming=True, cache_dir=args.cache_dir)
        english_ds = english_ds.rename_column("content", "text")
        english_ds = english_ds.remove_columns(['score', 'source'])
        english_ds = english_ds.filter(is_not_empty)

        english_ds, shard_dirs = parallel_stream_and_convert(
            iterable_ds=english_ds,
            total_size=total_size,
            cache_dir=args.cache_dir,
            num_proc=args.num_proc,
            ds_name="english"
        )
        print(f"English dataset: {english_ds}")

        if test_size > 0:
            english_ds = english_ds.train_test_split(test_size=test_size, shuffle=True, seed=args.seed)
        english_ds.save_to_disk(f"{args.save_dir}/english", num_proc=1)

        # Clean up the temporary shard directories
        for shard_dir in shard_dirs:
            try:
                shutil.rmtree(shard_dir)
            except OSError as e:
                print(f"Error removing temporary directory {shard_dir}: {e}")
    except Exception as e:
        print(f"English dataset download error: {e}")


def download_hindi_dataset(args, train_size, test_size):
    if os.path.isdir(f"{args.save_dir}/hindi"):
        print("Hindi dataset already exists. Skipping download.")
        return
    try:
        total_size = train_size + test_size
        hindi_split = total_size // 3
        hindi_split_size1 = min(hindi_split, 5250000)
        hindi_split_size2 = min(hindi_split, 8490000)
        hindi_split_size3 = min(hindi_split, 8780000)
        hindi_split_size4 = min(total_size - hindi_split_size1 - hindi_split_size2 - hindi_split_size3, 22000000)
        print(f"--- Preparing Hindi Dataset ({total_size:,} samples) ---")

        # Part 1: mC43
        hindi_ds1_stream = load_dataset("zicsx/mC4-Hindi-Cleaned", split="train", streaming=True, cache_dir=args.cache_dir)
        hindi_ds1_stream = hindi_ds1_stream.filter(is_not_empty)
        hindi_ds1, shard_dirs1 = parallel_stream_and_convert(
            iterable_ds=hindi_ds1_stream,
            total_size=hindi_split_size1,
            cache_dir=args.cache_dir,
            num_proc=args.num_proc,
            ds_name="hindi_baarat"
        )

        # Part 2: mC4
        hindi_ds2_stream = load_dataset("zicsx/mC4-Hindi-Cleaned-3.0", split="train", streaming=True, cache_dir=args.cache_dir)
        hindi_ds2_stream = hindi_ds2_stream.filter(is_not_empty)
        hindi_ds2, shard_dirs2 = parallel_stream_and_convert(
            iterable_ds=hindi_ds2_stream,
            total_size=hindi_split_size2,
            cache_dir=args.cache_dir,
            num_proc=args.num_proc,
            ds_name="hindi_mc4"
        )

        # Part 3: baarat
        hindi_ds3_stream = load_dataset("anirudhlakhotia/baarat-batched-hindi-pre-training", split="train", streaming=True, cache_dir=args.cache_dir)
        hindi_ds3_stream = hindi_ds3_stream.filter(is_not_empty)
        hindi_ds3, shard_dirs3 = parallel_stream_and_convert(
            iterable_ds=hindi_ds3_stream,
            total_size=hindi_split_size3,
            cache_dir=args.cache_dir,
            num_proc=args.num_proc,
            ds_name="hindi_mc43"
        )

        # Part 4: fineweb2
        if hindi_split_size4 > 0:
            hindi_ds4_stream = load_dataset("HuggingFaceFW/fineweb-2", "hin_Deva", split="train", streaming=True, cache_dir=args.cache_dir)
            hindi_ds4_stream = hindi_ds4_stream.remove_columns(['id', 'dump', 'url', 'date', 'file_path', 'language', 'language_score', 'language_script', 'minhash_cluster_size', 'top_langs'])
            hindi_ds4_stream = hindi_ds4_stream.filter(is_not_empty)
            hindi_ds4, shard_dirs4 = parallel_stream_and_convert(
                iterable_ds=hindi_ds4_stream,
                total_size=hindi_split_size4,
                cache_dir=args.cache_dir,
                num_proc=args.num_proc,
                ds_name="fineweb2_hindi"
            )

        if hindi_split_size4 > 0:
            hindi_ds = concatenate_datasets([hindi_ds1, hindi_ds2, hindi_ds3, hindi_ds4])
        else:
            hindi_ds = concatenate_datasets([hindi_ds1, hindi_ds2, hindi_ds3])
        print(f"Hindi dataset: {hindi_ds}")

        if test_size > 0:
            hindi_ds = hindi_ds.train_test_split(test_size=test_size, shuffle=True, seed=args.seed)
        hindi_ds.save_to_disk(f"{args.save_dir}/hindi", num_proc=1)

        # Clean up the temporary shard directories
        shard_dirs1.extend(shard_dirs2)
        shard_dirs1.extend(shard_dirs3)
        if hindi_split_size4 > 0:
            shard_dirs1.extend(shard_dirs4)

        for shard_dir in shard_dirs1:
            try:
                shutil.rmtree(shard_dir)
            except OSError as e:
                print(f"Error removing temporary directory {shard_dir}: {e}")
    except Exception as e:
        print(f"Hindi dataset download error: {e}")


def download_math_dataset(args, train_size, test_size):
    if os.path.isdir(f"{args.save_dir}/math"):
        print("Math dataset already exists. Skipping download.")
        return
    try:
        total_size = train_size + test_size
        math_split_size1 = min(total_size, 6700000)
        math_split_size2 = min(total_size - math_split_size1, 6300000)
        print(f"--- Preparing Math Dataset ({total_size:,} samples) ---")
        
        math_ds1_stream = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True, cache_dir=args.cache_dir)
        math_ds1_stream = math_ds1_stream.remove_columns(['url', 'fetch_time', 'content_mime_type', 'warc_filename', 'warc_record_offset', 'warc_record_length', 'token_count', 'char_count', 'metadata', 'score', 'int_score', 'crawl', 'snapshot_type', 'language', 'language_score'])
        math_ds1_stream = math_ds1_stream.filter(is_not_empty)
        math_ds1, shard_dirs1 = parallel_stream_and_convert(
            iterable_ds=math_ds1_stream,
            total_size=math_split_size1,
            cache_dir=args.cache_dir,
            num_proc=args.num_proc,
            ds_name="math4p"
        )

        if math_split_size2 > 0:
            math_ds2_stream = load_dataset("HuggingFaceTB/finemath", "infiwebmath-4plus", split="train", streaming=True, cache_dir=args.cache_dir)
            math_ds2_stream = math_ds2_stream.remove_columns(['url', 'fetch_time', 'content_mime_type', 'warc_filename', 'warc_record_offset', 'warc_record_length', 'token_count', 'char_count', 'metadata', 'score', 'int_score', 'crawl', 'snapshot_type', 'language', 'language_score'])
            math_ds2_stream = math_ds2_stream.filter(is_not_empty)
            math_ds2, shard_dirs2 = parallel_stream_and_convert(
                iterable_ds=math_ds2_stream,
                total_size=math_split_size2,
                cache_dir=args.cache_dir,
                num_proc=args.num_proc,
                ds_name="imath4p"
            )

        if math_split_size2 > 0:
            math_ds = concatenate_datasets([math_ds1, math_ds2])
        else:
            math_ds = math_ds1
        print(f"Math dataset: {math_ds}")

        if test_size > 0:
            math_ds = math_ds.train_test_split(test_size=test_size, shuffle=True, seed=args.seed)
        math_ds.save_to_disk(f"{args.save_dir}/math", num_proc=1)

        # Clean up the temporary shard directories
        if math_split_size2 > 0:
            shard_dirs1.extend(shard_dirs2)

        for shard_dir in shard_dirs1:
            try:
                shutil.rmtree(shard_dir)
            except OSError as e:
                print(f"Error removing temporary directory {shard_dir}: {e}")
    except Exception as e:
        print(f"Math dataset download error: {e}")


def download_code_dataset(args, train_size, test_size):
    if os.path.isdir(f"{args.save_dir}/code"):
        print("Code dataset already exists. Skipping download.")
        return
    try:
        total_size = train_size + test_size
        code_split = total_size // 2
        code_split_size1 = min(code_split, 7677467)
        code_split_size2 = min(total_size - code_split_size1, 9451316)
        print(f"--- Preparing Code Dataset ({total_size:,} samples) ---")
        
        code_ds1_stream = load_dataset("angie-chen55/python-github-code", split="train", streaming=True, cache_dir=args.cache_dir)
        code_ds1_stream = code_ds1_stream.rename_column("code", "text")
        code_ds1_stream = code_ds1_stream.remove_columns(['repo_name', 'path', 'language', 'license', 'size'])
        code_ds1_stream = code_ds1_stream.filter(is_not_empty)
        code_ds1, shard_dirs1 = parallel_stream_and_convert(
            iterable_ds=code_ds1_stream,
            total_size=code_split_size1,
            cache_dir=args.cache_dir,
            num_proc=args.num_proc,
            ds_name="code1"
        )

        code_ds2_stream = load_dataset("Avelina/python-edu-cleaned", split="train", streaming=True, cache_dir=args.cache_dir)
        code_ds2_stream = code_ds2_stream.remove_columns(['blob_id', 'repo_name', 'path', 'length_bytes', 'score', 'int_score'])
        code_ds2_stream = code_ds2_stream.filter(is_not_empty)
        code_ds2, shard_dirs2 = parallel_stream_and_convert(
            iterable_ds=code_ds2_stream,
            total_size=code_split_size2,
            cache_dir=args.cache_dir,
            num_proc=args.num_proc,
            ds_name="code2"
        )

        code_ds = concatenate_datasets([code_ds1, code_ds2])
        print(f"Code dataset: {code_ds}")

        if test_size > 0:
            code_ds = code_ds.train_test_split(test_size=test_size, shuffle=True, seed=args.seed)
        code_ds.save_to_disk(f"{args.save_dir}/code", num_proc=1)

        # Clean up the temporary shard directories
        shard_dirs1.extend(shard_dirs2)
        for shard_dir in shard_dirs1:
            try:
                shutil.rmtree(shard_dir)
            except OSError as e:
                print(f"Error removing temporary directory {shard_dir}: {e}")
    except Exception as e:
        print(f"Code dataset download error: {e}")


def concat_datasets(args):
    try:
        print("\n--- Loading datasets for concatenation ---")
        english_ds = load_from_disk(f"{args.save_dir}/english")
        hindi_ds = load_from_disk(f"{args.save_dir}/hindi")
        math_ds = load_from_disk(f"{args.save_dir}/math")
        code_ds = load_from_disk(f"{args.save_dir}/code")

        if 'train' not in english_ds.column_names:
            print("Combining train splits...")
            hub_train_ds = concatenate_datasets([english_ds, hindi_ds, math_ds, code_ds])
            hub_train_ds = hub_train_ds.shuffle(seed=args.seed)
            print(f"Final Train Split: {hub_train_ds}")
            hub_train_ds.save_to_disk(f"{args.save_dir}/{args.train_dataset}", num_proc=args.num_proc)
            print("Train Split Saved Successfully")
        else:
            print("Combining train splits...")
            hub_train_ds = concatenate_datasets([english_ds['train'], hindi_ds['train'], math_ds['train'], code_ds['train']])
            hub_train_ds = hub_train_ds.shuffle(seed=args.seed)
            print(f"Final Train Split: {hub_train_ds}")
            hub_train_ds.save_to_disk(f"{args.save_dir}/{args.train_dataset}", num_proc=args.num_proc)
            print("Train Split Saved Successfully")

            print("Combining test splits...")
            hub_test_ds = concatenate_datasets([english_ds['test'], hindi_ds['test'], math_ds['test'], code_ds['test']])
            hub_test_ds = hub_test_ds.shuffle(seed=args.seed)
            hub_test_ds = hub_test_ds.flatten_indices()
            print(f"Final Test Split: {hub_test_ds}")
            hub_test_ds.save_to_disk(f"{args.save_dir}/{args.test_dataset}", num_proc=1)
            print("Test Split Saved Successfully")
    except Exception as e:
        print(f"Concate dataset error: {e}")


def upload_to_hub(args):
    try:
        print("\n--- Loading datasets for Hub upload ---")
        if os.path.isdir(f"{args.save_dir}/english") and os.path.isdir(f"{args.save_dir}/hindi") \
            and os.path.isdir(f"{args.save_dir}/math") and os.path.isdir(f"{args.save_dir}/code"):
            english_ds = load_from_disk(f"{args.save_dir}/english")
            hindi_ds = load_from_disk(f"{args.save_dir}/hindi")
            math_ds = load_from_disk(f"{args.save_dir}/math")
            code_ds = load_from_disk(f"{args.save_dir}/code")

            if 'train' not in english_ds.column_names:
                print("Combining train splits...")
                hub_train_ds = concatenate_datasets([english_ds, hindi_ds, math_ds, code_ds])
                hub_train_ds = hub_train_ds.shuffle(seed=args.seed)
                print(f"Final Train Split: {hub_train_ds}")
                hub_train_ds.push_to_hub(args.repo_name, split="train", max_shard_size="2GB")
                print("Train Split Uploaded Successfully")
            else:
                print("Combining train splits...")
                hub_train_ds = concatenate_datasets([english_ds['train'], hindi_ds['train'], math_ds['train'], code_ds['train']])
                hub_train_ds = hub_train_ds.shuffle(seed=args.seed)
                print(f"Final Train Split: {hub_train_ds}")
                hub_train_ds.push_to_hub(args.repo_name, split="train", max_shard_size="2GB")
                print("Train Split Uploaded Successfully")

                print("Combining test splits...")
                hub_test_ds = concatenate_datasets([english_ds['test'], hindi_ds['test'], math_ds['test'], code_ds['test']])
                hub_test_ds = hub_test_ds.shuffle(seed=args.seed)
                hub_test_ds = hub_test_ds.flatten_indices()
                print(f"Final Test Split: {hub_test_ds}")
                hub_test_ds.push_to_hub(args.repo_name, split="test", num_shards=1)
                print("Test Split Uploaded Successfully")
        else:
            hub_train_ds = load_from_disk(f"{args.save_dir}/{args.train_dataset}")
            print(f"Final Train Split: {hub_train_ds}")
            hub_train_ds.push_to_hub(args.repo_name, split="train", max_shard_size="2GB")
            print("Train Split Uploaded Successfully")

            hub_test_ds = load_from_disk(f"{args.save_dir}/{args.test_dataset}")
            print(f"Final Test Split: {hub_test_ds}")
            hub_test_ds.push_to_hub(args.repo_name, split="test", num_shards=1)
            print("Test Split Uploaded Successfully")
    except Exception as e:
        print(f"Upload to hub error: {e}")


def main(args):
    # Calculate sizes per dataset
    english_train_size = int(args.num_train_samples * english_ratio)
    hindi_train_size = int(args.num_train_samples * hindi_ratio)
    math_train_size = int(args.num_train_samples * math_ratio)
    code_train_size = int(args.num_train_samples * code_ratio)

    english_test_size = int(args.num_test_samples * english_ratio)
    hindi_test_size = int(args.num_test_samples * hindi_ratio)
    math_test_size = int(args.num_test_samples * math_ratio)
    code_test_size = int(args.num_test_samples * code_ratio)

    print("--- Dataset Download Configuration ---")
    print(f"English: Train={english_train_size:,}, Test={english_test_size:,}")
    print(f"Hindi:   Train={hindi_train_size:,}, Test={hindi_test_size:,}")
    print(f"Math:    Train={math_train_size:,}, Test={math_test_size:,}")
    print(f"Code:    Train={code_train_size:,}, Test={code_test_size:,}")
    print("-" * 38)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    if args.upload_to_hub:
        if not args.repo_name:
            raise ValueError("Repository name must be provided when uploading to Hub")
        upload_to_hub(args)
    else:
        download_english_dataset(args, english_train_size, english_test_size)
        download_hindi_dataset(args, hindi_train_size, hindi_test_size)
        download_math_dataset(args, math_train_size, math_test_size)
        download_code_dataset(args, code_train_size, code_test_size)
        
        if args.concat_dataset:
            concat_datasets(args)


if __name__ == "__main__":
    multiprocessing.freeze_support() # For Windows compatibility
    
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, default=101, help="Random seed for reproducibility")
    parser.add_argument("--save_dir", type=str, default="./datasets", help="Directory to save datasets")
    parser.add_argument("--cache_dir", type=str, default="./cache", help="Directory for caching intermediate data")
    parser.add_argument("--num_proc", type=int, default=1, help="Number of parallel processes for downloading")
    parser.add_argument("--num_train_samples", type=int, default=50000000, help="Total training samples (default: 50000000)")
    parser.add_argument("--num_test_samples", type=int, default=1000, help="Total test samples (default: 1000)")
    parser.add_argument("--concat_dataset", action='store_true', help="Concat individual datasets to into one")
    parser.add_argument("--upload_to_hub", action='store_true', help="Upload the datasets to Hugging Face Hub")
    parser.add_argument("--train_dataset", type=str, default="pretrain_ds", help="Name of pretrain datasets")
    parser.add_argument("--test_dataset", type=str, default="validation_ds", help="Name of validation datasets")
    parser.add_argument("--repo_name", type=str, default=None, help="Repository name for uploading to Hub (e.g., 'username/my-dataset')")
    
    args = parser.parse_args()
    print(f"Running with arguments: {args}")
    
    main(args)
