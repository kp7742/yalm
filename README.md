# YALM: Yet Another Language Model

![YALM 130M](https://img.shields.io/badge/YALM-130M-blue) [![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E)](https://huggingface.co/kp7742/models) [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

YALM is a family of an experimental small language models developed through my ongoing exploration of language modeling and LLM architectures. This repository contains the essential tools/scripts used for development of YALM models.

## Features

- **Multi-dataset Integration**: Seamlessly download, combine, and upload multiple datasets to Hugging Face
- **Custom Tokenizer Training**: Build and test domain-specific tokenizers using on subset of data
- **Efficient Tokenization**: Process datasets with fixed context lengths using custom tokenizers
- **Distributed Training**: Leverage multi-GPU setups with Distributed Data Parallel (DDP) for faster pretraining of YALM model
- **Comprehensive Evaluation**: Evaluate model performance using lighteval library with custom tasks and metrics

## File Descriptions

#### yalm_ds_downloader.py
Downloads multiple datasets in defined portions, combines them, and uploads to Hugging Face.

#### yalm_ds_process.py
Downloads and tokenizes datasets with fixed context length using BFD(Best Fit Decreasing) packing with custom trained tokenizer.

#### yalm_pretrainer.py
Pretraining script that uses Distributed Data Parallel (DDP) for multi-GPU training.

#### YALM_Tokenizer.ipynb
Jupyter notebook to train and test a custom tokenizer using a subset of the dataset.

#### eval_base_model.sh
Evaluation script that uses the lighteval library to load and assess model performance on a variety of tasks.

#### task.py
Contains custom task definitions and evaluation metrics for the lighteval library.

#### base_evals.txt
It specifies which benchmarks, tasks, and metrics should be used for base model during the evaluation process.

## Citation
```bibtex
@misc{yalm2025,
  title={YALM: Yet Another Language Model},
  author={Kuldip Patel},
  year={2025},
  month={September},
  url={https://github.com/kp7742/YALM}
}
```

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Technlogy Communication
> Email: patel.kuldip91@gmail.com
