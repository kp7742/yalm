#!/bin/bash

MODEL_PATH="kp7742/YALM-130M"

MODEL_ARGS="model_name=$MODEL_PATH,trust_remote_code=True,dtype=bfloat16,max_length=2048,generation_parameters={max_new_tokens:2048}"
OUTPUT_DIR="./output/"

lighteval accelerate "$MODEL_ARGS" base_evals.txt --custom-tasks tasks.py --output-dir $OUTPUT_DIR