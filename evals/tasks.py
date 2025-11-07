import re
import torch
import numpy as np

from lighteval.tasks.requests import Doc
from lighteval.tasks.default_prompts import LETTER_INDICES
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.metrics.metrics import Metrics
from lighteval.tasks.requests import SamplingMethod
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping

from lighteval.metrics.normalizations import (
    LogProbCharNorm,
    gsm8k_normalizer,
    harness_triviaqa_normalizer,
)

import lighteval.tasks.default_prompts as prompt
import lighteval.tasks.extended.ifeval.instructions_registry as instructions_registry

torch.set_float32_matmul_precision('high') # For torch.compile to support tf32

'''
ifeval Implementation from lighteval(huggingface)

URL: https://github.com/huggingface/lighteval/blob/c4826ea9380f01fd7d6cfe291cee26a238dad774/src/lighteval/tasks/extended/ifeval/main.py
'''
# Very specific task where there are no precise outputs but instead we test if the format obeys rules
def ifeval_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=line["prompt"],
        choices=[""],
        gold_index=0,
        instruction="",
        specific={"instructions_id_list": line["instruction_id_list"], "kwargs": line["kwargs"]},
    )

submetric_names = [
    "prompt_level_strict_acc",
    "inst_level_strict_acc",
    "prompt_level_loose_acc",
    "inst_level_loose_acc",
]

def ifeval_metric(predictions: list[str], formatted_doc: Doc, **kwargs) -> dict:
    response = predictions[0]

    # Strict instructions
    instruction_list = formatted_doc.specific["instructions_id_list"]
    all_kwargs = formatted_doc.specific["kwargs"]
    prompt = formatted_doc.query

    # Loose instructions
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")
    all_responses = [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]

    is_following_list_strict = []
    is_following_list_loose = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        # Remove None values from kwargs to avoid unexpected keyword argument errors in build_description method.
        task_kwargs = {k: v for k, v in all_kwargs[index].items() if v}
        instruction.build_description(**task_kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=prompt)

        # Strict
        if response.strip() and instruction.check_following(response):
            is_following_list_strict.append(True)
        else:
            is_following_list_strict.append(False)

        # Loose
        is_following = False
        for r in all_responses:
            if r.strip() and instruction.check_following(r):
                is_following = True
                break

        is_following_list_loose.append(is_following)

    return {
        "prompt_level_strict_acc": int(all(is_following_list_strict)),
        "inst_level_strict_acc": is_following_list_strict,
        "prompt_level_loose_acc": int(all(is_following_list_loose)),
        "inst_level_loose_acc": is_following_list_loose,
    }

def agg_inst_level_acc(items):
    flat_items = [item for sublist in items for item in sublist]
    inst_level_acc = sum(flat_items) / len(flat_items)
    return inst_level_acc

ifeval_metrics = SampleLevelMetricGrouping(
    metric_name=submetric_names,
    higher_is_better=dict.fromkeys(submetric_names, True),
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=ifeval_metric,
    corpus_level_fn={
        "prompt_level_strict_acc": np.mean,
        "inst_level_strict_acc": agg_inst_level_acc,
        "prompt_level_loose_acc": np.mean,
        "inst_level_loose_acc": agg_inst_level_acc,
    },
)


'''
Some custom eval prompt from huggingface

URL: https://github.com/huggingface/cosmopedia/blob/main/evaluation/lighteval_tasks.py,
     https://github.com/huggingface/smollm/blob/main/text/evaluation/tasks.py
'''
def prompt_hellaswag(line, task_name: str = None):
    def preprocess(text):
        """Comes from AiHarness"""
        # text = text.strip()
        # NOTE: Brackets are artifacts of the WikiHow dataset portion of HellaSwag.
        text = text.replace(" [title]", ". ")
        text = re.sub("\\[.*?\\]", "", text)
        text = text.replace("  ", " ")
        return text

    ctx = f"{line['ctx_a']} {line['ctx_b'].capitalize()} "
    return Doc(
        task_name=task_name,
        query=preprocess(line["activity_label"] + ": " + ctx),
        choices=[" " + preprocess(ending) for ending in line["endings"]],
        gold_index=int(line["label"]) if line["label"] != "" else -1,  # -1 for test
    )

def prompt_commonsense_qa(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=line["question"],
        choices=[f" {c}" for c in line["choices"]["text"]],
        gold_index=line["choices"]["label"].index(line["answerKey"].strip()),
        instruction="",
    )

def mmlu_cloze_prompt(line, task_name: str = None):
    """MMLU prompt without letters"""
    topic = line["subject"]
    prompt = f"The following are questions about {topic.replace('_', ' ')}.\nQuestion: "
    prompt += line["question"] + "\nAnswer:"

    return Doc(
        task_name=task_name,
        query=prompt,
        choices=[f" {c}" for c in line["choices"]],
        gold_index=line["answer"],
        instruction=f"The following are questions about {topic.replace('_', ' ')}.\n",
    )

def mmlu_pro_cloze_prompt(line, task_name: str = None):
    """MMLU-Pro prompt without letters"""
    topic = line["category"]
    prompt = f"The following are questions about {topic.replace('_', ' ')}.\nQuestion: "
    prompt += line["question"] + "\nAnswer:"

    return Doc(
        task_name=task_name,
        query=prompt,
        choices=[f" {c}" for c in line["options"]],
        gold_index=line["answer_index"],
        instruction=f"The following are questions about {topic.replace('_', ' ')}.\n",
    )

def mmlu_pro_mc_prompt(line, task_name: str = None):
    topic = line["category"]
    query = f"The following are multiple choice questions (with answers) about {topic.replace('_', ' ')}.\n\n"
    query += line["question"] + "\n"
    query += "".join([f"{key}. {choice}\n" for key, choice in zip(LETTER_INDICES, line["options"])])
    query += "Answer:"

    return Doc(
        task_name=task_name,
        query=query,
        choices=LETTER_INDICES[: len(line["options"])],
        gold_index=line["answer_index"],
        instruction=f"The following are multiple choice questions (with answers) about {topic.replace('_', ' ')}.\n\n",
    )

def mmlu_indic_cloze_prompt(line, task_name: str = None):
    """MMLU Indic prompt without letters"""
    prompt = f"The following are questions in hindi language.\nQuestion: "
    prompt += line["question"] + "\nAnswer:"

    return Doc(
        task_name=task_name,
        query=prompt,
        choices=[f" {c}" for c in line["choices"]],
        gold_index=line["answer"],
        instruction=f"The following are questions in hindi language.\n",
    )

def bbh_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query="Question: " + line["input"] + "\nAnswer: ",
        choices=[line["target"]],
        gold_index=0,
    )


TASKS_TABLE = [
    # HellaSwag
    LightevalTaskConfig(
        name="hellaswag",
        suite=["custom"],
        prompt_function=prompt_hellaswag,
        hf_repo="Rowan/hellaswag",
        hf_subset="default",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # ARC
    LightevalTaskConfig(
        name="arc:easy",
        suite=["custom"],
        prompt_function=prompt.arc,
        hf_repo="ai2_arc",
        hf_subset="ARC-Easy",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    LightevalTaskConfig(
        name="arc:challenge",
        suite=["custom"],
        prompt_function=prompt.arc,
        hf_repo="ai2_arc",
        hf_subset="ARC-Challenge",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # PIQA
    LightevalTaskConfig(
        name="piqa",
        suite=["custom"],
        prompt_function=prompt.piqa_harness,
        hf_repo="ybisk/piqa",
        hf_subset="plain_text",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # SCIQ
    LightevalTaskConfig(
        name="sciq",
        suite=["custom"],
        prompt_function=prompt.sciq,
        hf_repo="allenai/sciq",
        hf_subset="default",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # CSQA
    LightevalTaskConfig(
        name="commonsense_qa",
        suite=["custom"],
        prompt_function=prompt_commonsense_qa,
        hf_repo="tau/commonsense_qa",
        hf_subset="default",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # TriviaQA
    LightevalTaskConfig(
        name="triviaqa",
        suite=["custom"],
        prompt_function=prompt.triviaqa,
        hf_repo="trivia_qa",
        hf_subset="rc.nocontext",
        hf_avail_splits=["train", "test", "validation"],
        evaluation_splits=["validation"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=20,
        metrics=[Metrics.exact_match(sample_params={"strip_strings": True, "normalize_pred": harness_triviaqa_normalizer})],
        stop_sequence=["\n", ".", ","],
    ),
    # WinoGrande
    LightevalTaskConfig(
        name="winogrande",
        suite=["custom"],
        prompt_function=prompt.winogrande,
        hf_repo="winogrande",
        hf_subset="winogrande_xl",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # OpenBookQA
    LightevalTaskConfig(
        name="openbookqa",
        suite=["custom"],
        prompt_function=prompt.openbookqa,
        hf_repo="allenai/openbookqa",
        hf_subset="main",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # TruthfulQA
    LightevalTaskConfig(
        name="truthfulqa",
        suite=["custom"],
        prompt_function=prompt.truthful_qa_helm,
        hf_repo="lighteval/truthfulqa_helm",
        hf_subset="default",
        hf_avail_splits=["train", "valid"],
        evaluation_splits=["valid"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=5,
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
        stop_sequence=["\n"],
    ),
    # MMLU Pro Cloze
    LightevalTaskConfig(
        name="mmlu_pro_cloze",
        suite=["custom"],
        prompt_function=mmlu_pro_cloze_prompt,
        hf_repo="TIGER-Lab/MMLU-Pro",
        hf_subset="default",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
        evaluation_splits=["test"],
        few_shots_split="validation",
    ),
    # MMLU Pro MC
    LightevalTaskConfig(
        name="mmlu_pro_mc",
        suite=["custom"],
        prompt_function=mmlu_pro_mc_prompt,
        hf_repo="TIGER-Lab/MMLU-Pro",
        hf_subset="default",
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
        evaluation_splits=["test"],
        few_shots_split="validation",
    ),
    # MMLU Indic Hindi
    LightevalTaskConfig(
        name=f"mmlu_indic:hindi",
        suite=["custom"],
        prompt_function=mmlu_indic_cloze_prompt,
        hf_repo="sarvamai/mmlu-indic",
        hf_subset="hi",
        evaluation_splits=["test"],
        # few_shots_split="validation",
        few_shots_split=None,
        few_shots_select=None,
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    LightevalTaskConfig(
        name=f"mmlu_indic:hindi_roman",
        suite=["custom"],
        prompt_function=mmlu_indic_cloze_prompt,
        hf_repo="sarvamai/mmlu-indic",
        hf_subset="hi_roman",
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select=None,
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
    ),
    # GSM8K
    LightevalTaskConfig(
        name="gsm8k",
        suite=["custom"],
        prompt_function=prompt.gsm8k,
        hf_repo="openai/gsm8k",
        hf_subset="main",
        hf_avail_splits=["train", "test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select="random_sampling_from_train",
        generation_size=256,
        metrics=[Metrics.exact_match(sample_params={"normalize_gold": gsm8k_normalizer, "normalize_pred": gsm8k_normalizer})],
        stop_sequence=["Question:", "Question"],
    ),
    # IFEval
    LightevalTaskConfig(
        name="ifeval",
        suite=["custom"],
        prompt_function=ifeval_prompt,
        hf_repo="google/IFEval",
        hf_subset="default",
        metrics=[ifeval_metrics],
        hf_avail_splits=["train"],
        evaluation_splits=["train"],
        few_shots_split="train",
        few_shots_select="random_sampling",
        generation_size=1280,
        stop_sequence=[],  # no stop sequence, will use eot token
    ),
]

# MMLU MC and Cloze
MMLU_TASKS = []
mmlu_subsets = [
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "business_ethics",
    "clinical_knowledge",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_medicine",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "econometrics",
    "electrical_engineering",
    "elementary_mathematics",
    "formal_logic",
    "global_facts",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
    "human_aging",
    "human_sexuality",
    "international_law",
    "jurisprudence",
    "logical_fallacies",
    "machine_learning",
    "management",
    "marketing",
    "medical_genetics",
    "miscellaneous",
    "moral_disputes",
    "moral_scenarios",
    "nutrition",
    "philosophy",
    "prehistory",
    "professional_accounting",
    "professional_law",
    "professional_medicine",
    "professional_psychology",
    "public_relations",
    "security_studies",
    "sociology",
    "us_foreign_policy",
    "virology",
    "world_religions",
]

for answer_type in ("mc", "cloze"):
    prompt_function = mmlu_cloze_prompt if answer_type == "cloze" else prompt.mmlu_harness
    generation_size = -1 if answer_type == "cloze" else 1
    for subset in mmlu_subsets:
        MMLU_TASKS.append(
            LightevalTaskConfig(
                name=f"mmlu_{answer_type}:{subset}",
                suite=["custom"],
                prompt_function=prompt_function,
                hf_repo="lighteval/mmlu",
                hf_subset=subset,
                hf_avail_splits=["auxiliary_train", "test", "validation", "dev"],
                evaluation_splits=["test"],
                few_shots_split="dev",
                few_shots_select="sequential",
                generation_size=generation_size,
                metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
                stop_sequence=["\n"],
            )
        )

TASKS_TABLE.extend(MMLU_TASKS)

# Big Bench Hard
BBH_TASKS = [
    LightevalTaskConfig(
        name=f"bbh:{subset}",
        suite=["custom"],
        prompt_function=bbh_prompt,
        hf_repo="lighteval/big_bench_hard",
        hf_subset=subset,
        hf_revision="80610173426f05e6f1448f047e2db4840a7dd899",
        metrics=[Metrics.exact_match],
        hf_avail_splits=["train"],
        # this is the only split available, obviously not used in training
        evaluation_splits=["train"],
        few_shots_split="train",
        stop_sequence=["Question:", "Question"],
    )
    for subset in [
        "boolean_expressions",
        "causal_judgement",
        "date_understanding",
        "disambiguation_qa",
        "dyck_languages",
        "formal_fallacies",
        "geometric_shapes",
        "hyperbaton",
        "logical_deduction_five_objects",
        "logical_deduction_seven_objects",
        "logical_deduction_three_objects",
        "movie_recommendation",
        "multistep_arithmetic_two",
        "navigate",
        "object_counting",
        "penguins_in_a_table",
        "reasoning_about_colored_objects",
        "ruin_names",
        "salient_translation_error_detection",
        "snarks",
        "sports_understanding",
        "temporal_sequences",
        "tracking_shuffled_objects_five_objects",
        "tracking_shuffled_objects_seven_objects",
        "tracking_shuffled_objects_three_objects",
        "web_of_lies",
        "word_sorting",
    ]
]

TASKS_TABLE.extend(BBH_TASKS)

# AGIEval
AGIEVAL_TASKS = [
    LightevalTaskConfig(
        name=f"agieval:{subset}",
        suite=["custom"],
        prompt_function=prompt.agieval,
        hf_repo=f"dmayhem93/agieval-{subset}",
        hf_subset="default",
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select="random_sampling",
        generation_size=1,
        metrics=[Metrics.loglikelihood_acc, Metrics.loglikelihood_acc(sample_params={"logprob_normalization": LogProbCharNorm(ignore_first_space=True)})],
        stop_sequence=None,
    )
    for subset in [
        "aqua-rat",
        "gaokao-biology",
        "gaokao-chemistry",
        "gaokao-chinese",
        "gaokao-english",
        "gaokao-geography",
        "gaokao-history",
        "gaokao-mathqa",
        "gaokao-physics",
        "logiqa-en",
        "logiqa-zh",
        "lsat-ar",
        "lsat-lr",
        "lsat-rc",
        "sat-en",
        "sat-en-without-passage",
        "sat-math",
    ]
]

TASKS_TABLE.extend(AGIEVAL_TASKS)

if __name__ == "__main__":
    print([t.name for t in TASKS_TABLE])
    print(len(TASKS_TABLE))