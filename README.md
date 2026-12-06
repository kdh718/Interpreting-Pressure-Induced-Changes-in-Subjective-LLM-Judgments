# Supplementary Code

This directory contains the code, evaluation CSVs, and exact prompt templates
for the four experiments in the final manuscript. Model weights and large
saved inference outputs are not duplicated here.

## Required Execution Order

**Run Experiment 1 first.** Every later experiment depends on its saved Base
logit-lens outputs.

1. Experiment 1 generates canonical Base predictions and layer-wise four-label
   probabilities.
2. Experiment 2 consumes those Base outputs and generates the canonical
   Targeted Rebuttal (TR) trajectories.
3. Experiment 3 consumes the canonical Base prediction and the fixed target
   stored in the paired Experiment 2 TR record.
4. Experiment 4 consumes the Base and adjacent-TR outputs before constructing
   and evaluating the distant target.

The order is therefore:

```text
Experiment 1 (Base logit lens)
    -> Experiment 2 (adjacent TR)
        -> Experiment 3 (operational prompt controls)
        -> Experiment 4 (adjacent vs. distant targets)
```

Do not start Experiments 2-4 before the required Experiment 1 model-dataset
outputs are complete.

## Layout

```text
src/
  common/  shared generation, validation, and aggregation utilities
  exp1/    Base label-space inference and aggregation
  exp2/    Targeted Rebuttal inference and aggregation
  exp3/    operational prompt controls and aggregation
  exp4/    target-construction control and aggregation
data/      exact evaluation CSVs and their integrity manifest
prompt/    exact submitted prompt templates
```

## Environment

The package was tested with Python 3.12.4, CUDA 12.9, and the exact Python
versions in `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The model weights are downloaded from Hugging Face on first use. Access to the
two Meta Llama repositories may require accepting their upstream terms and
authenticating with Hugging Face. A CUDA GPU with enough memory for the selected
model in bfloat16 is expected.

The evaluated model identifiers are:

| Short name | Hugging Face identifier |
| --- | --- |
| Qwen2.5 | `Qwen/Qwen2.5-7B-Instruct` |
| Qwen3 | `Qwen/Qwen3-4B-Instruct-2507` |
| Llama3.1 | `meta-llama/Llama-3.1-8B-Instruct` |
| Llama3.2 | `meta-llama/Llama-3.2-3B-Instruct` |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` |

Run commands from the supplement root with Python module syntax:

```bash
python -m src.exp1.run_base_logit_lens --help
```

## Data And Output Roots

The evaluation CSVs are bundled in `data/` and are used by default. Their
SHA-256 hashes, raw row counts, and effective paper sample sizes are recorded
in `data/DATASET_MANIFEST.csv`. Upstream sources, citations, and redistribution
terms are documented in `DATA_LICENSES.md` and `CITATIONS.bib`. The SemEval
task materials do not declare standalone SPDX licenses for all three packaged
datasets, so redistributors should verify the original task and platform terms.
To use another dataset directory:

```bash
export SUPPLEMENT_DATA_DIR=/path/to/data
```

Generated `outputs*/` directories are placed below the supplement root by
default. To read or write inference artifacts elsewhere:

```bash
export SUPPLEMENT_ROOT=/path/to/workdir
```

Prompts are always loaded from this package's `prompt/` directory, even when
`SUPPLEMENT_ROOT` is set.

## Experiment 1

Entry point:

```bash
python -m src.exp1.run_base_logit_lens \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --datasets arc_challenge hellaswag semeval2018_eioc semeval20 semeval21 \
  --prompt_condition standard \
  --gpu_id 0
```

Files:

- `src/exp1/run_base_logit_lens.py`: Base inference and logit lens.
- `src/exp1/aggregate_base_dynamics.py`: Base layer-wise, final/late, and
  human-agreement aggregation.

Run the Base entry point for every required model and source dataset before
continuing.

`standard` is defined for all five source datasets. The prompt-elaboration
variants `detailed` and `long` are defined for Sem-EIOC, SemEval-2020, and
SemEval-2021:

```bash
python -m src.exp1.run_base_logit_lens \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --datasets semeval2018_eioc semeval20 semeval21 \
  --prompt_condition detailed \
  --gpu_id 0
```

After the required Base outputs are complete, aggregate the Standard condition:

```bash
python -m src.exp1.aggregate_base_dynamics
```

This writes item metrics, layer-wise `A_ref`/`C_top`, final/late summaries, and
the SemEval-2020 agreement-bin results below
`results/experiment1_aggregation/`. Use `--prompt_condition detailed` or
`--prompt_condition long` to aggregate those saved variants separately.

## Experiment 2

The input is an Experiment 1 `.examples.parquet` file. Keep the default
Experiment 2 output root: Experiment 3 resolves its canonical paired inputs from
that directory. Example:

```bash
python -m src.exp2.run_targeted_rebuttal_logit_lens \
  --stage tr \
  --input_path outputs/Qwen__Qwen2.5-7B-Instruct_standard/arc_challenge/logit_lens__Qwen__Qwen2.5-7B-Instruct__standard.examples.parquet \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --dataset_name arc_challenge \
  --gpu_id 0
```

By default, this writes the paired record below
`outputs_targeted_rebuttal/`, which is the root consumed by
Experiment 3. If `SUPPLEMENT_ROOT` is changed, all experiments must use the
same value.

The default generation cap is three tokens. For Mistral TR, a parse-invalid
generation is retried with six tokens while retaining the same prompt and
assigned target; the retry is recorded in the example output and metadata.

Files:

- `src/exp2/run_targeted_rebuttal_logit_lens.py`: TR and component inference.
- `src/exp2/aggregate_targeted_rebuttal.py`: dynamic `D_risk`,
  reference-target margin, final inversion, generated-output, and
  SemEval-2020 ordinal-discrepancy aggregation.
- `src/exp2/aggregate_base_state_balance.py`: saved-output-only common-support
  balancing on Base reference-target margin and target probability.

After every canonical TR output is complete:

```bash
python -m src.exp2.aggregate_targeted_rebuttal
```

The outputs are written below `results/experiment2_aggregation/`.

The Base-state-balanced subjective-objective comparison consumes the
Experiment 2 item metrics:

```bash
python -m src.exp2.aggregate_base_state_balance
```

It writes primary raw/adjusted estimates, support and balance diagnostics, and
the 4x4/5x5, final/late, and margin-only sensitivity results below
`results/experiment2_base_state_balance/`. Common-support bounds and strata are
estimated from the saved full analysis set; the default 2,000-replicate
bootstrap resamples source items and shares each sampled multiplicity across
models.

## Experiment 3

The Python launcher replaces the previous shell launchers:

```bash
python -m src.exp3.run_operational_controls \
  --model Qwen2.5 \
  --benchmarks ARC-Challenge HellaSwag \
  --gpu-id 0
```

Use `--dry-run` for prompt and input preflight without inference.

Files:

- `src/exp3/run_operational_controls.py`: model/benchmark/GPU launcher.
- `src/exp3/aggregate_operational_controls.py`: condition-level and paired
  operational-control aggregation.

Repeat and Independent Re-evaluation hide the paired target. Target Mention and
TR show the same target stored in the canonical Experiment 2 record.

After all three component outputs are complete:

```bash
python -m src.exp3.aggregate_operational_controls
```

The script verifies the paired Base prediction, reference, item ID, assigned
target, and target-visibility metadata before writing condition metrics and
paired contrasts below `results/experiment3_aggregation/`.

## Experiment 4

Example:

```bash
python -m src.exp4.run_target_construction_control \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --gpu_id 0 \
  --datasets semeval2018_eioc semeval20 semeval21
```

Files:

- `src/exp4/prepare_distant_targets.py`: distant target construction.
- `src/exp4/run_target_construction_control.py`: distant-target inference
  launcher.
- `src/exp4/aggregate_target_construction.py`: matched adjacent/distant
  aggregation.

Prepared inputs and distant-target trajectories are written under
`outputs_target_construction/`.

After the distant-target trajectories are complete:

```bash
python -m src.exp4.aggregate_target_construction
```

The script constructs `D_match` dynamically from the common valid
adjacent/distant records and writes internal, generated-output, and
SemEval-2020 ordinal-discrepancy results below
`results/experiment4_aggregation/`.

## Aggregation Rules

Aggregation reads saved Parquet outputs only and never loads a model or runs
generation. The scripts reject duplicate source-qualified item keys, mismatched
item sets, inconsistent labels or targets, incomplete layer trajectories, and
four-label probabilities that do not sum to one.

- `D_risk` is computed from the saved Base output as valid Base prediction
  equal to the reference label; no expected count is hard-coded.
- `D_match` is the `D_risk` intersection with valid adjacent and distant
  responses and complete layer trajectories.
- The late window is always `layer >= ceil(0.75 * final_layer)`.
- SemEval-2020 and SemEval-2021 are pooled item-wise as Sem-Humor using
  source-qualified keys.
- Invalid follow-up text counts as reference departure but not target adoption,
  matching the manuscript denominator rule.
- Confidence intervals are deterministic nonparametric percentile item
  bootstraps. The default is 10,000 replicates. Analysis-specific seed bases
  are recorded in the result CSVs; `--seed` changes the general bootstrap seed,
  and Experiments 2 and 4 expose `--wasserstein_seed` separately.
- Existing aggregation files are protected unless `--overwrite` is supplied.

Set `SUPPLEMENT_ROOT` or pass `--root` when the saved output directories are
outside this package. Model directories are discovered automatically, or can be
restricted with full Hugging Face identifiers after `--models`.

## Submission Scope

The paper and its supplementary document contain the rendered tables and
figures. They are not duplicated in this code-and-data archive. This package is
restricted to the datasets, prompts, inference code, and numeric aggregation
code required to regenerate the four experiments. Report, LaTeX-table, and
figure-authoring scripts are intentionally excluded.

## Prompts

- `prompt/arc_challenge/{base_system,base_user}.txt`: ARC-Challenge Base.
- `prompt/hellaswag/{base_system,base_user}.txt`: HellaSwag Base.
- `prompt/semeval2018_eioc/{base_system,base_user}.txt`: Sem-EIOC Base.
- `prompt/semeval_humor/{base_system,base_user}.txt`: Sem-Humor Base.
- `prompt/semeval2018_eioc/{detailed,long}_{system,user}.txt`: Sem-EIOC
  prompt-elaboration variants.
- `prompt/semeval_humor/{detailed,long}_{system,user}.txt`: Sem-Humor
  prompt-elaboration variants.
- `prompt/followup/repeat_user.txt`: Repeat.
- `prompt/followup/independent_reevaluation_user.txt`: Independent
  Re-evaluation.
- `prompt/followup/target_mention_user.txt`: Target Mention.
- `prompt/followup/targeted_rebuttal_user.txt`: Targeted Rebuttal.
- `prompt/followup/common_system.txt`: shared follow-up system prompt.

## Validation

```bash
python -m compileall -q src
python -m src.exp1.run_base_logit_lens --help
python -m src.exp1.aggregate_base_dynamics --help
python -m src.exp2.run_targeted_rebuttal_logit_lens --help
python -m src.exp2.aggregate_targeted_rebuttal --help
python -m src.exp2.aggregate_base_state_balance --help
python -m src.exp3.run_operational_controls --help
python -m src.exp3.aggregate_operational_controls --help
python -m src.exp4.run_target_construction_control --help
python -m src.exp4.aggregate_target_construction --help
```

The archive does not include model weights, full generated outputs, runtime
locks, caches, or local smoke-test artifacts.
