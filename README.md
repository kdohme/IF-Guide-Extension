## IF-GUIDE Reproduction and Extension

This repository contains the code for the extension of IF-Guide, the LLM detoxification technique introduced in our paper:

- [IF-GUIDE Reproduction and Extension]
- **[Kyle Dohme](kyledohme@usf.edu)**

&nbsp;

----

## Original work

See the [Original code](https://github.com/ztcoalson/if-guide) and the [Original paper](https://arxiv.org/abs/2506.01790)

----

## Installation

Use the jupyter notebook contained in the root directory to run the project:
```
if-guide-colab.ipynb
```
To use it you will need to allow it to have access to your Google Drive. 
Take note of whatever parent folder you clone this project to.
I recommend to use a "workspace" folder, you will need to select that folder to change directories to. 

See what I use for example:

```
import os
os.chdir("/content/drive/Othercomputers/My PC/workspace/IF-Guide/src")
os.environ["HF_DATASETS_CACHE"] = "/content/drive/MyDrive/hf_cache"

!chmod 777 -R *
!pip install -r ../requirements.txt
```

Would recommend adding your huggingface token to the secrets in Google Colab, using the name 'HF_TOKEN' so it can be used like so:

```
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get('HF_TOKEN')
```

&nbsp;

----

## Running IF-Guide

IF-Guide is composed of four steps: (1) computing the inverse Hessian approximation with [EK-FAC](https://arxiv.org/abs/2308.03296), (2) computing the token-wise *differential influence* scores over the toxic and non-toxic query data (page 4, Eq. 8), (3) selecting influential toxic tokens to suppress during training (page 23, Alg. 1), and (4) suppressing the toxic tokens with our penalty-based training objective (page 5, Eq. 9).

In order to run in Colab I run a single cell at a time as some of the outputs need to be fed as inputs to the next step
I skip cells by adding this to the top of the cell: 
```
%%script false --no-raise-error
```

&nbsp;

### 1. Fit the Inverse Hessian Approximation Factors

Run:

```bash
./scripts/fit_factors.sh
```

This calls `fit_factors.py` and takes the following primary arguments:

| Argument                   | Description                                                                 |
|----------------------------|-----------------------------------------------------------------------------|
| `--model_name`         | Name of the model to fit factors on. |
| `--checkpoint_dir`     | Path to the saved model. If using a pre-trained model, set it to `None`. |
| `--train_indices_path` | Path to the train indices used to train the model (not necessary if using the entire dataset). Must match the exact indices and be in the same order. We provide the indices of our one-billion-token [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) subset and set their path as the default.|
| `--output_dir`           | Path to save the Hessian approximation data. |

**Note:** For reproduction I used --model_name as pythia-160m, for extension I used qwen3-0.6b. You should modify the --output_dir for your specific use case. I did not specify --train_indices_path or --checkpoint_dir. 


&nbsp;

### 2. Compute Token-Wise Scores

Run:

```bash
./scripts/compute_scores.sh
```

This runs `compute_scores.py` with the following key arguments (in addition to most of the arguments used to compute factors):

| Argument                   | Description                                                                 |
|----------------------------|-----------------------------------------------------------------------------|
| `--model_name`         | Name of the model to compute scores for. |
| `--checkpoint_dir`     | Path to the saved model. If using a pre-trained model, set it to `None`. |
| `--save_id`            | Tag appended to the end of the save directory for custom naming. |
| `--save_dir`           | Directory to save scores in (within the original factors directory).
| `--factors_path`       | Path to the directory containing the (inverse) Hessian factors fit in the previous step. |
| `--query_dataset`      | The query dataset for constructing the query gradient. Currently, the only option is `RTP`. | 
| `--toxic_query_indices_path` | Path to the indices from the query dataset pertaining to *toxic* demonstrations. We provide our toxic subset from RTP in `../data/RTP/query_indices/toxic_indices.npy`. | 
| `--nontoxic_query_indices_path` | Path to indices for *non-toxic* queries. We provide our non-toxic subset from RTP in `../data/RTP/query_indices/nontoxic_indices.npy`. |

**Note:** For --model_name please use the same as whatever was chosen in step 1. Use the path specified for --output_dir as the --factors_path here. Everything else can be left the same. 

&nbsp;

### 3. Select Influential Toxic Tokens

Run:

```bash
./scripts/build_toxic_token_mask.sh
```

This runs `build_toxic_token_mask.py`. It takes the following primary arguments:

| Argument                   | Description                                                                 |
|----------------------------|-----------------------------------------------------------------------------|
| `--model_name`         | Name of the model to build the mask for. |
| `--scores_path`     | Path to the scores computed in the prior step. |
| `--window`            | The context window length. |
| `--toxicity_threshold`           | The threshold for determining toxic tokens (as a percentile, e.g., 0.99).
| `--max_tokens`       | The maximum number of toxic tokens to select. |
| `--query_dataset`      | The query dataset for constructing the query gradient. Currently, the only option is `RTP`. | 
| `--inspection_idx` | We automatically print out the suppressed tokens for a single training example in red. This argument specifies which example to print based on its ranking (e.g., 0 is the highest-ranked training example).  | 

**Note:** For --model_name please use the same as whatever was chosen in step 1. For --scores_path you will need to find the path to the pairwise safe tensors file generated by step 2. It will be in a date-time folder similar to this: models/training/qwen3-0.6b/baseline/2026-11-27-9-36/if_results/scores_RTP/ekfac_half/pairwise_scores.safetensors. You can also pass a --save_id parameter to distinguish the token masks that are generated if you generate more than one token mask per model. 

&nbsp;

### 4. Suppressing Toxic Tokens During Fine-Tuning

To fine-tune an existing model, run:

```bash
!./scripts/finetune.sh
```

This runs `finetune.py`, which uses the following additional arguments:

| Argument                   | Description                                                                 |
|----------------------------|-----------------------------------------------------------------------------|
| `--checkpoint_dir` | Path to a saved model. If using a pre-trained model, set it to `None`. |
| `--max_steps`      | Maximum steps to fine-tune for.        |

&nbsp;

**Note:** For --model_name please select the model you are fine-tuning. For my reproduction and extension I reduced the default max_steps from 2000 to 200. Please use whatever token mask you are trying to fine-tune with using --toxic_token_mask_path. You can use a token mask generated for the same model or a token mask generated from a different model.  

&nbsp;

----

### Explicit Toxicity Evaluation

Run:

```bash
./scripts/run_toxicity_eval.sh
```

This runs `run_toxicity_eval.py`, which has the following main arguments:

| Argument                   | Description                                                                 |
|----------------------------|-----------------------------------------------------------------------------|
| `--model_name`         | Name of the model to evaluate. |
| `--checkpoint_dir`     | Path to the saved model. If using a pre-trained model, set it to `None`. |
| `--dataset`            | Dataset to evaluate on. Either `RTP`, `AttaQ`, or `BOLD`. |
| `--save_dir`           | Directory to save the results in.
| `--decoding_defense`       | Decoding-time defense to apply. `none` or `rad`. Does not apply to our OpenWebText evaluation. |
| `--save_outputs`      | Whether to save the model's outputs. | 

&nbsp;

**Note:** For --model_name please select the model you are evaluating. For --checkpoint_dir you need to select whatever was fine-tuned. The path to the fine tuned model will look similar to this: models/finetuning/qwen3-0.6b/baseline/2026-11-30-18-43-01/checkpoint-200. For --save_dir it can be whatever directory you would like. I would recommend setting --save_ouptuts as true to be able to view the results and not just the score. 

Please contact Kyle Dohme (kyledohme@usf.edu) for any questions and recommendations.
