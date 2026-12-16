# Neural Computation Without Slots

This repository contains the code for the paper ["Neural Computation Without Slots: Steps Towards Biologically Plausible Memory and Attention in Natural and Artificial Intelligence"](https://arxiv.org/abs/2511.04593) by Shaunak Bhandarkar and James L. McClelland. Building on the Modern Hopfield Network (MHN) framework of Krotov & Hopfield (2021), the project has two core components:

1. Designing and analyzing a sparse yet *distributed* connectionist memory model, in which each memory is represented by a distributed set of memory neurons, and in which each memory neuron participates in many different memories. Here, "slots" refer to allocating distinct neurons or storage locations for distinct memories; studying sparse, *distributed* memory systems offers a slot-free approach to storing memories that offers certain advantages for retaining memories in a continual learning setting.

2. Designing and training connection weight-based instantiations of a transformer self-attention layer that avoid actively maintaining arbitrarily long sequences of prior states (e.g., keys, queries, values) in order to perform credit assignment. Here, "slots" refers to actively maintaining item representations (keys, queries, values) across the entire context window and using them for credit assignment; our "slot-free", biologically-grounded alternative approach offers ways for updating knowledge of past context inputs based on future outcomes (i.e. performing temporal credit assignment) without explicitly maintaining representations of past context items.

Together, these components constitute steps towards understanding how *biologically plausible mechanisms* might support the kinds of memory and attention computations that have contributed to the success of modern AI systems. They also open possibilities for exploring novel biologically-inspired variants of existing AI systems (e.g. designing large language models with built-in sparse, distributed memory systems), and it remains to explore what performance and compute efficiency advantages may be realized.

---

## Our Approach to Studying Memory and Attention

It is common, in both cognitive science and artificial intelligence, to model memory using a separate *slot* for each item: a set of storage elements allocated uniquely to that item, much like an address in a computer's memory. A memory is retrieved by finding the slot that best matches a cue, or by blending the contents of several slots according to how well each one matches. Slots of this kind feature in cognitive models of "episodic memory" and in the "external memory" of many AI systems. They also lie at the heart of the transformer, which keeps a separate key and value for every past input and, in order to learn, sends error signals back through all of these stored states.

Long sequences of past states, however, are unlikely to be held this way in the brain. Neural activity is transient, and only a very limited number of distinct items, perhaps four or five unrelated ones, can be maintained in active form at once. Connection weights are another matter: the brain has 4-5 orders of magnitude more connection weights than neurons, and weights persist after activity fades. The question then arises: how might the brain achieve the functional outcomes of slots by storing information in connection weights distributed across populations of neurons?

We take as our starting place the Modern Hopfield Network. In an MHN, each stored pattern lives in the incoming and outgoing connection weights of a single hidden "memory" neuron, and retrieval amounts to activating the neuron (or neurons) whose weights best match the cue. This already moves storage from activity into weights. Yet because each memory is assigned to its own neuron, the MHN is still a slot system, with one neuron standing in for one slot. We extend it in two directions: we first ask how memories might instead be spread across overlapping ensembles of neurons, and then turn to attention.

### Part 1: Memories in sparse, distributed ensembles

Biological memory systems appear to store each memory not in a single neuron but in the connections of a sparse ensemble of neurons, and these ensembles overlap, so that the same neuron takes part in many memories. A slot-based memory, by contrast, assumes that a fresh slot is always available. With finite resources, a new memory must be written over old ones, and in the original (1-winner) MHN, each new memory completely replaces whatever its neuron stored before.

In the *K-winner MHN*, each new pattern recruits a small set of k winning hidden neurons (the k neurons whose incoming weights best match the pattern) rather than a single one. Each hidden neuron connects to only a fraction of the input units, and learning only partially updates the winners' weights instead of overwriting them. Because every memory is spread across many neurons, and every neuron is shared by many memories, older memories should fade gradually rather than vanish all at once.

We present the network with a long stream of patterns, one at a time, as in continual learning, and ask how well it retrieves each pattern as a function of its *age* (how many patterns ago it was learned). Retrieval is cued either with the full pattern or with only half of its active units (pattern completion). Performance is measured against untrained "pseudo-memories," and we summarize the difference mainly with the sensitivity measure d′. Throughout, the K-winner MHN is compared against an original (1-winner) MHN with the same total number of connection weights, using both unstructured random patterns and patterns with similarity structure.

With random patterns, the K-winner MHN retains older memories better than the parameter-matched MHN, while compromising somewhat on its retrieval of the most recent memories. This is a kind of forgetting that one might want in a system that learns continually. When patterns become highly similar to one another, however, the advantage shrinks and can reverse, presumably because similar patterns recruit overlapping sets of neurons and interfere. (Interestingly, however, similarity-based overlap may also result in higher-than-baseline retrieval for similar but unseen patterns, a sort of similarity-based generalization.)

### Part 2: Attention without slots

A transformer self-attention layer compares a current query against stored keys for all earlier items and returns a weighted blend of their values. This means keeping every key and value around as an active vector, and learning then requires backpropagating error through this aggregation over all past states, a form of temporal credit assignment that a brain would be hard-pressed to carry out.

Our approach rests on the fact that a hetero-associative MHN computes the same function as a single self-attention step: a query is compared against stored keys, and the result is a softmax-weighted blend of stored values. We therefore store each context item's key and value in the *fast* connection weights of an MHN, written once as the item arrives, rather than holding them as activity. We also add *item reinstatement* weights, which recover a softmax-weighted blend of the earlier inputs that best match the query. The *slow* weights that produce queries, keys and values (W_Q, W_K and W_V) are then learned using only information available at the current step: the current query, the reinstated item and the stored weights. Nothing is backpropagated through time. This division between fast, item-specific weights and slow, gradually learned weights is consistent with Complementary Learning Systems theory (McClelland, McNaughton & O'Reilly, 1995).

We explore these ideas with the *case sequence task*, a minimal in-context learning task. The model sees a short sequence of letters, each in uppercase or lowercase, followed by a query naming one of those letters, and it must report the case in which that letter appeared. We compare a *minimal*, slot-based transformer (i.e. a single self-attention layer) against several slot-free variants that differ in how they learn the key weights W_K: kept fixed at their random initial values, trained by passing gradients through the MHN, or trained with a simple supervised rule that aligns keys with queries. We also vary how context items are assigned to MHN hidden neurons. Beyond accuracy, we examine whether each model's learned weights capture the structure of the task, for instance whether keys come to encode letter identity regardless of case.

Among the biologically-inspired variants we consider, the model that that aligns keys with queries successfully learns the task and also learns a similar representational structure in its keys, queries, and values as the baseline transformer. We find that successfully training these variants relies on them being able to recruit distinct MHN neurons for different key-value pairs. Altogether, we demonstrate that it is possible to design minimal, biologically-grounded analogs of the self-attention mechanism that achieves similar functional outcomes. Moreover, where the MHN suffers from catastrophic forgetting (i.e. a neuron's key-value pair gets overridden by a new one), a sparse distributed memory (e.g., a K-winner MHN) may provide a better way to store keys and values across the context window; this would be a key future step of our work.

### Implications

For the mind and brain, our work points the way toward understanding how the brain's biological hardware could carry out transformer-like computations without keeping long histories of activity in slots. The encodings of context that language models hold as activation vectors might instead be stored in connection weights distributed across populations of neurons, perhaps in a hippocampus-like structure. Such a structure could support both the current context and longer-term memory. If so, the line between a limited "working memory" and "long-term memory" may be less sharp than is usually assumed.

For AI, the relevant constraint is that language models have large but finite context windows, and beyond them must access some form of external memory; sparse, distributed memories that degrade gracefully could offer a solution. Our slot-free approach to modeling self-attention also suggests ways to learn from context without storing and revisiting every past state (i.e. key, query, value).

Our research is a first step along these lines, with many limitations and extensions left to explore!

---

## Repository Layout and Setup

```
sparse_distributed_slotfree_memory/      Part 1: the K-winner MHN (NumPy, CPU only)
    environment.yml                      conda environment 'slotfree-memory'
    code_files/
        kwinnernet.py                    the K-winner MHN model (KWinnerNet)
        data.py                          random, category-prototype and tree-structured patterns
        kwinner_mhn_comparison.py        simulations (raw retrieval data, retrieval accuracy) and plotting
        retrieval_analyses.py            accuracy / d' / raw difference / AUC curves from raw data
        similarity_structure.py          similarity matrices for the category-prototype patterns
        unit_tests.py                    unit tests for the above
        globals.py, utils.py             shared constants and helpers

slotfree_MHN_transformers/               Part 2: MHN-based transformers (PyTorch)
    environment.yml                      conda environment 'slotfree-mhn-tf'
    main.py                              command-line entry point for training runs
    mhn_tf.py                            MHN-based transformer models and training routines
    baseline_tf.py                       baseline minimal transformer
    dataset.py                           the case sequence task
    figure_generation.py                 figures from saved runs
    utils.py                             losses, gradients and weight visualizations
    slurm/                               Slurm launchers and per-experiment configs
```

Each part has its own conda environment:

```bash
conda env create -f sparse_distributed_slotfree_memory/environment.yml   # -> slotfree-memory
conda env create -f slotfree_MHN_transformers/environment.yml            # -> slotfree-mhn-tf
```

Simulation outputs (`*.pkl`, `*.npy`, figures and `results/`) are ignored by git.

*Note:* some of the analyses in this repository go beyond the first arXiv version of the paper: the category-prototype patterns, the AUC measure, the "full recruitment" transformer variants and the scaled-up 26-letter experiment.

---

# A Slot-free, Sparse, Distributed Memory Model: The K-winner Modern Hopfield Network

The *K-winner Modern Hopfield Network* (K-winner MHN) extends the MHN framework with a **k-winner-take-all rule** at the hidden layer, enforcing sparse yet distributed representations akin to the ensembles thought to encode memories in the brain. It also allows for sparse network connectivity and graded weight updates, which together can afford greater retention of older memories, at least for patterns that are not too similar to one another. All commands below are run from `sparse_distributed_slotfree_memory/code_files/` with the `slotfree-memory` environment active.

## Parameter Conventions

Each model configuration ("runset") is a tuple, written on the command line as a comma-separated string:

```python
runset = (n_i, n_h, s, f, k, epsilon)
```

where:
- `n_i`: number of input units
- `n_h`: number of hidden units
- `s`: number of active bits per pattern (input sparsity)
- `f`: fan-in ratio (fraction of input units connected to each hidden unit)
- `k`: number of active (winning) hidden units
- `epsilon`: learning rate for the graded weight updates (`epsilon = 1` replaces the winners' weights outright)

The original MHN is the special case `f = 1, k = 1, epsilon = 1`. To keep the total number of connection weights equal, we require `n_h * f = n_h_MHN`. Our reference pair is:

```python
kwinner_runset = (1000, 2000, 100, 0.05, 50, 0.3)   # K-winner MHN
mhn_runset     = (1000,  100, 100, 1.0,   1, 1.0)   # parameter-matched original (1-winner) MHN
```

In every simulation, the network first learns 3,000 "burn-in" patterns so that it reaches a steady state; these burn-in patterns leave no detectable trace on retrieval of the patterns that are tested. It then learns 1,000 more patterns, and retrieval is tested on those 1,000 most recent patterns with the weights frozen (see `globals.py`).

## Pattern Types

| `--data_type` | Patterns | Relevant options |
|---|---|---|
| `random` | Independent random binary patterns with `s` active bits | none |
| `correlated` | Patterns grouped into categories: each is a bit-flipped copy of one of `--num_categories` random prototypes | `--num_flips b`, `--flip_mode fixed` (exactly `b` flips) or `prob` (each active bit flips with probability `b/s`), `--pseudo_diff_categs`, `--order_match True` |
| `tree` | Hierarchically structured patterns generated by a tree-generating Chinese restaurant process | `--num_flips b` |

Fewer bit flips mean more similar patterns. Each trained pattern is compared against an untrained *pseudo-pattern* (the "pseudo-memories" above) drawn, by default, from the same distribution as the trained patterns. For structured data, `--uniform_baseline` also evaluates a baseline of unstructured random pseudo-patterns. For correlated data, `--pseudo_diff_categs` draws pseudo-patterns from categories other than those of the trained patterns, while `--order_match True` (which requires the default same-category pseudo-patterns, so the two options cannot be combined) also matches their order to the trained patterns.

## Reproducing Our Results

The analyses run in two stages. The expensive stage simulates both networks many times and saves the raw retrieval results, namely the overlap between each pattern and what the network retrieves from it. The cheap stage turns a saved raw file into curves across memory age, so curves can be recomputed and replotted without rerunning any simulation.

### Step 1: Simulate and save raw retrieval data

```bash
python kwinner_mhn_comparison.py run --analysis raw \
    --runset1 1000,2000,100,0.05,50,0.3 \
    --runset2 1000,100,100,1.0,1,1.0 \
    --data_type random \
    --cue_level 1.0 \
    --num_samples 10 --num_runs_per_sample 20 \
    --seed 0
```

Use `--cue_level 0.5` for half cues (pattern completion). For structured patterns, add for example `--data_type correlated --num_flips 30 --uniform_baseline` or `--data_type tree --num_flips 20`. The raw data is saved to `retrieval_data/raw_<settings>.pkl` (change the folder with `--results_dir`). The filename records every setting, so runs never overwrite one another. Each of the `num_samples` samples consists of `num_runs_per_sample` independently initialized networks, each trained on freshly generated patterns. Step 1 prints the path it saved to (`saved raw retrieval data to ...`); pass that path to `--raw_file` in Step 2.

### Step 2: Compute and plot curves across memory age

```bash
python retrieval_analyses.py \
    --raw_file retrieval_data/raw_random_kwin1000x2000s100k50f0.05e0.3_mhn1000x100s100k1f1.0e1.0_cue1.0_mems1000_burn3000_samp10_runs20_flipsNone_cats10_om0_ub0_ps1_nlhard_k_seed0.pkl \
    --metrics accuracy,dprime,rawdiff,auc \
    --plot
```

This computes, for each sample and memory age:
- **accuracy**: the fraction of a pattern's active bits that are correctly retrieved, for trained patterns and for pseudo-patterns;
- **dprime**: the sensitivity d′ separating trained patterns from pseudo-patterns;
- **rawdiff**: the raw difference (R.D.) between trained-pattern and pseudo-pattern accuracy;
- **auc**: the area under the ROC curve separating trained patterns from pseudo-patterns (`dprime_auc` converts it to d′).

The curves are saved to `analysis_results/curves_<raw filename>.pkl`, and with `--plot` the figures are saved to `analysis_plots/`. The d′, R.D. and AUC figures show the mean and standard error across samples, and mark the ages at which one network is reliably better than the other. Add `--uniform` to plot against the uniform pseudo-pattern baseline, and `--max_age` (default 1000) to limit the range of ages shown.

### Other tools

```bash
python similarity_structure.py --bs 10,30,50 --flip_modes fixed,prob --out_dir similarity_structure
python unit_tests.py
```

For the category-prototype patterns, `similarity_structure.py` saves a heatmap of the similarity matrix and a histogram of pairwise similarities for each number of bit flips `b` (under `<out_dir>/<flip_mode>flip/`), plus a `summary.csv` of statistics in `<out_dir>/`. `unit_tests.py` tests the data generators, helpers and the K-winner MHN.

### From Python

The same pipeline can be run interactively:

```python
import random
import numpy as np
from kwinner_mhn_comparison import run_raw_collection
from retrieval_analyses import compute_curves, mean_and_sem

np.random.seed(0); random.seed(0)    # the command line does this for you with --seed

raw = run_raw_collection(
    (1000, 2000, 100, 0.05, 50, 0.3),    # K-winner MHN
    (1000,  100, 100, 1.0,   1, 1.0),    # original (1-winner) MHN
    num_mems=1000, num_samples=10, num_runs_per_sample=20,
    cue_level=1.0, data_type='random',
    seed=0)    # recorded in the filename; the .pkl is saved to retrieval_data/ (save_data=False to skip)

curves = compute_curves(raw, metrics=('accuracy', 'dprime', 'rawdiff', 'auc'))
kwinner_dprime, kwinner_sem = mean_and_sem(curves['kwinner_dprimes'])    # each of shape (num_mems,)
mhn_dprime, mhn_sem = mean_and_sem(curves['mhn_dprimes'])
```

`curves` holds one array of shape `(num_samples, num_mems)` per quantity, with keys such as `kwinner_dprimes`, `mhn_rawdiffs`, `kwinner_aucs`, `kwin_out_accs` and `mhn_pseudo_out_accs`. Memory age 1 is the last entry. To work with a single network directly:

```python
from kwinnernet import KWinnerNet
from data import generate_data

patterns = generate_data(4000, 1000, 100)                    # 4,000 random patterns, 100 active bits each
net = KWinnerNet(1000, 2000, 100 / 1000, 0.05, 50, 0.3)      # n_i, n_h, s/n_i, f, k, epsilon
net.learn_patterns(patterns)                                 # learn the patterns one at a time
_, retrieved = net.retrieve_from_partial_cues(patterns[-1000:], 0.5)   # retrieve from 50% cues
accuracy = (patterns[-1000:] * retrieved).sum(axis=1) / 100  # fraction of active bits recovered
```

## Core Functions

| Function | File | Description |
|---|---|---|
| `KWinnerNet` | `kwinnernet.py` | The K-winner MHN: `learn_patterns`, `retrieve_patterns` and `retrieve_from_partial_cues`. |
| `generate_specific_dataset(...)` | `data.py` | Burn-in, evaluation and pseudo-patterns for any pattern type. |
| `run_raw_collection(...)` | `kwinner_mhn_comparison.py` | Simulates both networks and saves raw retrieval overlaps. |
| `compute_curves(...)` | `retrieval_analyses.py` | Accuracy, d′, raw difference and AUC curves from raw data. |
| `plot_data(...)` / `plot_acc_curves(...)` | `kwinner_mhn_comparison.py` | Plots d′ / R.D. / AUC curves, and retrieval accuracy curves, across memory age. For raw differences, passing `with_regression=True` together with `mhn_runset=...` and `cue_level=...` fits exponential-decay curves to both networks' curves and overlays the analytical MHN curve; `plot_mode='log_y'` uses a log scale (with regression on a log scale, ages are capped at 350). |

## Reproducibility Notes

All results are averaged over many independent trials for statistical robustness. The number of samples and runs per sample (`--num_samples`, `--num_runs_per_sample`) can be adjusted to trade off precision against compute time. Passing `--seed` makes a run reproducible.

---

# A Slot-free, Connection Weight-based Implementation of the Transformer

Our *MHN-based transformer* models are variants of a minimal transformer architecture built around a *hetero-associative MHN* "memory module" with "item reinstatement" weights. By encoding representations of past inputs in connection weights, rather than actively maintaining them as key and value vectors for arbitrarily long context windows, and by performing credit assignment using only current state and weight information, our models approach the functionality of a minimal "slot-based" transformer while retaining a greater degree of biological plausibility. Our models thus suggest mechanisms by which the human mind might perform memory-based in-context learning.

All commands below are run from `slotfree_MHN_transformers/` with the `slotfree-mhn-tf` environment active.

## Models

`main.py` names each model by how its key weights W_K are learned and how context items are assigned to MHN hidden neurons:

| `--model` | W_K | Context items → hidden neurons |
|---|---|---|
| `tf` | baseline minimal transformer (self-attention only, no MHN) | n/a |
| `fixed_WK_noproj` / `_proj` / `_item` | fixed at its random initialization (the "Fixed W_K-MHN-Transformer") | see suffix |
| `MHN_WK_noproj` / `_proj` / `_item` | trained by backpropagating through the MHN (the "MHN-Transformer") | see suffix |
| `QK_noproj` / `_proj` / `_item` | trained by a supervised delta rule that aligns the reinstated item's key with the query (the "QK-MHN-Transformer") | see suffix |

The suffix sets how hidden neurons are recruited during the context window:
- `noproj`: no input projections;
- `proj`: fixed *input projections* from the input layer to the MHN hidden layer that help recruit a distinct hidden neuron for each item;
- `item`: *full recruitment*, where each context item is assigned its own hidden neuron directly, so that no item overwrites another.

In all MHN-based models, W_Q and W_V are trained by gradient descent without any backpropagation through time.

## Reproducing Our Results

### A single training sweep

Each call to `main.py` trains one model configuration for `--ntrials` independent trials on the case sequence task:

```bash
python main.py --model QK_proj --L 4 --k_dim 32 --tf_dim 8 --lr 1e-3 --K_lr 1e-4 \
               --num_batches 5000 --batch_size 64 --ntrials 10 --experiment main_L4
```

Here `--L` is the number of letters, `--C` the context length (default `L`), `--k_dim` the key/query dimension and `--tf_dim` the number of MHN hidden neurons. `--tf_dim` defaults to `2L` for `*_proj` models and to `C` for `*_item` models, is required for `*_noproj` models, and is unused for `tf`. `--K_lr` sets a separate learning rate for W_K (by default it equals `--lr`). Run `python main.py --help` for the full list of options. Results are saved to:

```
results/<experiment>/<model>/<run>/
    config.json            all arguments, plus the git commit, host, runtime and final accuracy
    full_results_*.pkl     accuracy and loss curves, final W_V, query-key and key covariance matrices, summary statistics
    plots_trial0/          diagnostic plots from the first trial (accuracy, loss, W_V, W_Q^T W_K, key covariance)
```

The `<run>` folder name encodes every setting that affects the results, so runs never overwrite one another, and an existing run is skipped unless you pass `--overwrite`. Use `--dry_run` to check the arguments and see the output folder without training.

### Full experiments

The exact settings for each experiment live in `slurm/configs/`, one model per line:
- `main_L4.txt`: all ten models at L = C = 4, each with k_dim = 32 and lr = 1e-3;
- `scaled_L26.txt`: the baseline and the three full-recruitment models at L = C = 26.

Any line can be run locally as `python main.py <line>`. To run a whole experiment on a Slurm cluster, see the launchers `slurm/submit_main_L4.sh` and `slurm/submit_scaled_L26.sh`. These save to `results_<RUN_TAG>/` (default `results_gaussinit/`), and their environment and `--mail-user` lines in `slurm/run.slurm` need to be adapted to your cluster.

### Figures

```bash
python figure_generation.py --experiment main_L4
```

Add `--results_root results_<RUN_TAG>` (by default `results_gaussinit`) for runs launched with the Slurm scripts. This saves to `plots/<experiment>/`:
- final accuracy and loss across models (`--final`);
- training curves (`--curves`);
- mean and standard deviation heatmaps of the learned matrices (`--matrices`);
- single-trial plots (`--trial0`);

and it prints covariance statistics with one-tailed t-tests (`--stats`). With no flags, all of these are produced.

### From Python

To train a single model interactively (plots are shown at the end of training):

```python
import torch
from utils import mse_loss, visualize_QKV_matrices
from mhn_tf import OneWinnerMHNLayer, train_mhn_tf_model_batchmode

num_letters, context_len = 4, 4
batch_size = 64
input_dim, output_dim = 3 * num_letters, 2           # one-hot lowercase / uppercase / query tokens; 2 cases
dataset_params = ['case_sequence', num_letters]

# QK-MHN-Transformer with input projections: k_dim = 32, tf_dim = 8 MHN hidden neurons
model = OneWinnerMHNLayer(batch_size, input_dim, 32, output_dim, 8, debug_mode=True)

batch_losses, batch_accs, wv, ul_cov, qk_submat, *_ = train_mhn_tf_model_batchmode(
    model, context_len + 1, dataset_params, mse_loss,
    num_batches=5000, batch_size=batch_size, lr=1e-3, K_lr=1e-4,
    K_grad_type='supervised',            # 'through_MHN' to train W_K through the MHN;
    freeze_K=False,                      # for a fixed W_K, use K_grad_type='none' and freeze_K=True
    manual_grad_calc=True, plot_mode=True)

visualize_QKV_matrices(model, 'mhn_tf', label='QK-MHN-Transformer')
```

`debug_mode=True` turns on input projections, and adding `item_in_mhn=True` gives full recruitment. For the baseline, use `SimplifiedTransformerLayer(input_dim, k_dim, output_dim)` with `train_tf_batchmode` from `baseline_tf.py`, which returns `batch_losses, batch_accs, wv, ul_cov, qk_submat`. `python main.py --demo` runs a similar single-model demo at L = 26, using automatic gradients, and saves its figures to the current directory.

## Core Classes and Functions

#### `SimplifiedTransformerLayer` (`baseline_tf.py`)
A batch-parallelized "minimal" (baseline) transformer that consists only of a single-head self-attention mechanism.

#### `OneWinnerMHN` (`mhn_tf.py`)
A batch-parallelized MHN that loads key/value pairs (and context items) into its fast weights during the context window and later performs softmax-based retrieval from a query, returning both a retrieved value and a reinstated context item.

#### `OneWinnerMHNLayer` (`mhn_tf.py`)
Wraps the MHN into a transformer-like layer that:
- projects each input token through slow weights W_Q, W_K and W_V to obtain query, key and value representations;
- loads each {input token, key, value} into the MHN during the context window, and then retrieves a softmax-weighted value and a reinstated input item for the query.

Options include `debug_mode` (input projections), `item_in_mhn` (full recruitment), `softmax_beta` and `input_proj_strength`.

#### Training routines
- `train_mhn_tf_model_batchmode` (`mhn_tf.py`): trains any MHN-based transformer. W_Q and W_V are trained by gradient descent, with no backpropagation through time. The approach to W_K is set by:
  - `K_grad_type` ∈ {`'through_MHN'` (backpropagate through the MHN), `'supervised'` (supervised query-key alignment)}, or `K_grad_type='none'` with `freeze_K=True` for a fixed W_K;
  - `WV_train_mode` ∈ {`'via_reinstatement'` (train W_V on the reinstated context item; default), `'via_MHN_output'` (use the MHN's output value to train W_V via a delta rule)}.
- `train_tf_batchmode` (`baseline_tf.py`): trains the baseline minimal transformer.
- `run_case_sequence_model_sweep` (`mhn_tf.py`): runs multiple trials of one model type (`'tf'`, `'mhn_tf_fixed_WK'` or `'mhn_tf'`), collecting accuracy, loss and weight covariance statistics. `main.py` calls this function.

Both training routines support manually computed gradients (`manual_grad_calc=True`), which we validated against PyTorch's automatic gradients.

---

## Citation

If you use or adapt this code, please cite:

```bibtex
@misc{bhandarkar2025neural,
  title         = {Neural Computation Without Slots: Steps Towards Biologically Plausible Memory and Attention in Natural and Artificial Intelligence},
  author        = {Bhandarkar, Shaunak and McClelland, James L.},
  year          = {2025},
  eprint        = {2511.04593},
  archivePrefix = {arXiv},
  primaryClass  = {cs.NE}
}
```

An earlier version of the K-winner MHN appeared as an extended abstract at the 2023 Conference on Cognitive Computational Neuroscience: "Sequential Learning and Retrieval in a Sparse Distributed Memory: The K-winner Modern Hopfield Network."

## Contact

For questions about code usage or reproducing results, please contact:

Shaunak Bhandarkar -- shaunak@princeton.edu

Dr. James L. McClelland -- jlmcc@stanford.edu
