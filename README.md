# Cyran AI
Cyran AI is a self-hosted AI platform.

It contains:

- Cyran API
- Cyran Engine
- Model registry
- Model runtime
- Training pipeline
- File handling
- Web interface
- Coding Playground
- Docker configuration

## Cyran models

Cyran 4.0
Cyran 5.0
Cyran 6.0

These tiers use separate Cyran decoder-only Transformers initialized from
random weights and trained by Cyran's scratch-training code. The text-model
runtime loads only Cyran's own scratch checkpoints.
Each tier has a different Cyran architecture size; this is ownership of the
model implementation and weights, not a claim of frontier-level capability.
The image and video generators remain separate third-party pretrained models.

## Architecture

```text
Browser
    |
    v
Cyran API
    |
    v
Cyran Engine
    |
    +-- Memory
    |
    +-- Context
    |
    +-- Files
    |
    +-- Model Router
    |
    v
Cyran Runtime
    |
    v
Cyran Model
```

## Install

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train all Cyran model tiers

Run the unified training script with existing licensed corpora in
`training/data/`, or supply per-tier corpus paths:

```bash
chmod +x train_all.sh
./train_all.sh
```

The script no longer regenerates or overwrites demo data by default. To
explicitly run the tiny synthetic pipeline demo:

```bash
CYRAN_USE_DEMO_DATA=true ./train_all.sh
```

For larger corpora, set `CYRAN_DATASET_4_0`, `CYRAN_DATASET_5_0`, and
`CYRAN_DATASET_6_0` to JSONL or plain-text files you have permission to use.
The trainer optimizes assistant responses for chat examples, validates on held-
out examples, and keeps the checkpoint with the best validation loss. Existing
checkpoints are unchanged until you train a tier again.

The script trains three Cyran text models separately from random
initialization. It does not download a base language model:

```text
Cyran 4.0
Cyran 5.0
Cyran 6.0
```

Training time depends on your device and configured step count. The current
small example datasets are development data only; models trained on them will
not be reliable general-purpose or coding assistants. Supply substantially
larger, high-quality, legally usable data before expecting meaningful capability.

The scratch checkpoints are stored in:

```text
training/output/novyrix-tier-4.0-scratch
training/output/novyrix-tier-5.0-scratch
training/output/novyrix-tier-6.0-scratch
```

The training script also creates the tier-specific training data and configuration it needs.

The checkpoint folder names above retain their original `novyrix-tier-*` spelling so existing local checkpoints and resumable training runs continue to work. New settings use `CYRAN_*`; existing `NOVYRIX_*` variables remain supported as deprecated fallbacks.


After training, make sure `.env` points each Cyran tier to its corresponding checkpoint:

```env
CYRAN_MODEL_4_0_CHECKPOINT=./training/output/novyrix-tier-4.0-scratch
CYRAN_MODEL_5_0_CHECKPOINT=./training/output/novyrix-tier-5.0-scratch
CYRAN_MODEL_6_0_CHECKPOINT=./training/output/novyrix-tier-6.0-scratch
```

## Start

Start the Cyran API:

```bash
python3 apps/api/server.py
```

Open:

```text
http://localhost:3000
```

## Model tiers

### Cyran 4.0

Low mode: designed to use the smallest/faster Cyran configuration. The engine
caps its reply at 512 generated tokens.

### Cyran 5.0

Medium mode: the balanced Cyran configuration. The engine caps its reply at
1,024 generated tokens.

### Cyran 6.0

High mode: the largest of the three Cyran scratch configurations. The engine
caps its reply at 1,536 generated tokens. It has not yet been benchmarked as a
capable assistant; size alone does not establish quality.

These are resource/configuration tiers, not measured intelligence levels. The
existing legacy checkpoints completed about 5,000, 5,600, and 7,400 training
steps on filtered public/curated data. Their validation loss is not a measure of
answer correctness: they can still produce incoherent text. More useful
capability requires substantially more high-quality data and compute.


### Contribute
When Cyran searches the web, or its text output is unreadable or clearly says it does not know, it tries a web search and saves structured results in the local cache at `data/research_memory.json`. Cyran can use matching cached results for similar questions later.

When Cyran searches, it uses the search results as evidence and writes a concise answer in its own words, with links to the sources. The answer and source snippets are saved in the local cache. The next `train_all.sh` or `training/train_tier.py` run automatically exports eligible cached questions, summarized answers, and citations into tier-specific training JSONL and includes those files in the training corpus. You can also refresh the export without starting training:

```bash
python3 training/export_research_cache.py
```

Only entries with useful snippets from at least two distinct source domains are exported; prompts that appear to contain contact or sensitive personal details are excluded. Time-sensitive lookups remain in the live cache but are not taught to a checkpoint, since those facts can quickly go stale. The cache and generated JSONL stay local and are ignored by Git. Training uses the normal validation and checkpoint selection flow, so adding an example does not guarantee the model will retain every fact. Restart the API after a successful training run so it loads the updated checkpoint.

Have an idea for a behavior change or another improvement? I’d be happy to create a branch for your contribution and credit you.

Thank you for supporting Cyran and helping me build it!
