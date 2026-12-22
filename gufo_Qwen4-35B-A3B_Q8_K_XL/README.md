# gufo_Qwen4-35B-A3B_Q8_K_XL

Qwen4-35B-A3B UD-Q8_K_XL on the official
`ghcr.io/gufo-org/toolboxes/gufo-runtime` image. One project, four profiles:

| Profile | What it does |
| --- | --- |
| `download` | One-shot fetch of the quant + sidecars + BF16 engram table, then exits. Builds nothing: reuses the `hf-model-downloader:local` image already built at the repository root. |
| `download-dflash2` | One-shot fetch of the 240 MB DFlash2 drafter from `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` into `MODELS_DIR/DFlash2/`, then exits. |
| `serve` | OpenAI-compatible API on `${API_PORT:-18080}` as `qwen4-35b-a3b-q8`, speculating with the **DFlash2 drafter** - upstream's recommended mode since Gufo v0.41.0 and the one Gufo measured fastest on this quant. |
| `serve-mtp` | The same API drafting with the MTP head built into the quant's weights - BF16 end to end here, the most precise of the three Qwen4 projects. |

The model (`qwen4exp`): 35B total / 3B active, plus a 20.5B per-layer
n-gram embedding (engram) and a 2B MTP module; native 1,048,576-token
context; text, images, video. Source
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (HEAD as checked
2026-12-10) - the pin the Q4 and Q6 projects use. Against the previous pin
`3ef64303` it carries Qwen's December 7 MTP update (`400b9113`, what gufo
`models.lock.json` pins in gufo 0.41.0 through 0.44.0): shard 1 changed -
the built-in MTP
head, now 8-21% faster at 1-8 users and 21-41% at depth - while shard 2
and the engram files are byte-identical, so a re-download only refetches
the ~40.5 GB shard 1. The `UD-Q8_K_XL` shard sha256s at this revision are
exactly the ones that lock pins for `qwen4-35b-a3b-q8` (checked
2026-12-11).

UD-Q8_K_XL is the highest-fidelity quant Unsloth ships for this model,
and the reference the rest of their sweep is measured against: mean KLD
vs BF16 0.0171 (Q4: 0.0375, Q6: 0.0247 - less than half of Q4's), top-1
agreement 95.49% (Q4: 93.20%), accuracy 94.8% against BF16's 95.3%. The
benchmark accuracy is flat across the top quants (Q4 scores 95.0%), so Q8
buys distributional fidelity, not benchmark wins; Unsloth uses it as the
reference for their tool-calling (BFCL v3) and vision tables, and it
scores 1.000 at all three long-context lengths (32K/64K/128K). The price
is speed: Gufo measures ~34 tokens/s AR and ~2,700-2,800 tok/s prefill on
Strix Halo against Q4's ~60 and ~3,300-3,600, and the model page puts it
at about half Q4's generation speed. This project exists so you can
measure what that buys in quality here.

> **Engine support.** `example.env` pins `GUFO_RUNTIME_VERSION=0.44.0`
> (2026-12-20). The floor for **both** serve profiles is 0.41.0
> (2026-12-08): it is the first release that loads this quant at all - Gufo
> added it as `qwen4-35b-a3b-q8` (#1679, merged 2026-12-06) and its lock
> file ships it - because the MTP block (`blk.40`), routed experts
> included, is BF16 here and 0.40.0's loader rejects BF16 expert tensors
> (#1693, filed against 0.40.0). 0.41.0 is also the first release that runs
> the DFlash2 drafter on Qwen4 (`serve` needs it), and v0.40.0 the first
> that contains `qwen4exp` at all (0.39.0 refuses the checkpoint with an
> unknown-architecture error). Unlike
> [`gufo_Qwen4-35B-A3B_Q6_K_XL`](../gufo_Qwen4-35B-A3B_Q6_K_XL/README.md)
> this project never needed an edge build: the routed experts are Q8_0,
> which every release's gate/up pair GEMM accepts - #1822 only concerns
> Q6_K tensors.
>
> 0.42.0 is the release this quant was measured on. Its notes call out
> Qwen4-35B-A3B **Q8KXL decode throughput, about +18% with or without the
> DFlash2 drafter** (#1829, with #1928 and #1937 behind it - the numbers
> above, measured 2026-12-07 on 0.41.0, are the ones Gufo has published
> per mode), plus two fixes on this build's unusual tensors: #1911 lets
> DFlash2 draft over a format-state head and a BF16 token embedding, and
> #1863 keeps short prefill passes on the BF16 residual and paired expert
> routes. 0.43.0 follows with **#2035, faster Q8 prompt processing and
> multi-session decoding**, plus #2088 (deep-context MTP and DFlash2
> decoding) and #2002 (BF16 projections read from a lossless 12.25-bit
> copy - on this quant the MTP block itself is BF16 end to end). 0.44.0
> adds **#2250, deep prompt-row selection**: Qwen4 prefill at very long
> context +13% at 512K tokens and +32% at 1M per the release notes, and
> this quant's long-context AR rows were re-measured on that exact build
> (December 20, #2253). 0.41.0's rotary fix at position 131,072 and its
> MTP overwrite fix near 125,000-token prompts stay in force, and the
> model lock file is byte-identical from v0.41.0 through v0.44.0, so
> nothing here is re-pinned.

## DFlash2 vs the built-in MTP head on this quant

Gufo's Q8 runs (Strix Halo, 2026-12-07; `BENCHMARKS.md` in the gufo
repository), 21 prompts of 384 tokens, greedy, aggregate tokens/s over
wall time; both modes give the model's own answers:

| Users | Built-in MTP | DFlash2 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 59.0 | 77.0 | +31% |
| 2 | 79.7 | 91.8 | +15% |
| 4 | 89.5 | 101.8 | +14% |
| 8 | 99.4 | 114.1 | +15% |

| Prompt tokens | Question | MTP | DFlash2 | Gain |
| ---: | --- | ---: | ---: | ---: |
| 7,957 | code | 60.9 | 90.8 | +49% |
| 7,952 | summary | 58.4 | 68.5 | +17% |
| 30,133 | code | 59.6 | 88.0 | +48% |
| 30,128 | summary | 60.4 | 70.4 | +17% |
| 56,033 | code | 62.8 | 89.7 | +43% |
| 56,028 | summary | 58.0 | 61.1 | +5% |

Four users at 30K tokens: 84.3 against 88.9 aggregate (+5%). DFlash2
leads **every category Gufo measured on Q8** - the Q4 exception (built-in
MTP 5-18% ahead on 30K-token+ document summaries) does not appear in
these runs - so `serve` is the default and `serve-mtp` the comparison:
draft acceptance is workload-dependent, and the BF16 head here is the one
most likely to hold up on unusual text.

## Serve parameters

Identical flags to [`gufo_Qwen4-35B-A3B_Q4_K_XL`](../gufo_Qwen4-35B-A3B_Q4_K_XL/README.md#serve-parameters)
for the same reasons, with the Q8-specific notes in the rows below:

| Flag | Value | Why |
| --- | --- | --- |
| `--context` | `1048576` | Native 1M context. 3 of every 4 layers are Gated DeltaNet with constant recurrent state, and the sparse-attention indexer reads a budget of 512 blocks / 2,048 tokens per query, so the cache at full length stays affordable - but the weights are the heaviest of the three Qwen4 trees (~58 GiB resident without the engram swap, ~76 GiB with it). If the state pool for three sessions fails to fit, halve this before cutting sessions, and see the ENGRAM_SWAP note below. |
| `--max-tokens` | `393216` | Qwen's recommended output budget within the 1M window: 262,144 reasoning + 131,072 final response. |
| `--reasoning-budget` | `262144` | Server default forced reasoning cutoff (Gufo `docs/server.md`); per-request `reasoning_budget_tokens` overrides. |
| `--think on` + `--reasoning-effort high` | | Hybrid thinking model, default effort `high`. Requests may send `reasoning_effort` `xhigh`/`high`/`low`/`off`; keep it constant across a conversation (it is part of the prompt). |
| `--temperature 1.0 --top-p 0.95 --top-k 20` | | Model-card thinking-mode sampling; `min_p 0.0`, `presence_penalty 0.0`, `repetition_penalty 1.0` are engine defaults. Non-thinking mode (`temperature 0.7`, `top_p 0.8`, `presence_penalty 1.5`, `enable_thinking: false`) is a per-request setting. `preserve_thinking` is on by default. |
| `--speculative dflash2 --dflash-model DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | | Gufo's recommended mode since v0.41.0: the 240 MB drafter from [`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) (`66d7eb47`, the revision the engine's lock pins; the `qwen4-35b-a3b-q8` lock entry uses this Q4_K_M file for the Q8 target; BF16 also exists). On Q8 it beats the built-in MTP head in every category Gufo measured (table above). DFlash2 always drafts the full block, so there is no `--draft-tokens`. |
| `serve-mtp`: `--speculative mtp --draft-tokens 2` | | The MTP head embedded in the quant's weights (`blk.40`, BF16 in this quant - 1.72 GB, the most precise of the three Qwen4 heads), so no `--mtp-model` and no separate head file. Gufo's Q8 runs put DFlash2 ahead everywhere measured; keep this profile to compare acceptance on your own workloads. Unsloth depth guidance: 1.2-1.35x decode at depths 1-2, depths 3-4 **slower than 2** (acceptance ~0.89/0.68/0.5). |

## Model directory

`MODELS_DIR` is this project's own tree, named after the quant it serves
(the Q4 and Q6 projects keep separate `...-q4-k-xl` / `...-q6-k-xl`
trees):

```text
qwen4-35b-a3b-q8-k-xl/
├── UD-Q8_K_XL/          # 2 shards, 62.3 GB: 40.5 GB weights + 21.8 GB Q8_0 engram
│   └── ...
├── engram/
│   ├── Qwen4-35B-A3B-engram-BF16.gguf_file   # 41.0 GB lossless table upgrade
│   └── set_split.py
├── DFlash2/
│   └── Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf     # 0.24 GB drafter
└── mmproj-BF16.gguf     # 0.9 GB
```

### The engram files

Every quant's second shard holds only the 20.5B-value per-layer n-gram
embedding table (`per_layer_token_embd.weight`), so serving works without
the `engram/` files. UD-Q8_K_XL already ships the Q8_0 table - byte for
byte the `engram/` Q8_0 file except the split-numbering header - so a
Q8_0 swap would be a byte-identical 21.8 GB download; the only upgrade
for this quant is the **lossless BF16** table (relative RMSE against
BF16: 0.0053 for the shipped Q8_0, 0 for the swap), and it costs ~19 GB
more resident memory.

The `download` profile applies it automatically after a successful fetch:

```bash
cp engram/Qwen4-35B-A3B-engram-BF16.gguf_file \
   UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf.tmp
python engram/set_split.py \
   UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf.tmp 2 2
mv UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf.tmp \
   UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf
```

Stamping the copy, not the original, keeps the `engram/` table
byte-identical to HF's, so a later download run's hash check passes and
the table is not refetched. The shipped shard is kept next to it as
`...00002-of-00002.gguf.original`, so re-running the profile re-heals the
swap even after hf notices the mismatched shard and re-downloads the
original. `ENGRAM_SWAP=off` in `.env` skips all of this; to revert for
good, set that first and then move the `.original` back over the shard.
Drop the `engram/` patterns from `HF_INCLUDE` to also skip the 41 GB
download.

**Memory is the Q8 tax.** With the swap the tree holds ~76 GiB of
resident weights (37.7 GiB shard 1 + 38.1 GiB table) plus the 0.9 GiB
sidecar, the 0.24 GB drafter and the session state - the tightest of the
three Qwen4 trees on the 128 GB host. Without it, ~58 GiB. If three
1M-context sessions do not fit, the engram delta is the cheapest ~19 GB
to give back: `ENGRAM_SWAP=off` keeps the shipped Q8_0 table (Unsloth's
own pairing for this quant) before you halve `--context`. The engine
treats the table as an ordinary weight (llama.cpp would stream it from
CPU/SSD with `-ot per_layer_token_embd`; Gufo's engine manages that
itself on Strix Halo).

## Run

```bash
cd gufo_Qwen4-35B-A3B_Q8_K_XL
cp example.env .env          # paths, IDs, GUFO_RUNTIME_VERSION
mkdir -p "$MODELS_DIR"

# One time, from the repository root, if the fetcher image is missing:
#   docker compose --profile download-gufo build download-gufo

# run (not up) gives the downloader a TTY, so the progress bars render
docker compose --profile download run --rm download   # resumable, swaps the engram after
docker compose --profile download-dflash2 run --rm download-dflash2   # the drafter
docker compose --profile serve up -d              # or: --profile serve-mtp up -d
curl --fail http://127.0.0.1:18080/ready
```

`['text', 'image']` from `/v1/models` confirms the vision sidecar loaded.
Model id for requests: `qwen4-35b-a3b-q8`. Release the model memory
(`docker compose --profile serve down`) before starting another project;
they share the API port and the accelerator.