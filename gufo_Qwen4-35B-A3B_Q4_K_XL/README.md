# gufo_Qwen4-35B-A3B_Q4_K_XL

Qwen4-35B-A3B UD-Q4_K_XL on the official
`ghcr.io/gufo-org/toolboxes/gufo-runtime` image. One project, four profiles:

| Profile | What it does |
| --- | --- |
| `download` | One-shot fetch of the quant + sidecars + engram table, then exits. Builds nothing: reuses the `hf-model-downloader:local` image already built at the repository root. |
| `download-dflash2` | One-shot fetch of the 240 MB DFlash2 drafter from `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` into `MODELS_DIR/DFlash2/`, then exits. |
| `serve` | OpenAI-compatible API on `${API_PORT:-18080}` as `qwen4-35b-a3b-q4`, speculating with the **DFlash2 drafter** - upstream's recommended mode since Gufo v0.41.0. |
| `serve-mtp` | The same API drafting with the MTP head built into the quant's weights; it still leads when summarizing very long documents. |

The model (`qwen4exp`): 35B total / 3B active, plus a 20.5B per-layer
n-gram embedding (engram) and a 2B MTP module; native 1,048,576-token
context; text, images, video. Source
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (HEAD as checked
2026-12-10). Against the previous pin `3ef64303` this carries Qwen's
December 7 MTP update (`400b9113`, what `models.lock.json` pins in gufo
0.41.0 through 0.44.0): shard 1 of each quant changed - the built-in MTP head, now 8-21%
faster at 1-8 users and 21-41% at depth - while shard 2 and the engram
files are byte-identical, so a re-download only refetches the ~24.7 GB
shard 1. Against `400b9113` HEAD adds only `MTP/` files this project does
not fetch; unsloth's new `MTP/dflash-*.gguf` drafter copy is not
byte-identical to gufo-org's, which `download-dflash2` pins.

> **Engine support.** `example.env` pins `GUFO_RUNTIME_VERSION=0.44.0`
> (2026-12-20). The floors are lower: v0.41.0 (2026-12-08) is the first
> release that runs the DFlash2 drafter on Qwen4 (`serve` needs it), and
> v0.40.0 (2026-12-04) the first that contains `qwen4exp` at all - the
> older 0.39.0 refuses the checkpoint with an unknown-architecture error -
> so it still runs `serve-mtp`. 0.41.0 also fixes the qwen4exp rotary
> embeddings from position 131,072 and an overwrite that broke MTP decoding
> near 125,000-token prompts, both relevant at this model's 1M context.
> 0.42.0 is where the engine's Qwen4 speed-up lands (#1829, prefill and
> decode without moving outputs, with #1928 and #1937 behind it). 0.43.0
> continues it with the batched-decode series (#2018 with #2035): on this
> quant with the built-in MTP head at eight sessions, upstream measured
> median decode +7.6% at one user, +7.8% at four and +10.4% at eight, with
> prefill unchanged and identical output (December 13, 2026); #2088 speeds
> up deep-context MTP and DFlash2 decoding and #2002 reads BF16 projections
> from a lossless 12.25-bit copy. 0.44.0 follows with #2250 (deep
> prompt-row selection without the score matrix): its notes put Qwen4
> prefill at very long context **+13% at 512K tokens and +32% at 1M** -
> directly the shape this profile serves - plus #2227 (dense WMMA
> activation staging in registers), #2229 (lockstepped batched greedy
> DFlash2) and #2237 (reduction order preserved across ROCm SDKs). The
> release's other headline, sampled decoding 22-30% faster, holds only
> with top-k disabled, so it is not this server's path (top_k 20 per the
> model card). The model lock file is byte-identical from v0.41.0 through
> v0.44.0, so the weights, drafter and sidecar pins here are unchanged.

## Serve parameters

Derived from the Qwen model card, the Unsloth "How to Run Qwen4" guide, and
Gufo's server documentation:

| Flag | Value | Why |
| --- | --- | --- |
| `--context` | `1048576` | Native 1M context. 3 of every 4 layers are Gated DeltaNet with constant recurrent state, and the sparse-attention indexer reads a budget of 512 blocks / 2,048 tokens per query, so the cache at full length stays affordable on 128 GB. If the state pool for three sessions fails to fit, halve this before cutting sessions. |
| `--max-tokens` | `393216` | Qwen's recommended output budget within the 1M window: 262,144 reasoning + 131,072 final response. |
| `--reasoning-budget` | `262144` | Server default forced reasoning cutoff (Gufo `docs/server.md`); per-request `reasoning_budget_tokens` overrides. |
| `--think on` + `--reasoning-effort high` | | Hybrid thinking model, default effort `high`. Requests may send `reasoning_effort` `xhigh`/`high`/`low`/`off`; keep it constant across a conversation (it is part of the prompt). |
| `--temperature 1.0 --top-p 0.95 --top-k 20` | | Model-card thinking-mode sampling; `min_p 0.0`, `presence_penalty 0.0`, `repetition_penalty 1.0` are engine defaults. Non-thinking mode (`temperature 0.7`, `top_p 0.8`, `presence_penalty 1.5`, `enable_thinking: false`) is a per-request setting. `preserve_thinking` is on by default. |
| `--speculative dflash2 --dflash-model DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | | Gufo's recommended mode since v0.41.0: the 240 MB drafter from [`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) (`66d7eb47`, the revision the engine's lock pins; BF16 also exists). Gufo's Qwen4 page, Q4 on Strix Halo (2026-12-07): 135 vs 125 aggregate tokens/s at one user, 242 vs 220 at eight (+8-10% over the built-in MTP head); keeps leading code questions at 30-56K prompts by 2-7%; answers are the ones the model gives alone. DFlash2 always drafts the full block, so there is no `--draft-tokens`. |
| `serve-mtp`: `--speculative mtp --draft-tokens 2` | | The MTP head embedded in the quant's weights (`blk.40`), so no `--mtp-model` and the separate Q8_0 head is not downloaded. It beats DFlash2 on summaries of 30K-token+ documents by 5-18% and on four users at 32K by ~3%. Unsloth depth guidance: 1.2-1.35x decode at depths 1-2, depths 3-4 **slower than 2** (acceptance ~0.89/0.68/0.5). |

## Model directory

`MODELS_DIR` is this project's own tree, named after the quant it serves
(`gufo_Qwen4-35B-A3B_Q6_K_XL` keeps a separate `...-q6-k-xl`):

```text
qwen4-35b-a3b-q4-k-xl/
├── UD-Q4_K_XL/          # 2 shards, 36.2 GB: 24.7 GB weights + 11.5 GB IQ4_NL engram
│   └── ...
├── engram/
│   ├── Qwen4-35B-A3B-engram-Q8_0.gguf_file   # 21.8 GB table upgrade
│   └── set_split.py
├── DFlash2/
│   └── Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf     # 0.24 GB drafter
└── mmproj-BF16.gguf     # 0.9 GB
```

### The engram files

Every quant's second shard holds only the 20.5B-value per-layer n-gram
embedding table (`per_layer_token_embd.weight`), so serving works without
the `engram/` files. The downloaded Q8_0 table is Unsloth's upgrade
pairing for UD-Q4_K_XL (KLD vs BF16 0.0325 vs 0.0334 for the shipped
IQ4_NL); it adds ~10 GB of resident memory.

The `download` profile applies it automatically after a successful fetch:

```bash
cp engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
   UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf.tmp
python engram/set_split.py \
   UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf.tmp 2 2
mv UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf.tmp \
   UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
```

Stamping the copy, not the original, keeps the `engram/` table
byte-identical to HF's, so a later download run's hash check passes and
the table is not refetched. The shipped shard is kept next to it as
`...00002-of-00002.gguf.original`, so re-running the profile re-heals the
swap even after hf notices the mismatched shard and re-downloads the
original. `ENGRAM_SWAP=off` in `.env` skips all of this; to revert for
good, set that first and then move the `.original` back over the shard.
The engine treats the table as an ordinary weight (llama.cpp would stream
it from CPU/SSD with `-ot per_layer_token_embd`; Gufo's engine manages
that itself on Strix Halo).

## Run

```bash
cd gufo_Qwen4-35B-A3B_Q4_K_XL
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
Model id for requests: `qwen4-35b-a3b-q4`. Release the model memory
(`docker compose --profile serve down`) before starting another project;
they share the API port and the accelerator.
