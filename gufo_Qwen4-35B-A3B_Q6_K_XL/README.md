# gufo_Qwen4-35B-A3B_Q6_K_XL

Qwen4-35B-A3B UD-Q6_K_XL on the official
`ghcr.io/gufo-org/toolboxes/gufo-runtime` image. One project, four profiles:

| Profile | What it does |
| --- | --- |
| `download` | One-shot fetch of the quant + sidecars + BF16 engram table, then exits. Builds nothing: reuses the `hf-model-downloader:local` image already built at the repository root. |
| `download-dflash2` | One-shot fetch of the 240 MB DFlash2 drafter from `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` into `MODELS_DIR/DFlash2/`, then exits. |
| `serve` | OpenAI-compatible API on `${API_PORT:-18080}` as `qwen4-35b-a3b-q6`, speculating with the **DFlash2 drafter** - upstream's recommended mode since Gufo v0.41.0. |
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
files are byte-identical, so a re-download only refetches the ~30.4 GB
shard 1. Against `400b9113` HEAD adds only `MTP/` files this project does
not fetch; unsloth's new `MTP/dflash-*.gguf` drafter copy is not
byte-identical to gufo-org's, which `download-dflash2` pins.

> **Engine support.** This is the one Qwen4 quant that **no release before
> 0.42.0 covers**, so 0.42.0 is the floor: gufo #1822 (`3224d00`,
> 2026-12-09) is what lets the routed experts' gate/up pair GEMM take Q6_K,
> and that commit reached a release only in v0.42.0. On 0.41.0 and below the
> model loads for ~13 s and then dies - see
> [Why this project needed 0.42.0](#why-this-project-needed-0420).
> `example.env` pins `GUFO_RUNTIME_VERSION=0.44.0` (2026-12-20) above
> that floor.
> The rest of the floor is the usual one: v0.41.0 (2026-12-08) is the first
> release that runs the DFlash2 drafter on Qwen4 (`serve` needs it), v0.40.0
> (2026-12-04) the first that contains `qwen4exp` at all - the older 0.39.0
> refuses the checkpoint with an unknown-architecture error - and still runs
> `serve-mtp`. 0.41.0 also fixes the qwen4exp rotary embeddings from
> position 131,072 and an overwrite that broke MTP decoding near
> 125,000-token prompts, both relevant at this model's 1M context,
> 0.42.0 adds the Qwen4 prefill/decode speed-up (#1829 with #1928 and
> #1937) on top, and 0.43.0 continues with the batched-decode series
> (#2018 with #2035): +7.6-10.4% median decode at 1-8 users measured on
> the model's Q4 tree with prefill unchanged, with #2018 running the
> one-input Q6_K head at its DRAM roof and #2088 speeding up deep-context
> MTP and DFlash2 decoding. 0.44.0 adds #2250: Qwen4 prefill at very long
> context +13% at 512K tokens and +32% at 1M - the native window this
> profile serves - plus #2227 and #2237 (register-staged WMMA, reduction
> order across ROCm SDKs). The lock file is byte-identical from 0.41.0
> through 0.44.0, so nothing here re-pins.

Q6 vs Q4 (Unsloth quant sweep): KLD vs BF16 0.0247 vs 0.0375, accuracy
94.9% vs 95.0% - within noise of each other and of BF16, at equal decode
speed on other hardware. Q6 buys precision margin, not benchmark wins; this
project exists so you can measure that here.

## Why this project needed 0.42.0

`UD-Q6_K_XL` keeps the routed experts' gate and up weights in Q6_K. Until
gufo #1822 (`3224d00`, 2026-12-09) the ROCm decode kernel that serves that
pair - `qwen4exp_mmq_moe_vec`, reached from `Executor::GatedExperts` -
accepted only Q4_K, Q5_K and Q8_0; Q6_K was allowed for the non-gated down
projection alone. So every load of this quant on 0.41.0 aborted in the
expert warm-up:

```text
qwen4exp_mmq_moe_vec: unsupported weight type 14
Error loading model '/models/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf':
  Failed to load Qwen4-35B-A3B model: expert vector pair GEMM failed
```

14 is `GGML_TYPE_Q6_K` in the enum the engine pins,
`src/families/qwen/qwen4exp_mmq/qwen4exp_ggml_stubs.h` (that fork's
numbering predates llama.cpp's BF16-at-2 shuffle, so BF16 is 30 there and
Q6_K stays 14). Two things about that message mislead:

- The `[loader]` line next to it reports `host_available_mib` and
  `gpu_device_free_mib`, which reads like an allocation failure. It is
  not one: on the 128 GB host those stay near 122 GB / 121 GB free and RSS
  is ~280 MiB at the abort. `--context`, `--sessions` and GTT sizing
  cannot change the outcome.
- The shards are fine. `gguf` dumps of the file match the repository's,
  and the same tree loads as soon as the kernels know Q6_K.

**v0.42.0 (2026-12-12) contains the fix** - its CHANGELOG lists #1822 - so
0.42.0 became this project's floor in place of the edge build (the pin has
since moved to 0.44.0). Two footnotes for anyone comparing builds:

- **`3224d00` is not alone in the release.** `v0.42.0` is 85 commits past
  the fix, so a bisect that blames 0.42.0 for something should not stop at
  #1822; and 0.41.0 was 27 commits *behind* it, which is why the same
  failure text on 0.41.0 is not a regression but the missing kernel.
  `docker inspect --format '{{index .Config.Labels
  "org.gufo.engine.revision"}}' <image>` reads `6162ae2b...` for the pinned
  0.44.0 tag (`b4ffa663...` for 0.43.0, `4c07096a...` for 0.42.0), not the
  fix itself.
- **The *file* pins never moved.**
  `src/models/qwen4_35b_a3b/models.lock.json` is byte-identical between
  v0.41.0 and v0.44.0, so `download-dflash2`'s drafter (`66d7eb47`) and
  `mmproj-BF16.gguf` are exactly what the engine installs itself on all
  three.

The history, since the digest still appears in old `.env` copies: until
0.42.0 existed this project pinned `edge@sha256:5e4020828223e5e9a8dd381f62af54cd8b08ad5240e7e4c39da65383f649eab9`
(image built 2026-12-10, engine revision `e0f463467ee85abf34874e9a90faa6978a6cbaa3`
- v0.41.0 plus 40 unreleased commits), because `edge` is rebuilt from gufo's
default branch and only the digest froze a build that had the kernel. Moving
from that pin is just

```bash
docker compose pull serve && docker compose --profile serve up -d
```

Whatever the tag, a load that fails on a build without the fix leaves the
service in `exited` after three tries rather than restarting forever:
`serve` and `serve-mtp` carry `restart: on-failure:3` instead of the
anchor's `unless-stopped`, because a rejected quant otherwise re-reads the
~30 GB shard through mmap every ~13 s indefinitely.

## Serve parameters

Identical to [`gufo_Qwen4-35B-A3B_Q4_K_XL`](../gufo_Qwen4-35B-A3B_Q4_K_XL/README.md#serve-parameters)
except for the quant path and the served name:

| Flag | Value | Why |
| --- | --- | --- |
| `--context` | `1048576` | Native 1M context. 3 of every 4 layers are Gated DeltaNet with constant recurrent state, and the sparse-attention indexer reads a budget of 512 blocks / 2,048 tokens per query, so the cache at full length stays affordable on 128 GB. If the state pool for three sessions fails to fit, halve this before cutting sessions. |
| `--max-tokens` | `393216` | Qwen's recommended output budget within the 1M window: 262,144 reasoning + 131,072 final response. |
| `--reasoning-budget` | `262144` | Server default forced reasoning cutoff (Gufo `docs/server.md`); per-request `reasoning_budget_tokens` overrides. |
| `--think on` + `--reasoning-effort high` | | Hybrid thinking model, default effort `high`. Requests may send `reasoning_effort` `xhigh`/`high`/`low`/`off`; keep it constant across a conversation (it is part of the prompt). |
| `--temperature 1.0 --top-p 0.95 --top-k 20` | | Model-card thinking-mode sampling; `min_p 0.0`, `presence_penalty 0.0`, `repetition_penalty 1.0` are engine defaults. Non-thinking mode (`temperature 0.7`, `top_p 0.8`, `presence_penalty 1.5`, `enable_thinking: false`) is a per-request setting. `preserve_thinking` is on by default. |
| `--speculative dflash2 --dflash-model DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | | Gufo's recommended mode since v0.41.0: the 240 MB drafter from [`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) (`66d7eb47`, the revision the engine's lock pins; BF16 also exists). Gufo measured it on the Q4 (+8-10% aggregate over the built-in MTP head) and Q8 (+14-31%) quants on Strix Halo (2026-12-07); Q6 itself is unmeasured but decodes at Q4-like speed. Answers are the ones the model gives alone. DFlash2 always drafts the full block, so there is no `--draft-tokens`. |
| `serve-mtp`: `--speculative mtp --draft-tokens 2` | | The MTP head embedded in the quant's weights (`blk.40`), so no `--mtp-model` and the separate Q8_0 head is not downloaded. It beats DFlash2 on summaries of 30K-token+ documents by 5-18% and on four users at 32K by ~3%. Unsloth depth guidance: 1.2-1.35x decode at depths 1-2, depths 3-4 **slower than 2** (acceptance ~0.89/0.68/0.5). |

## Model directory

`MODELS_DIR` is this project's own tree, named after the quant it serves
(`gufo_Qwen4-35B-A3B_Q4_K_XL` keeps a separate `...-q4-k-xl`):

```text
qwen4-35b-a3b-q6-k-xl/
├── UD-Q6_K_XL/          # 2 shards, 52.2 GB: 30.4 GB weights + 21.8 GB Q8_0 engram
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
the `engram/` files. UD-Q6_K_XL already ships the Q8_0 table, so a Q8_0
swap file would be a byte-identical 21.8 GB download; the only upgrade for
this quant is the **lossless BF16** table, and it costs ~19 GB more
resident memory than the shipped Q8_0.

The `download` profile applies it automatically after a successful fetch:

```bash
cp engram/Qwen4-35B-A3B-engram-BF16.gguf_file \
   UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf.tmp
python engram/set_split.py \
   UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf.tmp 2 2
mv UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf.tmp \
   UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
```

Stamping the copy, not the original, keeps the `engram/` table
byte-identical to HF's, so a later download run's hash check passes and
the table is not refetched. The shipped shard is kept next to it as
`...00002-of-00002.gguf.original`, so re-running the profile re-heals the
swap even after hf notices the mismatched shard and re-downloads the
original. `ENGRAM_SWAP=off` in `.env` skips all of this (the shipped Q8_0
is the sensible default if the BF16 table does not fit alongside three
1M-context sessions); to revert for good, set that first and then move the
`.original` back over the shard. Drop the `engram/` patterns from
`HF_INCLUDE` to also skip the 41 GB download. The engine treats the table
as an ordinary weight (llama.cpp would stream it from CPU/SSD with
`-ot per_layer_token_embd`; Gufo's engine manages that itself on Strix
Halo).

## Run

```bash
cd gufo_Qwen4-35B-A3B_Q6_K_XL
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
Model id for requests: `qwen4-35b-a3b-q6`. Release the model memory
(`docker compose --profile serve down`) before starting another project;
they share the API port and the accelerator.
