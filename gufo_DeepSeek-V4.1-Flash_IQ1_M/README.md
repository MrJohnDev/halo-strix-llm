# gufo_DeepSeek-V4.1-Flash_IQ1_M

DeepSeek V4.1 Flash 1214 UD-IQ1_M on the official
`ghcr.io/gufo-org/toolboxes/gufo-runtime` image. One project, three
profiles:

| Profile | What it does |
| --- | --- |
| `download` | One-shot fetch of the five shards and the vision sidecar (~251 GB: the 250.4 GB tree plus the 0.97 GB sidecar), then exits. Builds nothing: reuses the `hf-model-downloader:local` image already built at the repository root. |
| `download-dspark` | One-shot fetch of the 4.9 GB DSpark drafter from `Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF` into `MODELS_DIR/DSpark/`, then exits. |
| `serve` | OpenAI-compatible API on `${API_PORT:-18080}` as `deepseek-v4.1-flash-iq1-m`, streaming the routed experts through a 92 GiB cache (upstream's Strix Halo pair `--stream-experts --expert-cache-bytes`) and speculating with the **DSpark drafter** - the only speculative mode this model has. |

## The model and its quant

The model (`deepseek41`, `general.size_label` 748B-A16B): 40 layers, 384
routed experts per layer with the top 6 plus one shared expert, an Engram
n-gram table read in layers 1 and 14, native 1,048,576-token context (YaRN
16x over a 65,536 base); text and images. Source
[`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
revision `d84dcdef7b153330554f89c54070152486b12b8f` - the December 14
weights release the engine's `src/models/deepseek41flash/models.lock.json`
has pinned as `deepseek41` since v0.43.0 and still pins in v0.44.0. That
lock entry ships `UD-IQ2_XXS/*` (the
[`gufo_DeepSeek-V4.1-Flash_IQ2_XXS`](../gufo_DeepSeek-V4.1-Flash_IQ2_XXS/README.md)
project); this project serves the same checkpoint's smaller **`UD-IQ1_M`**
quant (five shards, 250.4 GB) by explicit shard path. MIT, like the
drafter.

UD-IQ1_M is Unsloth's 250.4 GB step between `UD-IQ1_S` (233.0 GB) and
`UD-IQ2_XXS` (300.5 GB). The GGUF headers report the dynamic mix of routed
formats it actually uses: IQ1_S in layers 0-4 (all three projections) and
for gate/up in layers 5-19, IQ2_XXS for gate/up in layers 20-37 and for
down in layers 5-19, IQ2_S for down in layers 20-29, and IQ2_XS for down
in layers 30-37 and all three projections in layers 38-39; there are no
type-29 IQ1_M blocks despite the quant's name. The 40 layers' routed
weights total 123.1 GiB in 15,360 experts of 6.6-9.8 MiB; the dense
weights are 7.07 GiB, and the fifth shard is the 110.6 GB IQ4_NL Engram
table.

On Unsloth's 1214 KLD table (checked 2026-12-24), UD-IQ1_M scores 91.03%
top-1 agreement and 0.1033 average KLD (code 0.0689, long context 0.1522)
against UD-IQ2_XXS's 92.93% and 0.0635 (code 0.0445, long context 0.0839);
on their v3.1 six-benchmark sweep it averages 85.55 against 86.63 (AIME25
95.00 vs 96.88, HMMT Feb26 62.88 vs 67.61, Aider pass@1 42.13 vs 44.38).
In exchange it is ~50.1 GB smaller: 139.8 GB of backbone instead of
165.3 GB, and the IQ4_NL Engram (110.6 GB) instead of Q5_K (135.2 GB).
Unsloth sizes it for ~64 GB of RAM+VRAM with the Engram on SSD against
~92 GB for UD-IQ2_XXS. On this 128 GB host both quants still stream; at
the same 92 GiB expert cache IQ1_M holds about 75% of its 123.1 GiB
routed experts instead of 63% of the sibling's 146.1 GiB, and a decode
token's routed reads drop from about 2.5 GB to about 2.1 GB.
Upstream's published Strix Halo performance grid (prefill, AR, DSpark) is
measured on UD-IQ2_XXS, not on this quant; treat it as the shape and
measure here.

> **Engine support.** `example.env` pins `GUFO_RUNTIME_VERSION=0.44.0`
> (2026-12-20). The floor is **v0.41.0** (2026-12-08): `deepseek41flash`
> arrived there (#1640, merged 2026-12-06), in the same release that retired
> the older DeepSeek V4 support (#1715), so 0.40.0 and earlier do not know
> this architecture at all; that first release's expert kernels already
> cover the IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S formats this tree carries.
> 0.42.0 was a refresh rather than a requirement - concurrent hipBLASLt
> matmul dispatch aborts (#1899, #1865) and the memory-accounting fixes
> (#1363, #1894), the parts of the engine a server whose weights stream
> from an SSD leans on hardest. 0.43.0 is about speed for exactly such a
> server: upstream puts **streamed-experts decode about 20% ahead of 0.42.0**
> (the December kernel series #1984-#1992 and #2033, the Q2_K_XL/IQ2_XXS
> work of #2116, and #2126's bit-identical router, prefill attention and
> indexer kernels), and 0.44.0 adds two more bit-identical decode-kernel
> wins (#2137 chains the attention-output and shared-expert launches,
> #2138 permutes LDS activation chunks), expert-cache recency from routes
> ranked just past the top 6 (#2230), tokenizer.json-style pre-tokenization
> on the 1214 weights (#2228), and #2165 - host-memory caches stop being
> bounded by free GTT on a small GPU heap, which is this container's
> 512 MiB UMA carve-out.
> 0.43.0 also moved the engine's `deepseek41` lock to the 1214 weights
> release; the lock's own file list stays `UD-IQ2_XXS`, so this project does
> not rely on a lock entry.

## Why the weights stream

This is the lighter sibling of the repository's `UD-IQ2_XXS` DeepSeek
project and is still **not** sized to fit: the tree is 250.4 GB (139.8 GB
backbone plus the 110.6 GB IQ4_NL Engram) and the host has 128 GB. Gufo's
answer is its expert store.

| Part | Size | Where |
| --- | ---: | --- |
| Dense weights - attention, shared experts, head, router, mix | 7.07 GiB | Device heap, resident |
| Routed experts, 15,360 of 6.6-9.8 MiB | 123.1 GiB | SSD, cached in free memory |
| Engram table (`IQ4_NL`, shard 5) | 110.6 GB (103.0 GiB) | SSD, rows read per token |

A decode token touches six experts in each of 40 layers, so streamed decode
is a route-hit-rate problem: by Gufo's own figure, about **99% of routes have
to hit to reach 90% of resident speed**. The cache fills the memory the
sessions and the prompt cache leave (about 95-100 GiB on this host) and is
sized *after* them, with 2 GiB of headroom - which is why this project serves
one session instead of the three the Qwen4 projects run: each session
reserves memory for a full context before the store claims what is left.

The serve command pins the store the way upstream's Strix Halo recipe does
(gufo [`docs/models/deepseek-v4.1-flash.md`](https://github.com/gufo-org/gufo/blob/v0.44.0/docs/models/deepseek-v4.1-flash.md)):
**`--stream-experts`** names the mode outright - the engine would stream on
its own, since a resident build would leave this host far under the 4 GiB
trigger - and **`--expert-cache-bytes 98784247808`** fixes the cache at the
92 GiB through which upstream's published performance table was measured
(on UD-IQ2_XXS). On this quant 92 GiB already holds about 75% of the
123.1 GiB of routed experts (about 63% on the sibling), with the 124 GiB
the kernel maps for the GPU (`amdgpu.gttsize=126976`, root README) leaving
room for the dense weights, the one session's reservation and the
prompt-cache backing.

Two knobs worth knowing before tuning:

- `--expert-cache-bytes` is set here to upstream's 92 GiB. Lower it when
  something else on the host needs the RAM; it is a measured budget, not a
  number to chase upward. Dropping the flag entirely hands the store back
  its default fill of the remaining memory. Upstream's table is measured
  on UD-IQ2_XXS; tune this quant by measurement.
- `MODEL.gguf.expert-tails`, written by gufo's
  `tools/models/deepseek41flash/pack_expert_tails.py` onto a **second** NVMe
  drive, splits every expert read across both drives: a cold miss drops from
  1.3-1.5 ms to 0.87 ms and the results do not change.
  `MODEL.gguf.expert-histogram` (`expert_histogram.py`) replaces the
  engine's built-in ranking of the 15,360 experts. Both sit next to the first
  shard and are optional; the engine falls back to the GGUF when one does not
  match. This project's download fetches neither.

For scale: one decoded token reads about 2.1 GB of routed experts here
(against about 2.5 GB on UD-IQ2_XXS), plus the dense projections and the
head; the routed slice is the part streamed from the SSD, and the dense
weights are resident.

## DSpark

DeepSeek V4.1 ships a DSpark block drafter, **not** an MTP head, so there is
no `serve-mtp` here. The drafter's three stages run a draft-only Q2_S64 LM
head, five sequential Q4_M256 Markov selections reranked against the target
head's top 128, and a confidence head, at the trained block width of 5 -
there is no `--draft-tokens` to set. The target draws every row with the
request's own sampler, so **greedy DSpark output is identical to plain
decoding**; Gufo's `--spec-check` keeps verification rows bit-identical to
serial decode at widths 8, 12 and 16.

Gufo's runs (Strix Halo, 128 GiB, streamed `UD-IQ2_XXS` with its Q5_K Engram
as shard 6 and this same Q2K/Q4K drafter, greedy, thinking off, HTTP,
2026-12-04; pp2048 / tg128, depth is the cached prefix):

| Depth (tokens) | AR (tok/s) | DSpark mixed (tok/s) | DSpark repetitive (tok/s) |
| ---: | ---: | ---: | ---: |
| 0 | 18.48 | 26.04 | 64.57 |
| 8,192 | 19.28 | 28.33 | 71.92 |
| 32,768 | 19.29 | 27.68 | 64.10 |
| 131,072 | 18.75 | 25.83 | 61.24 |

About **+41% at one user**, holding across depth, and far more on text the
model wants to copy. That table is a 2026-12-04 build measured on
`UD-IQ2_XXS`; the drafter file is the same for every quant in the 1214 tree
and 0.43.0's kernel series lifted the decode underneath it (~+20% streamed,
per the release notes), but no IQ1_M grid is published - measure locally.
The multi-user rows (context 4,096 per user) are 81.77 tokens/s aggregate
for AR against 85.85 for DSpark at eight users - the drafter pays off most
where a single session spends its time. Prefill runs 1,071.83 tokens/s at
depth 0 on UD-IQ2_XXS, and that speed comes from how this model encodes:
layers 0-19 (the encoder half) run over every prompt token in 2,048-token
batches while layers 20-39 (the decoder half) run only over the last 140
positions, as DeepSeek's own inference engine does. Gufo's replay check puts
the difference at KL about 0.001 with 254-256 of 256 top-1 tokens agreeing
(measured on another build during development); layer 20 still compresses
every position, so the global KV and index keys stay complete.

Unsloth also publishes DSpark drafters in the target's own repository
(`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` at the root, a BF16 copy under
`dspark/`). Gufo's lock does **not** install those - since v0.43.0 it pins
Lucebox's `DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf`
(4,923,041,440 bytes, sha256
`8c7f297ec5675c5c722c898ee9ce8370922012cc3c12aef7f829914a16ed034c`), which
is what `download-dspark` fetches (the lock's `deepseek41-1017` entry keeps
the old Q2K/Q4K drafter, sha256
`fa71f5455ec1405dac5fb6938b5af5102c9724ac50fcacf8ad5dd1aed367edaa`).

## Serve parameters

| Flag | Value | Why |
| --- | --- | --- |
| `--sessions` | `1` | Sessions come out of the expert cache. Gufo's multi-user rows exist (8 users at 4,096 tokens of context each), but they are throughput, not latency, and a smaller cache costs every decode step. |
| `--stream-experts` | | Upstream's Strix Halo recipe names the mode instead of leaning on the engine's own trigger (a resident build would leave this host under 4 GiB, which streams by itself); the flag keeps the design explicit through a quant swap. |
| `--expert-cache-bytes` | `98784247808` | The 92 GiB upstream measures Strix Halo through. Within the 124 GiB the kernel maps for the GPU (`amdgpu.gttsize=126976`) it leaves room for the 7.07 GiB of dense weights, the session reservation and the prompt-cache backing; on this quant it holds about 75% of the 123.1 GiB routed experts (vs ~63% of UD-IQ2_XXS's 146.1 GiB). Upstream's published table is measured on UD-IQ2_XXS. |
| `--served-model-name` | `deepseek-v4.1-flash-iq1-m` | Quant-suffixed alias, distinct from the sibling's `deepseek-v4.1-flash`; both projects share port 18080 and the accelerator, so only one runs at a time. |
| `--context` | `262144` | A quarter of the checkpoint's declared 1,048,576. Decode is flat out to a 131,072-token prefix (18.75 against 18.48 tokens/s AR), so depth past 128K pays in prefill (898.97 tok/s at 131,072, still falling), and the session reserves this full window before the expert store claims what is left - the uncapped store measured a 123.09 GiB device peak on UD-IQ2_XXS ("Loading", below). Raise further with the state pool, not the weights, in mind. |
| `--think on` + `--reasoning-effort high` | | Thinking on with `high` effort is the model's own default, as in the DeepSeek API. Per request: `reasoning_effort` (`xhigh`/`high`/`low`/`off`, or `"none"` / `enable_thinking: false` against a `--think off` server), and `reasoning_budget_tokens` for a hard cutoff. |
| `--temperature 1.0 --top-p 1.0` | | The checkpoint's own `general.sampling.temp` / `general.sampling.top_p`. No top_k is declared, and `min_p 0.0`, `presence_penalty 0.0` and `repetition_penalty 1.0` are engine defaults. |
| `--max-request-bytes` | `33554432` | Images arrive base64-encoded and need a real allowance: a request's images share 3/4 of this limit (minimum 20 MiB), 20 MiB per image. 0.43.0 raised the default to 128 MiB (#2021); the explicit 32 MiB caps server memory and still covers one photo. Not about this model. |
| `--max-pending` | `4` | One session with a short queue, so a waiting client is told early instead of timing out behind a 1M-token prompt. |
| `--cache-disk /cache` | | See "Prompt cache". |
| `--speculative dspark --dspark-model DSpark/...` | | The mode above: +41% at one user on UD-IQ2_XXS, greedy output identical to AR. |

There is deliberately no `--max-tokens`: the server default is to generate
until the model stops or the context is full, and neither the model page nor
the checkpoint declares the output split Qwen's card does. Send `max_tokens`
per request when you want a ceiling.

## Prompt cache

`--cache-disk` is the one part of this server that writes, so it needs a
directory of its own: `CACHE_DIR` in `.env` (default
`/mnt/llm-data/cache/deepseek-v4.1-flash-iq1-m`), mounted read-write at
`/cache`, because `MODELS_DIR` is mounted read-only. Gufo gives a disk-cache
directory to exactly one server - a second server pointed at the same one
fails at startup - so every project keeps its own, and this one is distinct
from the UD-IQ2_XXS project's `.../deepseek-v4.1-flash`, even though the two
share the model tree. The tier is capped
at 8 GiB unless `--cache-disk-bytes` raises it, and it is what makes restarts
cheap: Gufo restored a 24,866-token prompt from disk in 1.8 s against about
50 s from scratch. From 0.43.0 the disk tier can also bound how long it
keeps a checkpoint (#2061).

The RAM tier is the one to think about on this model, because it competes
with the expert store: by default it takes half the RAM available when the
model loads, up to 32 GiB, always leaving 4 GiB for the system. Raising
`--cache-ram-bytes` (or using `--cache-ram-reserve-bytes` to drop the 32 GiB
cap) moves memory off the expert cache. Gufo's own DeepSeek numbers were
taken without any cache-ram flag, so this project leaves it alone too. Per
request, `cache_prompt: false`, `cache_persist: false` and
`cache_capture: false` (new in 0.42.0: reuse checkpoints, retain nothing
new) behave as documented in Gufo's `docs/cache.md`.

## Model directory

`MODELS_DIR` is one tree shared by both DeepSeek projects - on a fast NVMe
drive, with room for both downloads. Each quant's shards live in their own
subfolder, so the common files are fetched and stored once: the `mmproj` and
the DSpark drafter land next to `UD-IQ1_M/` and `UD-IQ2_XXS/`, and a
re-download skips what the other project already put there:

```text
deepseek-v4.1-flash/
├── UD-IQ1_M/          # 5 shards, 250.4 GB: 139.8 GB backbone + 110.6 GB IQ4_NL Engram
│   ├── DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf   # 5.8 MB
│   ├── ...-00002-of-00005.gguf ...-00003-of-00005.gguf            # 49.71 + 49.29 GB
│   ├── ...-00004-of-00005.gguf                                    # 40.80 GB
│   └── ...-00005-of-00005.gguf                                    # 110.6 GB, the IQ4_NL Engram table
├── DSpark/
│   └── DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf         # 4.9 GB drafter
└── mmproj-BF16.gguf     # 0.97 GB
```

Gufo finds shards 2-5 from the first one; the serve command passes shard 1.

### The Engram table

The fifth shard **is** the Engram table (`per_layer_token_embd.weight`,
256 x 768,022,850 values) in `IQ4_NL`, 110.6 GB (103.0 GiB), and it is part
of the build, not an upgrade: Unsloth stamps each quant's own table into
that slot (5 of 5 for UD-IQ1_M), and the `download` profile takes it with
`UD-IQ1_M/*`. It is also Unsloth's default pairing for its low-bit quants -
UD-IQ1_M and UD-IQ1_S ship IQ4_NL, where UD-IQ2_XXS and UD-Q2_K_XL ship
Q5_K. Gufo reads its rows from the SSD instead of pinning the table: a
2,048-token batch issues about 98,000 reads, under 10% of the table's
bytes but nearly all of its read operations, so the table costs disk and
not model memory.

Unsloth's `engram/` folder publishes other tables for the same slot -
`Q5_K` 135.2 GB, `Q6_K` 161.3 GB, the checkpoint's own lossless **MXFP8**
at 202.8 GB, plus `set_split.py`. On Unsloth's relative-RMSE scale the
shipped IQ4_NL table is the coarsest (0.0762 against 0.0356 for Q5_K,
0.0172 for Q6_K and 0 for MXFP8), so a swap buys accuracy at +24.6 GB or
more of NVMe and proportionally more bytes per row on the path that
already decides decode speed. This project does **not** do that by
default; the swap procedure is the same as the sibling README's "The
Engram table" (published files are stamped 1 of 1 and get restamped 5 of 5
with `set_split.py ... 5 5`, then linked over `...-00005-of-00005.gguf`).

### Downloading shard 5 (the 50 GB CDN cap)

The fetcher's default transport is Hugging Face's regular HTTPS CDN, which
serves at most 50 GB per file (`MAX_HTTP_DOWNLOAD_SIZE` in
`huggingface_hub`, hard-coded). Shards 1-4 are under it (49.71, 49.29 and
40.80 GB plus the 5.8 MB metadata shard); shard 5 at 110.6 GB is not, so a
first run takes the backbone shards and then stops with

```text
Error downloading file: The file is too large to be downloaded using the
regular download method.  Install `hf_xet` with `pip install hf_xet` for
xet-powered downloads
```

That pip hint is a dead end here: the fetcher image installs `hf-xet` together
with `huggingface_hub`, and it is `fetch-models.sh` that turns the transport
off (`HF_HUB_DISABLE_XET=1` default, because `transfer.xethub.hf.co` is not
reachable from every region). Re-run with the transport enabled:

```bash
HF_HUB_DISABLE_XET=0 docker compose --profile download run --rm download
```

Nothing already on disk is re-fetched - `hf download` checks every local file
against the revision metadata and only the missing shard travels. Do expect
that one transfer to move the other 139.8 GB through Xet too: the 110.6 GB
file is written by reconstructing its content chunks, and deduplication works
on content, so a tree filled over the HTTPS CDN is not a chunk cache for Xet.
The file that lands is byte-identical to what the regular CDN serves, so the
Engram notes above - stamping, swapping, checksums - are unaffected.

If `transfer.xethub.hf.co` is unreachable for you as well, there is no
supported way around the cap: it is a client-side constant and the HTTPS
endpoint refuses such files on the server side. The Xet chunk cache goes to
`$HOME/xet` - `/tmp` inside these containers - so point `HF_XET_CACHE` at a
disk path when `/tmp` is small.

The same applies to a larger table in
[The Engram table](#the-engram-table): its `hf download` needs
`HF_HUB_DISABLE_XET=0` as well.

## Before the first serve: lay the files out contiguously

A streamed store is only as fast as its misses, and a 250 GB download can
leave its files scattered on the drive. Upstream rewrites each file once
before the first start and puts the effect at **3.40 to 3.67 GiB/s of expert
reads** on Strix Halo (December 2026,
[`docs/models/deepseek-v4.1-flash.md`](https://github.com/gufo-org/gufo/blob/master/docs/models/deepseek-v4.1-flash.md)).
Run it after the downloads finish, with Gufo stopped - a running server keeps
the old files on disk and doubles the cost - and with nothing else writing to
the drive. `mv` works file by file, but the rewrite of the 110.6 GB Engram
shard needs that much free space beside it (check `df` on the drive first):

```bash
cd gufo_DeepSeek-V4.1-Flash_IQ1_M
source .env
DD=$(command -v gnudd || echo dd)   # Ubuntu 26.04's own dd fails on direct I/O
find "$MODELS_DIR/UD-IQ1_M" -name '*.gguf' | while read -r f; do
  "$DD" if="$f" of="$f.tmp" bs=16M iflag=direct oflag=direct conv=fsync &&
    find "$MODELS_DIR" -samefile "$f" ! -path "$f" -exec ln -f "$f.tmp" {} \; &&
    mv "$f.tmp" "$f"
done
```

The five shard sha256s at this revision match the HF tree (checked
2026-12-24; shard 1 is
`0043c09c0d63783321477d5fafd0193f005630fb1c57e949b491e33548cbb183`).
Upstream closes the same loop with `gufo model verify deepseek41`, which
checks a `gufo model install` tree against the lock; this project's tree is
built by the `download` profile from the same pinned revision but is not a
lock entry, so the check here is the file list and sizes above (re-hashing
all 250 GB with `sha256sum` is the paranoid version).

## Run

```bash
cd gufo_DeepSeek-V4.1-Flash_IQ1_M
cp example.env .env          # establish the paths and IDs in .env, then:
source .env                  # load them for mkdir; Compose reads .env itself
mkdir -p "$MODELS_DIR" "$CACHE_DIR"

# One time, from the repository root, if the fetcher image is missing:
#   docker compose --profile download-gufo build download-gufo

# run (not up) gives the downloaders a TTY, so the progress bars render.
# Shard 5 (110.6 GB) is over the regular CDN's 50 GB per-file cap: on a fresh
# tree - or to fetch just that shard - prefix the next command with
# HF_HUB_DISABLE_XET=0 ("Downloading shard 5" above).
docker compose --profile download run --rm download               # ~251 GB, resumable
docker compose --profile download-dspark run --rm download-dspark     # the drafter
# downloads done? lay the files out contiguously once
# ("Before the first serve" above), then:
docker compose --profile serve up -d
curl --fail http://127.0.0.1:18080/ready
```

Loading is not the slow part: upstream reached HTTP readiness from cold files
in 23.45 s on UD-IQ2_XXS with the drafter loaded and 262,144 context, because
only the ~7 GiB of dense weights has to be read; IQ1_M has 7.07 GiB of dense
weights, so cold load is similar, while the first requests warm its smaller
routed-expert set. Peak device memory measured 123.09 GiB with one session at
262,144 context on UD-IQ2_XXS before the store was pinned: that was the
uncapped cache filling what it was handed. The serve command's
`--expert-cache-bytes 98784247808` is what bounds it now, keeping the peak
clear of the 124 GiB the kernel maps for the GPU (`amdgpu.gttsize=126976`,
root README).

`['text', 'image']` from `/v1/models` confirms the vision sidecar loaded;
image positions route with the gates' image bias and take no Engram term.
Model id for requests: `deepseek-v4.1-flash-iq1-m`. Release the memory
(`docker compose --profile serve down`) before starting another project:
they share the API port and the accelerator, and no two servers may share one
`CACHE_DIR`.
