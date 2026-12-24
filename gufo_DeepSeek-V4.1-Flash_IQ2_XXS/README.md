# gufo_DeepSeek-V4.1-Flash_IQ2_XXS

DeepSeek V4.1 Flash 1214 UD-IQ2_XXS on the official
`ghcr.io/gufo-org/toolboxes/gufo-runtime` image. One project, three
profiles:

| Profile | What it does |
| --- | --- |
| `download` | One-shot fetch of the six shards and the vision sidecar (~301 GB: the 300.5 GB tree plus the 0.97 GB sidecar), then exits. Builds nothing: reuses the `hf-model-downloader:local` image already built at the repository root. |
| `download-dspark` | One-shot fetch of the 4.9 GB DSpark drafter from `Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF` into `MODELS_DIR/DSpark/`, then exits. |
| `serve` | OpenAI-compatible API on ${API_PORT:-18080} as `deepseek-v4.1-flash`, streaming the routed experts through a 92 GiB cache (upstream's Strix Halo pair `--stream-experts --expert-cache-bytes`) and speculating with the **DSpark drafter** - the only speculative mode this model has. |

The model (`deepseek41`, `general.size_label` 748B-A16B): 40 layers, 384
routed experts per layer with the top 6 plus one shared expert, an Engram
n-gram table read in layers 1 and 14, native 1,048,576-token context (YaRN
16x over a 65,536 base); text and images. Those numbers come from the first
shard's own GGUF header, so the flags below are checked against the same
source the loader reads. Source
[`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
revision `d84dcdef7b153330554f89c54070152486b12b8f` - the December 14
weights release the engine's own
`src/models/deepseek41flash/models.lock.json` has pinned as `deepseek41`
since v0.43.0 and still pins in v0.44.0 (shard sha256s checked against
the HF tree on 2026-12-23), so this tree is what `gufo model install
deepseek41` writes. MIT, like the drafter.

> **Engine support.** `example.env` pins `GUFO_RUNTIME_VERSION=0.44.0`
> (2026-12-20). The floor is **v0.41.0** (2026-12-08): `deepseek41flash`
> arrived there (#1640, merged 2026-12-06), in the same release that retired
> the older DeepSeek V4 support (#1715), so 0.40.0 and earlier do not know
> this architecture at all. 0.42.0 was a refresh rather than a requirement -
> concurrent hipBLASLt matmul dispatch aborts (#1899, #1865) and the
> memory-accounting fixes (#1363, #1894), the parts of the engine a server
> whose weights stream from an SSD leans on hardest. 0.43.0 is about speed
> for exactly such a server: upstream puts **streamed-experts decode about
> 20% ahead of 0.42.0** (the December kernel series #1984-#1992 and #2033,
> the Q2_K_XL/IQ2_XXS work of #2116, and #2126's bit-identical router,
> prefill attention and indexer kernels), and 0.44.0 adds two more
> bit-identical decode-kernel wins (#2137 chains the attention-output
> and shared-expert launches, #2138 permutes LDS activation chunks),
> expert-cache recency from routes ranked just past the top 6 (#2230),
> tokenizer.json-style pre-tokenization on the 1214 weights (#2228),
> and #2165 - host-memory caches stop being bounded by free GTT on a
> small GPU heap, which is this container's 512 MiB UMA carve-out.
> 0.43.0 also moved the engine's lock to the 1214 weights release, and
> this project moved with it; see
> [Switching to the 1214 tree](#switching-to-the-1214-tree).

## Switching to the 1214 tree

v0.43.0 moved the engine's `deepseek41` lock entry to Unsloth's **1214**
release, and this project's `download`/`download-dspark` profiles
followed it: `gufo model install deepseek41` and the profiles here write
the same tree -
[`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
at `d84dcdef7b153330554f89c54070152486b12b8f` (`UD-IQ2_XXS/*` + the root
`mmproj-BF16.gguf`) plus Lucebox's matching drafter,
`Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF` at
`8b218357ba980f6f20a235683ab4084b402a58a3`
(`DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf`, 4,923,041,440
bytes - the 1017 build's size - sha256
`8c7f297ec5675c5c722c898ee9ce8370922012cc3c12aef7f829914a16ed034c`).
The lock's per-shard sha256s match the HF tree (checked 2026-12-23). The
1214 release also carries two bigger builds of the checkpoint,
`deepseek41-q2` (`UD-Q2_K_XL`, 334.8 GB) and `deepseek41-q4`
(`UD-Q4_K_XL`, 506.9 GB), which upstream sizes for 192 GiB hosts or
two-host TP=2 pairs, not this 128 GB Desktop.

What switching means in practice:

- Re-run both download profiles. The 1214 shard names differ from the
  1017 ones, so a tree that still holds the old build gets the new
  files alongside it, and serve is unaffected either way - it names
  shard 1 explicitly. `mmproj-BF16.gguf` keeps its name but not its
  bytes; `hf` notices and refetches it (0.97 GB).
- 1214's shard 6 is again the 135.2 GB `Q5_K` Engram, so the same
  `HF_HUB_DISABLE_XET=0` cap story applies ("Downloading shard 6").
- Once `/ready` succeeds against the 1214 shards, reclaim the ~300 GB
  of leftovers:

  ```bash
  rm "$MODELS_DIR"/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-*.gguf
  rm "$MODELS_DIR"/DSpark/DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf
  ```

- The engine still runs the old build - `models.lock.json` keeps the
  exact 1017 repository/revision/files as `deepseek41-1017` - so a
  pre-switch tree keeps working; it just carries #2072's template
  warning on load (the template #2104 pins ships embedded in the 1214
  GGUFs, which is one reason to move).
- Every throughput number quoted in this README was measured on the
  1017 build. Upstream re-measured the 1214 grids on Strix Halo on
  December 19 (#2189): single-user AR decode sits 1.2-3.2% under the
  December 4 rows and multi-user AR is up to 10.1% over them - the
  re-measure runs on another host with a hotter GPU, so treat the
  table as the 1017-era shape it is, not a tag-on-tag delta.

## Why the weights stream

This is the larger of the repository's two streaming DeepSeek quants and is
**not** sized to fit: the tree is 300.5 GB and the host has 128 GB. Gufo's
answer is its expert store.

| Part | Size | Where |
| --- | ---: | --- |
| Dense weights - attention, shared experts, head, router, mix | 7.0 GiB | Device heap, resident |
| Routed experts, 15,360 of 7.3-11.5 MiB | 146.1 GiB | SSD, cached in free memory |
| Engram table (`Q5_K` 126 GiB as shard 6, `MXFP8` 189 GiB optional) | | SSD, rows read per token |

A decode token touches six experts in each of 40 layers, so streamed decode
is a route-hit-rate problem: by Gufo's own figure, about **99% of routes have
to hit to reach 90% of resident speed**. The cache fills the memory the
sessions and the prompt cache leave (about 95-100 GiB on this host) and is
sized *after* them, with 2 GiB of headroom - which is why this project serves
one session instead of the three the Qwen4 projects run: each session
reserves memory for a full context before the store claims what is left.

The serve command pins the store the way upstream's Strix Halo recipe does
(gufo [`docs/models/deepseek-v4.1-flash.md`](https://github.com/gufo-org/gufo/blob/master/docs/models/deepseek-v4.1-flash.md)):
**`--stream-experts`** names the mode outright - the engine would stream on
its own, since a resident build would leave this host far under the 4 GiB
trigger - and **`--expert-cache-bytes 98784247808`** fixes the cache at the
92 GiB through which upstream's published performance table for this machine
was measured. The kernel lets the GPU map 124 GiB here
(`amdgpu.gttsize=126976`, root README), so the capped store, the dense
weights, the one session's reservation and the prompt-cache backing fit with
room, and the budget is a measured constant rather than whatever the default
fill happens to leave - the uncapped version measured a 123.09 GiB device
peak ("Loading", below).
Two knobs worth knowing before tuning:

- `--expert-cache-bytes` is set here to upstream's 92 GiB. Lower it when
  something else on the host needs the RAM; it is a measured budget, not a
  number to chase upward. Dropping the flag entirely hands the store back
  its default fill of the remaining memory.
- `MODEL.gguf.expert-tails`, written by gufo's
  `tools/models/deepseek41flash/pack_expert_tails.py` onto a **second** NVMe
  drive, splits every expert read across both drives: a cold miss drops from
  1.3-1.5 ms to 0.87 ms and the results do not change.
  `MODEL.gguf.expert-histogram` (`expert_histogram.py`) replaces the
  engine's built-in ranking of the 15,360 experts. Both sit next to the first
  shard and are optional; the engine falls back to the GGUF when one does not
  match.

For scale: one decoded token reads about 10 GB (6.3 GB of dense projections,
2.5 GB of routed experts, 1.2 GB of head), which is about 42 ms at the 240
GB/s read ceiling and 53-58 ms in a steady AR run.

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
model wants to copy. That table is a 2026-12-04 build; 0.43.0's kernel
series lifted the decode underneath it (~+20% streamed, per the release
notes) without republishing the DSpark head-to-head, so expect roughly
proportional gains on the pinned tag. The multi-user rows (context 4,096 per user) are 81.77
tokens/s aggregate for AR against 85.85 for DSpark at eight users - the
drafter pays off most where a single session spends its time. Prefill runs
1,071.83 tokens/s at depth 0, and that speed comes from how this model
encodes: layers 0-19 (the encoder half) run over every prompt token in
2,048-token batches while layers 20-39 (the decoder half) run only over the
last 140 positions, as DeepSeek's own inference engine does. Gufo's replay
check puts the difference at KL about 0.001 with 254-256 of 256 top-1 tokens
agreeing (measured on another build during development); layer 20 still
compresses every position, so the global KV and index keys stay complete.

Unsloth also publishes DSpark drafters in the target's own repository
(`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` at the root, a BF16 copy under
`dspark/`). Gufo's lock does **not** install those - since v0.43.0 it
pins Lucebox's
`DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf` (4,923,041,440 bytes,
sha256 `8c7f297ec5675c5c722c898ee9ce8370922012cc3c12aef7f829914a16ed034c`),
which is what `download-dspark` fetches (the lock's `deepseek41-1017`
entry keeps the old Q2K/Q4K drafter, sha256
`fa71f5455ec1405dac5fb6938b5af5102c9724ac50fcacf8ad5dd1aed367edaa`).

## Serve parameters

| Flag | Value | Why |
| --- | --- | --- |
| `--sessions` | `1` | Sessions come out of the expert cache. Gufo's multi-user rows exist (8 users at 4,096 tokens of context each), but they are throughput, not latency, and a smaller cache costs every decode step. |
| `--stream-experts` | | Upstream's Strix Halo recipe names the mode instead of leaning on the engine's own trigger (a resident build would leave this host under 4 GiB, which streams by itself); the flag keeps the design explicit through a quant swap. |
| `--expert-cache-bytes` | `98784247808` | The 92 GiB upstream measures this machine through. Within the 124 GiB the kernel maps for the GPU (`amdgpu.gttsize=126976`) it leaves room for the dense weights, the session reservation and the prompt cache; the uncapped default fill measured a 123.09 GiB device peak. |
| `--context` | `262144` | A quarter of the checkpoint's declared 1,048,576. Decode is flat out to a 131,072-token prefix (18.75 against 18.48 tokens/s AR), so depth past 128K pays in prefill (898.97 tok/s at 131,072, still falling), and the session reserves this full window before the expert store claims what is left - one session here measured 123.09 GiB device peak, the cache filling what it was handed ("Loading", below). Raise further with the state pool, not the weights, in mind. |
| `--think on` + `--reasoning-effort high` | | Thinking on with `high` effort is the model's own default, as in the DeepSeek API. Per request: `reasoning_effort` (`xhigh`/`high`/`low`/`off`, or `"none"` / `enable_thinking: false` against a `--think off` server), and `reasoning_budget_tokens` for a hard cutoff. |
| `--temperature 1.0 --top-p 1.0` | | The checkpoint's own `general.sampling.temp` / `general.sampling.top_p`. No top_k is declared, and `min_p 0.0`, `presence_penalty 0.0` and `repetition_penalty 1.0` are engine defaults. |
| `--max-request-bytes` | `33554432` | Images arrive base64-encoded and need a real allowance: a request's images share 3/4 of this limit (minimum 20 MiB), 20 MiB per image. 0.43.0 raised the default to 128 MiB (#2021); the explicit 32 MiB caps server memory and still covers one photo. Not about this model. |
| `--max-pending` | `4` | One session with a short queue, so a waiting client is told early instead of timing out behind a 1M-token prompt. |
| `--cache-disk /cache` | | See "Prompt cache". |
| `--speculative dspark --dspark-model DSpark/...` | | The mode above: +41% at one user, greedy output identical to AR. |

There is deliberately no `--max-tokens`: the server default is to generate
until the model stops or the context is full, and neither the model page nor
the checkpoint declares the output split Qwen's card does. Send `max_tokens`
per request when you want a ceiling.

## Prompt cache

`--cache-disk` is the one part of this server that writes, so it needs a
directory of its own: `CACHE_DIR` in `.env` (default
`/mnt/llm-data/cache/deepseek-v4.1-flash`), mounted read-write at
`/cache`, because `MODELS_DIR` is mounted read-only. Gufo gives a disk-cache
directory to exactly one server - a second server pointed at the same one
fails at startup - so every project keeps its own. The tier is capped at
8 GiB unless `--cache-disk-bytes` raises it, and it is what makes restarts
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
subfolder, so the common files are fetched and stored once (the UD-IQ1_M
project fills `UD-IQ1_M/` beside this project's `UD-IQ2_XXS/`):

```text
deepseek-v4.1-flash/
├── UD-IQ2_XXS/          # 6 shards, 300.5 GB: 165.3 GB backbone + 135.2 GB Q5_K Engram
│   ├── DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf   # 5.8 MB
│   ├── ...-00002-of-00006.gguf ...-00003-of-00006.gguf            # 49.96 + 49.95 GB
│   ├── ...-00004-of-00006.gguf ...-00005-of-00006.gguf            # 48.97 + 16.42 GB
│   └── ...-00006-of-00006.gguf                                    # 135.2 GB, the Engram table
├── DSpark/
│   └── DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf         # 4.9 GB drafter
└── mmproj-BF16.gguf     # 0.97 GB
```

Gufo finds shards 2-6 from the first one; the serve command passes shard 1.
(Right after switching, the tree may still hold the 1017 build next to
the 1214 one - serve names shard 1 explicitly, so the old files are
inert; delete them once `/ready` passes, per "Switching to the 1214
tree".)

### The Engram table

The sixth shard **is** the Engram table (`per_layer_token_embd.weight),
256 x 768,022,850 values) in `Q5_K`, and it is part of the build, not an
upgrade: Unsloth stamps each quant's own table into that slot - 6 of 6 for
UD-IQ2_XXS - and the `download` profile takes it with `UD-IQ2_XXS/*`. Gufo
reads its rows from the SSD instead of pinning the table: a 2,048-token batch
issues about 98,000 reads, under 10% of the table's bytes but nearly all of
its read operations, so the table costs disk and not model memory.

Unsloth's `engram/` folder publishes other tables for the same slot -
`IQ4_NL` 110.6 GB, `Q6_K` 161.3 GB, and the checkpoint's own lossless
**MXFP8** at 202.8 GB, plus `set_split.py` - and Gufo's model page links one
into the build:

```bash
# 1. the table and the stamping script: about 203 GB
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --revision d84dcdef7b153330554f89c54070152486b12b8f \
  --include 'engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file' \
  --include 'engram/set_split.py' --local-dir "$MODELS_DIR"

# 2. the published file is stamped 1 of 1; this build wants 6 of 6
python3 "$MODELS_DIR"/engram/set_split.py \
  "$MODELS_DIR"/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file 6 6

# 3. link it over the shipped Q5_K shard, which Gufo then reads instead
ln -sf ../engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file \
  "$MODELS_DIR"/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf
```

This project does **not** do that by default. Gufo's oracle measures the two
tables within 0.5% of each other in perplexity on both of its test texts,
MXFP8 costs +67.6 GB of NVMe, and its rows are proportionally more bytes on
the path that already decides decode speed. `Q5_K` is also the table every
DeepSeek number quoted here was measured with. To undo a swap, delete the
symlink and re-run the `download` profile, which brings the 135.2 GB shard
back. (A table whose recorded shard position does not match still loads, with
a warning; gufo's `tools/models/deepseek41flash/engram_split.py` rewrites the
position the way `set_split.py` does.)

### Downloading shard 6 (the 50 GB CDN cap)

The fetcher's default transport is Hugging Face's regular HTTPS CDN, which
serves at most 50 GB per file (`MAX_HTTP_DOWNLOAD_SIZE` in `huggingface_hub`,
hard-coded). Shards 1-5 are under it; shard 6 at 135.2 GB is not, so a first
run takes the backbone shards and then stops with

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
that one transfer to move the other 165 GB through Xet too: the 135.2 GB file
is written by reconstructing its content chunks, and deduplication works on
content, so a tree filled over the HTTPS CDN is not a chunk cache for Xet. The
file that lands is byte-identical to what the regular CDN serves, so the Engram
notes above - stamping, swapping, checksums - are unaffected.

If `transfer.xethub.hf.co` is unreachable for you as well, there is no
supported way around the cap: it is a client-side constant and the HTTPS
endpoint refuses such files on the server side. The Xet chunk cache goes to
`$HOME/xet` - `/tmp` inside these containers - so point `HF_XET_CACHE` at a
disk path when `/tmp` is small.

The same applies to the 202.8 GB MXFP8 table in
[The Engram table](#the-engram-table): its `hf download` needs
`HF_HUB_DISABLE_XET=0` as well.

## Before the first serve: lay the files out contiguously

A streamed store is only as fast as its misses, and a 300 GB download can
leave its files scattered on the drive. Upstream rewrites each file once
before the first start and puts the effect at **3.40 to 3.67 GiB/s of expert
reads** on Strix Halo (December 2026,
[`docs/models/deepseek-v4.1-flash.md`](https://github.com/gufo-org/gufo/blob/master/docs/models/deepseek-v4.1-flash.md)).
Run it after the downloads finish, with Gufo stopped - a running server keeps
the old files on disk and doubles the cost - and with nothing else writing to
the drive. `mv` works file by file, but the rewrite of the 135.2 GB Engram
shard needs that much free space beside it:

```bash
cd gufo_DeepSeek-V4.1-Flash_IQ2_XXS
source .env
DD=$(command -v gnudd || echo dd)   # Ubuntu 26.04's own dd fails on direct I/O
find "$MODELS_DIR/UD-IQ2_XXS" -name '*.gguf' | while read -r f; do
  "$DD" if="$f" of="$f.tmp" bs=16M iflag=direct oflag=direct conv=fsync &&
    find "$MODELS_DIR" -samefile "$f" ! -path "$f" -exec ln -f "$f.tmp" {} \; &&
    mv "$f.tmp" "$f"
done
```

Upstream closes the same loop with `gufo model verify deepseek41`, which
checks a `gufo model install` tree against the lock; this project's tree is
built by the `download` profile from the same pinned revision, so the check
here is the file list and sizes above (the lock's per-shard sha256s are
restated in the download profile's comments, and re-hashing all 300 GB with
`sha256sum` is the paranoid version).

## Run

```bash
cd gufo_DeepSeek-V4.1-Flash_IQ2_XXS
cp example.env .env          # paths, IDs, GUFO_RUNTIME_VERSION
mkdir -p "$MODELS_DIR" "$CACHE_DIR"

# One time, from the repository root, if the fetcher image is missing:
#   docker compose --profile download-gufo build download-gufo

# run (not up) gives the downloaders a TTY, so the progress bars render.
# Shard 6 (135.2 GB) is over the regular CDN's 50 GB per-file cap: on a fresh
# tree - or to fetch just that shard - prefix the next command with
# HF_HUB_DISABLE_XET=0 ("Downloading shard 6" above).
docker compose --profile download run --rm download               # ~301 GB, resumable
docker compose --profile download-dspark run --rm download-dspark     # the drafter
# downloads done? lay the files out contiguously once
# ("Before the first serve" above), then:
docker compose --profile serve up -d
curl --fail http://127.0.0.1:18080/ready
```

Loading is not the slow part: Gufo reached HTTP readiness from cold files in
23.45 s with the drafter loaded and 262,144 context, because only the 7.0 GiB
of dense weights has to be read. The **first requests** are - the expert
cache starts empty, and its warm-up is where the route-hit rate comes from.
Peak device memory measured 123.09 GiB with one session at 262,144 context
before the store was pinned: that was the uncapped cache filling what it was
handed. The serve command's `--expert-cache-bytes 98784247808` is what
bounds it now, keeping the peak clear of the 124 GiB the kernel maps for the
GPU (`amdgpu.gttsize=126976`, root README).

`['text', 'image']` from `/v1/models` confirms the vision sidecar loaded;
image positions route with the gates' image bias and take no Engram term.
Model id for requests: `deepseek-v4.1-flash`. Release the memory
(`docker compose --profile serve down`) before starting another project:
they share the API port and the accelerator, and no two servers may share one
`CACHE_DIR`.
