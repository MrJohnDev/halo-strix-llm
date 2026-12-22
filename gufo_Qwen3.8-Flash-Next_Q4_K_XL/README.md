# gufo_Qwen3.8-Flash-Next_Q4_K_XL

Qwen3.8 Flash-Next UD-Q4_K_XL on the official
`ghcr.io/gufo-org/toolboxes/gufo-runtime` image. One project, four profiles:

| Profile | What it does |
| --- | --- |
| `download` | One-shot fetch of the model tree (shards, vision sidecar, MTP head), then exits. Builds nothing: reuses the `hf-model-downloader:local` image already built at the repository root. |
| `download-dflash2` | One-shot fetch of the DFlash2 drafter (~0.3 GB) from [`incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF), revision `4f5a39be8f0a9e9a573ac9824251830a8f4096d9`, into `DFlash2/`. |
| `serve` | OpenAI-compatible API on `${API_PORT:-18080}` as `qwen3.8-flash-next`, speculating with the **DFlash2 drafter** - upstream's recommended mode since Gufo v0.40.0. |
| `serve-mtp` | The same API with the measured MTP-4 configuration from the repository-root comparison. |

The image tag comes from `GUFO_RUNTIME_VERSION` in `.env`, pinned to
`0.44.0` (2026-12-20). The floors are lower: `0.40.0` (2026-12-04) is the
first release containing the DFlash2 drafter, so `serve` needs it, and
`serve-mtp` also runs on the `0.39.0` the root comparison validated
Flash-Next on. What `0.43.0` brings is measured speed: its batched-decode
series (#2018 with #2035) moved `serve-mtp`'s exact shape - shared Q8_0
head, two sessions - from 50.0 to 55.5 tok/s at one user and 55.2 to 57.7
at two (+4.6%), identical output, and #2088 speeds up deep-context MTP and
DFlash2 decoding in the same engine work. The qwen fixes worth naming for
a three-session image server: #2023 (compact tool-call values parsed like
vLLM/SGLang/llama.cpp), #1974 (Qwen tool-call order, paused-decoder
counting) and #2066 (GTT session state budgeted where a memory cgroup
charges it). `0.44.0` (2026-12-20) adds the qwen tool-call fixes #2183
(the official 2026-11-07 Qwen3.8 chat template now loads) and #2184
(reasoning ends at a runner's compact tool-call header), live
draft-acceptance counters per session in `/slots` (#2203), and #2165 -
host-memory caches stop being bounded by free GTT when the GPU heap is
small, which describes this container's 512 MiB UMA carve-out. The model
lock file is byte-identical from v0.42.0 through v0.44.0, so nothing
here re-pins. Upstream re-measured Flash-Next on Strix Halo on December
18 (#2174); the published AR rows run 10.7-11.4% above the October build
they replaced - cumulative over the autumn, not a tag-on-tag jump. The
release line also serves Flash-Next TP=2 across two
hosts over RDMA (prefill +14-27%, decode +12-42% over one host, per
upstream's December 16 tables) - but that needs a second Strix Halo and
refuses the DFlash2 drafter; on this single Desktop the configuration is
unchanged.

## DFlash2 vs MTP

DFlash2 is a 5-layer draft model that proposes a whole block of seven
tokens per pass (~2 ms) and verifies only the prefix likely to be kept.
Upstream's measurements on Strix Halo (gufo PR #1550) put it **+5% over
MTP on greedy decode, +11% with sampling and +10-22% at 4-8 concurrent
users**; the biggest gains are on predictable-but-not-copied output (JSON
extraction, non-English prose, math). Greedy output stays byte-identical
to AR in both modes. MTP keeps a small lead on follow-up turns that
rework earlier answers, on short tool calls and on copies from far back
in a long prompt - `serve-mtp` covers those and reproduces the September
numbers. The drafter costs ~0.3 GB of weights plus a fixed 62 MiB of
state per session; the 2.6 GB MTP head only matters for `serve-mtp`. The
DFlash2-over-MTP margins were measured before 0.43's batched-decode
series lifted the MTP side too; upstream has not re-published the head to
head on the new tag.

## Model directory

`MODELS_DIR` layout (sources
[`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF),
revision `f5d175de2cf7f720d45d6064019a81fcf056e986` - the root README's
pin - and the incoai drafter repository at the revision above):

```text
qwen3.8-flash-next-q4-k-xl/
├── UD-Q4_K_XL/                                  # 4 shards
├── DFlash2/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf
├── MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf  # only serve-mtp needs it
└── mmproj-BF16.gguf
```

The repository also publishes `UD-Q6_K_XL` (6 shards, ~169 GB); those
weights do not fit this 128 GB host, so they are not fetched or served here.

## Run

```bash
cd gufo_Qwen3.8-Flash-Next_Q4_K_XL
cp example.env .env          # paths and IDs
mkdir -p "$MODELS_DIR"       # after sourcing .env, or type the path

# One time, from the repository root, if the fetcher image is missing:
#   docker compose --profile download-gufo build download-gufo

# run (not up) gives the downloaders a TTY, so the progress bars render
docker compose --profile download run --rm download                 # resumable
docker compose --profile download-dflash2 run --rm download-dflash2 # the drafter
docker compose --profile serve up -d
curl --fail http://127.0.0.1:18080/ready
```

For the measured MTP mode, take the port down first
(`docker compose --profile serve down`), then
`docker compose --profile serve-mtp up -d`.

`['text', 'image']` from `/v1/models` confirms the vision sidecar loaded:

```bash
curl -s http://127.0.0.1:18080/v1/models \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["architecture"]["input_modalities"])'
```

Model id for requests: `qwen3.8-flash-next`. Release the model memory
(`docker compose --profile serve down`) before starting one of the Qwen4
projects; they share the API port and the accelerator.
