# Gufo service configurations for Strix Halo

Serving models day-to-day lives in the standalone per-model projects of
this repository - `gufo_Qwen3.8-Flash-Next_Q4_K_XL/`, the three
`gufo_Qwen4-35B-A3B_*_K_XL/` quants and the two
`gufo_DeepSeek-V4.1-Flash_*` quants (`IQ2_XXS` and `IQ1_M`) - each with
its own download, drafter and serve profiles. The repository root keeps
what those projects do not carry: the **frozen runtime settings** of
the September 28, 2026 measured run, a source-built Gufo serving the
measured MTP-4 configuration, and the build of the shared Hugging Face
fetcher image. The measured runs used direct `docker run`; the inference
settings here match those runs, and Compose adds service restart/log
rotation policy, the model alias `qwen3.8-flash-next` and port 18080.

The tuning pass was small: Gufo MTP ceilings 4/7. It selected MTP-4. This is a
reproducible configuration, not a claim of globally optimal tuning. Calibration
preceded the final version update.

Upstream projects: [Gufo](https://github.com/gufo-org/gufo) ·
[Gufo toolboxes](https://github.com/gufo-org/toolboxes) ·
[Strix Halo Toolboxes](https://github.com/kyuz0/amd-strix-halo-toolboxes).

## Hardware and engine settings

Framework Desktop, Ryzen AI Max+ 395 / Radeon 8060S, 128 GB shared RAM,
Ubuntu 26.04, 512 MiB firmware UMA carve-out.

| Setting | Gufo (the measured `gufo-build` run) |
| --- | --- |
| Version tested | `982bffea86fd5568759a420c4808c5b2123161c8`, ROCm 10.2 |
| Target weights | Four `UD-Q4_K_XL` GGUF shards |
| Total context per request | 126,000 tokens |
| Concurrent sessions | 3 |
| Shared context pool | Engine-managed session state |
| Speculation | Adaptive MTP, ceiling 4 (released runtimes in the per-model projects draft with DFlash2 instead) |
| Prefill tuning | Engine defaults |
| Sampling defaults | Temperature 1.0, top-p 0.95, top-k 20 |
| Thinking | On |
| Live prompt cache | On |
| Persistent prompt cache | Off in this comparison |

126K is **input + reasoning + answer**, not 126K input plus an output allowance.
Three configured sessions describes capacity; the final easy test was a single
request, not three simultaneously full contexts.

These were the latest upstream versions checked at **2026-09-28 02:24 UTC**.
The pinned references reproduce that point in time. Gufo v0.39.0 was exactly
the revision the source build pins; the newer v0.40.0 (2026-12-04) adds the
DFlash2 drafter for Flash-Next and Qwen4 35B-A3B support, v0.41.0
(2026-12-08) runs that drafter on Qwen4 too (+8-10% over its built-in MTP
head), fixes the qwen4exp rotary embeddings from position 131,072 and adds
DeepSeek V4.1 Flash, v0.42.0 (2026-12-12) is the Qwen4 speed release
(about +18% Q8KXL decode, #1829) that also carries the Q6_K expert kernels
of #1822 - which is why every project now runs a released tag again - and
v0.43.0 (2026-12-17) continues that line: batched multi-session decode
(+7.6-10.4% on Qwen4-35B-A3B, +4.6% on the measured Flash-Next MTP shape),
about 20% faster streamed DeepSeek V4.1 Flash decode, and a move of that
model's engine lock to the 1214 weights release (the 1017 build stays
supported as `deepseek41-1017`); v0.44.0 (2026-12-20) raises Qwen4
prefill at very long context (+13% at 512K tokens, +32% at 1M, #2250),
adds two more bit-identical DeepSeek decode-kernel wins (#2137, #2138)
and sizes caches correctly in containers with small GPU heaps (#2165).
0.44's breaking changes are two-machine-only: TP control traffic now
defaults to RDMA (#2214) and the benchmark file format changed.
On two-machine hosts 0.43+ also serves Flash-Next and DeepSeek TP=2 over
RDMA; single-host setups see no configuration change. The per-model
projects pin `GUFO_RUNTIME_VERSION` and run those releases - v0.44.0 as
of the 2026-12-24 check. The DeepSeek projects serve the 1214 weights
release that the 0.43.0 lock moved to (`UD-IQ2_XXS` is the lock's
`deepseek41`; `UD-IQ1_M` is served by explicit path); the root
`gufo-build` profile keeps the frozen source revision and the measured
MTP-4 configuration.

## Files

- `docker-compose.yml`: the frozen `gufo-build` reference (source-built
  Gufo, measured MTP-4) and the `download-gufo` profile, which only
  builds the fetcher image every project reuses.
- `example.env`: local paths and numeric device-group IDs.
- `build-gufo/`: source- and recipe-pinned Gufo build (Dockerfile,
  `openh264.spec` and `build-gufo.sh`, an alternative to
  `docker compose --profile gufo-build build gufo-build`).
- `download-models/`: one-shot Hugging Face fetcher image (Dockerfile
  and `fetch-models.sh`) built by the `download-gufo` profile; the
  projects' download profiles reuse it with `pull_policy: never`.
- `gufo_Qwen3.8-Flash-Next_Q4_K_XL/`, `gufo_Qwen4-35B-A3B_Q4_K_XL/`,
  `gufo_Qwen4-35B-A3B_Q6_K_XL/`, `gufo_Qwen4-35B-A3B_Q8_K_XL/`,
  `gufo_DeepSeek-V4.1-Flash_IQ2_XXS/` and
  `gufo_DeepSeek-V4.1-Flash_IQ1_M/`: the projects that serve the
  models, one per model and quant. Each has a one-shot `download` and a
  drafter-fetch profile plus `serve` and - for the Qwen projects -
  `serve-mtp`, the measured MTP configuration for that model. Flash-Next
  drafts with incoai's drafter; the Qwen4 projects draft with
  `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`, the pair pinned by the engine's
  own lock, and their `serve-mtp` drafts with the MTP head embedded in the
  quant's weights. DeepSeek V4.1 Flash has no MTP head at all: the two
  DeepSeek projects' `download-dspark` profiles fetch the DSpark block
  drafter that their `serve` uses, the only speculation mode the model
  has, and both stream the routed experts through the same 92 GiB cache
  (`IQ2_XXS` is the lock's 300.5 GB quant, `IQ1_M` the smaller 250.4 GB
  one with its 110.6 GB IQ4_NL Engram). The runtime image tag comes from
  `GUFO_RUNTIME_VERSION` and nothing is built inside them.
- [`tuned/strix-halo-performance/tuned.conf`](tuned/strix-halo-performance/tuned.conf): the host's TuneD profile.

## Model directories

`gufo-build` mounts `MODELS_DIR` and expects this tree (the same shards,
sidecar and MTP head the Flash-Next project fetches into its own tree,
minus the DFlash2 drafter - `gufo-build`'s engine predates it):

```text
Qwen3.8-Flash-Next-GGUF/
├── UD-Q4_K_XL/
│   ├── Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
│   ├── Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf
│   ├── Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf
│   └── Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf
├── MTP/
│   └── mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
└── mmproj-BF16.gguf
```

Source: [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66),
revision `f5d175de2cf7f720d45d6064019a81fcf056e986` - the pin every
project here reuses. With the Hugging Face CLI installed:

```bash
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision f5d175de2cf7f720d45d6064019a81fcf056e986 \
  --include 'mmproj-BF16.gguf' 'MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf' 'UD-Q4_K_XL/*' \
  --local-dir /srv/models/Qwen3.8-Flash-Next-GGUF
```

Every pinned file here is under the regular Hugging Face CDN's 50 GB
per-file cap, so the fetcher's default transport covers them; a larger file
(the DeepSeek Engram shards - 135.2 GB Q5_K in UD-IQ2_XXS, 110.6 GB IQ4_NL
in UD-IQ1_M - or an MXFP8 engram table) needs Xet and is handled by
`HF_HUB_DISABLE_XET=0` in the project that fetches it.

The DFlash2 drafter (`incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`, revision
`4f5a39be8f0a9e9a573ac9824251830a8f4096d9`) and the Qwen4 trees are
documented and fetched by the projects that use them. Set `HF_TOKEN` in a
project's `.env` for gated repositories; the repositories pinned here are
public. Downloads are resumable and land with your host user's ownership.

## Images

Gufo reads images and needs one extra file next to the text weights:
`mmproj-BF16.gguf`, 908 MB, at the model tree's repository root, passed
with `--mmproj /models/mmproj-BF16.gguf` (Gufo otherwise looks for that
name beside the first shard and one directory above it). A model tree
downloaded before these entries were added does not have it, and Gufo then
answers every image with `model does not support image input`.

The download profiles fetch it. To check what a running server actually
loaded, ask it - the list reports the modalities of the model in memory:

```bash
curl -s http://127.0.0.1:18080/v1/models \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["architecture"]["input_modalities"])'
```

`['text']` means the sidecar is missing or unreadable; `['text', 'image']`
means image parts work. Every Gufo service here sets `--max-request-bytes`
to an explicit 32 MiB: clients send images as base64 data URLs, and one
photo needs the allowance. On the frozen `ca42c1` engine the default is
8 MiB, so the override matters there; the 0.43.0 releases raised the
default to 128 MiB (#2021) and let a request's images share 3/4 of the
configured limit with a 20 MiB per-image cap. 32 MiB works on both: it
covers one base64 photo and caps request memory.

What the engine accepts, from the [Gufo server guide](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/docs/server.md#images):
PNG, JPEG or WebP, up to 32 megapixels each and 20 MiB plus 15 seconds of
downloading per request. `image_url` links must be public HTTPS - private
and loopback addresses are refused, so send data URLs. Arithmetic-coded and
lossless JPEG are rejected. Image tokens count toward the 262,144-token
context; `detail: "low"` scales an image to 512 × 512 pixels and uses at most
256 tokens. The Gufo sidecar adds about 0.9 GiB of resident weights on top of
the text model.

The September 28 measured request was text-only; image paths are not part
of those measured numbers.

## Configure and run

Clone this repository, then set the paths and host group IDs:

```bash
git clone https://github.com/orenaksakal/strix-halo-gufo-halogen-configs.git
cd strix-halo-gufo-halogen-configs
cp example.env .env
# Edit .env: model directory, UID/GID, and device group IDs.
id -u
id -g
stat -c %g /dev/kfd
stat -c %g /dev/dri/renderD128

# Once, builds hf-model-downloader:local for every project's downloads:
docker compose --profile download-gufo build download-gufo

# Once, the frozen source image (or: bash build-gufo/build-gufo.sh):
docker compose --profile gufo-build build gufo-build

# Serve the frozen comparison configuration:
docker compose --profile gufo-build up -d
curl --fail http://127.0.0.1:18080/ready
```

To serve Flash-Next, Qwen4 or DeepSeek V4.1 Flash on released runtimes,
use the per-model projects; `gufo-build` binds the same API port as their
serve profiles, so run one at a time (the two DeepSeek projects,
`gufo_DeepSeek-V4.1-Flash_IQ2_XXS` and `gufo_DeepSeek-V4.1-Flash_IQ1_M`,
additionally want `MODELS_DIR` on a fast NVMe drive and a `CACHE_DIR` of
their own, because their weights stream from disk). Readiness succeeds
once loading finishes; `docker compose logs -f` shows startup. Stop any
existing model server before using these services.
Both GPU devices belong to group 990 on the tested host, so `group_add` lists
that GID once. If the two `stat` commands return different GIDs on your host,
add the second numeric GID as another `group_add` entry in `docker-compose.yml`.

## Podman

The same Compose file works with Podman, either through `podman compose`
(it delegates to `podman-compose` or Docker Compose, whichever is installed)
or through Podman's Docker-compatible socket:

```bash
sudo systemctl enable --now podman.socket
export DOCKER_HOST=unix:///run/podman/podman.sock
docker compose --profile gufo-build build gufo-build
docker compose --profile gufo-build up -d
```

`build-gufo/build-gufo.sh` auto-detects Podman when Docker is absent;
override the choice with `CONTAINER_CLI=podman` or `CONTAINER_CLI=docker`.

For **rootless** Podman, run the service as your own host user instead of
mapping numeric IDs: set `HOST_UID=0`, `HOST_GID=0` and `GPU_GID=keep-groups`
in `.env`. `keep-groups` passes your host supplementary groups into the
container, so your account must already be in the `render` group that owns
`/dev/kfd`, and you must log out and back in after `usermod` so the systemd
user session picks the new group up. Rootless sessions can also cap
`memlock`; ROCm wants it unlimited, so raise it for your user session
(`DefaultLimitMEMLOCK=infinity` in `/etc/systemd/user.conf.d/`, then
re-login) if model loading fails with allocation errors.

## Exact measured request

The request below ran against the configuration the root `gufo-build`
profile (or the Flash-Next project's `serve-mtp`) reproduces. The service
defaults are not the complete benchmark configuration. The final easy
request explicitly set **low** reasoning effort and a 125,847-token maximum,
the remaining space after its 153-token prompt, and ended naturally. Gufo's
service default was 126,000; the explicit request overrides it.

```bash
curl http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-flash-next",
    "messages": [{"role": "user", "content": "Implement Python function merge_intervals(intervals). Input is a list of [start,end] closed integer intervals with start <= end. Return a new list sorted by start, merging overlapping OR touching intervals (e.g. [1,3] and [3,4] merge; [1,2] and [3,4] do not). Handle empty input, duplicates, negative endpoints, and zero-length intervals. Do not mutate the input. O(n log n) time. Return only the complete Python code in one python code block, using the standard library."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "seed": 12345,
    "chat_template_kwargs": {"enable_thinking": true},
    "reasoning_effort": "low",
    "max_tokens": 125847,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

## Actual TuneD host profile

The measured runs used one host profile:

```ini
[main]
summary=Accelerator performance compatible with Secure Boot kernel lockdown
include=accelerator-performance

# Kernel lockdown denies the parent's scheduler debugfs reads/writes.
[scheduler]
enabled=0
```

CPU governors were `performance`. The host boot parameters included:

```text
amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

These describe the measured host; they are not established prerequisites or a
universal tuning recipe. The shared 153-token benchmark does not measure bulk
prefill throughput or thermally steady-state behavior.

## Image identity

- Gufo official runtime image: every per-model project pins
  `GUFO_RUNTIME_VERSION=0.44.0` (released 2026-12-20), so all six run the
  same released tag. The floors differ, and they are what each project's
  README explains: 0.40.0 was the first build with the DFlash2 drafter and
  Qwen4 35B-A3B support, 0.41.0 adds the DFlash2 drafter for Qwen4 itself,
  the qwen4exp long-context fixes and DeepSeek V4.1 Flash (#1640), and
  `gufo_Qwen4-35B-A3B_Q8_K_XL` needs 0.41.0 for a second reason - its quant
  is the one `models.lock.json` ships as `qwen4-35b-a3b-q8`, and 0.40.0
  rejects that BF16 MTP block (gufo #1693).
  `gufo_Qwen4-35B-A3B_Q6_K_XL` was the last exception: its quant's routed
  experts need gufo #1822 (`3224d00`, 2026-12-09), which first reached a
  release in v0.42.0, so the project has moved off the `edge` digest it
  pinned onto the tag - see
  [that project's README](gufo_Qwen4-35B-A3B_Q6_K_XL/README.md#why-this-project-needed-0420).
  The Qwen projects ride 0.43.0 and 0.44.0 as pure tag bumps - their
  model locks are byte-identical from v0.41.0 through v0.44.0. The
  DeepSeek projects are the exception with content: 0.43.0 moved the
  engine's `deepseek41` lock to the 1214 weights release; both projects
  fetch 1214 files in their `download`/`download-dspark` profiles -
  UD-IQ2_XXS (~301 GB before the drafter, the lock's `deepseek41` entry)
  and UD-IQ1_M (~251 GB before the drafter, served by explicit path; see
  `gufo_DeepSeek-V4.1-Flash_IQ1_M/README.md`, "The model and its quant",
  and the UD-IQ2_XXS README, "Switching to the 1214 tree").
- Gufo source-built image observed locally (gufo-build profile):
  `sha256:ca42c1761cc900cd823961e58d9c02ee9bf86133`.
  This is a local image ID, not a public download. `docker compose --profile
  gufo-build build gufo-build` and `build-gufo/build-gufo.sh` both create the
  `gufo-local:ca42c1-rocm102` tag used by Compose. Source and recipe are pinned;
  Fedora/ROCm package resolution at build time can produce a different image digest.
- The build never contacts `ciscobinary.openh264.org` (Fedora's only openh264
  mirror, which refuses connections from some regions). It builds the same
  `libopenh264.so.8` soname from the pinned upstream v2.7.0 source archive and
  packages it with `build-gufo/openh264.spec`; the Fedora cisco-openh264
  repository is disabled in every package transaction.
