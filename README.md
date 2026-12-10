# Gufo / Halogen service configurations for Strix Halo

These are the **tested runtime settings** from the September 28, 2026 comparison,
packaged as Docker Compose services. The measured runs used direct `docker run`.
The inference settings here match those runs; Compose adds service restart/log
rotation policy, uses the model alias `qwen3.8-flash-next`, and publishes port 18080.

The tuning pass was small: Gufo MTP ceilings 4/7 and Halogen prefill arenas 4K/8K.
It selected MTP-4 and an 8K arena. This is a reproducible configuration, not a
claim of globally optimal tuning. Calibration preceded the final version update.

Upstream projects: [Gufo](https://github.com/gufo-org/gufo) ·
[Gufo toolboxes](https://github.com/gufo-org/toolboxes) ·
[Halogen](https://github.com/peonist-ai/halogen-flash-server) ·
[Strix Halo Toolboxes](https://github.com/kyuz0/amd-strix-halo-toolboxes).

## Hardware and engine settings

Framework Desktop, Ryzen AI Max+ 395 / Radeon 8060S, 128 GB shared RAM,
Ubuntu 26.04, 512 MiB firmware UMA carve-out.

| Setting | Gufo | Halogen |
| --- | --- | --- |
| Version tested | `982bffea86fd5568759a420c4808c5b2123161c8`, ROCm 10.2 | `0.21.0` |
| Target weights | Same four `UD-Q4_K_XL` GGUF shards | Same four `UD-Q4_K_XL` GGUF shards converted |
| Total context per request | 126,000 tokens | 126,000 tokens |
| Concurrent sessions | 3 | 3 |
| Shared context pool | Engine-managed session state | 378,624 positions, shrinking disabled |
| Speculation | DFlash2 drafter in `gufo`; adaptive MTP, ceiling 4 in `gufo-build` (the measured run) | Default MTP depth 2 and adaptive policy |
| Prefill tuning | Engine defaults | 8,192-token arena and chunk |
| Sampling defaults | Temperature 1.0, top-p 0.95, top-k 20 | Same |
| Thinking | On | On; automatic answer reserve disabled |
| Live prompt cache | On | On |
| Persistent prompt cache | Off in this comparison | Off in this comparison |

The engines require different compatible MTP heads. Halogen repacks the same
target GGUF in RAM; this configuration does not use Halogen's native checkpoint.
126K is **input + reasoning + answer**, not 126K input plus an output allowance.
Three configured sessions describes capacity; the final easy test was a single
request, not three simultaneously full contexts.

These were the latest upstream versions checked at **2026-09-28 02:24 UTC**.
The pinned references reproduce that point in time. Gufo v0.39.0 was exactly
the revision the source build pins; the newer v0.40.0 (2026-12-04) adds the
DFlash2 drafter for Flash-Next and Qwen4 35B-A3B support, and v0.41.0
(2026-12-08) runs that drafter on Qwen4 too (+8-10% over its built-in MTP
head) and fixes the qwen4exp rotary embeddings from position 131,072, so the
`gufo` profile now runs the official `ghcr.io/gufo-org/toolboxes` image at
`0.41.0` with `--speculative dflash2` - upstream's recommended mode, +5%
greedy and +11% sampled decode over MTP for one user and +10-22% at 4-8
users - while the `gufo-build` profile keeps the frozen source revision and
the measured MTP-4 configuration.

## Files

- `docker-compose.yml`: services selectable by profile (`gufo`,
  `gufo-build`, `halogen`, plus the one-shot `download-gufo`,
  `download-dflash2` and `download-halogen` profiles).
- `example.env`: local paths and numeric device-group IDs.
- `build-gufo/`: source- and recipe-pinned Gufo build (Dockerfile,
  `openh264.spec` and `build-gufo.sh`, an alternative to
  `docker compose --profile gufo-build build gufo-build`).
- `download-models/`: one-shot Hugging Face fetcher image (Dockerfile and
  `fetch-models.sh`) behind the separate `download-gufo` and
  `download-halogen` profiles.
- `gufo_Qwen3.8-Flash-Next_Q4_K_XL/`, `gufo_Qwen4-35B-A3B_Q4_K_XL/`,
  `gufo_Qwen4-35B-A3B_Q6_K_XL/`: standalone Gufo-runtime-only projects,
  one per model and quant. Each has a one-shot `download` and
  `download-dflash2` profile plus `serve` (DFlash2) and `serve-mtp` (the
  measured MTP configuration for that model). Flash-Next drafts with
  incoai's drafter; the Qwen4 projects draft with
  `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`, the pair pinned by the engine's
  own lock, and their `serve-mtp` drafts with the MTP head embedded in the
  quant's weights. The runtime image tag comes from
  `GUFO_RUNTIME_VERSION` and nothing is built inside them.
- [`tuned/strix-halo-performance/tuned.conf`](tuned/strix-halo-performance/tuned.conf): the host's TuneD profile.

## Model directories

Set `MODELS_DIR` to this tree:

```text
Qwen3.8-Flash-Next-GGUF/
├── UD-Q4_K_XL/
│   ├── Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
│   ├── Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf
│   ├── Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf
│   └── Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf
├── DFlash2/
│   └── Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf
├── MTP/
│   └── mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
└── mmproj-BF16.gguf
```

Source: [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66),
revision `f5d175de2cf7f720d45d6064019a81fcf056e986`. The DFlash2 drafter
comes from [`incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF),
revision `4f5a39be8f0a9e9a573ac9824251830a8f4096d9`; the `gufo` profile
drafts with it, the `gufo-build` profile drafts with the MTP head.

Set `HALOGEN_MODELS_DIR` to the directory the halogen service mounts at
`/models`. It must contain the checkpoint whose name `HALOGEN_CHECKPOINT`
in `docker-compose.yml` points to, the MTP head `qwen38-flash-next-mtp.hgn`,
the vision tower `qwen38-flash-next-vision.hgn` (which `HALOGEN_VISION_TOWER=1`
finds beside the checkpoint and uses to accept image input), and the complete
`tokenizer/` directory. The head, vision tower and tokenizer come from
[`peonist-ai/halogen-qwen3.8-flash-next`](https://huggingface.co/peonist-ai/halogen-qwen3.8-flash-next/tree/3cd2e5fd0d894bcbaa1986a1d7068e7b9064ef29),
revision `3cd2e5fd0d894bcbaa1986a1d7068e7b9064ef29` (HEAD as checked
2026-12-10; the MTP head, vision tower and tokenizer are byte-identical to
the previous pin `6bee31c0` - the newer commits add native checkpoints and
draft heads the GGUF path used here does not read); keep
`HALOGEN_CHECKPOINT` in sync with the checkpoint file you place there.

With the Hugging Face CLI installed, the corresponding downloads are:

```bash
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision f5d175de2cf7f720d45d6064019a81fcf056e986 \
  --include 'mmproj-BF16.gguf' 'MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf' 'UD-Q4_K_XL/*' \
  --local-dir /srv/models/Qwen3.8-Flash-Next-GGUF

hf download incoai/Qwen3.8-Flash-Next-DFlash2-GGUF \
  --revision 4f5a39be8f0a9e9a573ac9824251830a8f4096d9 \
  --include 'Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf' \
  --local-dir /srv/models/Qwen3.8-Flash-Next-GGUF/DFlash2

hf download peonist-ai/halogen-qwen3.8-flash-next \
  --revision 3cd2e5fd0d894bcbaa1986a1d7068e7b9064ef29 \
  --include 'qwen38-flash-next-mtp.hgn' 'qwen38-flash-next-vision.hgn' 'tokenizer/*' \
  --local-dir /srv/models/halogen-models
```

The same downloads run inside a container, into the directories `.env`
mounts, without installing anything on the host. Each tree has its own
profile:

```bash
# Gufo GGUF shards, MTP head and vision sidecar, into MODELS_DIR:
docker compose --profile download-gufo up --build

# DFlash2 drafter (~0.3 GB) for the gufo service, into MODELS_DIR/DFlash2:
docker compose --profile download-dflash2 up

# halogen MTP head, vision tower and tokenizer, into HALOGEN_MODELS_DIR:
docker compose --profile download-halogen up --build
```

Each service fetches the revision pinned above once and exits. Set
`HF_TOKEN` in `.env` for gated repositories; the repositories pinned
here are public. Files land with your host user's ownership, and
re-running resumes partial downloads.

## Images

Both engines read images, and each needs one extra file next to the text
weights. A model tree downloaded before these entries were added does not
have it, and Gufo then answers every image with `model does not support image
input`.

| Engine | Vision file | How the service enables it |
| --- | --- | --- |
| Gufo | `mmproj-BF16.gguf`, 908 MB, repository root | `--mmproj /models/mmproj-BF16.gguf`; Gufo otherwise looks for that name beside the first shard and one directory above it |
| Halogen | `qwen38-flash-next-vision.hgn`, 898 MB | `HALOGEN_VISION_TOWER=1`, which finds the tower beside `HALOGEN_CHECKPOINT` |

The two download profiles fetch them. To check what a running server actually
loaded, ask it - the list reports the modalities of the model in memory:

```bash
curl -s http://127.0.0.1:18080/v1/models \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["architecture"]["input_modalities"])'
```

`['text']` means the sidecar is missing or unreadable; `['text', 'image']`
means image parts work. The Gufo profiles also raise `--max-request-bytes`
from the 8 MiB default to 32 MiB: clients send images as base64 data URLs, and
the engine's own allowance of 20 MiB of encoded image data per request already
inflates past 8 MiB, which returns `413`.

What the engines accept, from the [Gufo server guide](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/docs/server.md#images):
PNG, JPEG or WebP, up to 32 megapixels each and 20 MiB plus 15 seconds of
downloading per request. `image_url` links must be public HTTPS - private and
loopback addresses are refused, so send data URLs. Arithmetic-coded and
lossless JPEG are rejected. Image tokens count toward the 262,144-token
context; `detail: "low"` scales an image to 512 × 512 pixels and uses at most
256 tokens. The Gufo sidecar adds about 0.9 GiB of resident weights on top of
the text model.

The September 28 comparison was a text-only request; image paths are not part
of those measured numbers.

## Configure and run

Clone this repository, then set the paths and host group IDs:

```bash
git clone https://github.com/orenaksakal/strix-halo-gufo-halogen-configs.git
cd strix-halo-gufo-halogen-configs
cp example.env .env
# Edit .env: model directories, UID/GID, and device group IDs.
id -u
id -g
stat -c %g /dev/kfd
stat -c %g /dev/dri/renderD128

docker compose --profile gufo pull           # official Gufo runtime image
docker compose --profile download-dflash2 up # one-time drafter fetch (see Model directories)
docker compose --profile gufo-build build gufo-build   # or: bash build-gufo/build-gufo.sh
docker compose --profile halogen pull
docker compose --profile gufo --profile gufo-build --profile halogen config --quiet

# Start Gufo (official image):
docker compose --profile gufo up -d
curl --fail http://127.0.0.1:18080/ready

# The source-built variant uses its own profile once built:
docker compose --profile gufo-build up -d

# Switch to Halogen, releasing Gufo's model memory first:
docker compose --profile gufo --profile gufo-build --profile halogen down
docker compose --profile halogen up -d
curl --fail http://127.0.0.1:18080/health
```

Select one engine at a time on this 128 GB host; `gufo`, `gufo-build`, and
`halogen` all bind the same API port. Readiness succeeds once loading
finishes; `docker compose logs -f` shows startup. Both profiles use the same
loopback API port. Stop any existing model server before using these services.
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
docker compose --profile gufo pull
docker compose --profile gufo up -d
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

The service defaults are not the complete benchmark configuration. The final easy
request explicitly set **low** reasoning effort and a 125,847-token maximum,
the remaining space after its 153-token prompt. Both engines ended naturally.
Gufo's service default was 126,000; Halogen's default was 32,768 with a 126,000
cap. The explicit request overrides both defaults. `HALOGEN_MAX_TOK=8192` sizes
prefill scratch; it is not a generation limit.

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

Both engines ran on the same host profile:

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

- Gufo official runtime image (default `gufo` profile):
  `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.41.0` (released 2026-12-08;
  0.40.0 was the first build with the DFlash2 drafter and Qwen4 35B-A3B
  support, 0.41.0 adds the DFlash2 drafter for Qwen4 itself and the
  qwen4exp long-context fixes). It is two engine revisions ahead of the
  frozen source build; only the `gufo-build` profile still reproduces
  revision `ca42c1761cc900cd823961e58d9c02ee9bf86133` with the measured
  MTP-4 serve flags.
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
- Halogen public image:
  `ghcr.io/peonist-ai/halogen-flash-server@0.21.0`.
