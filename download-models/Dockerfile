# One-shot Hugging Face fetcher. Downloads the file list given in the
# HF_REPO/HF_REVISION/HF_INCLUDE environment variables into the bind-mounted
# TARGET_DIR. Used by the download profile:
#   docker compose --profile download build
#   docker compose --profile download up

FROM python:3.13-slim

# Pinned for reproducibility; hf-xet is Hugging Face's accelerated transport,
# the only path for files past the regular CDN's 50 GB cap. It is installed
# here and switched off by fetch-models.sh's HF_HUB_DISABLE_XET default, so
# the "Install hf_xet" error this can produce is never a missing package.
ARG HUGGINGFACE_HUB_VERSION=2.8.0
RUN pip install --no-cache-dir "huggingface_hub[hf-xet]==${HUGGINGFACE_HUB_VERSION}"

COPY fetch-models.sh /usr/local/bin/fetch-models.sh
ENTRYPOINT ["/usr/local/bin/fetch-models.sh"]
