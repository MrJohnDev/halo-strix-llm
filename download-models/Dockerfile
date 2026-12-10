# One-shot Hugging Face fetcher. Downloads the file list given in the
# HF_REPO/HF_REVISION/HF_INCLUDE environment variables into the bind-mounted
# TARGET_DIR. Used by the download profile:
#   docker compose --profile download build
#   docker compose --profile download up

FROM python:3.13-slim

# Pinned for reproducibility; hf-xet is Hugging Face's accelerated transport.
ARG HUGGINGFACE_HUB_VERSION=2.7.0
RUN pip install --no-cache-dir "huggingface_hub[hf-xet]==${HUGGINGFACE_HUB_VERSION}"

COPY fetch-models.sh /usr/local/bin/fetch-models.sh
ENTRYPOINT ["/usr/local/bin/fetch-models.sh"]
