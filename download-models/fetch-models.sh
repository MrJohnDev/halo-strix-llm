#!/bin/sh
# Downloads $HF_INCLUDE (space-separated paths or globs) from $HF_REPO at
# $HF_REVISION into $TARGET_DIR. Set HF_TOKEN for gated repositories. The
# pip/user cache stays in HOME (/tmp), outside the mounted model tree; the
# metadata in TARGET_DIR/.cache/huggingface is hf's own and must persist.
set -eu
: "${HF_REPO:?Set HF_REPO to a Hugging Face repository id}"
: "${HF_REVISION:?Set HF_REVISION to a tag, branch, or full commit}"
: "${HF_INCLUDE:?Set HF_INCLUDE to space-separated file paths or globs}"
: "${TARGET_DIR:?Set TARGET_DIR to the download destination}"
if [ ! -d "$TARGET_DIR" ]; then
    echo "TARGET_DIR $TARGET_DIR is missing; mount the destination directory" >&2
    exit 1
fi
HOME="${HOME:-/tmp}"
# Regional reachability of the Xet transfer CDN (transfer.xethub.hf.co) is
# uneven; default to the regular HTTPS CDN. Override with HF_HUB_DISABLE_XET=0
# where it is reachable. Explicit timeouts make stalled connections fail with
# a message instead of hanging silently before any progress is shown.
#
# The regular CDN has a hard 50 GB per-file cap (huggingface_hub's
# MAX_HTTP_DOWNLOAD_SIZE, not configurable), so a file larger than that only
# downloads over Xet. With this default it aborts at once with "The file is
# too large to be downloaded using the regular download method. Install
# hf_xet with pip install hf_xet for xet-powered downloads" - ignore the
# second sentence: this image installs hf-xet with huggingface_hub, the
# script is what turns it off, so the fix is HF_HUB_DISABLE_XET=0, not pip.
# Files already on disk resume normally (the cap applies only to a transfer
# starting from zero), and Xet writes byte-identical files. With Xet on the
# chunk cache is HOME/xet - /tmp in these containers - so export HF_XET_CACHE
# to a disk path if /tmp is small. The 135.2 GB (UD-IQ2_XXS Q5_K) and
# 110.6 GB (UD-IQ1_M IQ4_NL) DeepSeek Engram shards and the 202.8 GB MXFP8
# table are the files this concerns; every other pin here is under the cap.
HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-30}"
HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DISABLE_XET HF_HUB_DOWNLOAD_TIMEOUT HF_HUB_ETAG_TIMEOUT
echo "fetching ${HF_REPO}@${HF_REVISION}: ${HF_INCLUDE} -> ${TARGET_DIR}"
# set -f keeps * in HF_INCLUDE literal for hf instead of globbing the CWD.
set -f
# One invocation per pattern: huggingface_hub 2.x misreads glob patterns when
# the same --include list also carries literal paths, fetching them verbatim.
for pattern in $HF_INCLUDE; do
    hf download "$HF_REPO" --revision "$HF_REVISION" \
        --include "$pattern" --local-dir "$TARGET_DIR"
done
