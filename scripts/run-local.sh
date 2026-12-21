#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "${ACCEPT_EULA:-}" != Y ]]; then
    echo 'Set ACCEPT_EULA=Y after reading the NVIDIA license linked in README.md.' >&2
    exit 1
fi
image="${SO101_IMAGE:-so101-course:0.1}"
if ! docker image inspect "$image" >/dev/null 2>&1; then
    echo "Course image '$image' is missing. Build it once with: docker build -t so101-course:0.1 ." >&2
    exit 1
fi
mkdir -p data runs
docker_command=(docker run --runtime=nvidia --gpus "device=${GPU_INDEX:-0}")
if [[ "${SO101_GPU_MODE:-toolkit}" == direct ]]; then
    docker_command=(python3 scripts/direct_gpu.py "${GPU_INDEX:-0}")
fi
policy_mounts=()
if [[ -n "${SO101_POLICY_WORKSPACE:-}" ]]; then
    policy_workspace="$(cd -- "$SO101_POLICY_WORKSPACE" && pwd -P)"
    policy_python="$policy_workspace/.venv/bin/python"
    if [[ ! -x "$policy_python" ]]; then
        echo "Host policy Python is not executable: $policy_python" >&2
        exit 1
    fi
    # uv virtualenvs link to a standalone interpreter outside the workspace.
    # Mount both the editable LeRobot source and the interpreter read-only.
    interpreter="$(readlink -f -- "$policy_python")"
    interpreter_root="$(dirname -- "$(dirname -- "$interpreter")")"
    policy_mounts=(-v "$policy_workspace:$policy_workspace:ro")
    if [[ "$interpreter_root" != "$policy_workspace" && "$interpreter_root" != "$policy_workspace/"* ]]; then
        policy_mounts+=(-v "$interpreter_root:$interpreter_root:ro")
    fi
    interpreter_link="$(readlink -- "$policy_python" || true)"
    if [[ "$interpreter_link" == /* ]]; then
        interpreter_alias="$(dirname -- "$(dirname -- "$interpreter_link")")"
        if [[ "$interpreter_alias" != "$interpreter_root" ]]; then
            policy_mounts+=(-v "$interpreter_root:$interpreter_alias:ro")
        fi
    fi
    case "${1:-}" in
        collect|evaluate|evaluate-colors)
            set -- "$@" --policy-python "$policy_python" ;;
        *)
            echo 'SO101_POLICY_WORKSPACE is supported for collect/evaluate/evaluate-colors.' >&2
            exit 1 ;;
    esac
fi
# Mount the checkout over the image's source tree so code edits are live.
exec "${docker_command[@]}" --rm --shm-size=2g \
    -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e OMNI_KIT_ALLOW_ROOT=1 \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e PRIVACY_CONSENT="${PRIVACY_CONSENT:-N}" \
    -e XDG_CACHE_HOME=/opt/so101/data/cache -e PYTHONPATH=/opt/so101 \
    -e TOKENIZERS_PARALLELISM=false \
    -v "$PWD:/opt/so101" \
    "${policy_mounts[@]}" \
    --workdir /opt/so101 --entrypoint /opt/so101/scripts/entrypoint.sh \
    "$image" "$@"
