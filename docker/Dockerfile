# Minimal SVM image: git, uv, gcc (Triton JIT), EGL/GL (mujoco import). Python, torch
# and CUDA libs come from uv into the mounted repo (.venv-docker) and uv cache.
FROM ubuntu:24.04

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /usr/local/bin/

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates libegl1 libgl1 gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

# graphics: injects the NVIDIA EGL driver, needed by `import mujoco` with MUJOCO_GL=egl
ENV UV_PROJECT_ENVIRONMENT=/workspace/SuperVisualMimic/.venv-docker \
    UV_PYTHON_INSTALL_DIR=/root/.cache/uv/python \
    UV_LINK_MODE=copy \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

WORKDIR /workspace/SuperVisualMimic
