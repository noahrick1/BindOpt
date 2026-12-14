# BindOpt core image: the complete `bindopt` environment (environment.yml) and nothing else.
#
#   docker pull ghcr.io/noahrick1/bindopt:latest
#   apptainer pull bindopt.sif docker://ghcr.io/noahrick1/bindopt:latest      # or singularity
#
# What is NOT in the image, on purpose:
#   * the BindOpt code      -> your git checkout, bind-mounted at run time (so a code change never
#                              needs a rebuild; the image changes only when environment.yml does)
#   * model weights (~9 GB) -> $BL_CACHE on the host (python pipeline/fetch_weights.py, or `bindopt weights`)
#   * FoldX / PyRosetta     -> licensed; mount your own copy (sites.<site>.foldx_binary)
# The CUDA runtime comes with the torch wheels (cu124), so the host only needs an NVIDIA driver >= 525
# (`--nv` for apptainer/singularity, `--gpus all` for docker).
FROM ubuntu:22.04

LABEL org.opencontainers.image.source="https://github.com/noahrick1/BindOpt" \
      org.opencontainers.image.description="BindOpt core environment (ESM-IF, ProteinMPNN, ThermoMPNN, ESM-2, AntiBERTa2, AbNatiV)" \
      org.opencontainers.image.licenses="NOASSERTION"

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl bzip2 git procps \
 && rm -rf /var/lib/apt/lists/*

# micromamba: a single static binary that reads environment.yml (conda + pip parts)
ARG MAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/latest
RUN curl -fsSL "$MAMBA_URL" | tar -xj -C /usr/local bin/micromamba

COPY environment.yml /tmp/environment.yml
RUN micromamba create -y -p /opt/env -f /tmp/environment.yml \
 && micromamba clean -a -y \
 && rm -rf /root/.cache /tmp/environment.yml

# The env's own libstdc++ must win over the host's (the old system one lacks GLIBCXX_3.4.29).
ENV PATH=/opt/env/bin:$PATH \
    LD_LIBRARY_PATH=/opt/env/lib \
    BL_PYTHON=/opt/env/bin/python \
    BL_IN_CONTAINER=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /work
CMD ["python", "--version"]
