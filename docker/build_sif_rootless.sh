#!/bin/bash
# Build a Singularity/Apptainer SIF of the core image WITHOUT root or fakeroot (e.g. on a cluster).
# It mirrors docker/Dockerfile: ubuntu:22.04 + the conda env from environment.yml at /opt/env.
# For releases use the Dockerfile via CI (.github/workflows/image.yml); this is for local testing.
#
#   bash docker/build_sif_rootless.sh [WORKDIR]      # default WORKDIR=$PWD/core_build ; needs ~25 GB free
#   -> WORKDIR/bindopt-core.sif   (use with: bindopt run --container WORKDIR/bindopt-core.sif)
#
# Needs: singularity or apptainer, a conda on PATH (only to fetch micromamba), internet.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="$(realpath -m "${1:-$PWD/core_build}")"
RT="$(command -v apptainer || command -v singularity)" || { echo "need apptainer or singularity" >&2; exit 1; }
export SINGULARITY_TMPDIR="$W/tmp" APPTAINER_TMPDIR="$W/tmp"
export SINGULARITY_CACHEDIR="$W/cache" APPTAINER_CACHEDIR="$W/cache"
mkdir -p "$W/tmp" "$W/opt_env"
ts(){ echo "[$(date +%H:%M:%S)] $*"; }
if [ ! -x "$W/mm/bin/micromamba" ]; then
  ts "micromamba via host conda"; conda create -y -q -p "$W/mm" -c conda-forge --override-channels micromamba
fi
if [ ! -d "$W/rootfs/etc" ]; then
  ts "ubuntu:22.04 sandbox"; "$RT" build --sandbox --force "$W/rootfs" docker://ubuntu:22.04
fi
CA="${BL_CA_BUNDLE:-/etc/pki/tls/certs/ca-bundle.crt}"; [ -f "$CA" ] || CA=/etc/ssl/certs/ca-certificates.crt
ts "creating the env at /opt/env (same command as the Dockerfile)"
"$RT" exec --cleanenv --bind "$W/opt_env:/opt/env" --bind "$W/mm/bin/micromamba:/usr/local/bin/micromamba:ro" \
  --bind "$REPO/environment.yml:/tmp/environment.yml:ro" --bind "$(dirname "$CA"):$(dirname "$CA"):ro" "$W/rootfs" bash -c "
  set -e
  export PATH=/opt/env/bin:\$PATH SSL_CERT_FILE=$CA REQUESTS_CA_BUNDLE=$CA CURL_CA_BUNDLE=$CA GIT_SSL_CAINFO=$CA HOME=/tmp/h MAMBA_ROOT_PREFIX=/tmp/mroot
  mkdir -p \$HOME
  micromamba create -y -p /opt/env -f /tmp/environment.yml
  micromamba clean -a -y"
ts "env built: $(du -sh "$W/opt_env" | cut -f1)"
chmod -R u+w "$W/rootfs/opt" 2>/dev/null || true
rm -rf "${W:?}/rootfs/opt/env"; mv "$W/opt_env" "$W/rootfs/opt/env"
# stale helper links from the sandbox make the SIF pack fail ("symlinkat ... file exists")
for l in singularity environment .exec .run .shell .test; do rm -f "${W:?}/rootfs/$l"; done
mkdir -p "$W/rootfs/.singularity.d/env"
cat > "$W/rootfs/.singularity.d/env/90-bindopt.sh" <<'ENVEOF'
export PATH=/opt/env/bin:$PATH
export LD_LIBRARY_PATH=/opt/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export BL_PYTHON=/opt/env/bin/python BL_IN_CONTAINER=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
ENVEOF
ts "building the SIF"
"$RT" build --force "$W/bindopt-core.sif" "$W/rootfs"
ts "done: $(ls -la "$W/bindopt-core.sif")"
