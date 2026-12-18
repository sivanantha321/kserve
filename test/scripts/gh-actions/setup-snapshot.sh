#!/bin/bash

# Copyright 2026 The KServe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Installs the NVIDIA Snapshot operator into the current cluster.
# With SNAPSHOT_CRDS_ONLY=true only the CRDs are applied, which is enough for the
# cluster_cpu checkpoint tests: they check the rendered SnapshotJob, not a capture.
#
# Env: SNAPSHOT_VERSION        release of ai-dynamo/snapshot (default: 0.3.2)
#      SNAPSHOT_NS             namespace for the operator (default: snapshot)
#      SNAPSHOT_CRDS_ONLY      apply only the CRDs (default: false)
#      SNAPSHOT_STORAGE_CLASS  RWX storage class for the default store (full install only)

set -o errexit
set -o nounset
set -o pipefail

SNAPSHOT_VERSION="${SNAPSHOT_VERSION:-0.3.2}"
SNAPSHOT_NS="${SNAPSHOT_NS:-snapshot}"
SNAPSHOT_CRDS_ONLY="${SNAPSHOT_CRDS_ONLY:-false}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${SNAPSHOT_CRDS_ONLY}" == "true" ]]; then
  kubectl apply --server-side -f "${SCRIPT_DIR}/../../crds/nvidia.com_snapshot.yaml"
  kubectl wait --for=condition=Established --timeout=60s \
    crd/snapshotjobs.nvidia.com crd/podsnapshots.nvidia.com crd/podsnapshotcontents.nvidia.com
  exit 0
fi

: "${SNAPSHOT_STORAGE_CLASS:?SNAPSHOT_STORAGE_CLASS must name an RWX storage class}"

helm upgrade --install snapshot oci://ghcr.io/ai-dynamo/snapshot/snapshot \
  --version "${SNAPSHOT_VERSION}" \
  --namespace "${SNAPSHOT_NS}" --create-namespace \
  --set storage.pvc.storageClassName="${SNAPSHOT_STORAGE_CLASS}" \
  --wait --timeout 10m
