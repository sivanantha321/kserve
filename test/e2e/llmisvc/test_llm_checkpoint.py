# Copyright 2026 The KServe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Checkpoint/restore e2e tests.

All tests need the checkpoint feature gate. cluster_cpu tests need only the Snapshot
CRDs (test/scripts/gh-actions/setup-snapshot.sh with SNAPSHOT_CRDS_ONLY=true) and check
admission and the rendered SnapshotJob. cluster_nvidia tests need the full Snapshot
install and CHECKPOINT_VLLM_CUDA_IMAGE, and capture and restore for real.
Services use v1alpha2 because v1alpha1 conversion drops spec.checkpoint.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import pytest
from kserve import KServeClient, constants
from kubernetes import client

from .fixtures import inject_k8s_proxy
from .logging import log_execution
from .test_llm_inference_service import wait_for

PLURAL = "llminferenceservices"
VERSION = "v1alpha2"
SNAPSHOT_GROUP = "nvidia.com"
SNAPSHOT_VERSION = "v1alpha1"
ROLE_LABEL = "serving.kserve.io/checkpoint-role"
HASH_ANNOTATION = "serving.kserve.io/checkpoint-compatibility-hash"
RESTORE_FROM_ANNOTATION = "nvidia.com/restore-from"

CHECKPOINT_VLLM_CUDA_IMAGE = os.environ.get("CHECKPOINT_VLLM_CUDA_IMAGE", "")
CHECKPOINT_MODEL_URI = os.environ.get("CHECKPOINT_MODEL_URI", "hf://Qwen/Qwen3-0.6B")
CHECKPOINT_MODEL_NAME = os.environ.get("CHECKPOINT_MODEL_NAME", "Qwen/Qwen3-0.6B")

requires_cuda_image = pytest.mark.skipif(
    not CHECKPOINT_VLLM_CUDA_IMAGE, reason="CHECKPOINT_VLLM_CUDA_IMAGE is not set"
)


def _kserve_client() -> KServeClient:
    inject_k8s_proxy()
    return KServeClient(
        config_file=os.environ.get("KUBECONFIG", "~/.kube/config"),
        client_configuration=client.Configuration(),
    )


def _service(
    name: str,
    namespace: str,
    checkpoint: Dict[str, Any],
    image: str = "vllm/vllm-openai:latest",
    gpus: Optional[str] = None,
) -> Dict[str, Any]:
    resources: Dict[str, Any] = {"requests": {"cpu": "1", "memory": "2Gi"}}
    if gpus:
        resources = {
            "limits": {"nvidia.com/gpu": gpus},
            "requests": {"nvidia.com/gpu": gpus, "cpu": "4", "memory": "32Gi"},
        }
    return {
        "apiVersion": f"{constants.KSERVE_GROUP}/{VERSION}",
        "kind": "LLMInferenceService",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {
            "model": {"uri": CHECKPOINT_MODEL_URI, "name": CHECKPOINT_MODEL_NAME},
            "replicas": 1,
            "checkpoint": checkpoint,
            "router": {"scheduler": {}, "route": {}, "gateway": {}},
            "template": {
                "containers": [
                    {
                        "name": "main",
                        "image": image,
                        "command": ["vllm", "serve"],
                        "resources": resources,
                    }
                ]
            },
        },
    }


def _create(kserve_client: KServeClient, body: Dict[str, Any]) -> None:
    kserve_client.api_instance.create_namespaced_custom_object(
        constants.KSERVE_GROUP, VERSION, body["metadata"]["namespace"], PLURAL, body
    )


def _get(kserve_client: KServeClient, name: str, namespace: str) -> Dict[str, Any]:
    return kserve_client.api_instance.get_namespaced_custom_object(
        constants.KSERVE_GROUP, VERSION, namespace, PLURAL, name
    )


def _wait_for_checkpoint_condition(
    kserve_client: KServeClient,
    name: str,
    namespace: str,
    status: str,
    reason: Optional[str] = None,
    timeout: float = 120,
) -> Dict[str, Any]:
    def assertion():
        svc = _get(kserve_client, name, namespace)
        conds = {c["type"]: c for c in svc.get("status", {}).get("conditions", [])}
        cond = conds.get("CheckpointReady")
        assert cond is not None, "CheckpointReady condition is not set"
        assert cond["status"] == status, f"CheckpointReady: {cond}"
        if reason is not None:
            assert cond.get("reason") == reason, f"CheckpointReady: {cond}"
        return svc

    return wait_for(assertion, timeout=timeout, interval=2)


def _snapshot_jobs(name: str, namespace: str):
    return client.CustomObjectsApi().list_namespaced_custom_object(
        SNAPSHOT_GROUP,
        SNAPSHOT_VERSION,
        namespace,
        "snapshotjobs",
        label_selector=f"app.kubernetes.io/name={name},{ROLE_LABEL}=main",
    )["items"]


def _wait_for_snapshot_job(name: str, namespace: str, timeout: float = 120):
    def assertion():
        jobs = _snapshot_jobs(name, namespace)
        assert len(jobs) == 1, f"SnapshotJobs: {[j['metadata']['name'] for j in jobs]}"
        return jobs[0]

    return wait_for(assertion, timeout=timeout, interval=2)


def _deployment(name: str, namespace: str, timeout: float = 120):
    apps = client.AppsV1Api()

    def assertion():
        try:
            return apps.read_namespaced_deployment(f"{name}-kserve", namespace)
        except client.rest.ApiException as e:
            assert e.status != 404, f"deployment {namespace}/{name}-kserve not found"
            raise

    return wait_for(assertion, timeout=timeout, interval=2)


@pytest.mark.llmisvc_checkpoint
@pytest.mark.cluster_cpu
@pytest.mark.parametrize(
    "checkpoint,expected",
    [
        pytest.param(
            {"enabled": True, "snapshotRef": {"name": "s"}, "captureTimeout": "10m"},
            "captureTimeout",
            id="snapshot-ref-rejects-capture-timeout",
        ),
        pytest.param(
            {"enabled": True, "checkpointRetryLimit": 11},
            "checkpointRetryLimit",
            id="rejects-retry-limit-above-10",
        ),
        pytest.param(
            {"enabled": True, "startupPolicy": "Later"},
            "startupPolicy",
            id="rejects-unknown-startup-policy",
        ),
    ],
)
@log_execution
def test_checkpoint_admission(test_namespace, checkpoint, expected):
    kserve_client = _kserve_client()
    body = _service("ckpt-admission", test_namespace, checkpoint)

    with pytest.raises(client.rest.ApiException) as exc_info:
        _create(kserve_client, body)

    assert exc_info.value.status == 422, exc_info.value
    assert expected in exc_info.value.body, exc_info.value.body


@pytest.mark.llmisvc_checkpoint
@pytest.mark.cluster_cpu
@log_execution
def test_checkpoint_renders_snapshot_job(test_namespace):
    """WaitForCheckpoint creates a capture job and holds the workload at zero replicas."""
    kserve_client = _kserve_client()
    name = "ckpt-render"
    _create(
        kserve_client,
        _service(
            name,
            test_namespace,
            {
                "enabled": True,
                "startupPolicy": "WaitForCheckpoint",
                "captureTimeout": "20m",
            },
        ),
    )

    svc = _wait_for_checkpoint_condition(
        kserve_client, name, test_namespace, "False", "CaptureInProgress"
    )
    hash_ = svc["status"]["checkpoints"]["main"]["compatibilityHash"]

    job = _wait_for_snapshot_job(name, test_namespace)
    assert job["metadata"]["name"] == f"{name}-main-ckpt-{hash_[:10]}"
    spec = job["spec"]
    assert spec["activeDeadlineSeconds"] == 1200
    assert spec["podTemplate"]["metadata"]["labels"] == {
        "app.kubernetes.io/part-of": "llminferenceservice",
        "app.kubernetes.io/name": name,
        ROLE_LABEL: "main",
    }
    template = spec["podSnapshotTemplate"]
    assert template["targetContainers"] == ["main"]
    assert template["metadata"]["annotations"] == {HASH_ANNOTATION: hash_}
    probe = template["containers"][0]["checkpointReadinessProbe"]["httpGet"]
    assert probe == {"path": "/health", "port": 8000}

    deployment = _deployment(name, test_namespace)
    assert deployment.spec.replicas == 0
    annotations = deployment.spec.template.metadata.annotations or {}
    assert RESTORE_FROM_ANNOTATION not in annotations


@pytest.mark.llmisvc_checkpoint
@pytest.mark.cluster_cpu
@log_execution
def test_checkpoint_snapshot_ref_not_found(test_namespace):
    """A missing snapshotRef is reported and the workload starts cold."""
    kserve_client = _kserve_client()
    name = "ckpt-ref-missing"
    _create(
        kserve_client,
        _service(
            name, test_namespace, {"enabled": True, "snapshotRef": {"name": "missing"}}
        ),
    )

    _wait_for_checkpoint_condition(
        kserve_client, name, test_namespace, "False", "SnapshotNotFound"
    )
    deployment = _deployment(name, test_namespace)
    annotations = deployment.spec.template.metadata.annotations or {}
    assert RESTORE_FROM_ANNOTATION not in annotations
    assert not _snapshot_jobs(name, test_namespace)


@pytest.mark.llmisvc_checkpoint
@pytest.mark.cluster_nvidia
@requires_cuda_image
@log_execution
def test_checkpoint_capture_and_restore(test_namespace):
    """A real capture produces a snapshot, and serving pods restore from it."""
    kserve_client = _kserve_client()
    name = "ckpt-gpu"
    _create(
        kserve_client,
        _service(
            name,
            test_namespace,
            {
                "enabled": True,
                "startupPolicy": "WaitForCheckpoint",
                "captureTimeout": "30m",
            },
            image=CHECKPOINT_VLLM_CUDA_IMAGE,
            gpus="1",
        ),
    )

    svc = _wait_for_checkpoint_condition(
        kserve_client, name, test_namespace, "True", timeout=1800
    )
    snapshot = svc["status"]["checkpoints"]["main"]["podSnapshotName"]

    def restored():
        pods = (
            client.CoreV1Api()
            .list_namespaced_pod(
                test_namespace,
                label_selector=(
                    f"app.kubernetes.io/name={name},"
                    "app.kubernetes.io/component=llminferenceservice-workload"
                ),
            )
            .items
        )
        pods = [p for p in pods if p.metadata.deletion_timestamp is None]
        assert pods, "no serving pods"
        for pod in pods:
            assert (pod.metadata.annotations or {}).get(
                RESTORE_FROM_ANNOTATION
            ) == snapshot
            conds = {c.type: c.status for c in pod.status.conditions or []}
            assert conds.get("nvidia.com/Restored") == "True", conds
            assert conds.get("Ready") == "True", conds
        return pods

    wait_for(restored, timeout=900, interval=5)
