# Checkpoint/Restore Examples

> [!WARNING]
> **Proposed, not implemented.** This document describes the planned `spec.checkpoint` API. The
> field, the `CheckpointReady` condition and the `Checkpoint` feature gate do not exist yet. The
> example manifests are inline below rather than in separate files, because the documentation
> samples suite submits every `.yaml` under `docs/samples/llmisvc` to the API server.

This directory describes how an `LLMInferenceService` starts engine replicas from a checkpoint of an
already initialized worker, using NVIDIA's standalone [Snapshot](https://github.com/ai-dynamo/snapshot)
operator, the same backend as [Dynamo Snapshot](https://github.com/ai-dynamo/dynamo).

## Overview

A cold-started replica cannot serve until it has downloaded the model, loaded the weights into GPU
memory, initialized CUDA and the engine, warmed up kernels and compiled graphs. For large models that
takes minutes, and every scale-out, restart or reschedule pays it again.

Checkpoint/restore pays that cost once. KServe starts one capture pod, Snapshot checkpoints its
process (CPU memory with CRIU, GPU memory with `cuda-checkpoint`) into a shared store, and later
replicas restore that process instead of initializing. The restored engine resumes where the
capture pod was paused.

KServe's checkpoint support is **experimental**, gated by the `Checkpoint` feature gate, and configured
with `spec.checkpoint` (and `spec.prefill.checkpoint`). KServe only orchestrates. The Snapshot
operator and its node agent capture and restore.

### Checkpoint/restore and ModelExpress

The two features are complementary:

| | [ModelExpress](../modelexpress/README.md) | Checkpoint/restore |
|---|---|---|
| Goal | Faster model loading | Faster replica startup |
| Reuses | Model files and GPU-resident weights | The whole initialized worker process |
| Download and weight load | Optimized (streaming, GPU to GPU over RDMA) | Skipped on restore |
| Engine initialization and warmup | Still runs | Skipped on restore |
| Hardware | Any supported transfer path | Restore GPU and driver must match capture |
| Cluster footprint | ModelExpress server | Snapshot operator and a privileged node agent |

When both are enabled, cold pods (the fallback while no snapshot is ready) keep ModelExpress. Capture
and restored pods don't get it, because CRIU cannot checkpoint live RDMA state and restored pods never
load weights.

## Prerequisites

- The `Checkpoint` feature gate enabled in the `inferenceservice-config` ConfigMap:

  ```yaml
  llmisvc: |-
    { "featureGates": { "Checkpoint": true } }
  ```

- The [Snapshot](https://github.com/ai-dynamo/snapshot#installation) operator and node agent installed
  once per cluster. KServe doesn't bundle it:

  ```bash
  helm install snapshot oci://ghcr.io/ai-dynamo/snapshot/snapshot \
    --version <version> --namespace snapshot --create-namespace
  ```

- From Snapshot's own requirements: Kubernetes 1.32+, Linux kernel 5.13+, containerd or CRI-O,
  NVIDIA GPU Operator 26.3+, kernel-mode driver 580+, MIG disabled, a cluster that permits the
  privileged node agent, and a shared snapshot store (an RWX storage class or an S3 bucket).
- A vLLM image that honors the restore standby contract (see [The engine entrypoint](#the-engine-entrypoint)).
- Single-node workloads, with one or more GPUs. A worker that uses tensor or expert parallelism across
  several GPUs on one node is supported. `spec.worker` (multi-node) and the DisaggregatedSet path are
  rejected.

## Examples

### 1. Automatic capture, wait for the checkpoint

KServe captures the worker first and keeps serving replicas at zero until the snapshot is Ready, so
every replica restores.

```yaml
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata:
  name: qwen3-0-6b-ckpt
spec:
  model:
    uri: hf://Qwen/Qwen3-0.6B
    name: Qwen/Qwen3-0.6B
  replicas: 2
  checkpoint:
    enabled: true
    startupPolicy: WaitForCheckpoint
    captureTimeout: 20m
  router:
    scheduler: { }
    route: { }
    gateway: { }
  template:
    containers:
      - name: main
        image: example.com/vllm-snapshot:latest
        resources:
          limits:
            nvidia.com/gpu: '1'
          requests:
            nvidia.com/gpu: '1'
            cpu: '4'
            memory: 32Gi
```

### 2. Automatic capture, start cold immediately

With the default `startupPolicy: Immediate`, replicas start cold while capture runs. When the snapshot
becomes Ready, KServe updates the pod template and the Deployment rolls replicas onto restored pods.

```yaml
spec:
  checkpoint:
    enabled: true
```

### 3. Restore from an existing snapshot

`snapshotRef` names a `PodSnapshot` in the same namespace, for example one retained from an earlier
service with `deletionPolicy: Retain`. KServe runs no capture. The snapshot must be Ready and its
compatibility hash must match the service's engine configuration.

```yaml
spec:
  checkpoint:
    enabled: true
    snapshotRef:
      name: qwen3-0-6b-ckpt-main-ckpt-3f9a1c2b7d
```

### 4. Prefill and decode

`spec.checkpoint` covers the decode (main) workload and `spec.prefill.checkpoint` the prefill
workload. Each role gets its own capture and snapshot.

```yaml
spec:
  checkpoint:
    enabled: true
  prefill:
    replicas: 1
    checkpoint:
      enabled: true
```

### 5. Multi-GPU worker on one node

A worker that shards the model across several GPUs on one node is checkpointed and restored as a
whole. The restore node needs the same number of free GPUs.

```yaml
spec:
  parallelism:
    tensor: 4
  checkpoint:
    enabled: true
    startupPolicy: WaitForCheckpoint
    captureTimeout: 60m
  template:
    containers:
      - name: main
        resources:
          limits:
            nvidia.com/gpu: '4'
          requests:
            nvidia.com/gpu: '4'
```

## How It Works

### Fields

| Field | Default | Purpose |
|---|---|---|
| `enabled` | `false` | Enables checkpoint/restore for the workload. |
| `startupPolicy` | `Immediate` | `Immediate` starts replicas cold while capture runs. `WaitForCheckpoint` keeps replicas at zero until the snapshot is Ready. |
| `snapshotRef.name` | unset | Restores from an existing `PodSnapshot` in the same namespace instead of capturing. |
| `deletionPolicy` | `Delete` | `Delete` removes the KServe-created `SnapshotJob` and `PodSnapshot` with the service. `Retain` keeps the `PodSnapshot`. Whether its data is kept depends on the store's `reclaimPolicy` (see [Where snapshots are stored](#where-snapshots-are-stored)). A `snapshotRef` snapshot is never deleted. |
| `targetContainerName` | `main` | The container to checkpoint and restore. |
| `captureTimeout` | unset | Deadline for the capture pod (`SnapshotJob` `activeDeadlineSeconds`). |
| `checkpointRetryLimit` | Snapshot's default | Extra attempts, 0 to 10, the Snapshot agent makes to checkpoint the running capture pod (`SnapshotJob` `podSnapshotTemplate.checkpointRetryLimit`). `0` means one attempt. Ignored until a Snapshot release after v0.3.2 supports per-checkpoint retry limits. |

The admission webhook rejects `checkpoint` when the feature gate is off, together with `spec.worker`
or the DisaggregatedSet path, and `snapshotRef` combined with `captureTimeout` or `checkpointRetryLimit`.

### Retries

If CRIU or `cuda-checkpoint` fails on a running capture pod, the Snapshot agent tries again on the same
pod, up to `checkpointRetryLimit` times. The model stays loaded, so a retry is cheap.

KServe doesn't retry a failed capture. When the `SnapshotJob` fails (the pod failed to initialize, the
checkpoint retries ran out, or `captureTimeout` passed), `CheckpointReady` stays `False` with reason
`CaptureFailed`. With `Immediate`, replicas keep serving cold; with `WaitForCheckpoint`, they stay at
zero. Changing the engine configuration starts a new capture, and so does deleting the failed
`SnapshotJob` (see [Troubleshooting](#checkpointreadyfalse-with-reason-capturefailed)).

KServe doesn't retry failed restores either. The kubelet restarts the pod, and the restore startup
probe limits how long each restore may take.

### Where snapshots are stored

The Snapshot installation chooses the location, not the `LLMInferenceService`. A cluster
administrator configures a `SnapshotStore`, either an RWX PVC in Snapshot's namespace or an
S3-compatible bucket, and the Helm chart creates a default store from its `storage.*` values. See
Snapshot's [Configure Storage](https://github.com/ai-dynamo/snapshot/blob/main/docs/operate/configure-storage.md)
guide.

- KServe always captures to the default store. Snapshot binds new snapshots only through that store
  today, so there is no field to pick another.
- Engine pods don't mount the store, and KServe needs no storage credentials. The Snapshot node agent
  writes and reads the snapshot files.
- A restore finds its data through the snapshot itself, including a `snapshotRef` snapshot.
- On a shared cluster, the store's `allowedNamespaces` limits which namespaces can capture to it.
- The store's `reclaimPolicy` decides whether a snapshot's files are deleted with it. To keep a
  snapshot after its service is deleted, set `deletionPolicy: Retain` on the service, and use a store
  with `reclaimPolicy: Retain` if the files must survive a later deletion of the `PodSnapshot`.

### Capture and restore flow

```
LLMInferenceService (checkpoint.enabled)
        |
compatibility hash = sha256(namespace, name, UID, role, engine pod spec, images, GPU resources)
        |
snapshotRef set? -- yes --> get PodSnapshot, require Ready and matching hash
        | no
SnapshotJob <name>-<role>-ckpt-<hash>
  pod template = rendered engine pod, 1 replica
        |
capture pod: download -> load weights -> init engine -> warm up
        |
Snapshot agent: CRIU + cuda-checkpoint --> PodSnapshot (RWX PVC or S3)
        |
engine pod template gets restore annotations, startup probe and standby env
        |
new pod: Snapshot agent restores the process --> engine serves
```

Any change to the engine configuration changes the hash, so KServe starts a new capture. The old
`SnapshotJob` is removed once the new snapshot is Ready.

### What the controller adds to engine pods

Only once the snapshot is Ready, on the target container:

| Setting | Value |
|---|---|
| Restore candidate annotations | Snapshot name and UID, content name, target containers and compatibility hash, following Snapshot's pod contract |
| `SNAPSHOT_RESTORE_STANDBY` | `1` |
| Startup probe | Waits for Snapshot's restore-complete file, unless the container already defines a startup, liveness or readiness probe |
| ModelExpress wiring | Removed |

Before the snapshot is Ready, or if Snapshot isn't installed, the pod template is the same as without
checkpointing.

### The engine entrypoint

A restore pod has to stop before the engine initializes, so the Snapshot agent can replace the
process with the checkpointed one. The container entrypoint checks `SNAPSHOT_RESTORE_STANDBY`. If
it is set, the entrypoint records the restore context and sleeps. If not, it runs the engine normally.
Dynamo implements this in `maybe_run_restore_standby_mode()`, and KServe's vLLM presets need the
same behavior from the image they run. A container that ignores the variable starts cold, even though
it carries the restore annotations.

### Status

The `CheckpointReady` condition (`PrefillCheckpointReady` for prefill) reports the snapshot state.
With `Immediate` it does not affect `Ready`. With `WaitForCheckpoint` it gates `WorkloadsReady`.
`status.checkpoints.main` and `status.checkpoints.prefill` record the `podSnapshotName` and
`compatibilityHash` in use.

| Situation | Status | Reason |
|---|---|---|
| Snapshot Ready and compatible | `True` | |
| Capture running | `False` | `CaptureInProgress` |
| Capture failed or timed out | `False` | `CaptureFailed` |
| `snapshotRef` does not exist | `False` | `SnapshotNotFound` |
| Snapshot hash does not match the engine configuration | `False` | `SnapshotIncompatible` |
| Snapshot CRDs are not installed | `False`; replicas start cold | `SnapshotAPIUnavailable` |

A stopped service ignores the checkpoint configuration, so stopping always works.

## Limitations

- Single-node workloads only, though a worker may use several GPUs on that node. CRIU and
  `cuda-checkpoint` cannot restore InfiniBand or NCCL state across nodes.
- The restore node must have the same GPU model and driver version as the capture node, and enough
  free GPUs for the whole worker.
- vLLM only at first. SGLang is planned. TensorRT-LLM is out of scope.
- The Snapshot APIs are pre-1.0 and may change.
- The node agent is privileged. KServe itself needs no extra privileges; it only creates
  `SnapshotJob` objects and reads `PodSnapshot` objects.

## Verification

```bash
# CheckpointReady should be True
kubectl get llminferenceservice <name> -o jsonpath='{.status.conditions[?(@.type=="CheckpointReady")]}'

# The capture job and the snapshot it produced
kubectl get snapshotjobs,podsnapshots -l serving.kserve.io/llminferenceservice=<name>

# The store the snapshot was written to
kubectl get podsnapshotcontent "$(kubectl get podsnapshot <podsnapshot> -o jsonpath='{.status.boundSnapshotContentName}')" \
  -o jsonpath='{.spec.storage.snapshotStoreName}'

# A serving pod restored from the snapshot (excludes the capture pod)
kubectl get pod -l 'app.kubernetes.io/name=<name>,!nvidia.com/snapshot-job' \
  -o jsonpath='{.items[0].status.conditions[?(@.type=="nvidia.com/Restored")]}'
```

A restore succeeded only if the pod reports `nvidia.com/Restored=True` and its
`nvidia.com/restore-from` annotation names the expected snapshot. A Ready snapshot alone doesn't
prove it.

## Troubleshooting

### `CheckpointReady=False` with reason `SnapshotAPIUnavailable`

Install the Snapshot operator, and check that `kubectl get crd snapshotjobs.nvidia.com podsnapshots.nvidia.com`
finds both CRDs.

### Capture stays pending

Check GPU scheduling, image pulls, model download access, and that the Snapshot node agent is
running on the capture pod's node.

### `CheckpointReady=False` with reason `CaptureFailed`

Inspect the `SnapshotJob` conditions and the capture pod's logs. Raise `captureTimeout` for large
models, and `checkpointRetryLimit` if the checkpoint step fails intermittently. After fixing the
cause, delete the failed `SnapshotJob` and KServe creates a new one. Delete it by name, so a completed
job for another role (and the snapshot it owns) is left alone:

```bash
kubectl get snapshotjobs -l serving.kserve.io/llminferenceservice=<name>
kubectl delete snapshotjob <failed-job-name>
```

### Pods start cold even though the snapshot is Ready

Check that the image's entrypoint honors `SNAPSHOT_RESTORE_STANDBY`. Pods created before the
snapshot became Ready start cold until the rollout replaces them. See the
[Snapshot restore troubleshooting guide](https://github.com/ai-dynamo/snapshot/blob/main/docs/troubleshooting/restores.md).
