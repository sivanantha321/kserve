/*
Copyright 2026 The KServe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package llmisvc

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"

	"github.com/ai-dynamo/snapshot/api/podcontract"
	snapshotv1alpha1 "github.com/ai-dynamo/snapshot/api/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/constants"
	"github.com/kserve/kserve/pkg/utils"
)

const (
	checkpointRoleMain    = "main"
	checkpointRolePrefill = "prefill"

	// checkpointReasonAutomaticCaptureNotSupported is reported until SnapshotJob capture is implemented.
	checkpointReasonAutomaticCaptureNotSupported = "AutomaticCaptureNotSupported"
)

// checkpointRestore is the snapshot a workload role restores from in this reconcile.
type checkpointRestore struct {
	SnapshotName    string
	SourceContainer string
	TargetContainer string
}

type checkpointRole struct {
	name         string
	workload     *v1alpha2.WorkloadSpec
	status       **v1alpha2.CheckpointStatus
	markReady    func()
	markNotReady func(reason, messageFormat string, messageA ...interface{})
	markUnset    func()
}

func checkpointRoles(llmSvc *v1alpha2.LLMInferenceService, statuses *v1alpha2.CheckpointsStatus) []checkpointRole {
	return []checkpointRole{
		{
			name:         checkpointRoleMain,
			workload:     &llmSvc.Spec.WorkloadSpec,
			status:       &statuses.Main,
			markReady:    llmSvc.MarkCheckpointReady,
			markNotReady: llmSvc.MarkCheckpointNotReady,
			markUnset:    llmSvc.MarkCheckpointUnset,
		},
		{
			name:         checkpointRolePrefill,
			workload:     llmSvc.Spec.Prefill,
			status:       &statuses.Prefill,
			markReady:    llmSvc.MarkPrefillCheckpointReady,
			markNotReady: llmSvc.MarkPrefillCheckpointNotReady,
			markUnset:    llmSvc.MarkPrefillCheckpointUnset,
		},
	}
}

// reconcileCheckpoint resolves the snapshot each single-node workload role restores
// from into config.CheckpointRestores and reports it on the checkpoint conditions.
// A role without a usable snapshot renders cold; only API errors are returned.
func (r *LLMISVCReconciler) reconcileCheckpoint(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, config *Config) error {
	config.CheckpointRestores = nil
	statuses := &v1alpha2.CheckpointsStatus{}
	for _, role := range checkpointRoles(llmSvc, statuses) {
		restore, err := r.reconcileCheckpointRole(ctx, llmSvc, config, role)
		if err != nil {
			return err
		}
		if restore != nil {
			if config.CheckpointRestores == nil {
				config.CheckpointRestores = map[string]*checkpointRestore{}
			}
			config.CheckpointRestores[role.name] = restore
		}
	}
	if statuses.Main == nil && statuses.Prefill == nil {
		llmSvc.Status.Checkpoints = nil
	} else {
		llmSvc.Status.Checkpoints = statuses
	}
	return nil
}

func (r *LLMISVCReconciler) reconcileCheckpointRole(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, config *Config, role checkpointRole) (*checkpointRestore, error) {
	w := role.workload
	if w == nil || w.Checkpoint == nil || !w.Checkpoint.Enabled ||
		!config.FeatureGates.Checkpoint || utils.GetForceStopRuntime(llmSvc) {
		role.markUnset()
		return nil, nil
	}
	if w.Worker != nil {
		role.markNotReady(v1alpha2.CheckpointReasonUnsupportedWorkload,
			"checkpoint supports single-node workloads only; the multi-node workload starts cold")
		return nil, nil
	}
	if llmSvc.DisaggregatedSetRequested() && config.FeatureGates.DisaggregatedSet && r.DisaggregatedSetAvailable {
		role.markNotReady(v1alpha2.CheckpointReasonUnsupportedWorkload,
			"checkpoint does not support the DisaggregatedSet backend; the workload starts cold")
		return nil, nil
	}
	ckpt := w.Checkpoint
	target := ckpt.TargetContainerName
	if target == "" {
		target = mainContainerName
	}

	hash, err := checkpointCompatibilityHash(llmSvc.Spec.Model, role.name, w, target)
	if err != nil {
		return nil, err
	}
	*role.status = &v1alpha2.CheckpointStatus{CompatibilityHash: hash}

	if !r.SnapshotAvailable {
		role.markNotReady(v1alpha2.CheckpointReasonSnapshotAPIUnavailable,
			"NVIDIA Snapshot CRDs are not installed; the workload starts cold")
		return nil, nil
	}
	if ckpt.SnapshotRef == nil {
		role.markNotReady(checkpointReasonAutomaticCaptureNotSupported,
			"automatic capture is not supported yet; set snapshotRef to restore from an existing PodSnapshot")
		return nil, nil
	}

	name := ckpt.SnapshotRef.Name
	snap := &snapshotv1alpha1.PodSnapshot{}
	if err := r.Get(ctx, types.NamespacedName{Namespace: llmSvc.Namespace, Name: name}, snap); err != nil {
		if apierrors.IsNotFound(err) {
			role.markNotReady(v1alpha2.CheckpointReasonSnapshotNotFound, "PodSnapshot %s does not exist", name)
			return nil, nil
		}
		return nil, fmt.Errorf("failed to get PodSnapshot %s/%s: %w", llmSvc.Namespace, name, err)
	}
	if got := snap.Annotations[constants.CheckpointCompatibilityHashAnnotationKey]; got != hash {
		role.markNotReady(v1alpha2.CheckpointReasonSnapshotIncompatible,
			"PodSnapshot %s was captured from another engine configuration: %s is %q, want %q",
			name, constants.CheckpointCompatibilityHashAnnotationKey, got, hash)
		return nil, nil
	}
	if snapshotv1alpha1.IsPodSnapshotFailed(snap) {
		role.markNotReady(v1alpha2.CheckpointReasonCaptureFailed, "PodSnapshot %s failed", name)
		return nil, nil
	}
	if !snapshotv1alpha1.IsPodSnapshotSucceeded(snap) {
		role.markNotReady(v1alpha2.CheckpointReasonCaptureInProgress, "PodSnapshot %s is not Ready yet", name)
		return nil, nil
	}
	sources := snap.Spec.Source.PodRef.Containers
	if len(sources) != 1 {
		role.markNotReady(v1alpha2.CheckpointReasonSnapshotIncompatible,
			"PodSnapshot %s captured %d containers; exactly one is supported", name, len(sources))
		return nil, nil
	}

	(*role.status).PodSnapshotName = name
	role.markReady()
	return &checkpointRestore{SnapshotName: name, SourceContainer: sources[0], TargetContainer: target}, nil
}

// modelExpressForRole returns the ModelExpress setup for a role's pods: none when
// they restore from a snapshot, since a restored engine never loads weights.
func modelExpressForRole(config *Config, role string) *modelExpressConfig {
	if config.CheckpointRestores[role] != nil {
		return nil
	}
	return config.ModelExpress
}

// checkpointCompatibilityHash identifies the engine configuration a snapshot of
// the role must have been captured from. It excludes the service identity so a
// retained snapshot can restore into another service with the same engine.
func checkpointCompatibilityHash(model v1alpha2.LLMModelSpec, role string, w *v1alpha2.WorkloadSpec, target string) (string, error) {
	data, err := json.Marshal(struct {
		Role              string                          `json:"role"`
		Model             v1alpha2.LLMModelSpec           `json:"model"`
		Template          *corev1.PodSpec                 `json:"template,omitempty"`
		Parallelism       *v1alpha2.ParallelismSpec       `json:"parallelism,omitempty"`
		KVCacheOffloading *v1alpha2.KVCacheOffloadingSpec `json:"kvCacheOffloading,omitempty"`
		TargetContainer   string                          `json:"targetContainer"`
	}{
		Role:              role,
		Model:             model,
		Template:          w.Template,
		Parallelism:       w.Parallelism,
		KVCacheOffloading: w.KVCacheOffloading,
		TargetContainer:   target,
	})
	if err != nil {
		return "", fmt.Errorf("failed to encode the checkpoint compatibility inputs: %w", err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:16]), nil
}

// attachCheckpointRestore shapes template into a Snapshot restore pod for restore.
func attachCheckpointRestore(template *corev1.PodTemplateSpec, restore *checkpointRestore) error {
	if restore == nil {
		return nil
	}
	request := podcontract.Request{SnapshotName: restore.SnapshotName, SourceContainer: restore.SourceContainer}
	if restore.TargetContainer != restore.SourceContainer {
		request.Mappings = []podcontract.ContainerMapping{{Source: restore.SourceContainer, Destination: restore.TargetContainer}}
	}
	pod := &corev1.Pod{ObjectMeta: template.ObjectMeta, Spec: *template.Spec.DeepCopy()}
	// Snapshot requires its own Localhost profile on restore containers; the presets' RuntimeDefault gives way to it.
	if c := utils.GetContainerWithName(&pod.Spec, restore.TargetContainer); c != nil &&
		c.SecurityContext != nil && c.SecurityContext.SeccompProfile != nil &&
		c.SecurityContext.SeccompProfile.Type == corev1.SeccompProfileTypeRuntimeDefault {
		c.SecurityContext.SeccompProfile = nil
	}
	built, err := podcontract.Build(
		pod,
		request,
		podcontract.Options{SeccompProfile: podcontract.DefaultSeccompLocalhostProfile, EnableStartupGate: true},
	)
	if err != nil {
		return fmt.Errorf("failed to shape the restore pod for PodSnapshot %s: %w", restore.SnapshotName, err)
	}
	template.Annotations = built.Annotations
	template.Spec = built.Spec
	return nil
}

// enqueueOnPodSnapshotChange requeues the services in the snapshot's namespace that use checkpointing.
func (r *LLMISVCReconciler) enqueueOnPodSnapshotChange() handler.EventHandler {
	return handler.EnqueueRequestsFromMapFunc(func(ctx context.Context, obj client.Object) []reconcile.Request {
		list := &v1alpha2.LLMInferenceServiceList{}
		if err := r.List(ctx, list, client.InNamespace(obj.GetNamespace())); err != nil {
			return nil
		}
		var reqs []reconcile.Request
		for _, svc := range list.Items {
			if svc.Status.Checkpoints != nil {
				reqs = append(reqs, reconcile.Request{NamespacedName: client.ObjectKeyFromObject(&svc)})
			}
		}
		return reqs
	})
}
