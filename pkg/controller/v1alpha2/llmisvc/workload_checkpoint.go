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
	"strings"

	"github.com/ai-dynamo/snapshot/api/podcontract"
	snapshotv1alpha1 "github.com/ai-dynamo/snapshot/api/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/utils/ptr"
	"knative.dev/pkg/kmeta"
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

	// checkpointEnginePort is the vLLM preset's serving port, whose /health gates capture.
	checkpointEnginePort = 8000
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
		if r.SnapshotAvailable {
			return nil, r.deleteSnapshotJobs(ctx, llmSvc, role.name, "")
		}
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
	if ckpt.SnapshotRef != nil {
		restore, _, err := r.resolvePodSnapshot(ctx, llmSvc, role, ckpt.SnapshotRef.Name, hash, target)
		return restore, err
	}
	return r.reconcileCapture(ctx, llmSvc, config, role, hash, target)
}

// resolvePodSnapshot returns the restore for a Ready PodSnapshot captured with hash, or nil
// after reporting why the role cannot restore from it.
func (r *LLMISVCReconciler) resolvePodSnapshot(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, role checkpointRole, name, hash, target string) (*checkpointRestore, *snapshotv1alpha1.PodSnapshot, error) {
	snap := &snapshotv1alpha1.PodSnapshot{}
	if err := r.Get(ctx, types.NamespacedName{Namespace: llmSvc.Namespace, Name: name}, snap); err != nil {
		if apierrors.IsNotFound(err) {
			role.markNotReady(v1alpha2.CheckpointReasonSnapshotNotFound, "PodSnapshot %s does not exist", name)
			return nil, nil, nil
		}
		return nil, nil, fmt.Errorf("failed to get PodSnapshot %s/%s: %w", llmSvc.Namespace, name, err)
	}
	if got := snap.Annotations[constants.CheckpointCompatibilityHashAnnotationKey]; got != hash {
		role.markNotReady(v1alpha2.CheckpointReasonSnapshotIncompatible,
			"PodSnapshot %s was captured from another engine configuration: %s is %q, want %q",
			name, constants.CheckpointCompatibilityHashAnnotationKey, got, hash)
		return nil, snap, nil
	}
	if snapshotv1alpha1.IsPodSnapshotFailed(snap) {
		role.markNotReady(v1alpha2.CheckpointReasonCaptureFailed, "PodSnapshot %s failed", name)
		return nil, snap, nil
	}
	if !snapshotv1alpha1.IsPodSnapshotSucceeded(snap) {
		role.markNotReady(v1alpha2.CheckpointReasonCaptureInProgress, "PodSnapshot %s is not Ready yet", name)
		return nil, snap, nil
	}
	sources := snap.Spec.Source.PodRef.Containers
	if len(sources) != 1 {
		role.markNotReady(v1alpha2.CheckpointReasonSnapshotIncompatible,
			"PodSnapshot %s captured %d containers; exactly one is supported", name, len(sources))
		return nil, snap, nil
	}

	(*role.status).PodSnapshotName = name
	role.markReady()
	return &checkpointRestore{SnapshotName: name, SourceContainer: sources[0], TargetContainer: target}, snap, nil
}

// reconcileCapture drives the SnapshotJob that captures the role's engine with hash and
// restores from its PodSnapshot once Ready. A failed job is reported and never replaced;
// deleting it or changing the engine starts a new capture.
func (r *LLMISVCReconciler) reconcileCapture(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, config *Config, role checkpointRole, hash, target string) (*checkpointRestore, error) {
	if config.EnableTLS {
		// Snapshot's checkpoint readiness probe speaks plain HTTP only.
		role.markNotReady(v1alpha2.CheckpointReasonUnsupportedWorkload,
			"automatic capture does not support TLS-enabled workloads; set snapshotRef or disable TLS")
		return nil, nil
	}
	template, err := r.capturePodTemplate(ctx, llmSvc, config, role.name)
	if err != nil {
		return nil, err
	}
	if template == nil || utils.GetContainerWithName(&template.Spec, target) == nil {
		role.markNotReady(v1alpha2.CheckpointReasonUnsupportedWorkload,
			"the workload template has no container %s to capture", target)
		return nil, nil
	}
	if !runsVLLM(utils.GetContainerWithName(&template.Spec, target)) {
		role.markNotReady(v1alpha2.CheckpointReasonUnsupportedWorkload,
			"automatic capture supports vLLM engines only; container %s does not run vllm", target)
		return nil, nil
	}

	expected := expectedSnapshotJob(llmSvc, role.name, hash, target, role.workload.Checkpoint, *template)
	curr := &snapshotv1alpha1.SnapshotJob{}
	if err := r.Get(ctx, client.ObjectKeyFromObject(expected), curr); err != nil {
		if !apierrors.IsNotFound(err) {
			return nil, fmt.Errorf("failed to get SnapshotJob %s/%s: %w", expected.Namespace, expected.Name, err)
		}
		if err := Create(ctx, r, llmSvc, expected); err != nil && !apierrors.IsAlreadyExists(err) {
			return nil, err
		}
		role.markNotReady(v1alpha2.CheckpointReasonCaptureInProgress, "SnapshotJob %s is capturing the engine", expected.Name)
		return nil, nil
	}

	reason, message, done := snapshotJobProgress(curr)
	if !done {
		role.markNotReady(reason, "%s", message)
		return nil, nil
	}
	name := curr.Status.PodSnapshotName
	if name == "" {
		name = curr.Name
	}
	restore, snap, err := r.resolvePodSnapshot(ctx, llmSvc, role, name, hash, target)
	if err != nil || snap == nil {
		return restore, err
	}
	if err := r.ensurePodSnapshotOwnership(ctx, llmSvc, role.workload.Checkpoint, snap); err != nil {
		return nil, err
	}
	if restore != nil {
		if err := r.deleteSnapshotJobs(ctx, llmSvc, role.name, curr.Name); err != nil {
			return nil, err
		}
	}
	return restore, nil
}

// capturePodTemplate renders the role's cold engine pod template, without ModelExpress.
func (r *LLMISVCReconciler) capturePodTemplate(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, config *Config, role string) (*corev1.PodTemplateSpec, error) {
	cold := *config
	cold.ModelExpress = nil
	cold.CheckpointRestores = nil
	var rendered *singleNodePodTemplate
	var err error
	switch role {
	case checkpointRolePrefill:
		if llmSvc.Spec.Prefill == nil || llmSvc.Spec.Prefill.Template == nil {
			return nil, nil
		}
		rendered, err = r.expectedSingleNodePrefillPodTemplate(ctx, llmSvc, &cold, corev1.PodSpec{})
	default:
		if llmSvc.Spec.Template == nil {
			return nil, nil
		}
		rendered, err = r.expectedSingleNodeMainPodTemplate(ctx, llmSvc, &cold, corev1.PodSpec{})
	}
	if err != nil {
		return nil, fmt.Errorf("failed to render the %s capture pod template: %w", role, err)
	}
	return &rendered.Template, nil
}

func checkpointLabels(llmSvc *v1alpha2.LLMInferenceService, role string) map[string]string {
	return map[string]string{
		constants.KubernetesPartOfLabelKey:  constants.LLMInferenceServicePartOfValue,
		constants.KubernetesAppNameLabelKey: llmSvc.GetName(),
		constants.CheckpointRoleLabelKey:    role,
	}
}

// expectedSnapshotJob renders the capture of a role's engine. The capture pod carries only
// checkpoint labels so no workload Service, Deployment or InferencePool selects it.
func expectedSnapshotJob(llmSvc *v1alpha2.LLMInferenceService, role, hash, target string, ckpt *v1alpha2.CheckpointSpec, template corev1.PodTemplateSpec) *snapshotv1alpha1.SnapshotJob {
	pod := *template.DeepCopy()
	pod.Labels = checkpointLabels(llmSvc, role)
	pod.Spec.RestartPolicy = corev1.RestartPolicyNever
	job := &snapshotv1alpha1.SnapshotJob{
		ObjectMeta: metav1.ObjectMeta{
			Name:            kmeta.ChildName(llmSvc.GetName(), "-"+role+"-ckpt-"+hash[:10]),
			Namespace:       llmSvc.GetNamespace(),
			Labels:          checkpointLabels(llmSvc, role),
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(llmSvc, v1alpha2.LLMInferenceServiceGVK)},
		},
		Spec: snapshotv1alpha1.SnapshotJobSpec{
			PodTemplate: pod,
			PodSnapshotTemplate: snapshotv1alpha1.PodSnapshotTemplate{
				Metadata: &snapshotv1alpha1.PodSnapshotTemplateMetadata{
					Labels:      checkpointLabels(llmSvc, role),
					Annotations: map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: hash},
				},
				TargetContainers: []string{target},
				Containers: []snapshotv1alpha1.ContainerSnapshotConfig{{
					Name: target,
					CheckpointReadinessProbe: &snapshotv1alpha1.CheckpointReadinessProbe{
						CheckpointReadinessProbeHandler: snapshotv1alpha1.CheckpointReadinessProbeHandler{
							HTTPGet: &snapshotv1alpha1.HTTPGetAction{Path: "/health", Port: intstr.FromInt32(checkpointEnginePort)},
						},
						PeriodSeconds: 5,
					},
				}},
			},
		},
	}
	if ckpt.CaptureTimeout != nil {
		job.Spec.ActiveDeadlineSeconds = ptr.To(int64(ckpt.CaptureTimeout.Seconds()))
	}
	return job
}

// snapshotJobProgress maps a SnapshotJob to the checkpoint condition reason and message;
// done means the job completed and its PodSnapshot can be resolved.
func snapshotJobProgress(job *snapshotv1alpha1.SnapshotJob) (reason, message string, done bool) {
	if snapshotv1alpha1.IsSnapshotJobFailed(job) {
		c := meta.FindStatusCondition(job.Status.Conditions, snapshotv1alpha1.SnapshotJobConditionFailed)
		return v1alpha2.CheckpointReasonCaptureFailed,
			fmt.Sprintf("SnapshotJob %s failed (%s): %s; delete it to capture again", job.Name, c.Reason, c.Message), false
	}
	if snapshotv1alpha1.IsSnapshotJobCompleted(job) {
		return "", "", true
	}
	return v1alpha2.CheckpointReasonCaptureInProgress, fmt.Sprintf("SnapshotJob %s is capturing the engine", job.Name), false
}

// ensurePodSnapshotOwnership makes a captured PodSnapshot follow the service's lifetime
// under deletionPolicy Delete; Snapshot creates it without an owner.
func (r *LLMISVCReconciler) ensurePodSnapshotOwnership(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, ckpt *v1alpha2.CheckpointSpec, snap *snapshotv1alpha1.PodSnapshot) error {
	if ckpt.DeletionPolicy == v1alpha2.CheckpointDeletionPolicyRetain {
		return nil
	}
	for _, ref := range snap.OwnerReferences {
		if ref.UID == llmSvc.UID {
			return nil
		}
	}
	patched := snap.DeepCopy()
	gvk := v1alpha2.LLMInferenceServiceGVK
	patched.OwnerReferences = append(patched.OwnerReferences, metav1.OwnerReference{
		APIVersion: gvk.GroupVersion().String(), Kind: gvk.Kind, Name: llmSvc.Name, UID: llmSvc.UID,
	})
	if err := r.Patch(ctx, patched, client.MergeFrom(snap)); err != nil {
		return fmt.Errorf("failed to own PodSnapshot %s/%s: %w", snap.Namespace, snap.Name, err)
	}
	return nil
}

// deleteSnapshotJobs deletes the role's SnapshotJobs other than keep; an empty role matches all roles.
func (r *LLMISVCReconciler) deleteSnapshotJobs(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, role, keep string) error {
	selector := client.MatchingLabels{
		constants.KubernetesPartOfLabelKey:  constants.LLMInferenceServicePartOfValue,
		constants.KubernetesAppNameLabelKey: llmSvc.GetName(),
	}
	if role != "" {
		selector[constants.CheckpointRoleLabelKey] = role
	}
	jobs := &snapshotv1alpha1.SnapshotJobList{}
	if err := r.List(ctx, jobs, client.InNamespace(llmSvc.Namespace), selector); err != nil {
		return fmt.Errorf("failed to list SnapshotJobs: %w", err)
	}
	for i := range jobs.Items {
		job := &jobs.Items[i]
		if job.Name == keep || !metav1.IsControlledBy(job, llmSvc) {
			continue
		}
		if err := Delete(ctx, r, llmSvc, job); err != nil {
			return err
		}
	}
	return nil
}

// runsVLLM reports whether the container's command line starts vLLM, whose /health gates capture.
func runsVLLM(c *corev1.Container) bool {
	return strings.Contains(strings.Join(append(append([]string{}, c.Command...), c.Args...), " "), "vllm")
}

func waitsForCheckpoint(ckpt *v1alpha2.CheckpointSpec) bool {
	return ckpt != nil && ckpt.Enabled && ckpt.StartupPolicy == v1alpha2.CheckpointStartupPolicyWaitForCheckpoint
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
