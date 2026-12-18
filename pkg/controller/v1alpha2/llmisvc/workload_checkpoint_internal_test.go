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
	"testing"
	"time"

	"github.com/ai-dynamo/snapshot/api/podcontract"
	snapshotv1alpha1 "github.com/ai-dynamo/snapshot/api/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/utils/ptr"
	"knative.dev/pkg/apis"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/constants"
)

func checkpointTestModel(t *testing.T) v1alpha2.LLMModelSpec {
	t.Helper()
	u, err := apis.ParseURL("hf://Qwen/Qwen3-0.6B")
	require.NoError(t, err)
	return v1alpha2.LLMModelSpec{Name: ptr.To("qwen"), URI: *u}
}

func TestCheckpointCompatibilityHash(t *testing.T) {
	model := checkpointTestModel(t)
	base := &v1alpha2.WorkloadSpec{Template: &corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "vllm:1"}}}}
	baseHash, err := checkpointCompatibilityHash(model, checkpointRoleMain, base, "main")
	require.NoError(t, err)

	again, err := checkpointCompatibilityHash(model, checkpointRoleMain, base.DeepCopy(), "main")
	require.NoError(t, err)
	require.Equal(t, baseHash, again, "hash must be stable")

	replicas := base.DeepCopy()
	replicas.Replicas = ptr.To[int32](5)
	replicas.Checkpoint = &v1alpha2.CheckpointSpec{Enabled: true, StartupPolicy: v1alpha2.CheckpointStartupPolicyWaitForCheckpoint}
	h, err := checkpointCompatibilityHash(model, checkpointRoleMain, replicas, "main")
	require.NoError(t, err)
	require.Equal(t, baseHash, h, "replicas and checkpoint settings must not change the hash")

	image := base.DeepCopy()
	image.Template.Containers[0].Image = "vllm:2"
	otherModel := checkpointTestModel(t)
	otherModel.Name = ptr.To("other")

	changes := map[string]func() (string, error){
		"image": func() (string, error) { return checkpointCompatibilityHash(model, checkpointRoleMain, image, "main") },
		"role":  func() (string, error) { return checkpointCompatibilityHash(model, checkpointRolePrefill, base, "main") },
		"model": func() (string, error) {
			return checkpointCompatibilityHash(otherModel, checkpointRoleMain, base, "main")
		},
		"target": func() (string, error) { return checkpointCompatibilityHash(model, checkpointRoleMain, base, "engine") },
	}
	for name, hash := range changes {
		t.Run(name, func(t *testing.T) {
			h, err := hash()
			require.NoError(t, err)
			require.NotEqual(t, baseHash, h)
		})
	}
}

func TestAttachCheckpointRestore(t *testing.T) {
	newTemplate := func() *corev1.PodTemplateSpec {
		return &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name:            "main",
			Image:           "vllm",
			SecurityContext: &corev1.SecurityContext{SeccompProfile: &corev1.SeccompProfile{Type: corev1.SeccompProfileTypeRuntimeDefault}},
		}}}}
	}

	t.Run("nil restore leaves the template unchanged", func(t *testing.T) {
		template := newTemplate()
		require.NoError(t, attachCheckpointRestore(template, nil))
		require.Equal(t, newTemplate(), template)
	})

	t.Run("shapes a valid restore pod over the preset's RuntimeDefault profile", func(t *testing.T) {
		template := newTemplate()
		restore := &checkpointRestore{SnapshotName: "snap", SourceContainer: "main", TargetContainer: "main"}
		require.NoError(t, attachCheckpointRestore(template, restore))
		require.NoError(t, attachCheckpointRestore(template, restore), "must be idempotent")

		pod := &corev1.Pod{ObjectMeta: template.ObjectMeta, Spec: template.Spec}
		require.NoError(t, podcontract.Validate(pod, podcontract.Request{SnapshotName: "snap", SourceContainer: "main"}))
		require.Equal(t, corev1.SeccompProfileTypeLocalhost, template.Spec.Containers[0].SecurityContext.SeccompProfile.Type)
	})

	t.Run("maps the captured container onto a differently named target", func(t *testing.T) {
		template := newTemplate()
		template.Spec.Containers[0].Name = "engine"
		require.NoError(t, attachCheckpointRestore(template, &checkpointRestore{SnapshotName: "snap", SourceContainer: "main", TargetContainer: "engine"}))
		require.Equal(t, "main=engine", template.Annotations[podcontract.RestoreContainerMapAnnotation])
	})

	t.Run("refuses to override a user's Localhost profile", func(t *testing.T) {
		template := newTemplate()
		template.Spec.Containers[0].SecurityContext.SeccompProfile = &corev1.SeccompProfile{
			Type: corev1.SeccompProfileTypeLocalhost, LocalhostProfile: ptr.To("profiles/custom.json"),
		}
		require.Error(t, attachCheckpointRestore(template, &checkpointRestore{SnapshotName: "snap", SourceContainer: "main", TargetContainer: "main"}))
	})
}

func TestModelExpressForRole(t *testing.T) {
	mx := &modelExpressConfig{}
	config := &Config{ModelExpress: mx, CheckpointRestores: map[string]*checkpointRestore{checkpointRoleMain: {SnapshotName: "snap"}}}
	require.Nil(t, modelExpressForRole(config, checkpointRoleMain), "restored pods never load weights")
	require.Same(t, mx, modelExpressForRole(config, checkpointRolePrefill), "cold pods keep ModelExpress")
	require.Same(t, mx, modelExpressForRole(&Config{ModelExpress: mx}, checkpointRoleMain))
}

func TestReconcileCheckpoint(t *testing.T) {
	scheme := runtime.NewScheme()
	require.NoError(t, v1alpha2.AddToScheme(scheme))
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme))

	enabled := &v1alpha2.CheckpointSpec{Enabled: true, SnapshotRef: &corev1.LocalObjectReference{Name: "snap"}}
	gates := FeatureGates{Checkpoint: true}

	tests := []struct {
		name              string
		workload          v1alpha2.WorkloadSpec
		annotations       map[string]string
		gates             FeatureGates
		snapshotAvailable bool
		disaggAvailable   bool
		wantReason        string
		wantCondition     bool
	}{
		{
			name:     "feature gate off clears the condition",
			workload: v1alpha2.WorkloadSpec{Checkpoint: enabled},
		},
		{
			name:              "Snapshot not installed renders cold",
			workload:          v1alpha2.WorkloadSpec{Checkpoint: enabled},
			gates:             gates,
			wantReason:        v1alpha2.CheckpointReasonSnapshotAPIUnavailable,
			wantCondition:     true,
			snapshotAvailable: false,
		},
		{
			name:              "multi-node workload is reported unsupported",
			workload:          v1alpha2.WorkloadSpec{Checkpoint: enabled, Worker: &corev1.PodSpec{}},
			gates:             gates,
			snapshotAvailable: true,
			wantReason:        v1alpha2.CheckpointReasonUnsupportedWorkload,
			wantCondition:     true,
		},
		{
			name:              "DisaggregatedSet backend is reported unsupported",
			workload:          v1alpha2.WorkloadSpec{Checkpoint: enabled},
			annotations:       map[string]string{constants.LLMDisaggregatedSetAnnotationKey: "true"},
			gates:             FeatureGates{Checkpoint: true, DisaggregatedSet: true},
			snapshotAvailable: true,
			disaggAvailable:   true,
			wantReason:        v1alpha2.CheckpointReasonUnsupportedWorkload,
			wantCondition:     true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			llmSvc := &v1alpha2.LLMInferenceService{
				ObjectMeta: metav1.ObjectMeta{Name: "svc", Namespace: "ns"},
				Spec: v1alpha2.LLMInferenceServiceSpec{
					Model:        checkpointTestModel(t),
					WorkloadSpec: tt.workload,
				},
			}
			llmSvc.Spec.Annotations = tt.annotations
			r := &LLMISVCReconciler{
				Client:                    fake.NewClientBuilder().WithScheme(scheme).Build(),
				SnapshotAvailable:         tt.snapshotAvailable,
				DisaggregatedSetAvailable: tt.disaggAvailable,
			}
			config := &Config{FeatureGates: tt.gates}

			require.NoError(t, r.reconcileCheckpoint(t.Context(), llmSvc, config))

			require.Empty(t, config.CheckpointRestores, "an unusable checkpoint must render cold")
			cond := llmSvc.Status.GetCondition(v1alpha2.CheckpointReady)
			if !tt.wantCondition {
				require.Nil(t, cond)
				require.Nil(t, llmSvc.Status.Checkpoints)
				return
			}
			require.NotNil(t, cond)
			require.Equal(t, corev1.ConditionFalse, cond.Status)
			require.Equal(t, tt.wantReason, cond.Reason)
		})
	}
}

func TestExpectedSnapshotJob(t *testing.T) {
	llmSvc := &v1alpha2.LLMInferenceService{
		ObjectMeta: metav1.ObjectMeta{Name: "svc", Namespace: "ns", UID: "uid-1"},
	}
	ckpt := &v1alpha2.CheckpointSpec{Enabled: true, CaptureTimeout: &metav1.Duration{Duration: 20 * time.Minute}, CheckpointRetryLimit: ptr.To(int32(3))}
	template := corev1.PodTemplateSpec{
		ObjectMeta: metav1.ObjectMeta{
			Labels: map[string]string{
				constants.KubernetesPartOfLabelKey: constants.LLMInferenceServicePartOfValue,
				constants.KServeComponentLabelKey:  constants.KServeComponentWorkload,
				constants.LLMDRoleLabelKey:         constants.LLMDRoleDecode,
			},
			Annotations: map[string]string{"a": "b"},
		},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "vllm"}}},
	}

	got := expectedSnapshotJob(llmSvc, checkpointRoleMain, "0123456789abcdef", "main", ckpt, template)

	labels := map[string]string{
		constants.KubernetesPartOfLabelKey:  constants.LLMInferenceServicePartOfValue,
		constants.KubernetesAppNameLabelKey: "svc",
		constants.CheckpointRoleLabelKey:    checkpointRoleMain,
	}
	want := &snapshotv1alpha1.SnapshotJob{
		ObjectMeta: metav1.ObjectMeta{
			Name:            "svc-main-ckpt-0123456789",
			Namespace:       "ns",
			Labels:          labels,
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(llmSvc, v1alpha2.LLMInferenceServiceGVK)},
		},
		Spec: snapshotv1alpha1.SnapshotJobSpec{
			PodTemplate: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels, Annotations: map[string]string{"a": "b"}},
				Spec: corev1.PodSpec{
					Containers:    []corev1.Container{{Name: "main", Image: "vllm"}},
					RestartPolicy: corev1.RestartPolicyNever,
				},
			},
			ActiveDeadlineSeconds: ptr.To(int64(1200)),
			PodSnapshotTemplate: snapshotv1alpha1.PodSnapshotTemplate{
				Metadata: &snapshotv1alpha1.PodSnapshotTemplateMetadata{
					Labels:      labels,
					Annotations: map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: "0123456789abcdef"},
				},
				TargetContainers: []string{"main"},
				Containers: []snapshotv1alpha1.ContainerSnapshotConfig{{
					Name: "main",
					CheckpointReadinessProbe: &snapshotv1alpha1.CheckpointReadinessProbe{
						CheckpointReadinessProbeHandler: snapshotv1alpha1.CheckpointReadinessProbeHandler{
							HTTPGet: &snapshotv1alpha1.HTTPGetAction{Path: "/health", Port: intstr.FromInt32(8000)},
						},
						PeriodSeconds: 5,
					},
				}},
			},
		},
	}
	require.Equal(t, want, got)
}

func TestSnapshotJobProgress(t *testing.T) {
	cond := func(typ, reason, msg string) metav1.Condition {
		return metav1.Condition{Type: typ, Status: metav1.ConditionTrue, Reason: reason, Message: msg}
	}
	tests := []struct {
		name       string
		conditions []metav1.Condition
		wantReason string
		wantDone   bool
	}{
		{name: "new job is in progress", wantReason: v1alpha2.CheckpointReasonCaptureInProgress},
		{
			name:       "running job is in progress",
			conditions: []metav1.Condition{cond(snapshotv1alpha1.SnapshotJobConditionRunning, snapshotv1alpha1.ReasonPodReady, "")},
			wantReason: v1alpha2.CheckpointReasonCaptureInProgress,
		},
		{
			name:       "failed job is a capture failure",
			conditions: []metav1.Condition{cond(snapshotv1alpha1.SnapshotJobConditionFailed, snapshotv1alpha1.ReasonDeadlineExceeded, "too slow")},
			wantReason: v1alpha2.CheckpointReasonCaptureFailed,
		},
		{
			name:       "completed job is done",
			conditions: []metav1.Condition{cond(snapshotv1alpha1.SnapshotJobConditionCompleted, snapshotv1alpha1.ReasonJobCompleted, "")},
			wantDone:   true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			job := &snapshotv1alpha1.SnapshotJob{ObjectMeta: metav1.ObjectMeta{Name: "job"}, Status: snapshotv1alpha1.SnapshotJobStatus{Conditions: tt.conditions}}
			reason, _, done := snapshotJobProgress(job)
			require.Equal(t, tt.wantReason, reason)
			require.Equal(t, tt.wantDone, done)
		})
	}
}

func TestCheckpointHoldsWorkload(t *testing.T) {
	wait := &v1alpha2.CheckpointSpec{Enabled: true, StartupPolicy: v1alpha2.CheckpointStartupPolicyWaitForCheckpoint}
	tests := []struct {
		name   string
		ckpt   *v1alpha2.CheckpointSpec
		reason string
		want   bool
	}{
		{name: "capture in progress holds", ckpt: wait, reason: v1alpha2.CheckpointReasonCaptureInProgress, want: true},
		{name: "missing snapshot holds", ckpt: wait, reason: v1alpha2.CheckpointReasonSnapshotNotFound, want: true},
		{name: "failed capture starts cold", ckpt: wait, reason: v1alpha2.CheckpointReasonCaptureFailed},
		{name: "immediate never holds", ckpt: &v1alpha2.CheckpointSpec{Enabled: true}, reason: v1alpha2.CheckpointReasonCaptureInProgress},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			svc := &v1alpha2.LLMInferenceService{Spec: v1alpha2.LLMInferenceServiceSpec{WorkloadSpec: v1alpha2.WorkloadSpec{Checkpoint: tt.ckpt}}}
			svc.MarkCheckpointNotReady(tt.reason, "")
			require.Equal(t, tt.want, svc.MainCheckpointHoldsWorkload())
		})
	}
}

func TestReconcileCheckpointRejectsTLSCapture(t *testing.T) {
	scheme := runtime.NewScheme()
	require.NoError(t, v1alpha2.AddToScheme(scheme))
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme))
	llmSvc := &v1alpha2.LLMInferenceService{
		ObjectMeta: metav1.ObjectMeta{Name: "svc", Namespace: "ns"},
		Spec: v1alpha2.LLMInferenceServiceSpec{
			Model:        checkpointTestModel(t),
			WorkloadSpec: v1alpha2.WorkloadSpec{Checkpoint: &v1alpha2.CheckpointSpec{Enabled: true}},
		},
	}
	r := &LLMISVCReconciler{Client: fake.NewClientBuilder().WithScheme(scheme).Build(), SnapshotAvailable: true}
	config := &Config{FeatureGates: FeatureGates{Checkpoint: true}, EnableTLS: true}

	require.NoError(t, r.reconcileCheckpoint(t.Context(), llmSvc, config))

	require.Empty(t, config.CheckpointRestores)
	cond := llmSvc.Status.GetCondition(v1alpha2.CheckpointReady)
	require.NotNil(t, cond)
	require.Equal(t, corev1.ConditionFalse, cond.Status)
	require.Equal(t, v1alpha2.CheckpointReasonUnsupportedWorkload, cond.Reason)
	jobs := &snapshotv1alpha1.SnapshotJobList{}
	require.NoError(t, r.List(t.Context(), jobs))
	require.Empty(t, jobs.Items)
}

func TestRunsVLLM(t *testing.T) {
	tests := []struct {
		name      string
		container corev1.Container
		want      bool
	}{
		{name: "preset shell launching vllm", container: corev1.Container{Command: []string{"/bin/bash", "-c"}, Args: []string{"exec vllm serve /mnt/models"}}, want: true},
		{name: "vllm entrypoint", container: corev1.Container{Command: []string{"vllm", "serve"}}, want: true},
		{name: "sglang", container: corev1.Container{Command: []string{"python3", "-m", "sglang.launch_server"}}},
		{name: "image default entrypoint", container: corev1.Container{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, runsVLLM(&tt.container))
		})
	}
}
