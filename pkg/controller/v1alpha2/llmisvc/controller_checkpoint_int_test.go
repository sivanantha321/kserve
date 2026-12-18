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

package llmisvc_test

import (
	"context"

	"github.com/ai-dynamo/snapshot/api/podcontract"
	snapshotv1alpha1 "github.com/ai-dynamo/snapshot/api/v1alpha1"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/retry"
	"k8s.io/utils/ptr"
	"knative.dev/pkg/apis"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/constants"
	. "github.com/kserve/kserve/pkg/controller/v1alpha2/llmisvc/fixture"
)

func checkpointService(name, ns string, ckpt *v1alpha2.CheckpointSpec) *v1alpha2.LLMInferenceService {
	modelURL, err := apis.ParseURL("hf://Qwen/Qwen3-0.6B")
	Expect(err).ToNot(HaveOccurred())
	return &v1alpha2.LLMInferenceService{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: ns},
		Spec: v1alpha2.LLMInferenceServiceSpec{
			Model: v1alpha2.LLMModelSpec{Name: ptr.To("qwen"), URI: *modelURL},
			WorkloadSpec: v1alpha2.WorkloadSpec{
				Checkpoint: ckpt,
				// Automatic capture supports vLLM engines only.
				Template: &corev1.PodSpec{Containers: []corev1.Container{{
					Name: "main", Image: "vllm/vllm-openai:latest", Command: []string{"vllm", "serve"},
				}}},
			},
			Router: &v1alpha2.RouterSpec{
				Route:     &v1alpha2.GatewayRoutesSpec{},
				Gateway:   &v1alpha2.GatewaySpec{},
				Scheduler: &v1alpha2.SchedulerSpec{},
			},
		},
	}
}

// createPodSnapshot stands in for the Snapshot operator, which envtest does not run.
func createPodSnapshot(ctx context.Context, name, ns string, annotations map[string]string, ready bool) *snapshotv1alpha1.PodSnapshot {
	GinkgoHelper()
	snap := &snapshotv1alpha1.PodSnapshot{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: ns, Annotations: annotations},
		Spec: snapshotv1alpha1.PodSnapshotSpec{
			Source: snapshotv1alpha1.PodSnapshotSource{
				PodRef: snapshotv1alpha1.PodReference{Name: "capture-pod", Containers: []string{"main"}},
			},
		},
	}
	Expect(envTest.Create(ctx, snap)).To(Succeed())
	if ready {
		markPodSnapshotReady(ctx, snap)
	}
	return snap
}

func markPodSnapshotReady(ctx context.Context, snap *snapshotv1alpha1.PodSnapshot) {
	GinkgoHelper()
	Expect(retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &snapshotv1alpha1.PodSnapshot{}
		if err := envTest.Get(ctx, client.ObjectKeyFromObject(snap), current); err != nil {
			return err
		}
		meta.SetStatusCondition(&current.Status.Conditions, metav1.Condition{
			Type:   snapshotv1alpha1.PodSnapshotConditionReady,
			Status: metav1.ConditionTrue,
			Reason: "Captured",
		})
		return envTest.Status().Update(ctx, current)
	})).To(Succeed())
}

func expectCheckpointCondition(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, status corev1.ConditionStatus, reason string) *v1alpha2.LLMInferenceService {
	GinkgoHelper()
	current := &v1alpha2.LLMInferenceService{}
	Eventually(func(g Gomega, ctx context.Context) {
		g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(llmSvc), current)).To(Succeed())
		cond := current.Status.GetCondition(v1alpha2.CheckpointReady)
		g.Expect(cond).ToNot(BeNil())
		g.Expect(cond.Status).To(BeComparableTo(status))
		g.Expect(cond.Reason).To(BeComparableTo(reason))
	}).WithContext(ctx).Should(Succeed())
	return current
}

func expectRestoreTemplate(ctx context.Context, svcName, ns, snapshotName string) {
	GinkgoHelper()
	Eventually(func(g Gomega, ctx context.Context) {
		d := &appsv1.Deployment{}
		g.Expect(envTest.Get(ctx, types.NamespacedName{Name: svcName + "-kserve", Namespace: ns}, d)).To(Succeed())
		g.Expect(d.Spec.Template.Annotations).To(HaveKeyWithValue(podcontract.RestoreFromAnnotation, snapshotName))
		pod := &corev1.Pod{ObjectMeta: d.Spec.Template.ObjectMeta, Spec: d.Spec.Template.Spec}
		g.Expect(podcontract.Validate(pod, podcontract.Request{SnapshotName: snapshotName, SourceContainer: "main"})).To(Succeed())
	}).WithContext(ctx).Should(Succeed())
}

func expectColdTemplate(ctx context.Context, svcName, ns string) {
	GinkgoHelper()
	Consistently(func(g Gomega, ctx context.Context) {
		d := &appsv1.Deployment{}
		g.Expect(envTest.Get(ctx, types.NamespacedName{Name: svcName + "-kserve", Namespace: ns}, d)).To(Succeed())
		g.Expect(d.Spec.Template.Annotations).ToNot(HaveKey(podcontract.RestoreFromAnnotation))
	}).WithContext(ctx).WithTimeout(2 * podSnapshotWatchSettle).Should(Succeed())
}

const podSnapshotWatchSettle = 500_000_000 // 500ms

// expectSnapshotJob waits for the controller to create the role's capture job.
func expectSnapshotJob(ctx context.Context, svcName, ns string) *snapshotv1alpha1.SnapshotJob {
	GinkgoHelper()
	job := &snapshotv1alpha1.SnapshotJob{}
	Eventually(func(g Gomega, ctx context.Context) {
		jobs := &snapshotv1alpha1.SnapshotJobList{}
		g.Expect(envTest.List(ctx, jobs, client.InNamespace(ns), client.MatchingLabels{
			constants.KubernetesAppNameLabelKey: svcName,
			constants.CheckpointRoleLabelKey:    "main",
		})).To(Succeed())
		g.Expect(jobs.Items).To(HaveLen(1))
		*job = jobs.Items[0]
	}).WithContext(ctx).Should(Succeed())
	return job
}

// setSnapshotJobCondition stands in for the Snapshot operator, which envtest does not run.
func setSnapshotJobCondition(ctx context.Context, job *snapshotv1alpha1.SnapshotJob, condType, reason string) {
	GinkgoHelper()
	Expect(retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &snapshotv1alpha1.SnapshotJob{}
		if err := envTest.Get(ctx, client.ObjectKeyFromObject(job), current); err != nil {
			return err
		}
		meta.SetStatusCondition(&current.Status.Conditions, metav1.Condition{
			Type: condType, Status: metav1.ConditionTrue, Reason: reason, Message: "simulated",
		})
		if condType == snapshotv1alpha1.SnapshotJobConditionCompleted {
			current.Status.PodSnapshotName = current.Name
		}
		return envTest.Status().Update(ctx, current)
	})).To(Succeed())
}

// completeCapture simulates a successful capture of the service's main role and waits for the restore.
func completeCapture(ctx context.Context, llmSvc *v1alpha2.LLMInferenceService, svcName, ns string) *snapshotv1alpha1.SnapshotJob {
	GinkgoHelper()
	pending := expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureInProgress)
	job := expectSnapshotJob(ctx, svcName, ns)
	createPodSnapshot(ctx, job.Name, ns,
		map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: pending.Status.Checkpoints.Main.CompatibilityHash}, true)
	setSnapshotJobCondition(ctx, job, snapshotv1alpha1.SnapshotJobConditionCompleted, snapshotv1alpha1.ReasonJobCompleted)
	expectCheckpointCondition(ctx, llmSvc, corev1.ConditionTrue, "")
	expectRestoreTemplate(ctx, svcName, ns, job.Name)
	return job
}

var _ = Describe("LLMInferenceService Controller - Checkpoint", Ordered, func() {
	BeforeAll(func(ctx SpecContext) {
		PatchLLMISVCFeatureGates(ctx, envTest.Client, map[string]bool{"checkpoint": true})
		// Automatic capture refuses TLS workloads: Snapshot's readiness probe speaks plain HTTP only.
		PatchIngressConfigKey(ctx, envTest.Client, "enableLLMInferenceServiceTLS", false)
		DeferCleanup(func(ctx SpecContext) {
			PatchLLMISVCFeatureGates(ctx, envTest.Client, nil)
			PatchIngressConfigKey(ctx, envTest.Client, "enableLLMInferenceServiceTLS", true)
		})
	})

	It("restores from a Ready, compatible snapshot reference", func(ctx SpecContext) {
		svcName := "test-ckpt-ref"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{
			Enabled:     true,
			SnapshotRef: &corev1.LocalObjectReference{Name: "qwen-snapshot"},
		})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		// The hash is only known once the controller computed it for this engine configuration.
		pending := expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonSnapshotNotFound)
		Expect(pending.Status.Checkpoints).ToNot(BeNil())
		Expect(pending.Status.Checkpoints.Main).ToNot(BeNil())
		hash := pending.Status.Checkpoints.Main.CompatibilityHash
		Expect(hash).ToNot(BeEmpty())
		expectColdTemplate(ctx, svcName, testNs.Name)

		createPodSnapshot(ctx, "qwen-snapshot", testNs.Name,
			map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: hash}, true)

		ready := expectCheckpointCondition(ctx, llmSvc, corev1.ConditionTrue, "")
		Expect(ready.Status.Checkpoints.Main.PodSnapshotName).To(BeComparableTo("qwen-snapshot"))
		expectRestoreTemplate(ctx, svcName, testNs.Name, "qwen-snapshot")
	})

	It("renders cold until a referenced snapshot becomes Ready", func(ctx SpecContext) {
		svcName := "test-ckpt-not-ready"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{
			Enabled:     true,
			SnapshotRef: &corev1.LocalObjectReference{Name: "late-snapshot"},
		})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		pending := expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonSnapshotNotFound)
		hash := pending.Status.Checkpoints.Main.CompatibilityHash

		snap := createPodSnapshot(ctx, "late-snapshot", testNs.Name,
			map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: hash}, false)
		expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureInProgress)
		expectColdTemplate(ctx, svcName, testNs.Name)

		markPodSnapshotReady(ctx, snap)
		expectCheckpointCondition(ctx, llmSvc, corev1.ConditionTrue, "")
		expectRestoreTemplate(ctx, svcName, testNs.Name, "late-snapshot")
	})

	It("refuses a snapshot captured from another engine configuration", func(ctx SpecContext) {
		svcName := "test-ckpt-incompatible"
		testNs := NewTestNamespace(ctx, envTest)

		createPodSnapshot(ctx, "other-snapshot", testNs.Name,
			map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: "not-this-engine"}, true)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{
			Enabled:     true,
			SnapshotRef: &corev1.LocalObjectReference{Name: "other-snapshot"},
		})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonSnapshotIncompatible)
		expectColdTemplate(ctx, svcName, testNs.Name)
	})

	It("clears the condition and renders cold when checkpoint is disabled", func(ctx SpecContext) {
		svcName := "test-ckpt-disabled"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{Enabled: false})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		getDeployment(ctx, svcName+"-kserve", testNs.Name)
		Consistently(func(g Gomega, ctx context.Context) {
			current := &v1alpha2.LLMInferenceService{}
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(llmSvc), current)).To(Succeed())
			g.Expect(current.Status.GetCondition(v1alpha2.CheckpointReady)).To(BeNil())
			g.Expect(current.Status.Checkpoints).To(BeNil())
		}).WithContext(ctx).WithTimeout(2 * podSnapshotWatchSettle).Should(Succeed())
		expectColdTemplate(ctx, svcName, testNs.Name)
	})

	It("captures the engine with a SnapshotJob and restores from its snapshot", func(ctx SpecContext) {
		svcName := "test-ckpt-auto"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{Enabled: true})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		pending := expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureInProgress)
		hash := pending.Status.Checkpoints.Main.CompatibilityHash
		job := expectSnapshotJob(ctx, svcName, testNs.Name)
		Expect(job.Spec.PodTemplate.Labels).To(BeComparableTo(map[string]string{
			constants.KubernetesPartOfLabelKey:  constants.LLMInferenceServicePartOfValue,
			constants.KubernetesAppNameLabelKey: svcName,
			constants.CheckpointRoleLabelKey:    "main",
		}))
		Expect(job.Spec.PodSnapshotTemplate.Metadata.Annotations).To(BeComparableTo(
			map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: hash}))
		expectColdTemplate(ctx, svcName, testNs.Name)

		snap := createPodSnapshot(ctx, job.Name, testNs.Name,
			map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: hash}, true)
		setSnapshotJobCondition(ctx, job, snapshotv1alpha1.SnapshotJobConditionCompleted, snapshotv1alpha1.ReasonJobCompleted)

		expectCheckpointCondition(ctx, llmSvc, corev1.ConditionTrue, "")
		expectRestoreTemplate(ctx, svcName, testNs.Name, job.Name)
		Eventually(func(g Gomega, ctx context.Context) {
			current := &snapshotv1alpha1.PodSnapshot{}
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(snap), current)).To(Succeed())
			g.Expect(current.OwnerReferences).To(HaveLen(1))
			g.Expect(current.OwnerReferences[0].Name).To(BeComparableTo(svcName))
		}).WithContext(ctx).Should(Succeed())
	})

	It("reports a failed capture without starting another", func(ctx SpecContext) {
		svcName := "test-ckpt-failed"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{Enabled: true})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		job := expectSnapshotJob(ctx, svcName, testNs.Name)
		setSnapshotJobCondition(ctx, job, snapshotv1alpha1.SnapshotJobConditionFailed, snapshotv1alpha1.ReasonDeadlineExceeded)

		expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureFailed)
		Consistently(func(g Gomega, ctx context.Context) {
			current := &snapshotv1alpha1.SnapshotJob{}
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(job), current)).To(Succeed())
			g.Expect(current.UID).To(BeComparableTo(job.UID))
		}).WithContext(ctx).WithTimeout(2 * podSnapshotWatchSettle).Should(Succeed())
		expectColdTemplate(ctx, svcName, testNs.Name)
	})

	It("holds the workload at zero replicas until the snapshot is Ready under WaitForCheckpoint", func(ctx SpecContext) {
		svcName := "test-ckpt-wait"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{
			Enabled:       true,
			StartupPolicy: v1alpha2.CheckpointStartupPolicyWaitForCheckpoint,
		})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		pending := expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureInProgress)
		hash := pending.Status.Checkpoints.Main.CompatibilityHash
		Eventually(func(g Gomega, ctx context.Context) {
			d := &appsv1.Deployment{}
			g.Expect(envTest.Get(ctx, types.NamespacedName{Name: svcName + "-kserve", Namespace: testNs.Name}, d)).To(Succeed())
			g.Expect(d.Spec.Replicas).To(BeComparableTo(ptr.To(int32(0))))
			current := &v1alpha2.LLMInferenceService{}
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(llmSvc), current)).To(Succeed())
			cond := current.Status.GetCondition(v1alpha2.WorkloadReady)
			g.Expect(cond).ToNot(BeNil())
			g.Expect(cond.Reason).To(BeComparableTo(v1alpha2.CheckpointReasonCaptureInProgress))
		}).WithContext(ctx).Should(Succeed())

		job := expectSnapshotJob(ctx, svcName, testNs.Name)
		createPodSnapshot(ctx, job.Name, testNs.Name,
			map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: hash}, true)
		setSnapshotJobCondition(ctx, job, snapshotv1alpha1.SnapshotJobConditionCompleted, snapshotv1alpha1.ReasonJobCompleted)

		expectRestoreTemplate(ctx, svcName, testNs.Name, job.Name)
		Eventually(func(g Gomega, ctx context.Context) {
			d := &appsv1.Deployment{}
			g.Expect(envTest.Get(ctx, types.NamespacedName{Name: svcName + "-kserve", Namespace: testNs.Name}, d)).To(Succeed())
			g.Expect(d.Spec.Replicas).To(BeComparableTo(ptr.To(int32(1))))
		}).WithContext(ctx).Should(Succeed())
	})

	It("starts another capture when the failed SnapshotJob is deleted", func(ctx SpecContext) {
		svcName := "test-ckpt-recapture"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{Enabled: true})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		job := expectSnapshotJob(ctx, svcName, testNs.Name)
		setSnapshotJobCondition(ctx, job, snapshotv1alpha1.SnapshotJobConditionFailed, snapshotv1alpha1.ReasonDeadlineExceeded)
		expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureFailed)

		Expect(envTest.Delete(ctx, job)).To(Succeed())
		Eventually(func(g Gomega, ctx context.Context) {
			current := &snapshotv1alpha1.SnapshotJob{}
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(job), current)).To(Succeed())
			g.Expect(current.UID).ToNot(BeComparableTo(job.UID))
		}).WithContext(ctx).Should(Succeed())
		expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureInProgress)
	})

	It("captures again on an engine change and deletes the superseded job once the new snapshot is Ready", func(ctx SpecContext) {
		svcName := "test-ckpt-change"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{Enabled: true})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		first := completeCapture(ctx, llmSvc, svcName, testNs.Name)

		Expect(retry.RetryOnConflict(retry.DefaultRetry, func() error {
			current := &v1alpha2.LLMInferenceService{}
			if err := envTest.Get(ctx, client.ObjectKeyFromObject(llmSvc), current); err != nil {
				return err
			}
			current.Spec.Model.Name = ptr.To("qwen-v2")
			return envTest.Update(ctx, current)
		})).To(Succeed())

		var second snapshotv1alpha1.SnapshotJob
		Eventually(func(g Gomega, ctx context.Context) {
			jobs := &snapshotv1alpha1.SnapshotJobList{}
			g.Expect(envTest.List(ctx, jobs, client.InNamespace(testNs.Name), client.MatchingLabels{
				constants.KubernetesAppNameLabelKey: svcName,
			})).To(Succeed())
			g.Expect(jobs.Items).To(HaveLen(2), "the superseded job stays until the new snapshot is Ready")
			for _, j := range jobs.Items {
				if j.Name != first.Name {
					second = j
				}
			}
		}).WithContext(ctx).Should(Succeed())
		pending := expectCheckpointCondition(ctx, llmSvc, corev1.ConditionFalse, v1alpha2.CheckpointReasonCaptureInProgress)

		createPodSnapshot(ctx, second.Name, testNs.Name,
			map[string]string{constants.CheckpointCompatibilityHashAnnotationKey: pending.Status.Checkpoints.Main.CompatibilityHash}, true)
		setSnapshotJobCondition(ctx, &second, snapshotv1alpha1.SnapshotJobConditionCompleted, snapshotv1alpha1.ReasonJobCompleted)

		expectRestoreTemplate(ctx, svcName, testNs.Name, second.Name)
		Eventually(func(g Gomega, ctx context.Context) {
			jobs := &snapshotv1alpha1.SnapshotJobList{}
			g.Expect(envTest.List(ctx, jobs, client.InNamespace(testNs.Name), client.MatchingLabels{
				constants.KubernetesAppNameLabelKey: svcName,
			})).To(Succeed())
			g.Expect(jobs.Items).To(HaveLen(1))
			g.Expect(jobs.Items[0].Name).To(BeComparableTo(second.Name))
		}).WithContext(ctx).Should(Succeed())
	})

	It("leaves a captured snapshot unowned under deletionPolicy Retain", func(ctx SpecContext) {
		svcName := "test-ckpt-retain"
		testNs := NewTestNamespace(ctx, envTest)

		llmSvc := checkpointService(svcName, testNs.Name, &v1alpha2.CheckpointSpec{
			Enabled:        true,
			DeletionPolicy: v1alpha2.CheckpointDeletionPolicyRetain,
		})
		Expect(envTest.Create(ctx, llmSvc)).To(Succeed())
		defer func() { testNs.DeleteAndWait(ctx, llmSvc) }()

		job := completeCapture(ctx, llmSvc, svcName, testNs.Name)
		Consistently(func(g Gomega, ctx context.Context) {
			current := &snapshotv1alpha1.PodSnapshot{}
			g.Expect(envTest.Get(ctx, types.NamespacedName{Name: job.Name, Namespace: testNs.Name}, current)).To(Succeed())
			g.Expect(current.OwnerReferences).To(BeEmpty())
		}).WithContext(ctx).WithTimeout(2 * podSnapshotWatchSettle).Should(Succeed())
	})
})
