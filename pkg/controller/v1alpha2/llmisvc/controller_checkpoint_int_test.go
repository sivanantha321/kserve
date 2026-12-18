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
			Model:        v1alpha2.LLMModelSpec{Name: ptr.To("qwen"), URI: *modelURL},
			WorkloadSpec: v1alpha2.WorkloadSpec{Checkpoint: ckpt},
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

var _ = Describe("LLMInferenceService Controller - Checkpoint", Ordered, func() {
	BeforeAll(func(ctx SpecContext) {
		PatchLLMISVCFeatureGates(ctx, envTest.Client, map[string]bool{"checkpoint": true})
		DeferCleanup(func(ctx SpecContext) {
			PatchLLMISVCFeatureGates(ctx, envTest.Client, nil)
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
})
