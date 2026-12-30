//! Core Token-as-Time LIF neuron dynamics, FastSigmoid STE surrogate gradients,
//! and combined SNN × BitNet b1.58 sparsity / SOPs metrics.

pub mod lif;
pub mod metrics;

pub use lif::{
    LifConfig, LifSeqOutput, lif_forward_seq, lif_forward_seq_with_state, lif_step,
    surrogate_spike_ste,
};
pub use metrics::{
    SopsReport, SparsityMetrics, effective_synapse_rate, estimate_sops, firing_rate,
    firing_rate_tensor, mean_spike_level, weight_zero_ratio, weight_zero_ratio_tensor,
};

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::*;

    fn test_device() -> Device {
        #[cfg(feature = "cuda")]
        {
            Device::cuda(0)
        }
        #[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
        {
            Device::vulkan(Default::default())
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), feature = "metal"))]
        {
            Device::metal(Default::default())
        }
        #[cfg(all(
            not(feature = "cuda"),
            not(feature = "vulkan"),
            not(feature = "metal"),
            feature = "cpu"
        ))]
        {
            Device::flex()
        }
        #[cfg(not(any(
            feature = "cuda",
            feature = "vulkan",
            feature = "metal",
            feature = "cpu"
        )))]
        {
            Device::default()
        }
    }

    fn tensor_to_f32_vec<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
        t.clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("tensor data should convert to Vec<f32>")
    }

    #[test]
    fn lif_config_defaults_and_builders() {
        let cfg = LifConfig::default();
        assert_eq!(cfg.beta, 0.5);
        assert_eq!(cfg.v_th, 1.0);
        assert_eq!(cfg.surrogate_alpha, 10.0);
        assert!(!cfg.hard_reset, "default reset must be soft reset");
        assert_eq!(cfg.max_spike_level, 1, "default mode must be binary (D=1)");
        assert!(!cfg.bipolar, "default mode must be unipolar");

        let custom = LifConfig::new(0.8, 0.75, 5.0)
            .with_hard_reset(true)
            .with_max_spike_level(4)
            .with_bipolar(true);
        assert_eq!(custom.beta, 0.8);
        assert_eq!(custom.v_th, 0.75);
        assert_eq!(custom.surrogate_alpha, 5.0);
        assert!(custom.hard_reset);
        assert_eq!(custom.max_spike_level, 4);
        assert!(custom.bipolar);

        // Serde backward compatibility: legacy serialized configs missing `bipolar` default to `false`
        struct LegacyLifMap(usize);
        impl<'de> serde::de::MapAccess<'de> for LegacyLifMap {
            type Error = serde::de::value::Error;

            fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Self::Error> {
                const KEYS: [&str; 5] = [
                    "beta",
                    "v_th",
                    "surrogate_alpha",
                    "hard_reset",
                    "max_spike_level",
                ];
                if self.0 >= KEYS.len() {
                    return Ok(None);
                }
                let key = KEYS[self.0];
                self.0 += 1;
                seed.deserialize(serde::de::value::StrDeserializer::new(key))
                    .map(Some)
            }

            fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Self::Error> {
                match self.0 - 1 {
                    0 => seed.deserialize(serde::de::value::F32Deserializer::new(0.5)),
                    1 => seed.deserialize(serde::de::value::F32Deserializer::new(1.0)),
                    2 => seed.deserialize(serde::de::value::F32Deserializer::new(10.0)),
                    3 => seed.deserialize(serde::de::value::BoolDeserializer::new(false)),
                    4 => seed.deserialize(serde::de::value::U32Deserializer::new(1)),
                    _ => unreachable!(),
                }
            }
        }
        let parsed = <LifConfig as serde::Deserialize>::deserialize(
            serde::de::value::MapAccessDeserializer::new(LegacyLifMap(0)),
        )
        .expect("legacy LifConfig map without `bipolar` must deserialize");
        assert!(!parsed.bipolar);
        assert_eq!(parsed, LifConfig::default());
    }

    #[test]
    fn binary_spikes_are_in_zero_one_with_exact_threshold() {
        let device = test_device();
        let cfg = LifConfig::new(0.5, 1.0, 10.0);
        let v = Tensor::<1>::from_floats([-2.0, 0.0, 0.9999, 1.0, 1.0001, 5.0], &device);

        let spikes = surrogate_spike_ste(v, &cfg);
        let vals = tensor_to_f32_vec(&spikes);
        assert_eq!(vals, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        for &s in &vals {
            assert!(s == 0.0 || s == 1.0, "binary spike must be 0 or 1, got {s}");
        }
    }

    #[test]
    fn soft_reset_vs_hard_reset_behavior() {
        let device = test_device();

        // v_prev = [0.0, 0.5], input = [1.4, 0.4], beta = 0.5, v_th = 1.0
        // Pre-reset V = [1.4, 0.65] -> spikes = [1.0, 0.0]
        // Soft reset: V_next = [1.4 - 1.0, 0.65 - 0.0] = [0.4, 0.65]
        // Hard reset: V_next = [1.4 * 0.0, 0.65 * 1.0] = [0.0, 0.65]
        let v_prev = Tensor::<2>::from_floats([[0.0, 0.5]], &device);
        let input = Tensor::<2>::from_floats([[1.4, 0.4]], &device);

        let soft_cfg = LifConfig::new(0.5, 1.0, 10.0).with_hard_reset(false);
        let (s_soft, v_soft) = lif_step(input.clone(), v_prev.clone(), &soft_cfg);
        assert_eq!(tensor_to_f32_vec(&s_soft), vec![1.0, 0.0]);
        let v_soft_vals = tensor_to_f32_vec(&v_soft);
        assert!((v_soft_vals[0] - 0.4).abs() < 1e-6);
        assert!((v_soft_vals[1] - 0.65).abs() < 1e-6);

        let hard_cfg = LifConfig::new(0.5, 1.0, 10.0).with_hard_reset(true);
        let (s_hard, v_hard) = lif_step(input, v_prev, &hard_cfg);
        assert_eq!(tensor_to_f32_vec(&s_hard), vec![1.0, 0.0]);
        let v_hard_vals = tensor_to_f32_vec(&v_hard);
        assert!((v_hard_vals[0] - 0.0).abs() < 1e-6);
        assert!((v_hard_vals[1] - 0.65).abs() < 1e-6);
    }

    #[test]
    fn isn_mode_clamping_and_reset() {
        let device = test_device();
        let cfg = LifConfig::new(0.5, 0.5, 10.0).with_max_spike_level(3);

        // V / 0.5 = [-1.0, 0.8, 1.0, 2.6, 3.0, 7.2]
        // floor   = [-1.0, 0.0, 1.0, 2.0, 3.0, 7.0]
        // clamp(0, 3) = [0.0, 0.0, 1.0, 2.0, 3.0, 3.0]
        let v = Tensor::<1>::from_floats([-0.5, 0.4, 0.5, 1.3, 1.5, 3.6], &device);
        let spikes = surrogate_spike_ste(v, &cfg);
        assert_eq!(
            tensor_to_f32_vec(&spikes),
            vec![0.0, 0.0, 1.0, 2.0, 3.0, 3.0]
        );

        // Check soft reset subtracts S * V_th: V = 1.3 -> S = 2 -> V_next = 1.3 - 2 * 0.5 = 0.3
        let input = Tensor::<2>::from_floats([[1.3, 3.6]], &device);
        let v_prev = Tensor::<2>::zeros([1, 2], &device);
        let (s_soft, v_next_soft) = lif_step(input.clone(), v_prev.clone(), &cfg);
        assert_eq!(tensor_to_f32_vec(&s_soft), vec![2.0, 3.0]);
        let v_soft_vals = tensor_to_f32_vec(&v_next_soft);
        assert!((v_soft_vals[0] - 0.3).abs() < 1e-5);
        assert!((v_soft_vals[1] - 2.1).abs() < 1e-5);

        // Check hard reset clears fired neurons to 0.0 even when S > 1
        let hard_cfg = cfg.with_hard_reset(true);
        let (s_hard, v_next_hard) = lif_step(input, v_prev, &hard_cfg);
        assert_eq!(tensor_to_f32_vec(&s_hard), vec![2.0, 3.0]);
        assert_eq!(tensor_to_f32_vec(&v_next_hard), vec![0.0, 0.0]);
    }

    #[test]
    fn lif_forward_seq_matches_iterated_lif_step() {
        let device = test_device();
        let batch = 2usize;
        let seq_len = 6usize;
        let channels = 4usize;

        // Deterministic varied input currents [B, T, C]
        let mut raw = Vec::with_capacity(batch * seq_len * channels);
        for b in 0..batch {
            for t in 0..seq_len {
                for c in 0..channels {
                    let idx = (b * seq_len * channels + t * channels + c) as f32;
                    raw.push(((idx * 1.37).sin() * 1.8) + 0.35);
                }
            }
        }
        let input = Tensor::<3>::from_data(TensorData::new(raw, [batch, seq_len, channels]), &device);

        let configs = [
            LifConfig::new(0.65, 0.9, 10.0).with_hard_reset(false),
            LifConfig::new(0.65, 0.9, 10.0).with_hard_reset(true),
            LifConfig::new(0.75, 0.6, 8.0)
                .with_hard_reset(false)
                .with_max_spike_level(4),
        ];

        for cfg in &configs {
            let seq_out = lif_forward_seq_with_state(input.clone(), None, cfg);
            let seq_spikes_only = lif_forward_seq(input.clone(), cfg);

            let mut v = Tensor::<2>::zeros([batch, channels], &device);
            let mut step_outputs = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let x_t = input
                    .clone()
                    .slice([0..batch, t..t + 1, 0..channels])
                    .squeeze_dim::<2>(1);
                let (s_t, v_next) = lif_step(x_t, v, cfg);
                v = v_next;
                step_outputs.push(s_t);
            }
            let stepped_spikes = Tensor::stack::<3>(step_outputs, 1);

            let seq_vals = tensor_to_f32_vec(&seq_out.spikes);
            let seq_only_vals = tensor_to_f32_vec(&seq_spikes_only);
            let step_vals = tensor_to_f32_vec(&stepped_spikes);
            let v_seq_vals = tensor_to_f32_vec(&seq_out.v_final);
            let v_step_vals = tensor_to_f32_vec(&v);

            for (a, b) in seq_vals.iter().zip(step_vals.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "spike mismatch for {cfg:?}: seq={a}, step={b}"
                );
            }
            for (a, b) in seq_vals.iter().zip(seq_only_vals.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
            for (a, b) in v_seq_vals.iter().zip(v_step_vals.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "v_final mismatch for {cfg:?}: seq={a}, step={b}"
                );
            }
        }
    }

    #[test]
    fn autodiff_fast_sigmoid_ste_produces_exact_analytical_gradients() {
        let device = test_device().autodiff();
        let cfg = LifConfig::new(0.5, 1.0, 4.0);

        let raw_v = vec![-0.5_f32, 0.5, 1.0, 1.25, 2.0];
        let v = Tensor::<1>::from_data(TensorData::new(raw_v.clone(), [raw_v.len()]), &device)
            .require_grad();

        let spikes = surrogate_spike_ste(v.clone(), &cfg);
        // Forward values must still be exact hard binary spikes
        assert_eq!(tensor_to_f32_vec(&spikes), vec![0.0, 0.0, 1.0, 1.0, 1.0]);

        let loss = spikes.sum();
        let grads = loss.backward();
        let v_grad = v
            .grad(&grads)
            .expect("gradient with respect to membrane potential must exist");
        let grad_vals = tensor_to_f32_vec(&v_grad);

        for (&vi, &gi) in raw_v.iter().zip(grad_vals.iter()) {
            let x = vi - cfg.v_th;
            let expected = 0.5 / (1.0 + cfg.surrogate_alpha * x.abs()).powi(2);
            assert!(gi.is_finite() && gi > 0.0, "grad must be finite & > 0: {gi}");
            assert!(
                (gi - expected).abs() < 1e-5,
                "FastSigmoid STE grad mismatch at v={vi}: got {gi}, expected {expected}"
            );
        }
    }

    #[test]
    fn autodiff_isn_ste_and_bptt_sequence_gradients() {
        let device = test_device().autodiff();

        // 1. ISN D=3 exact analytical multi-threshold FastSigmoid gradient check
        let isn_cfg = LifConfig::new(0.5, 0.8, 3.0).with_max_spike_level(3);
        let raw_v = vec![0.2_f32, 0.8, 1.6, 2.5];
        let v = Tensor::<1>::from_data(TensorData::new(raw_v.clone(), [raw_v.len()]), &device)
            .require_grad();
        let s_isn = surrogate_spike_ste(v.clone(), &isn_cfg);
        assert_eq!(tensor_to_f32_vec(&s_isn), vec![0.0, 1.0, 2.0, 3.0]);

        let grads = s_isn.sum().backward();
        let g_isn = tensor_to_f32_vec(&v.grad(&grads).expect("ISN grad must exist"));
        for (&vi, &gi) in raw_v.iter().zip(g_isn.iter()) {
            let expected: f32 = (1..=3)
                .map(|k| {
                    let x = vi - (k as f32) * isn_cfg.v_th;
                    0.5 / (1.0 + isn_cfg.surrogate_alpha * x.abs()).powi(2)
                })
                .sum();
            assert!(gi.is_finite() && gi > 0.0);
            assert!(
                (gi - expected).abs() < 1e-5,
                "ISN STE grad mismatch at v={vi}: got {gi}, expected {expected}"
            );
        }

        // 2. End-to-end BPTT through lif_forward_seq
        let bptt_cfg = LifConfig::new(0.7, 1.0, 5.0);
        let input = Tensor::<3>::from_floats(
            [[[0.6, 1.2, 0.3], [0.7, 0.4, 1.1], [0.5, 0.9, 0.8]]],
            &device,
        )
        .require_grad();
        let spikes = lif_forward_seq(input.clone(), &bptt_cfg);
        let loss = spikes.mean();
        let grads = loss.backward();
        let input_grad = tensor_to_f32_vec(
            &input
                .grad(&grads)
                .expect("BPTT gradient for LIF input sequence must exist"),
        );
        assert_eq!(input_grad.len(), 9);
        assert!(
            input_grad.iter().all(|g| g.is_finite()),
            "all BPTT gradients must be finite: {input_grad:?}"
        );
        assert!(
            input_grad.iter().any(|g| g.abs() > 1e-6),
            "BPTT gradients must be non-zero: {input_grad:?}"
        );
    }

    #[test]
    fn sparsity_metrics_and_sops_calculations() {
        let device = test_device();

        // 2 active out of 8 elements -> r_spike = 0.25; ISN level 2 still counts as active (> 0)
        let spikes = Tensor::<2>::from_floats([[0.0, 1.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], &device);
        let r = firing_rate(&spikes);
        assert!((r - 0.25).abs() < 1e-6);
        let mean_lvl = mean_spike_level(&spikes);
        assert!((mean_lvl - 0.375).abs() < 1e-6);

        // Ternary weights: 2 zeros out of 6 -> w_zero = 1/3
        let w_q = Tensor::<2>::from_floats([[-1.0, 0.0, 1.0], [0.0, 1.0, -1.0]], &device);
        let wz = weight_zero_ratio(&w_q);
        assert!((wz - (1.0 / 3.0)).abs() < 1e-6);

        let metrics = SparsityMetrics::from_tensors(&spikes, &w_q);
        // eff_ops = 0.25 * (1 - 1/3) = 1/6
        assert!((metrics.eff_ops - (1.0 / 6.0)).abs() < 1e-6);
        assert!((metrics.spike_sparsity() - 0.75).abs() < 1e-6);
        assert!((metrics.op_reduction_factor() - 6.0).abs() < 1e-5);

        // Design doc Section 2.5 reference check: r_spike = 0.113, w_zero = 0.35
        let report = SopsReport::compute(1_000_000, 0.113, 0.35);
        assert!((report.metrics.eff_ops - 0.07345).abs() < 1e-6);
        assert!((report.active_sops - 73_450.0).abs() < 1.0);
        assert!((report.reduction_factor() - (1.0 / 0.07345)).abs() < 1e-4);
    }

    #[test]
    fn lif_config_works_with_burn_module_skip() {
        #[derive(Module, Debug)]
        struct DummyLifHolder {
            #[module(skip)]
            lif: LifConfig,
            scale: burn::module::Param<Tensor<1>>,
        }

        let device = test_device();
        let holder = DummyLifHolder {
            lif: LifConfig::default(),
            scale: burn::module::Param::initialized(
                burn::module::ParamId::new(),
                Tensor::ones([4], &device),
            ),
        };
        let x = Tensor::<3>::ones([1, 2, 4], &device) * holder.scale.val().unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
        let s = lif_forward_seq(x, &holder.lif);
        assert_eq!(s.dims(), [1, 2, 4]);
    }

    #[test]
    fn bipolar_binary_forward_and_soft_vs_hard_reset() {
        let device = test_device();
        let cfg = LifConfig::new(0.5, 1.0, 10.0).with_bipolar(true);

        // Threshold boundaries at -1.0 and +1.0
        let v = Tensor::<1>::from_floats(
            [-3.5, -1.0001, -1.0, -0.9999, 0.0, 0.9999, 1.0, 1.0001, 2.5],
            &device,
        );
        let spikes = surrogate_spike_ste(v, &cfg);
        assert_eq!(
            tensor_to_f32_vec(&spikes),
            vec![-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        );

        // Soft reset on positive, negative, and silent channels:
        // v_prev = [0.0, 0.0, 0.5], input = [1.4, -1.4, -0.4], beta = 0.5, v_th = 1.0
        // V = [1.4, -1.4, -0.15] -> S = [1.0, -1.0, 0.0]
        // Soft reset: V_next = V - S * V_th = [0.4, -0.4, -0.15] (raises -1.4 back toward 0)
        // Hard reset: V_next = V * (1 - |S|) = [0.0, 0.0, -0.15]
        let v_prev = Tensor::<2>::from_floats([[0.0, 0.0, 0.5]], &device);
        let input = Tensor::<2>::from_floats([[1.4, -1.4, -0.4]], &device);

        let (s_soft, v_soft) = lif_step(input.clone(), v_prev.clone(), &cfg);
        assert_eq!(tensor_to_f32_vec(&s_soft), vec![1.0, -1.0, 0.0]);
        let vs = tensor_to_f32_vec(&v_soft);
        assert!((vs[0] - 0.4).abs() < 1e-6);
        assert!((vs[1] - (-0.4)).abs() < 1e-6);
        assert!((vs[2] - (-0.15)).abs() < 1e-6);

        let hard_cfg = cfg.with_hard_reset(true);
        let (s_hard, v_hard) = lif_step(input, v_prev, &hard_cfg);
        assert_eq!(tensor_to_f32_vec(&s_hard), vec![1.0, -1.0, 0.0]);
        let vh = tensor_to_f32_vec(&v_hard);
        assert!((vh[0] - 0.0).abs() < 1e-6);
        assert!((vh[1] - 0.0).abs() < 1e-6);
        assert!((vh[2] - (-0.15)).abs() < 1e-6);
    }

    #[test]
    fn bipolar_isn_forward_clamping_and_reset() {
        let device = test_device();
        let cfg = LifConfig::new(0.5, 0.5, 8.0)
            .with_max_spike_level(3)
            .with_bipolar(true);

        // V / 0.5 = [-7.2, -3.0, -2.6, -1.0, -0.8, 0.0, 0.8, 1.0, 2.6, 3.0, 7.2]
        // Expected bipolar ISN spikes in [-3, +3]:
        // [-3.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0]
        let v = Tensor::<1>::from_floats(
            [-3.6, -1.5, -1.3, -0.5, -0.4, 0.0, 0.4, 0.5, 1.3, 1.5, 3.6],
            &device,
        );
        let spikes = surrogate_spike_ste(v, &cfg);
        assert_eq!(
            tensor_to_f32_vec(&spikes),
            vec![-3.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0]
        );

        // Soft reset: V = [-1.3, -3.6, 1.3, -0.2], S = [-2, -3, 2, 0]
        // V_next = [-1.3 - (-2)*0.5, -3.6 - (-3)*0.5, 1.3 - 2*0.5, -0.2] = [-0.3, -2.1, 0.3, -0.2]
        let input = Tensor::<2>::from_floats([[-1.3, -3.6, 1.3, -0.2]], &device);
        let v_prev = Tensor::<2>::zeros([1, 4], &device);
        let (s_soft, v_soft) = lif_step(input.clone(), v_prev.clone(), &cfg);
        assert_eq!(tensor_to_f32_vec(&s_soft), vec![-2.0, -3.0, 2.0, 0.0]);
        let vs = tensor_to_f32_vec(&v_soft);
        assert!((vs[0] - (-0.3)).abs() < 1e-5);
        assert!((vs[1] - (-2.1)).abs() < 1e-5);
        assert!((vs[2] - 0.3).abs() < 1e-5);
        assert!((vs[3] - (-0.2)).abs() < 1e-5);

        // Hard reset clears all fired neurons (both positive and negative, |S| >= 1) to 0.0
        let hard_cfg = cfg.with_hard_reset(true);
        let (s_hard, v_hard) = lif_step(input, v_prev, &hard_cfg);
        assert_eq!(tensor_to_f32_vec(&s_hard), vec![-2.0, -3.0, 2.0, 0.0]);
        let vh = tensor_to_f32_vec(&v_hard);
        assert!((vh[0] - 0.0).abs() < 1e-6);
        assert!((vh[1] - 0.0).abs() < 1e-6);
        assert!((vh[2] - 0.0).abs() < 1e-6);
        assert!((vh[3] - (-0.2)).abs() < 1e-6);
    }

    #[test]
    fn bipolar_lif_forward_seq_matches_iterated_lif_step() {
        let device = test_device();
        let batch = 2usize;
        let seq_len = 6usize;
        let channels = 4usize;

        let mut raw = Vec::with_capacity(batch * seq_len * channels);
        for b in 0..batch {
            for t in 0..seq_len {
                for c in 0..channels {
                    let idx = (b * seq_len * channels + t * channels + c) as f32;
                    raw.push((idx * 1.43).sin() * 2.1);
                }
            }
        }
        let input =
            Tensor::<3>::from_data(TensorData::new(raw, [batch, seq_len, channels]), &device);

        let configs = [
            LifConfig::new(0.65, 0.9, 10.0)
                .with_hard_reset(false)
                .with_bipolar(true),
            LifConfig::new(0.65, 0.9, 10.0)
                .with_hard_reset(true)
                .with_bipolar(true),
            LifConfig::new(0.75, 0.6, 8.0)
                .with_hard_reset(false)
                .with_max_spike_level(3)
                .with_bipolar(true),
            LifConfig::new(0.75, 0.6, 8.0)
                .with_hard_reset(true)
                .with_max_spike_level(3)
                .with_bipolar(true),
        ];

        for cfg in &configs {
            let seq_out = lif_forward_seq_with_state(input.clone(), None, cfg);
            let seq_only = lif_forward_seq(input.clone(), cfg);

            let mut v = Tensor::<2>::zeros([batch, channels], &device);
            let mut step_outputs = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let x_t = input
                    .clone()
                    .slice([0..batch, t..t + 1, 0..channels])
                    .squeeze_dim::<2>(1);
                let (s_t, v_next) = lif_step(x_t, v, cfg);
                v = v_next;
                step_outputs.push(s_t);
            }
            let stepped = Tensor::stack::<3>(step_outputs, 1);

            for (a, b) in tensor_to_f32_vec(&seq_out.spikes)
                .iter()
                .zip(tensor_to_f32_vec(&stepped).iter())
            {
                assert!((a - b).abs() < 1e-5, "bipolar seq vs step spike mismatch: {a} vs {b}");
            }
            for (a, b) in tensor_to_f32_vec(&seq_out.spikes)
                .iter()
                .zip(tensor_to_f32_vec(&seq_only).iter())
            {
                assert!((a - b).abs() < 1e-6);
            }
            for (a, b) in tensor_to_f32_vec(&seq_out.v_final)
                .iter()
                .zip(tensor_to_f32_vec(&v).iter())
            {
                assert!(
                    (a - b).abs() < 1e-5,
                    "bipolar seq vs step v_final mismatch: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn autodiff_bipolar_fast_sigmoid_ste_exact_and_finite_diff() {
        let device = test_device().autodiff();
        let eps = 1e-3_f32;

        // 1. Bipolar binary (D = 1)
        let bin_cfg = LifConfig::new(0.5, 1.0, 4.0).with_bipolar(true);
        let raw_v = vec![-2.2_f32, -1.0, -0.4, 0.0, 0.6, 1.0, 1.8];
        let v = Tensor::<1>::from_data(TensorData::new(raw_v.clone(), [raw_v.len()]), &device)
            .require_grad();
        let spikes = surrogate_spike_ste(v.clone(), &bin_cfg);
        assert_eq!(
            tensor_to_f32_vec(&spikes),
            vec![-1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        );

        let grads = spikes.sum().backward();
        let g = tensor_to_f32_vec(&v.grad(&grads).expect("bipolar binary grad"));
        for (&vi, &gi) in raw_v.iter().zip(g.iter()) {
            let expected = 0.5 / (1.0 + bin_cfg.surrogate_alpha * (vi - bin_cfg.v_th).abs()).powi(2)
                + 0.5 / (1.0 + bin_cfg.surrogate_alpha * (vi + bin_cfg.v_th).abs()).powi(2);
            assert!(gi.is_finite() && gi > 0.0);
            assert!(
                (gi - expected).abs() < 1e-5,
                "bipolar binary grad mismatch at v={vi}: got {gi}, expected {expected}"
            );
            // Central finite-difference check on S_soft (skip exact kink points +-v_th)
            if (vi.abs() - bin_cfg.v_th).abs() > 2.0 * eps {
                let s_soft = |x: f32| {
                    let xp = x - bin_cfg.v_th;
                    let xn = -x - bin_cfg.v_th;
                    0.5 * (xp / (1.0 + bin_cfg.surrogate_alpha * xp.abs()) + 1.0)
                        - 0.5 * (xn / (1.0 + bin_cfg.surrogate_alpha * xn.abs()) + 1.0)
                };
                let fd = (s_soft(vi + eps) - s_soft(vi - eps)) / (2.0 * eps);
                assert!(
                    (gi - fd).abs() < 1e-4,
                    "bipolar binary central FD mismatch at v={vi}: grad={gi}, fd={fd}"
                );
            }
        }

        // 2. Bipolar ISN (D = 3)
        let isn_cfg = LifConfig::new(0.5, 0.75, 3.5)
            .with_max_spike_level(3)
            .with_bipolar(true);
        let raw_v2 = vec![-2.6_f32, -1.6, -0.8, 0.0, 0.8, 1.6, 2.6];
        let v2 = Tensor::<1>::from_data(TensorData::new(raw_v2.clone(), [raw_v2.len()]), &device)
            .require_grad();
        let s2 = surrogate_spike_ste(v2.clone(), &isn_cfg);
        assert_eq!(
            tensor_to_f32_vec(&s2),
            vec![-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
        );

        let grads2 = s2.sum().backward();
        let g2 = tensor_to_f32_vec(&v2.grad(&grads2).expect("bipolar ISN grad"));
        for (&vi, &gi) in raw_v2.iter().zip(g2.iter()) {
            let expected: f32 = (1..=3)
                .map(|k| {
                    let th = (k as f32) * isn_cfg.v_th;
                    0.5 / (1.0 + isn_cfg.surrogate_alpha * (vi - th).abs()).powi(2)
                        + 0.5 / (1.0 + isn_cfg.surrogate_alpha * (vi + th).abs()).powi(2)
                })
                .sum();
            assert!(gi.is_finite() && gi > 0.0);
            assert!(
                (gi - expected).abs() < 1e-5,
                "bipolar ISN grad mismatch at v={vi}: got {gi}, expected {expected}"
            );
            let s_soft = |x: f32| -> f32 {
                (1..=3)
                    .map(|k| {
                        let th = (k as f32) * isn_cfg.v_th;
                        let xp = x - th;
                        let xn = -x - th;
                        0.5 * (xp / (1.0 + isn_cfg.surrogate_alpha * xp.abs()) + 1.0)
                            - 0.5 * (xn / (1.0 + isn_cfg.surrogate_alpha * xn.abs()) + 1.0)
                    })
                    .sum()
            };
            let fd = (s_soft(vi + eps) - s_soft(vi - eps)) / (2.0 * eps);
            assert!(
                (gi - fd).abs() < 1e-4,
                "bipolar ISN central FD mismatch at v={vi}: grad={gi}, fd={fd}"
            );
        }
    }

    #[test]
    fn firing_rate_counts_bipolar_negative_spikes() {
        let device = test_device();
        // 4 active out of 8: +1, -1, +2, -3 => firing_rate = 0.5
        let spikes = Tensor::<2>::from_floats(
            [[0.0, 1.0, -1.0, 0.0], [2.0, 0.0, -3.0, 0.0]],
            &device,
        );
        let r = firing_rate(&spikes);
        assert!(
            (r - 0.5).abs() < 1e-6,
            "bipolar firing_rate must count negative spikes: got {r}, expected 0.5"
        );
        let r_tensor = tensor_to_f32_vec(&firing_rate_tensor(&spikes))[0];
        assert!((r_tensor - 0.5).abs() < 1e-6);

        // Non-negative spikes preserve exact behavior: 2 active out of 8 => 0.25
        let unipolar = Tensor::<2>::from_floats(
            [[0.0, 1.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]],
            &device,
        );
        assert!((firing_rate(&unipolar) - 0.25).abs() < 1e-6);
    }
}
