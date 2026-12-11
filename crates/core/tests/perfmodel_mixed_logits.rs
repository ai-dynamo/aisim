// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(test)]
mod tests {
    use std::path::Path;

    use aisim_core::perfmodel::engine::Engine;
    use aisim_core::perfmodel::engine::spec::{EngineSpec, OpSpec};
    use aisim_core::{ENGINE_CONFIG_SCHEMA_VERSION, EngineConfig};
    use serde_json::json;

    #[test]
    fn static_mixed_logits_match_the_scheduled_request_roofline() {
        let config: EngineConfig = serde_json::from_value(json!({
            "schema_version": ENGINE_CONFIG_SCHEMA_VERSION,
            "model_name": "Qwen/Qwen3-30B-A3B",
            "system_name": "h200_sxm",
            "backend": "sglang",
            "backend_version": "0.5.14",
            "tp_size": 1,
            "pp_size": 1,
            "database_mode": "SOL"
        }))
        .unwrap();
        let head = |name| -> OpSpec {
            serde_json::from_value(json!({"Gemm": {
                "name": name,
                "n": 151936,
                "k": 2048,
                "quant_mode": "bfloat16",
                "scale_factor": 1.0,
                "scale_num_tokens": 1,
                "low_precision_input": false
            }}))
            .unwrap()
        };
        let spec = EngineSpec::new(
            config,
            vec![head("context_logits_gemm")],
            vec![head("generation_logits_gemm")],
        );
        let systems =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/aisim/src/aisim_core/systems");
        let engine = Engine::from_spec_bytes(&spec.to_bincode().unwrap(), &systems).unwrap();

        // 128 complete prefills plus 256 decodes project 384 final states.
        // H200's checked-in BF16 peak is 989 TFLOP/s. This GEMM is compute
        // bound: 2*384*151936*2048 / 989e12 * 1000 = 0.24163262356319515 ms.
        // A one-row projection instead hits the 0.12971621333333333 ms
        // bandwidth floor, so it cannot accidentally satisfy this oracle.
        let expected_ms = 0.24163262356319515;
        for prefix in [0, 512] {
            let ctx_tokens = 128 * (32 + prefix);
            let (shared, context, decode) = engine
                .mixed_step_breakdown_per_op(ctx_tokens, 256, 32 + prefix, 2, prefix, 1.0, 1.0)
                .unwrap();
            assert_eq!(shared.len(), 1);
            assert_eq!(shared[0].0, "context_logits_gemm");
            assert!((shared[0].1 - expected_ms).abs() < 1e-12);
            assert!(context.is_empty());
            assert!(decode.is_empty());
            let total = engine
                .mixed_step_latency(ctx_tokens, 256, 32 + prefix, 2, prefix, 1.0, 1.0)
                .unwrap();
            assert!((total - expected_ms).abs() < 1e-12);
        }
    }
}
