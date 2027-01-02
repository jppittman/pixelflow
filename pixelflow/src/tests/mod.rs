//! Internal compiler test suite (formerly separate integration tests).

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[path = "support/lanes.rs"]
mod lanes;

mod backend;
#[cfg(target_arch = "aarch64")]
mod callee_saved_neon;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod collapse_abi_smoke;
#[cfg(target_arch = "x86_64")]
mod cross_tier;
mod dag_scratch_allocation;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod deep_frame;
mod derivative_axis_is_not_a_value;
mod dyadic_spec;
#[cfg(target_arch = "x86_64")]
mod edges_x86_64;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod eq_ne_jit;
mod exp_saturation_jit;
mod fold_exactness;
#[cfg(target_arch = "x86_64")]
mod generated_kernels;
#[cfg(feature = "saturation-telemetry")]
mod growth_prediction_exactness;
#[cfg(feature = "saturation-telemetry")]
mod growth_telemetry_determinism;
mod halve_fold_jit;
#[cfg(target_arch = "x86_64")]
mod integer_domain_jit;
mod ir_insert;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod jit_cache_sharing;
mod latency_prior_regression;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod linker_lto_integration;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod linker_object_roundtrip;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod loops;
mod matrix_contraction;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(target_arch = "x86_64")]
mod muladd_rounding;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod neon_fuse_binder;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod neon_local_encodings;
mod node_kids;
mod operations;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod optimization_errors;
mod packed_rows;
mod placement;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod pre_platform_ops;
mod prod_kernel_jit;
mod production_budget_determinism;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod residency;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod resize_is_a_reschedule;
mod root_shapes;
mod saturation_ceiling_env;
mod saturation_stop;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod shared_arm_value;
mod stack_probe;
mod symbolic_prices;
mod trig_range_jit;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod uniform_past_u16;
mod value_bounds;
mod variance_empty_fold;
mod word_domain_jit;
