//! `snn-harness` binary: serves the TerSpike verification harness, 3-tier memory
//! (L1 SQLite `:memory:`, L2 SQLite FTS5, L3 DuckDB-native NDJSON/RFT), and Web Cockpit UI.

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use snn_model::PackedSpikingRwkv;

use snn_harness::{
    AppState, GenerationConfig, HarnessEngine, HarnessTokenizer, L3AnalyticsStore, MemoryStore,
    MockGenerator, PackedCpuGenerator, PackedGpuGenerator, RftRolloutConfig, TokenGenerator,
    ToolConfig, ToolExecutor, build_router, run_rft_rollouts,
};

#[derive(Debug, Parser)]
#[command(
    name = "snn-harness",
    about = "TerSpike verification harness, 3-tier external memory (L1/L2/L3), and Web Cockpit UI"
)]
struct Args {
    /// Path to a packed `.snnp` checkpoint (`PackedSpikingRwkv`). Required unless `--mock` is set.
    #[arg(long)]
    load_packed: Option<PathBuf>,

    /// Attempt GPU-accelerated `GpuPackedSpikingRwkv` when built with CUDA/Vulkan/Metal.
    #[arg(long)]
    packed_gpu: bool,

    /// Path to HuggingFace `tokenizer.json` (defaults to UTF-8 byte mode if omitted).
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Path to persistent L2 SQLite + FTS5 database file.
    #[arg(long, default_value = "snn_harness_l2.sqlite")]
    l2_db: PathBuf,

    /// Path to L3 DuckDB-native NDJSON trace log.
    #[arg(long, default_value = "snn_harness_l3_traces.jsonl")]
    l3_log: PathBuf,

    /// Default output path for `POST /api/l3/export` RFT JSONL exports.
    #[arg(long, default_value = "snn_harness_rft_verified.jsonl")]
    rft_export: PathBuf,

    /// HTTP host interface to bind.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// HTTP port for the Web Cockpit UI and REST API.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Run with interactive MockGenerator (tests full Web Cockpit UI + real rustc/calc/SQLite without a `.snnp` file).
    #[arg(long)]
    mock: bool,

    /// Maximum tool-call rounds per user turn.
    #[arg(long, default_value_t = 4)]
    max_tool_rounds: usize,

    /// Maximum tokens generated per round before stopping.
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,

    /// Sampling temperature (`0.0` = greedy).
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,

    /// Top-k sampling cap (`0` = disabled).
    #[arg(long, default_value_t = 40)]
    top_k: usize,

    /// Keskar et al. repetition penalty (`1.0` = disabled, `1.1–1.2` recommended).
    #[arg(long, default_value_t = 1.15)]
    rep_penalty: f32,

    /// Random seed for sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Disable Semantic Salience Auto-Pinning into L1 during Prefill.
    #[arg(long, default_value_t = false)]
    no_auto_salience: bool,

    /// Run batch RFT (Rejection Sampling Fine-Tuning / STaR) rollouts from a prompt JSONL file
    /// instead of starting the Web Cockpit server.
    #[arg(long)]
    rft_rollout: Option<PathBuf>,

    /// Output path for accepted `snn-cli --sft` compatible RFT JSONL trajectories.
    #[arg(long, default_value = "rft_accepted_sft.jsonl")]
    rft_out: PathBuf,

    /// Number of independent rollouts per prompt (`K`) during `--rft-rollout`.
    #[arg(long, default_value_t = 4)]
    rft_k: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    let generator: Box<dyn TokenGenerator> = if args.mock {
        Box::new(MockGenerator::interactive_demo())
    } else {
        let Some(snnp_path) = args.load_packed.as_ref() else {
            bail!("provide --load-packed <file.snnp> or pass --mock to run in demo mode");
        };
        let tokenizer = HarnessTokenizer::from_optional_file(args.tokenizer.as_deref())?;
        let packed = PackedSpikingRwkv::load_packed(snnp_path)
            .with_context(|| format!("failed to load '{}'", snnp_path.display()))?;

        if args.packed_gpu {
            if let Some(gpu_model) = packed.into_gpu_packed() {
                Box::new(PackedGpuGenerator::new(gpu_model, tokenizer, args.seed))
            } else {
                eprintln!(
                    "[snn-harness] warning: --packed-gpu requested but no GPU backend active; falling back to packed CPU"
                );
                Box::new(PackedCpuGenerator::new(packed, tokenizer, args.seed))
            }
        } else {
            Box::new(PackedCpuGenerator::new(packed, tokenizer, args.seed))
        }
    };

    let memory = MemoryStore::open(&args.l2_db)?;
    let tools = ToolExecutor::new(ToolConfig::default());
    let analytics = L3AnalyticsStore::new(&args.l3_log)?;
    let gen_config = GenerationConfig {
        max_tokens_per_round: args.max_tokens,
        max_tool_rounds: args.max_tool_rounds,
        temperature: args.temperature,
        top_k: args.top_k,
        rep_penalty: args.rep_penalty,
        ..GenerationConfig::default()
    };

    let backend_label = generator.backend_label();
    let state_bytes = generator.state_bytes();
    let mut engine = HarnessEngine::new(generator, memory, tools, analytics, gen_config)
        .with_auto_salience(!args.no_auto_salience);

    // Batch Task 7 Stage A RFT Rollout Mode
    if let Some(prompts_path) = args.rft_rollout.as_ref() {
        let rft_cfg = RftRolloutConfig {
            k_samples: args.rft_k,
            max_rounds: args.max_tool_rounds,
            max_tokens: args.max_tokens,
            temperature: args.temperature,
            top_k: args.top_k,
            rep_penalty: args.rep_penalty,
            seed: args.seed,
        };
        println!("============================================================");
        println!(" TerSpike SNN-Harness — Task 7 Stage A RFT Rollout Engine");
        println!(" Backend   : {backend_label}");
        println!(" Prompts   : {}", prompts_path.display());
        println!(" K samples : {}", rft_cfg.k_samples);
        println!(" Output    : {}", args.rft_out.display());
        println!(" L3 Log    : {}", args.l3_log.display());
        println!("============================================================");

        let summary = run_rft_rollouts(&mut engine, prompts_path, &args.rft_out, &rft_cfg)?;
        println!(
            "RFT Summary: prompts={} rollouts={} passed={} exported={} pass@1={:.3} pass@k={:.3} rust_pass={:.3} calc_pass={:.3}",
            summary.prompts_total,
            summary.rollouts_total,
            summary.passed_rollouts,
            summary.exported_rows,
            summary.pass_at_1,
            summary.pass_at_k,
            summary.rust_pass_rate,
            summary.calc_pass_rate,
        );
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    let state = AppState::new(engine, args.rft_export.clone());
    let app = build_router(state);

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .context("invalid --host / --port")?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    let local_addr = listener
        .local_addr()
        .context("failed to query bound local address")?;

    println!("============================================================");
    println!(" TerSpike SNN-Harness Web Cockpit");
    println!(" URL       : http://{local_addr}");
    println!(" Backend   : {backend_label}");
    println!(" O(1) State: {state_bytes} bytes");
    println!(" L2 DB     : {}", args.l2_db.display());
    println!(" L3 Log    : {}", args.l3_log.display());
    println!("============================================================");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    println!("\n[snn-harness] shutting down...");
}
