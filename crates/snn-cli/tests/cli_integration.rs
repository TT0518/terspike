//! End-to-end CLI binary integration tests for `snn-cli`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "snn_cli_bin_it_{tag}_{}_{n}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn snn_cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_snn-cli")
}

#[test]
fn cli_binary_train_save_and_generate_packed_parity() {
    let tmp = temp_dir("byte");
    let data_path = tmp.join("tiny.txt");
    let ckpt_dir = tmp.join("ckpt");

    let text = "The quick brown fox jumps over the lazy dog. Spiking-RWKV x BitNet!\n".repeat(16);
    fs::write(&data_path, text).expect("write corpus");

    // Train via CLI binary
    let train_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--lr",
            "0.005",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "77",
        ])
        .output()
        .expect("execute snn-cli train");

    assert!(
        train_out.status.success(),
        "train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr),
    );
    let train_stdout = String::from_utf8_lossy(&train_out.stdout);
    assert!(train_stdout.contains("train_loss"));
    assert!(train_stdout.contains("val_loss"));
    assert!(train_stdout.contains("fire"));
    assert!(train_stdout.contains("sparsity"));
    assert!(train_stdout.contains("w_zero"));
    assert!(train_stdout.contains("eff_ops"));
    assert!(train_stdout.contains("tok/s"));
    assert!(ckpt_dir.join("latest.safetensors").exists());
    assert!(ckpt_dir.join("config.json").exists());

    // Generate standard (greedy, temperature 0.0)
    let gen_std = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--prompt",
            "The quick",
            "--max-tokens",
            "10",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "77",
        ])
        .output()
        .expect("execute snn-cli generate (standard)");
    assert!(
        gen_std.status.success(),
        "generate standard failed:\nstderr:\n{}",
        String::from_utf8_lossy(&gen_std.stderr)
    );
    let std_stdout = String::from_utf8_lossy(&gen_std.stdout);
    let std_output_text = std_stdout
        .split("--- output ---\n")
        .nth(1)
        .expect("standard output marker present");

    // Generate packed + verify-packed (greedy, temperature 0.0)
    let gen_packed = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--packed",
            "--verify-packed",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--prompt",
            "The quick",
            "--max-tokens",
            "10",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "77",
        ])
        .output()
        .expect("execute snn-cli generate (packed)");
    assert!(
        gen_packed.status.success(),
        "generate packed failed:\nstderr:\n{}",
        String::from_utf8_lossy(&gen_packed.stderr)
    );
    let packed_stdout = String::from_utf8_lossy(&gen_packed.stdout);
    assert!(packed_stdout.contains("packed(AND+POPCNT)"));
    assert!(packed_stdout.contains("matched_tokens=10/10"));
    let packed_output_text = packed_stdout
        .split("--- output ---\n")
        .nth(1)
        .expect("packed output marker present");

    assert_eq!(
        std_output_text, packed_output_text,
        "standard and packed greedy generation outputs must match identically"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_bpe_tokenizer_and_ablation_flags() {
    let tmp = temp_dir("bpe");
    let tok_path = tmp.join("tokenizer.json");
    let data_path = tmp.join("ja.txt");
    let ckpt_dir = tmp.join("ckpt_bpe");

    let bpe_json = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {
      "id": 0,
      "content": "<unk>",
      "single_word": false,
      "lstrip": false,
      "rstrip": false,
      "normalized": false,
      "special": true
    }
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "post_processor": null,
  "decoder": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "<unk>",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": {
      "<unk>": 0,
      "▁": 1,
      "吾": 2,
      "輩": 3,
      "は": 4,
      "猫": 5,
      "▁吾": 6,
      "▁吾輩": 7,
      "▁は": 8,
      "▁猫": 9
    },
    "merges": [
      ["▁", "吾"],
      ["▁吾", "輩"],
      ["▁", "は"],
      ["▁", "猫"]
    ]
  }
}"#;

    fs::write(&tok_path, bpe_json).expect("write bpe tokenizer");
    fs::write(&data_path, "吾輩 は 猫 ".repeat(32)).expect("write ja corpus");

    let train_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "6",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--no-bitlinear-o",
            "--beta",
            "0.6",
            "--v-th",
            "1.2",
            "--warmup-steps",
            "1",
            "--min-lr-ratio",
            "0.2",
            "--hard-reset",
            "--max-spike-level",
            "3",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "99",
        ])
        .output()
        .expect("execute snn-cli bpe train");
    assert!(
        train_out.status.success(),
        "bpe train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr),
    );
    let train_stdout = String::from_utf8_lossy(&train_out.stdout);
    assert!(train_stdout.contains("tokenizer=bpe (vocab=10)"));
    assert!(train_stdout.contains("bitlinear(v=true, o=false)"));
    assert!(train_stdout.contains("lif(beta=0.6, v_th=1.2, D=3, hard_reset=true)"));
    assert!(train_stdout.contains("| lr "));

    // Generate using --packed --verify-packed (auto-restoring BPE tokenizer from config.json)
    let gen_out = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--packed",
            "--verify-packed",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--prompt",
            "吾輩 は",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--seed",
            "99",
        ])
        .output()
        .expect("execute snn-cli bpe generate");
    assert!(
        gen_out.status.success(),
        "bpe generate failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&gen_out.stdout),
        String::from_utf8_lossy(&gen_out.stderr),
    );
    let gen_stdout = String::from_utf8_lossy(&gen_out.stdout);
    assert!(gen_stdout.contains("tokenizer=bpe (vocab=10)"));
    assert!(gen_stdout.contains("matched_tokens=8/8"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_phase3_4_grad_accum_bitlinear_all_packed_io_and_benchmarks() {
    let tmp = temp_dir("phase3_4");
    let data_path = tmp.join("corpus.txt");
    let ckpt_dir = tmp.join("ckpt_all");
    let snnp_path = tmp.join("model.snnp");

    let text = "Spiking-RWKV x BitNet b1.58 Phase 3-4 full-block ternary + O(1) state!\n".repeat(20);
    fs::write(&data_path, text).expect("write corpus");

    // 1. Train with --grad-accum 2 and --bitlinear-all
    let train_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--lr",
            "0.005",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "55",
        ])
        .output()
        .expect("execute snn-cli train --grad-accum 2 --bitlinear-all");

    assert!(
        train_out.status.success(),
        "phase3 train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr),
    );
    let train_stdout = String::from_utf8_lossy(&train_out.stdout);
    assert!(train_stdout.contains("batch=2x2 (eff_batch=4)"));
    assert!(train_stdout.contains("bitlinear_all=true"));
    let cfg_json = fs::read_to_string(ckpt_dir.join("config.json")).expect("read config.json");
    assert!(cfg_json.contains("\"use_bitlinear_all\": true"));

    // 2. Standalone --export-packed conversion from --ckpt-dir
    let export_out = Command::new(snn_cli_bin())
        .args([
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--export-packed",
            snnp_path.to_str().unwrap(),
        ])
        .output()
        .expect("execute snn-cli standalone --export-packed");
    assert!(
        export_out.status.success(),
        "export-packed failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&export_out.stdout),
        String::from_utf8_lossy(&export_out.stderr),
    );
    let export_stdout = String::from_utf8_lossy(&export_out.stdout);
    assert!(export_stdout.contains("packed_memory_report"));
    assert!(export_stdout.contains("compression="));
    assert!(snnp_path.exists());

    // 3. Greedy generation from Burn checkpoint (--packed --verify-packed)
    let gen_ckpt = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--packed",
            "--verify-packed",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--prompt",
            "Spiking",
            "--max-tokens",
            "10",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "55",
        ])
        .output()
        .expect("execute snn-cli generate --packed --verify-packed");
    assert!(
        gen_ckpt.status.success(),
        "generate ckpt failed:\nstderr:\n{}",
        String::from_utf8_lossy(&gen_ckpt.stderr)
    );
    let ckpt_stdout = String::from_utf8_lossy(&gen_ckpt.stdout);
    assert!(ckpt_stdout.contains("matched_tokens=10/10"));
    let ckpt_output_text = ckpt_stdout
        .split("--- output ---\n")
        .nth(1)
        .expect("ckpt output marker present");

    // 4. Greedy generation directly from --load-packed (without valid --ckpt-dir)
    let missing_ckpt = tmp.join("missing_ckpt_dir");
    let gen_snnp = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--ckpt-dir",
            missing_ckpt.to_str().unwrap(),
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--prompt",
            "Spiking",
            "--max-tokens",
            "10",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "55",
        ])
        .output()
        .expect("execute snn-cli generate --load-packed");
    assert!(
        gen_snnp.status.success(),
        "generate --load-packed failed:\nstderr:\n{}",
        String::from_utf8_lossy(&gen_snnp.stderr)
    );
    let snnp_stdout = String::from_utf8_lossy(&gen_snnp.stdout);
    assert!(snnp_stdout.contains("packed(AND+POPCNT)"));
    let snnp_output_text = snnp_stdout
        .split("--- output ---\n")
        .nth(1)
        .expect("snnp output marker present");
    assert_eq!(
        ckpt_output_text, snnp_output_text,
        "--load-packed greedy output must match --ckpt-dir --packed identically"
    );

    // 5. Phase 4 --bench-context --context-len 256 using --load-packed
    let bench_ctx = Command::new(snn_cli_bin())
        .args([
            "--bench-context",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--context-len",
            "256",
            "--bench-checkpoints",
            "64,128,256",
        ])
        .output()
        .expect("execute snn-cli --bench-context");
    assert!(
        bench_ctx.status.success(),
        "bench-context failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bench_ctx.stdout),
        String::from_utf8_lossy(&bench_ctx.stderr),
    );
    let ctx_stdout = String::from_utf8_lossy(&bench_ctx.stdout);
    assert!(ctx_stdout.contains("window_tok_s"));
    assert!(ctx_stdout.contains("state_bytes"));
    assert!(ctx_stdout.contains("transformer_kv_cache_est_mb"));
    assert!(ctx_stdout.contains("constant_o1=true"));

    // 6. Phase 4 --bench-scale --bench-iters 5
    let bench_scale = Command::new(snn_cli_bin())
        .args(["--bench-scale", "--bench-iters", "5"])
        .output()
        .expect("execute snn-cli --bench-scale");
    assert!(
        bench_scale.status.success(),
        "bench-scale failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bench_scale.stdout),
        String::from_utf8_lossy(&bench_scale.stderr),
    );
    let scale_stdout = String::from_utf8_lossy(&bench_scale.stdout);
    assert!(scale_stdout.contains("3M"));
    assert!(scale_stdout.contains("34M"));
    assert!(scale_stdout.contains("50M"));
    assert!(scale_stdout.contains("1B"));
    assert!(scale_stdout.contains("3B"));
    assert!(scale_stdout.contains("7B"));
    assert!(scale_stdout.contains("effective_gops"));
    assert!(scale_stdout.contains("BitPlane-INT8 Ternary GEMV Benchmark"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_train_tokenizer_resume_finetune_and_rep_penalty() {
    let tmp = temp_dir("phase4b_cli");
    let data_path = tmp.join("ja_corpus.txt");
    let tok_path = tmp.join("ja_bpe.json");
    let ckpt_dir = tmp.join("ckpt_pretrain");
    let ft_dir = tmp.join("ckpt_finetune");

    let text = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。\n\
                Spiking-RWKV x BitNet b1.58 pure-Rust BPE training!\n"
        .repeat(32);
    fs::write(&data_path, text).expect("write ja corpus");

    // 1. Built-in pure-Rust BPE tokenizer trainer (--train-tokenizer)
    let tok_out = Command::new(snn_cli_bin())
        .args([
            "--train-tokenizer",
            "--data",
            data_path.to_str().unwrap(),
            "--vocab-size",
            "384",
            "--min-frequency",
            "2",
            "--out",
            tok_path.to_str().unwrap(),
        ])
        .output()
        .expect("execute snn-cli --train-tokenizer");
    assert!(
        tok_out.status.success(),
        "train-tokenizer failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&tok_out.stdout),
        String::from_utf8_lossy(&tok_out.stderr),
    );
    let tok_stdout = String::from_utf8_lossy(&tok_out.stdout);
    assert!(tok_stdout.contains("snn-cli train-tokenizer"));
    assert!(tok_stdout.contains("exact=true"));
    assert!(tok_path.exists());

    // 2. Train 2 steps with the newly trained Japanese BPE tokenizer
    let train_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "11",
        ])
        .output()
        .expect("execute snn-cli train with trained bpe");
    assert!(
        train_out.status.success(),
        "train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr),
    );
    assert!(ckpt_dir.join("trainer_state.json").exists());
    let state1 = fs::read_to_string(ckpt_dir.join("trainer_state.json")).expect("read state1");
    assert!(state1.contains("\"completed_steps\": 2"));

    // 3. Resume for +2 additional steps (total 4)
    let resume_out = Command::new(snn_cli_bin())
        .args([
            "--resume",
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "11",
        ])
        .output()
        .expect("execute snn-cli --resume");
    assert!(
        resume_out.status.success(),
        "resume failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&resume_out.stdout),
        String::from_utf8_lossy(&resume_out.stderr),
    );
    let resume_stdout = String::from_utf8_lossy(&resume_out.stdout);
    assert!(resume_stdout.contains("resume: loaded"));
    assert!(resume_stdout.contains("target step 4"));
    let state2 = fs::read_to_string(ckpt_dir.join("trainer_state.json")).expect("read state2");
    assert!(state2.contains("\"completed_steps\": 4"));

    // 4. Fine-tune from ckpt_dir into ft_dir (+2 steps, counter reset to 0 -> 2)
    let ft_out = Command::new(snn_cli_bin())
        .args([
            "--finetune",
            ckpt_dir.to_str().unwrap(),
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--lr",
            "0.001",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ft_dir.to_str().unwrap(),
            "--seed",
            "19",
        ])
        .output()
        .expect("execute snn-cli --finetune");
    assert!(
        ft_out.status.success(),
        "finetune failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ft_out.stdout),
        String::from_utf8_lossy(&ft_out.stderr),
    );
    let ft_stdout = String::from_utf8_lossy(&ft_out.stdout);
    assert!(ft_stdout.contains("finetune: loaded pretrained weights"));
    let state_ft = fs::read_to_string(ft_dir.join("trainer_state.json")).expect("read state_ft");
    assert!(state_ft.contains("\"completed_steps\": 2"));

    // 5. Generate with --rep-penalty 1.2 and --packed --verify-packed
    let gen_out = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--packed",
            "--verify-packed",
            "--ckpt-dir",
            ft_dir.to_str().unwrap(),
            "--prompt",
            "吾輩は",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--rep-penalty",
            "1.2",
            "--seed",
            "19",
        ])
        .output()
        .expect("execute snn-cli generate --rep-penalty");
    assert!(
        gen_out.status.success(),
        "generate rep-penalty failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&gen_out.stdout),
        String::from_utf8_lossy(&gen_out.stderr),
    );
    let gen_stdout = String::from_utf8_lossy(&gen_out.stdout);
    assert!(gen_stdout.contains("matched_tokens=8/8"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_prepare_data_bin_load_max_mb_best_metrics_total_steps_and_sample_prompt() {
    let tmp = temp_dir("phase5_infra");
    let data_path = tmp.join("ja_large.txt");
    let tok_path = tmp.join("ja_bpe.json");
    let bin_path = tmp.join("ja_large.bin");
    let ckpt_dir = tmp.join("ckpt_p5");

    // Create a ~1.1 MiB corpus so --train-tokenizer-max-mb 1 exercises bounded newline slicing
    let line = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。\n\
                Spiking-RWKV x BitNet b1.58 production infrastructure test corpus!\n";
    let repeats = (1_150_000 / line.len()) + 1;
    let text = line.repeat(repeats);
    assert!(text.len() > 1024 * 1024);
    fs::write(&data_path, &text).expect("write >1 MiB corpus");

    // 1. --train-tokenizer with --train-tokenizer-max-mb 1
    let tok_out = Command::new(snn_cli_bin())
        .args([
            "--train-tokenizer",
            "--data",
            data_path.to_str().unwrap(),
            "--train-tokenizer-max-mb",
            "1",
            "--vocab-size",
            "320",
            "--min-frequency",
            "2",
            "--out",
            tok_path.to_str().unwrap(),
        ])
        .output()
        .expect("execute snn-cli --train-tokenizer --train-tokenizer-max-mb 1");
    assert!(
        tok_out.status.success(),
        "train-tokenizer failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&tok_out.stdout),
        String::from_utf8_lossy(&tok_out.stderr),
    );
    let tok_stdout = String::from_utf8_lossy(&tok_out.stdout);
    assert!(tok_stdout.contains("sliced=true"));
    assert!(tok_stdout.contains("exact=true"));
    assert!(tok_path.exists());

    // 2. --prepare-data -> .bin
    let prep_out = Command::new(snn_cli_bin())
        .args([
            "--prepare-data",
            "--data",
            data_path.to_str().unwrap(),
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--out",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("execute snn-cli --prepare-data");
    assert!(
        prep_out.status.success(),
        "prepare-data failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&prep_out.stdout),
        String::from_utf8_lossy(&prep_out.stderr),
    );
    let prep_stdout = String::from_utf8_lossy(&prep_out.stdout);
    assert!(prep_stdout.contains("snn-cli prepare-data"));
    assert!(bin_path.exists());

    // 3. Train 2 steps on auto-detected --data <bin> with --total-steps 4 and --sample-prompt
    let train_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            bin_path.to_str().unwrap(),
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--steps",
            "2",
            "--total-steps",
            "4",
            "--warmup-steps",
            "1",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--sample-prompt",
            "吾輩は",
            "--sample-tokens",
            "12",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .expect("execute snn-cli train on .bin");
    assert!(
        train_out.status.success(),
        "bin train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr),
    );
    let train_stdout = String::from_utf8_lossy(&train_out.stdout);
    assert!(train_stdout.contains("data_fmt=bin"));
    assert!(train_stdout.contains("ppl "));
    assert!(train_stdout.contains("tokens "));
    assert!(train_stdout.contains("ETA "));
    assert!(train_stdout.contains("[new best]"));
    assert!(train_stdout.contains("[sample step=2] 吾輩は"));
    assert!(ckpt_dir.join("best.safetensors").exists());
    assert!(ckpt_dir.join("latest.safetensors").exists());
    assert!(ckpt_dir.join("metrics.jsonl").exists());

    // 4. Resume +2 steps via explicit --data-bin and --total-steps 4
    let resume_out = Command::new(snn_cli_bin())
        .args([
            "--resume",
            "--data-bin",
            bin_path.to_str().unwrap(),
            "--steps",
            "2",
            "--total-steps",
            "4",
            "--warmup-steps",
            "1",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--sample-prompt",
            "吾輩は",
            "--sample-tokens",
            "12",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .expect("execute snn-cli resume on --data-bin");
    assert!(
        resume_out.status.success(),
        "bin resume failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&resume_out.stdout),
        String::from_utf8_lossy(&resume_out.stderr),
    );
    let resume_stdout = String::from_utf8_lossy(&resume_out.stdout);
    assert!(resume_stdout.contains("data_fmt=bin"));
    assert!(resume_stdout.contains("total_steps=4"));
    assert!(resume_stdout.contains("[sample step=4] 吾輩は"));

    let metrics_content = fs::read_to_string(ckpt_dir.join("metrics.jsonl")).expect("read metrics.jsonl");
    let lines: Vec<&str> = metrics_content.lines().collect();
    assert_eq!(lines.len(), 4, "expected 4 JSONL entries across 2 + 2 steps");
    assert!(lines[1].contains("\"step\":2") && lines[1].contains("\"ppl\":"));
    assert!(lines[3].contains("\"step\":4") && lines[3].contains("\"ppl\":"));

    let _ = fs::remove_dir_all(&tmp);
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
fn cli_binary_packed_gpu_generate_and_bench_context() {
    let tmp = temp_dir("packed_gpu_bin");
    let data_path = tmp.join("corpus.txt");
    let ckpt_dir = tmp.join("ckpt_gpu");
    let snnp_path = tmp.join("model.snnp");

    let text = "Spiking-RWKV x BitNet b1.58 GPU packed CLI binary test!\n".repeat(16);
    fs::write(&data_path, text).expect("write corpus");

    let train_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--max-spike-level",
            "2",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--export-packed",
            snnp_path.to_str().unwrap(),
            "--seed",
            "33",
        ])
        .output()
        .expect("execute snn-cli train + export");
    assert!(
        train_out.status.success(),
        "gpu train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr),
    );

    let gen_cpu = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--prompt",
            "Spiking",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--rep-penalty",
            "1.15",
            "--seed",
            "33",
        ])
        .output()
        .expect("execute snn-cli generate --load-packed");
    assert!(gen_cpu.status.success());
    let cpu_text = String::from_utf8_lossy(&gen_cpu.stdout)
        .split("--- output ---\n")
        .nth(1)
        .expect("cpu output marker")
        .to_string();

    let gen_gpu = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--packed-gpu",
            "--prompt",
            "Spiking",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--rep-penalty",
            "1.15",
            "--seed",
            "33",
        ])
        .output()
        .expect("execute snn-cli generate --load-packed --packed-gpu");
    assert!(
        gen_gpu.status.success(),
        "gpu generate failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&gen_gpu.stdout),
        String::from_utf8_lossy(&gen_gpu.stderr),
    );
    let gpu_stdout = String::from_utf8_lossy(&gen_gpu.stdout);
    assert!(gpu_stdout.contains("packed-gpu(AND+POPCNT)"));
    let gpu_text = gpu_stdout
        .split("--- output ---\n")
        .nth(1)
        .expect("gpu output marker");
    assert_eq!(cpu_text, gpu_text, "--packed-gpu greedy output must match CPU --load-packed");

    let bench_gpu = Command::new(snn_cli_bin())
        .args([
            "--bench-context",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--packed-gpu",
            "--context-len",
            "64",
            "--bench-checkpoints",
            "32,64",
        ])
        .output()
        .expect("execute snn-cli --bench-context --packed-gpu");
    assert!(
        bench_gpu.status.success(),
        "gpu bench-context failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bench_gpu.stdout),
        String::from_utf8_lossy(&bench_gpu.stderr),
    );
    let bench_stdout = String::from_utf8_lossy(&bench_gpu.stdout);
    assert!(bench_stdout.contains("packed-gpu(AND+POPCNT)"));
    assert!(bench_stdout.contains("constant_o1=true"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_v2_special_tokens_sft_finetune_and_piped_multiturn_chat() {
    use std::io::Write;
    use std::process::Stdio;

    let tmp = temp_dir("v2_sft_chat");
    let pretrain_path = tmp.join("pretrain.txt");
    let tok_path = tmp.join("v2_bpe.json");
    let sft_path = tmp.join("sft.jsonl");
    let ckpt_pre = tmp.join("ckpt_pre");
    let ckpt_sft = tmp.join("ckpt_sft");
    let snnp_path = tmp.join("sft.snnp");

    let pretrain_text = "吾輩は猫である。def fib(n): return n\n1 + 1 = 2\n<|eos|>\n".repeat(40);
    fs::write(&pretrain_path, &pretrain_text).expect("write pretrain corpus");

    // 1. Train v2 BPE tokenizer (includes all 6 atomic special tokens)
    let tok_out = Command::new(snn_cli_bin())
        .args([
            "--train-tokenizer",
            "--data",
            pretrain_path.to_str().unwrap(),
            "--vocab-size",
            "384",
            "--min-frequency",
            "2",
            "--out",
            tok_path.to_str().unwrap(),
        ])
        .output()
        .expect("execute --train-tokenizer");
    assert!(
        tok_out.status.success(),
        "train-tokenizer failed:\nstderr:\n{}",
        String::from_utf8_lossy(&tok_out.stderr)
    );
    let tok_json = fs::read_to_string(&tok_path).expect("read trained tokenizer.json");
    for sym in ["<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|think|>", "<|/think|>"] {
        assert!(tok_json.contains(sym), "tokenizer.json must contain {sym}");
    }

    // 2. Pretrain small TerSpike v2 model (--dynamic-decay --decay-lora-rank 8 --tie-embeddings --bitlinear-all --max-spike-level 2)
    let pre_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            pretrain_path.to_str().unwrap(),
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "16",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--max-spike-level",
            "2",
            "--dynamic-decay",
            "--decay-lora-rank",
            "8",
            "--tie-embeddings",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_pre.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .expect("execute pretrain");
    assert!(
        pre_out.status.success(),
        "pretrain failed:\nstderr:\n{}",
        String::from_utf8_lossy(&pre_out.stderr)
    );
    let pre_stdout = String::from_utf8_lossy(&pre_out.stdout);
    assert!(pre_stdout.contains("dynamic_decay=true (rank=8) tie_embeddings=true"));

    // 3. SFT fine-tune with --finetune + --sft + --sft-data + --export-packed
    let sft_jsonl = "\
{\"user\": \"1+1?\", \"think\": \"Add 1 and 1.\", \"assistant\": \"2\"}\n\
{\"user\": \"def fib\", \"think\": \"Base case n<=1.\", \"assistant\": \"def fib(n): return n\"}\n\
{\"instruction\": \"Greet\", \"output\": \"こんにちは\"}\n\
{\"user\": \"猫\", \"assistant\": \"吾輩は猫である。\"}\n"
        .repeat(3);
    fs::write(&sft_path, &sft_jsonl).expect("write sft jsonl");

    let sft_out = Command::new(snn_cli_bin())
        .args([
            "--finetune",
            ckpt_pre.to_str().unwrap(),
            "--sft",
            "--sft-data",
            sft_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--seq-len",
            "32",
            "--lr",
            "0.002",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_sft.to_str().unwrap(),
            "--export-packed",
            snnp_path.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .expect("execute SFT finetune");
    assert!(
        sft_out.status.success(),
        "SFT finetune failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&sft_out.stdout),
        String::from_utf8_lossy(&sft_out.stderr)
    );
    let sft_stdout = String::from_utf8_lossy(&sft_out.stdout);
    assert!(sft_stdout.contains("data_fmt=sft-jsonl"));
    assert!(sft_stdout.contains("finetune: loaded pretrained weights"));
    assert!(ckpt_sft.join("best.safetensors").exists());
    assert!(ckpt_sft.join("metrics.jsonl").exists());
    assert!(snnp_path.exists());
    let snnp_bytes = fs::read(&snnp_path).expect("read sft.snnp");
    assert_eq!(&snnp_bytes[0..8], b"SNNP0002", "exported v2 SFT .snnp must use SNNP0002");

    // 4. Piped multi-turn --chat using --load-packed (exits cleanly on /quit or EOF)
    let mut child = Command::new(snn_cli_bin())
        .args([
            "--chat",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--show-think=true",
            "--seed",
            "42",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn snn-cli --chat");

    {
        let stdin = child.stdin.as_mut().expect("open child stdin");
        stdin
            .write_all(b"1+1?\n/reset\ndef fib\n/quit\n")
            .expect("write piped chat turns");
    }

    let chat_out = child.wait_with_output().expect("wait on snn-cli --chat");
    assert!(
        chat_out.status.success(),
        "piped --chat failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chat_out.stdout),
        String::from_utf8_lossy(&chat_out.stderr)
    );
    let chat_stdout = String::from_utf8_lossy(&chat_out.stdout);
    assert!(chat_stdout.contains("snn-cli chat"));
    assert!(chat_stdout.contains("[state reset"));
    assert_eq!(chat_stdout.matches("Assistant> ").count(), 2);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_bf16_train_resume_from_fp32_and_verify_packed() {
    let tmp = temp_dir("bf16");
    let data_path = tmp.join("corpus.txt");
    let ckpt_dir = tmp.join("ckpt_bf16");
    fs::write(
        &data_path,
        "Spiking-RWKV x BitNet b1.58 BF16 mixed precision autocast verification!\n".repeat(20),
    )
    .expect("write corpus");

    // 1. Train FP32 checkpoint first
    let fp32_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "16",
            "--n-layers",
            "2",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--dynamic-decay",
            "--decay-lora-rank",
            "4",
            "--anchored-decay",
            "--tie-embeddings",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "123",
        ])
        .output()
        .expect("execute FP32 train");
    assert!(
        fp32_out.status.success(),
        "FP32 train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&fp32_out.stdout),
        String::from_utf8_lossy(&fp32_out.stderr),
    );
    assert!(String::from_utf8_lossy(&fp32_out.stdout).contains("precision=fp32"));

    // 2. Seamlessly resume FP32 checkpoint with --bf16 --grad-checkpoint
    let bf16_out = Command::new(snn_cli_bin())
        .args([
            "--resume",
            "--bf16",
            "--grad-checkpoint",
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--seed",
            "123",
        ])
        .output()
        .expect("execute BF16 resume");
    assert!(
        bf16_out.status.success(),
        "BF16 resume failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bf16_out.stdout),
        String::from_utf8_lossy(&bf16_out.stderr),
    );
    let bf16_stdout = String::from_utf8_lossy(&bf16_out.stdout);
    assert!(bf16_stdout.contains("precision=bf16(autocast, fp32_master)"));
    let cfg_json = fs::read_to_string(ckpt_dir.join("config.json")).expect("read config.json");
    assert!(cfg_json.contains("\"mixed_precision_bf16\": true"));

    // 3. Verify --generate --packed --verify-packed matches identically on BF16-resumed ckpt
    let gen_out = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--packed",
            "--verify-packed",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--prompt",
            "Spiking",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--seed",
            "123",
        ])
        .output()
        .expect("execute generate verify-packed");
    assert!(
        gen_out.status.success(),
        "generate verify-packed failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&gen_out.stdout),
        String::from_utf8_lossy(&gen_out.stderr),
    );
    assert!(String::from_utf8_lossy(&gen_out.stdout).contains("matched_tokens=8/8"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_cpu_fast_lm_head_int8_and_profile_cpu() {
    let tmp = temp_dir("cpu_fast_cli");
    let data_path = tmp.join("tiny.txt");
    let ckpt_dir = tmp.join("ckpt");
    let snnp_path = tmp.join("model.snnp");

    let text = "Fast CPU spiking event-driven BitLinear inference test!\n".repeat(16);
    fs::write(&data_path, text).expect("write corpus");

    let train_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--dynamic-decay",
            "--decay-lora-rank",
            "8",
            "--tie-embeddings",
            "--max-spike-level",
            "2",
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--export-packed",
            snnp_path.to_str().unwrap(),
            "--seed",
            "99",
        ])
        .output()
        .expect("execute snn-cli train");
    assert!(
        train_out.status.success(),
        "train failed:\nstderr:\n{}",
        String::from_utf8_lossy(&train_out.stderr)
    );

    // 1. `--cpu-fast --threads 2 --profile-cpu --verify-packed` on `.snnp`
    let fast_out = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--cpu-fast",
            "--threads",
            "2",
            "--profile-cpu",
            "--verify-packed",
            "--prompt",
            "Fast CPU",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "99",
        ])
        .output()
        .expect("execute snn-cli --cpu-fast");
    assert!(
        fast_out.status.success(),
        "cpu-fast failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&fast_out.stdout),
        String::from_utf8_lossy(&fast_out.stderr),
    );
    let fast_stdout = String::from_utf8_lossy(&fast_out.stdout);
    assert!(fast_stdout.contains("cpu-fast("));
    assert!(fast_stdout.contains("cpu-fast(event+simd+lm_f32)"));
    assert!(fast_stdout.contains("matched_tokens=8/8"));
    assert!(fast_stdout.contains("CPU 1-Token Profile"));
    assert!(fast_stdout.contains("BitLinear (spike)"));
    assert!(fast_stdout.contains("Int8BitLinear"));
    assert!(fast_stdout.contains("LM Head"));

    // 2. `--lm-head-int8 --profile-cpu` (auto-enables `--cpu-fast`)
    let i8_out = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--lm-head-int8",
            "--threads",
            "2",
            "--profile-cpu",
            "--prompt",
            "Fast CPU",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "99",
        ])
        .output()
        .expect("execute snn-cli --lm-head-int8");
    assert!(
        i8_out.status.success(),
        "lm-head-int8 failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&i8_out.stdout),
        String::from_utf8_lossy(&i8_out.stderr),
    );
    let i8_stdout = String::from_utf8_lossy(&i8_out.stdout);
    assert!(i8_stdout.contains("cpu-fast(event+simd+lm_int8)"));
    assert!(i8_stdout.contains("CPU 1-Token Profile"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_binary_hybrid_ttt_swa_graft_freeze_export_snnp0003_and_verify() {
    use std::io::Write;
    use std::process::Stdio;

    let tmp = temp_dir("hybrid_graft_e2e");
    let data_path = tmp.join("corpus.txt");
    let ckpt_pure = tmp.join("ckpt_pure");
    let ckpt_hybrid = tmp.join("ckpt_hybrid");
    let snnp_path = tmp.join("hybrid.snnp");

    let text = "TerSpike v2 Hybrid TTT-Linear and SWA grafting end-to-end test!\n\
                UUID=7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a fn main() { println!(\"ok\"); }\n"
        .repeat(24);
    fs::write(&data_path, text).expect("write corpus");

    // 1. Train tiny 4-layer pure RWKV (2 steps)
    let pure_out = Command::new(snn_cli_bin())
        .args([
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--d-model",
            "32",
            "--n-layers",
            "4",
            "--ffn-mult",
            "2",
            "--bitlinear-all",
            "--dynamic-decay",
            "--decay-lora-rank",
            "8",
            "--anchored-decay",
            "--tie-embeddings",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_pure.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .expect("execute pure RWKV train");
    assert!(
        pure_out.status.success(),
        "pure RWKV train failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&pure_out.stdout),
        String::from_utf8_lossy(&pure_out.stderr),
    );
    assert!(String::from_utf8_lossy(&pure_out.stdout).contains("hybrid=off"));

    // 2. `--finetune` with `--graft-ttt 1 --graft-swa 3 --freeze-backbone` (2 steps)
    let graft_out = Command::new(snn_cli_bin())
        .args([
            "--finetune",
            ckpt_pure.to_str().unwrap(),
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--lr",
            "0.003",
            "--graft-ttt",
            "1",
            "--graft-swa",
            "3",
            "--swa-window",
            "16",
            "--swa-q-heads",
            "4",
            "--swa-kv-heads",
            "2",
            "--ttt-heads",
            "4",
            "--ttt-chunk-size",
            "4",
            "--freeze-backbone",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--ckpt-dir",
            ckpt_hybrid.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .expect("execute hybrid graft finetune");
    assert!(
        graft_out.status.success(),
        "hybrid graft finetune failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&graft_out.stdout),
        String::from_utf8_lossy(&graft_out.stderr),
    );
    let graft_stdout = String::from_utf8_lossy(&graft_out.stdout);
    assert!(graft_stdout.contains("[hybrid-graft] replaced ttt=[1] swa=[3] zero_init=true"));
    assert!(graft_stdout.contains("[hybrid-freeze] backbone frozen"));
    let cfg_json = fs::read_to_string(ckpt_hybrid.join("config.json")).expect("read hybrid config");
    assert!(cfg_json.contains("\"ttt_layers\""));
    assert!(cfg_json.contains("\"swa_layers\""));

    // 3. Stage 2 `--resume --unfreeze-all` (1 step) + `--export-packed` (`SNNP0003`)
    let stage2_out = Command::new(snn_cli_bin())
        .args([
            "--resume",
            "--unfreeze-all",
            "--data",
            data_path.to_str().unwrap(),
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--lr",
            "0.001",
            "--eval-every",
            "1",
            "--eval-batches",
            "1",
            "--save-every",
            "1",
            "--ckpt-dir",
            ckpt_hybrid.to_str().unwrap(),
            "--export-packed",
            snnp_path.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .expect("execute Stage 2 resume + export-packed");
    assert!(
        stage2_out.status.success(),
        "Stage 2 resume failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&stage2_out.stdout),
        String::from_utf8_lossy(&stage2_out.stderr),
    );
    let stage2_stdout = String::from_utf8_lossy(&stage2_out.stdout);
    assert!(stage2_stdout.contains("[hybrid-unfreeze] all parameters trainable"));
    assert!(snnp_path.exists());
    let snnp_bytes = fs::read(&snnp_path).expect("read hybrid.snnp");
    assert_eq!(
        &snnp_bytes[0..8],
        b"SNNP0003",
        "exported hybrid .snnp must use SNNP0003 magic"
    );

    // 4a. `--load-packed --cpu-fast --profile-cpu --generate --verify-packed`
    //     (verifies FastPacked SNNP0003 SIMD engine vs baseline PackedSpikingRwkv -> exact 8/8 parity)
    let gen_out = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--cpu-fast",
            "--threads",
            "2",
            "--profile-cpu",
            "--verify-packed",
            "--prompt",
            "TerSpike v2",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "42",
        ])
        .output()
        .expect("execute hybrid --load-packed --cpu-fast --profile-cpu --generate --verify-packed");
    assert!(
        gen_out.status.success(),
        "hybrid generate failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&gen_out.stdout),
        String::from_utf8_lossy(&gen_out.stderr),
    );
    let gen_stdout = String::from_utf8_lossy(&gen_out.stdout);
    assert!(gen_stdout.contains("cpu-fast("), "stdout:\n{gen_stdout}");
    assert!(
        gen_stdout.contains("ref=baseline_packed"),
        "expected baseline_packed ref:\n{gen_stdout}"
    );
    assert!(
        gen_stdout.contains("matched_tokens=8/8"),
        "verify-packed mismatch:\n{gen_stdout}"
    );
    assert!(gen_stdout.contains("CPU 1-Token Profile"));
    assert!(
        gen_stdout.contains("SWA") && gen_stdout.contains("TTT"),
        "expected SWA and TTT rows in --profile-cpu table:\n{gen_stdout}"
    );

    // 4b. `--ckpt-dir --packed --verify-packed` (Burn FP32 vs in-memory PackedSpikingRwkv)
    let gen_burn_out = Command::new(snn_cli_bin())
        .args([
            "--generate",
            "--ckpt-dir",
            ckpt_hybrid.to_str().unwrap(),
            "--packed",
            "--verify-packed",
            "--prompt",
            "TerSpike v2",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--top-k",
            "0",
            "--seed",
            "42",
        ])
        .output()
        .expect("execute hybrid --ckpt-dir --packed --verify-packed");
    assert!(
        gen_burn_out.status.success(),
        "hybrid burn verify-packed failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&gen_burn_out.stdout),
        String::from_utf8_lossy(&gen_burn_out.stderr),
    );
    let burn_stdout = String::from_utf8_lossy(&gen_burn_out.stdout);
    assert!(
        burn_stdout.contains("verify_packed | ref=burn_fp32"),
        "expected burn_fp32 verify line:\n{burn_stdout}"
    );

    // 5. Piped `--chat --load-packed --cpu-fast --profile-cpu` with `/reset` & `/quit`
    let mut chat_child = Command::new(snn_cli_bin())
        .args([
            "--chat",
            "--load-packed",
            snnp_path.to_str().unwrap(),
            "--cpu-fast",
            "--threads",
            "2",
            "--profile-cpu",
            "--max-tokens",
            "6",
            "--temperature",
            "0.0",
            "--seed",
            "42",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn hybrid --chat");
    {
        let stdin = chat_child.stdin.as_mut().expect("open stdin");
        stdin
            .write_all(b"UUID check\n/reset\nfn main\n/quit\n")
            .expect("write chat turns");
    }
    let chat_out = chat_child.wait_with_output().expect("wait hybrid --chat");
    assert!(
        chat_out.status.success(),
        "hybrid chat failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chat_out.stdout),
        String::from_utf8_lossy(&chat_out.stderr),
    );
    let chat_stdout = String::from_utf8_lossy(&chat_out.stdout);
    assert!(chat_stdout.contains("[state reset"));
    assert_eq!(chat_stdout.matches("Assistant> ").count(), 2);
    assert!(chat_stdout.contains("CPU 1-Token Profile"));

    let _ = fs::remove_dir_all(&tmp);
}
