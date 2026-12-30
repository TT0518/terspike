//! High-performance CPU SIMD kernels and lightweight persistent thread pool for TerSpike v2.
//!
//! Built strictly on the Rust standard library (`std::arch`, `std::thread`, `std::sync`) with
//! zero external crate dependencies:
//!
//! 1. **ISA & Thread Helpers**: [`active_simd_isa`] and [`default_cpu_threads`].
//! 2. **Persistent Scoped Thread Pool** ([`CpuThreadPool`]): fixed worker threads using a
//!    generation counter with brief spin-wait followed by `Condvar` parking for sub-microsecond
//!    wakeups across back-to-back GEMVs and 0% idle CPU usage.
//! 3. **Event-Driven Spike Kernel** ([`FastColMajorBitLinear`]): unpacks 2-bit ternary weights
//!    at load time into input-indexed, output-contiguous `i8` rows (`[d_in, padded_d_out]`) so
//!    only the ~7–11% firing input rows are touched using multiplication-free SIMD `i8 -> i16`
//!    accumulation (AVX2 / NEON / scalar).
//! 4. **Dense INT8-Activation Ternary Kernel** ([`FastInt8BitLinear`]): unpacks 2-bit ternary
//!    weights into output-major `i8` rows (`[d_out, padded_d_in]`) and computes multiplication-free
//!    ternary dot products using AVX2 `_mm256_sign_epi8` + `_mm256_maddubs_epi16` (4-row unrolled),
//!    NEON bitwise sign-select, or scalar fallback.
//! 5. **Fast `lm_head` Kernels** ([`FastLmHeadF32`], [`FastLmHeadInt8`]): SIMD FP32 (AVX2/FMA,
//!    NEON, scalar) and load-time per-row symmetric INT8 (`[-127, 127]`) quantized projections
//!    (4x smaller memory footprint, exact non-saturating AVX2 `_mm256_maddubs_epi16` / NEON
//!    `vmull_s8` dot products).

use std::cell::UnsafeCell;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::bitplane_gemv::{INT8_ACT_EPS, INT8_ACT_QMAX};

// ============================================================================
// 1. ISA & Thread Helpers
// ============================================================================

/// Returns the active CPU SIMD instruction set selected at runtime/compile time:
/// - `"avx2"` on `x86_64` when AVX2 is detected at runtime,
/// - `"neon"` on `aarch64`,
/// - `"scalar"` otherwise.
#[inline]
pub fn active_simd_isa() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "neon";
    }
    #[allow(unreachable_code)]
    "scalar"
}

/// Returns a sensible default worker thread count for CPU GEMV workloads.
///
/// Halves [`std::thread::available_parallelism`] and clamps to `1..=8` so memory-bandwidth-bound
/// GEMV avoids SMT/Hyper-Threading thrashing and excessive cache-coherency traffic across sockets
/// or efficiency cores.
#[inline]
pub fn default_cpu_threads() -> usize {
    thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(1, 8))
        .unwrap_or(1)
}

// ============================================================================
// 2. Fixed Lightweight Persistent Thread Pool
// ============================================================================

/// Number of `spin_loop` iterations workers perform before parking on the condvar.
/// Keeps back-to-back per-layer GEMV wakeups sub-microsecond while dropping idle CPU to 0%.
const WORKER_SPIN_ITERS: u32 = 4000;

/// Number of `spin_loop` iterations the caller performs while waiting on the barrier before
/// yielding to the OS scheduler (prevents starvation on oversubscribed systems).
const BARRIER_SPIN_ITERS: u32 = 2048;

#[derive(Copy, Clone)]
struct Job {
    func: fn(*const (), usize, usize),
    env: *const (),
    active_workers: usize,
}

impl Default for Job {
    fn default() -> Self {
        fn noop(_: *const (), _: usize, _: usize) {}
        Self {
            func: noop,
            env: std::ptr::null(),
            active_workers: 0,
        }
    }
}

struct PoolShared {
    generation: AtomicU64,
    workers_done: AtomicUsize,
    shutdown: AtomicBool,
    panicked: AtomicBool,
    job: UnsafeCell<Job>,
    park_mutex: Mutex<()>,
    park_condvar: Condvar,
    parked_workers: AtomicUsize,
}

// SAFETY: `job` is written exclusively by the thread holding `CpuThreadPool::dispatch_lock`
// while all background workers are idle between generations, and read by workers only after
// observing the updated `generation` with Acquire/SeqCst ordering. The caller blocks until all
// background workers increment `workers_done` (Release/Acquire) before returning, ensuring
// `job.env` remains valid for the entire duration of worker execution.
unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

/// Wrapper to pass a `*mut f32` across worker threads for disjoint slice writes.
#[derive(Copy, Clone)]
struct SendMutPtr(*mut f32);

// SAFETY: Only used by `parallel_for_output_chunks` where each worker exclusively accesses
// a pairwise-disjoint subrange `[start, end)` within the caller's `&mut [f32]`.
unsafe impl Sync for SendMutPtr {}
unsafe impl Send for SendMutPtr {}

/// Fixed-size persistent thread pool backed solely by the Rust standard library.
///
/// Spawns `num_threads.saturating_sub(1)` persistent worker threads on construction and executes
/// worker 0 inline on the calling thread. When `num_threads <= 1`, zero background threads are
/// spawned and all work executes inline with zero synchronization overhead.
pub struct CpuThreadPool {
    num_threads: usize,
    dispatch_lock: Mutex<()>,
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for CpuThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuThreadPool")
            .field("num_threads", &self.num_threads)
            .finish()
    }
}

impl CpuThreadPool {
    /// Creates a persistent thread pool with `num_threads` total execution threads (the calling
    /// thread plus `num_threads.saturating_sub(1)` background worker threads).
    ///
    /// Passing `0` or `1` creates an inline single-threaded pool with zero background threads.
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new(PoolShared {
            generation: AtomicU64::new(0),
            workers_done: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            job: UnsafeCell::new(Job::default()),
            park_mutex: Mutex::new(()),
            park_condvar: Condvar::new(),
            parked_workers: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));
        for worker_id in 1..num_threads {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("terspike-cpu-{worker_id}"))
                .spawn(move || worker_loop(worker_id, shared_clone))
                .expect("failed to spawn CpuThreadPool worker thread");
            workers.push(handle);
        }

        Self {
            num_threads,
            dispatch_lock: Mutex::new(()),
            shared,
            workers,
        }
    }

    /// Returns the total number of threads in the pool (including the calling thread, `>= 1`).
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Splits `0..total` into contiguous disjoint chunks of at least `min_chunk` elements and
    /// executes `f(start, end)` in parallel across the pool, blocking until all chunks complete.
    ///
    /// When `min_chunk >= 16`, internal chunk boundaries are aligned to multiples of 16 elements
    /// (64 bytes for `f32`) to eliminate cache-line false sharing across workers.
    pub fn parallel_for_chunks<F>(&self, total: usize, min_chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let min_chunk = min_chunk.max(1);
        let align = if min_chunk >= 16 { 16 } else { 1 };
        let num_blocks = total.div_ceil(align);
        let active_workers = total
            .div_ceil(min_chunk)
            .min(self.num_threads)
            .min(num_blocks)
            .max(1);

        if active_workers <= 1 || self.num_threads <= 1 {
            f(0, total);
            return;
        }

        struct ChunkEnv<'a, F> {
            total: usize,
            align: usize,
            num_blocks: usize,
            f: &'a F,
        }

        fn trampoline<F: Fn(usize, usize) + Sync>(
            env_ptr: *const (),
            worker_id: usize,
            active: usize,
        ) {
            // SAFETY: `env_ptr` points to `ChunkEnv<F>` on the caller's stack, which remains
            // alive and immutable until the synchronous barrier in `dispatch` completes.
            let env = unsafe { &*(env_ptr as *const ChunkEnv<'_, F>) };
            let base = env.num_blocks / active;
            let rem = env.num_blocks % active;
            let block_start = worker_id * base + worker_id.min(rem);
            let block_len = base + usize::from(worker_id < rem);
            let start = (block_start * env.align).min(env.total);
            let end = ((block_start + block_len) * env.align).min(env.total);
            if start < end {
                (env.f)(start, end);
            }
        }

        let env = ChunkEnv {
            total,
            align,
            num_blocks,
            f: &f,
        };
        self.dispatch(
            trampoline::<F>,
            (&env as *const ChunkEnv<'_, F>) as *const (),
            active_workers,
        );
    }

    /// Splits `out` into disjoint mutable chunks and executes `f(chunk_start_idx, chunk_slice)`
    /// in parallel across the pool with zero extra allocation and zero `unsafe` in callers.
    pub fn parallel_for_output_chunks<F>(&self, out: &mut [f32], min_chunk: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        let total = out.len();
        if total == 0 {
            return;
        }
        let min_chunk = min_chunk.max(1);
        let align = if min_chunk >= 16 { 16 } else { 1 };
        let num_blocks = total.div_ceil(align);
        let active_workers = total
            .div_ceil(min_chunk)
            .min(self.num_threads)
            .min(num_blocks)
            .max(1);

        if active_workers <= 1 || self.num_threads <= 1 {
            f(0, out);
            return;
        }

        let out_ptr = SendMutPtr(out.as_mut_ptr());
        self.parallel_for_chunks(total, min_chunk, |start, end| {
            let ptr = out_ptr;
            // SAFETY: `parallel_for_chunks` invokes this closure with pairwise-disjoint
            // `[start, end)` subranges within `0..total`, and `parallel_for_output_chunks`
            // holds exclusive `&mut [f32]` borrow of `out` until the synchronous barrier returns.
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(start), end - start) };
            f(start, slice);
        });
    }

    fn dispatch(&self, func: fn(*const (), usize, usize), env: *const (), active_workers: usize) {
        let _guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let bg_workers = self.num_threads - 1;
        debug_assert!(bg_workers > 0);
        debug_assert!(active_workers >= 2 && active_workers <= self.num_threads);

        // SAFETY: Holding `dispatch_lock` guarantees no previous job is active and all background
        // workers have completed the previous generation and are waiting for `generation` to change.
        unsafe {
            *self.shared.job.get() = Job {
                func,
                env,
                active_workers,
            };
        }

        self.shared.workers_done.store(0, Ordering::Relaxed);
        self.shared.panicked.store(false, Ordering::Relaxed);

        let next_gen = self.shared.generation.load(Ordering::Relaxed).wrapping_add(1);
        // SeqCst pairs with workers' SeqCst check before parking to prevent lost wakeups,
        // and publishes `job`, `workers_done`, and `panicked`.
        self.shared.generation.store(next_gen, Ordering::SeqCst);

        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _park_guard = self
                .shared
                .park_mutex
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.shared.park_condvar.notify_all();
        }

        // Execute worker 0 on the calling thread while background workers run in parallel.
        let main_panicked = catch_unwind(AssertUnwindSafe(|| {
            func(env, 0, active_workers);
        }))
        .is_err();

        // Strictly wait for ALL background workers to finish before returning (even on panic)
        // so no worker can dereference `env` after this stack frame returns.
        let mut spins = 0u32;
        while self.shared.workers_done.load(Ordering::Acquire) < bg_workers {
            if spins < BARRIER_SPIN_ITERS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }

        if main_panicked || self.shared.panicked.load(Ordering::Acquire) {
            panic!("CpuThreadPool worker panicked during parallel execution");
        }
    }
}

impl Drop for CpuThreadPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let _guard = self
                .dispatch_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.shared.shutdown.store(true, Ordering::SeqCst);
            let _park_guard = self
                .shared
                .park_mutex
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.shared.park_condvar.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(worker_id: usize, shared: Arc<PoolShared>) {
    let mut last_gen = 0u64;
    loop {
        // 1. Short spin-wait for low-latency consecutive GEMV wakeups.
        let mut cur_gen = shared.generation.load(Ordering::Acquire);
        if cur_gen == last_gen {
            let mut spins = 0u32;
            while spins < WORKER_SPIN_ITERS {
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                cur_gen = shared.generation.load(Ordering::Acquire);
                if cur_gen != last_gen {
                    break;
                }
                std::hint::spin_loop();
                spins += 1;
            }
        }

        // 2. Park on Condvar if still idle after spin window.
        while cur_gen == last_gen {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let mut park_guard = shared
                .park_mutex
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            shared.parked_workers.fetch_add(1, Ordering::SeqCst);
            cur_gen = shared.generation.load(Ordering::SeqCst);
            if cur_gen == last_gen && !shared.shutdown.load(Ordering::SeqCst) {
                park_guard = shared
                    .park_condvar
                    .wait(park_guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                cur_gen = shared.generation.load(Ordering::Acquire);
            }
            shared.parked_workers.fetch_sub(1, Ordering::SeqCst);
            drop(park_guard);
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        last_gen = cur_gen;

        // SAFETY: Observing `generation != last_gen` (Acquire/SeqCst) synchronizes with the
        // main thread's write to `job` prior to updating `generation`.
        let job = unsafe { *shared.job.get() };

        if worker_id < job.active_workers
            && catch_unwind(AssertUnwindSafe(|| {
                (job.func)(job.env, worker_id, job.active_workers);
            }))
            .is_err()
        {
            shared.panicked.store(true, Ordering::Release);
        }

        shared.workers_done.fetch_add(1, Ordering::Release);
    }
}

// ============================================================================
// Internal Small Stack Buffers (Zero Heap Allocation on Hot Path)
// ============================================================================

const SMALL_IDX_CAP: usize = 1024;
const SMALL_I8_CAP: usize = 4096;
const SMALL_F32_CAP: usize = 4096;

#[allow(clippy::large_enum_variant)]
enum SmallIndexBuf {
    Stack { buf: [u32; SMALL_IDX_CAP], len: usize },
    Heap(Vec<u32>),
}

impl SmallIndexBuf {
    #[inline]
    fn new() -> Self {
        Self::Stack {
            buf: [0u32; SMALL_IDX_CAP],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, idx: u32) {
        match self {
            Self::Stack { buf, len } => {
                if *len < SMALL_IDX_CAP {
                    buf[*len] = idx;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(SMALL_IDX_CAP * 2);
                    v.extend_from_slice(&buf[..]);
                    v.push(idx);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(idx),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum SmallI8Buf {
    Stack { buf: [i8; SMALL_I8_CAP], len: usize },
    Heap(Vec<i8>),
}

impl SmallI8Buf {
    #[inline]
    fn zeroed(len: usize) -> Self {
        if len <= SMALL_I8_CAP {
            Self::Stack {
                buf: [0i8; SMALL_I8_CAP],
                len,
            }
        } else {
            Self::Heap(vec![0i8; len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[i8] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [i8] {
        match self {
            Self::Stack { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum SmallF32Buf {
    Stack { buf: [f32; SMALL_F32_CAP], len: usize },
    Heap(Vec<f32>),
}

impl SmallF32Buf {
    #[inline]
    fn zeroed(len: usize) -> Self {
        if len <= SMALL_F32_CAP {
            Self::Stack {
                buf: [0.0f32; SMALL_F32_CAP],
                len,
            }
        } else {
            Self::Heap(vec![0.0f32; len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f32] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        match self {
            Self::Stack { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

// ============================================================================
// 3. Event-Driven Input-Indexed / Output-Contiguous Spike Kernel
// ============================================================================

/// Minimum `active_count * d_out` work items before engaging multi-threaded dispatch.
const SPIKE_PARALLEL_WORK_THRESHOLD: usize = 32_768;

/// Maximum binary active rows accumulated in `i16` before flushing to `i32` (`<= 32767`).
const SPIKE_I16_FLUSH_BLOCK: usize = 16_384;

/// Event-driven CPU ternary linear layer storing weights in input-indexed, output-contiguous
/// `i8` layout (`[d_in, padded_d_out]`, padded to 32 bytes per row).
///
/// Only firing input channels (`~7-11%` in TerSpike SNNs) are visited, accumulating their
/// contiguous output rows with multiplication-free SIMD integer add/sub instructions.
#[derive(Clone, Debug)]
pub struct FastColMajorBitLinear {
    d_in: usize,
    d_out: usize,
    padded_d_out: usize,
    words_per_col: usize,
    gamma: f32,
    weights_i8: Vec<i8>,
}

impl FastColMajorBitLinear {
    /// Unpacks 2-bit column-major ternary bit-planes (`pos_masks`, `neg_masks`) into an
    /// input-indexed, output-contiguous `i8` matrix `[d_in, padded_d_out]` with 32-byte row
    /// alignment padding.
    pub fn from_packed_parts(
        d_in: usize,
        d_out: usize,
        words_per_col: usize,
        gamma: f32,
        pos_masks: &[u32],
        neg_masks: &[u32],
    ) -> Self {
        assert_eq!(
            words_per_col,
            d_in.div_ceil(32),
            "words_per_col ({words_per_col}) != ceil(d_in / 32) ({})",
            d_in.div_ceil(32)
        );
        assert_eq!(
            pos_masks.len(),
            d_out * words_per_col,
            "pos_masks len {} != d_out * words_per_col ({})",
            pos_masks.len(),
            d_out * words_per_col
        );
        assert_eq!(
            neg_masks.len(),
            d_out * words_per_col,
            "neg_masks len {} != d_out * words_per_col ({})",
            neg_masks.len(),
            d_out * words_per_col
        );

        let padded_d_out = d_out.next_multiple_of(32);
        let mut weights_i8 = vec![0i8; d_in * padded_d_out];

        for j in 0..d_out {
            let base = j * words_per_col;
            for w in 0..words_per_col {
                let pos = pos_masks[base + w];
                let neg = neg_masks[base + w];
                if (pos | neg) == 0 {
                    continue;
                }
                let i_base = w * 32;
                let max_b = (d_in - i_base).min(32);
                for b in 0..max_b {
                    let p = ((pos >> b) & 1) as i8;
                    let n = ((neg >> b) & 1) as i8;
                    let val = p - n;
                    if val != 0 {
                        weights_i8[(i_base + b) * padded_d_out + j] = val;
                    }
                }
            }
        }

        Self {
            d_in,
            d_out,
            padded_d_out,
            words_per_col,
            gamma,
            weights_i8,
        }
    }

    /// Input feature dimension `d_in`.
    #[inline]
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Output feature dimension `d_out`.
    #[inline]
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// AbsMean ternary scaling factor `gamma`.
    #[inline]
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Unpacked `i8` weight buffer size in bytes.
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weights_i8.len()
    }

    /// Event-driven forward pass from 32-bit packed binary spike words into `out`.
    pub fn forward_spike_words_into(
        &self,
        spike_words: &[u32],
        out: &mut [f32],
        pool: Option<&CpuThreadPool>,
    ) {
        assert_eq!(
            spike_words.len(),
            self.words_per_col,
            "spike_words len {} != words_per_col {}",
            spike_words.len(),
            self.words_per_col
        );
        assert_eq!(
            out.len(),
            self.d_out,
            "out len {} != d_out {}",
            out.len(),
            self.d_out
        );

        if self.d_out == 0 {
            return;
        }
        if self.d_in == 0 {
            out.fill(0.0);
            return;
        }

        let tail_bits = self.d_in % 32;
        let tail_mask = if tail_bits == 0 {
            u32::MAX
        } else {
            (1u32 << tail_bits) - 1
        };

        let mut active_pos = SmallIndexBuf::new();
        for (w, &raw_word) in spike_words.iter().enumerate() {
            let mut word = if w + 1 == self.words_per_col {
                raw_word & tail_mask
            } else {
                raw_word
            };
            let base = (w * 32) as u32;
            while word != 0 {
                let bit = word.trailing_zeros();
                active_pos.push(base + bit);
                word &= word - 1;
            }
        }

        let pos_slice = active_pos.as_slice();
        if pos_slice.is_empty() {
            out.fill(0.0);
            return;
        }

        self.dispatch_binary_events(pos_slice, &[], out, pool);
    }

    /// Event-driven forward pass from float spikes matching `PackedBitLinear::forward_spikes`
    /// (`bipolar == false`) and `PackedBitLinear::forward_spikes_bipolar` (`bipolar == true`)
    /// for both binary (`max_spike_level <= 1`) and ISN (`max_spike_level > 1`) modes.
    pub fn forward_spikes_into(
        &self,
        spikes: &[f32],
        max_spike_level: u32,
        bipolar: bool,
        out: &mut [f32],
        pool: Option<&CpuThreadPool>,
    ) {
        assert_eq!(
            spikes.len(),
            self.d_in,
            "spikes len {} != d_in {}",
            spikes.len(),
            self.d_in
        );
        assert_eq!(
            out.len(),
            self.d_out,
            "out len {} != d_out {}",
            out.len(),
            self.d_out
        );

        if self.d_out == 0 {
            return;
        }
        if self.d_in == 0 {
            out.fill(0.0);
            return;
        }

        // Note: `PackedBitLinear::forward_spikes` checks `s > 0.5` for binary spikes and
        // automatically delegates to bipolar (`s < -0.5` / `s < 0.0`) whenever any negative spike
        // is present. Handling positive and negative spikes uniformly matches both `bipolar == false`
        // and `bipolar == true` bit-for-bit.
        let _ = bipolar;

        if max_spike_level <= 1 {
            let mut active_pos = SmallIndexBuf::new();
            let mut active_neg = SmallIndexBuf::new();
            for (i, &s) in spikes.iter().enumerate() {
                if s > 0.5_f32 {
                    active_pos.push(i as u32);
                } else if s < -0.5_f32 {
                    active_neg.push(i as u32);
                }
            }
            let pos = active_pos.as_slice();
            let neg = active_neg.as_slice();
            if pos.is_empty() && neg.is_empty() {
                out.fill(0.0);
                return;
            }
            self.dispatch_binary_events(pos, neg, out, pool);
            return;
        }

        // ISN mode (`max_spike_level > 1`): split unit spikes (+1/-1) into the multiplication-free
        // fast path and collect higher-magnitude integer spikes (`|level| > 1`).
        let mut active_pos = SmallIndexBuf::new();
        let mut active_neg = SmallIndexBuf::new();
        let mut active_weighted: Vec<(u32, i64)> = Vec::new();

        for (i, &s) in spikes.iter().enumerate() {
            if s > 0.0_f32 {
                let level = (s.round() as u32).min(max_spike_level);
                match level {
                    0 => {}
                    1 => active_pos.push(i as u32),
                    _ => active_weighted.push((i as u32, level as i64)),
                }
            } else if s < 0.0_f32 {
                let level = ((-s).round() as u32).min(max_spike_level);
                match level {
                    0 => {}
                    1 => active_neg.push(i as u32),
                    _ => active_weighted.push((i as u32, -(level as i64))),
                }
            }
        }

        let pos = active_pos.as_slice();
        let neg = active_neg.as_slice();
        if pos.is_empty() && neg.is_empty() && active_weighted.is_empty() {
            out.fill(0.0);
            return;
        }
        if active_weighted.is_empty() {
            self.dispatch_binary_events(pos, neg, out, pool);
            return;
        }

        self.dispatch_isn_events(pos, neg, &active_weighted, max_spike_level, out, pool);
    }

    /// Allocates and returns the event-driven output vector `[d_out]`.
    pub fn forward_spikes(
        &self,
        spikes: &[f32],
        max_spike_level: u32,
        bipolar: bool,
        pool: Option<&CpuThreadPool>,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.d_out];
        self.forward_spikes_into(spikes, max_spike_level, bipolar, &mut out, pool);
        out
    }

    fn dispatch_binary_events(
        &self,
        active_pos: &[u32],
        active_neg: &[u32],
        out: &mut [f32],
        pool: Option<&CpuThreadPool>,
    ) {
        let total_active = active_pos.len() + active_neg.len();
        let use_pool = pool.filter(|p| {
            p.num_threads() > 1
                && self.d_out >= 128
                && total_active.saturating_mul(self.d_out) >= SPIKE_PARALLEL_WORK_THRESHOLD
        });

        let weights = self.weights_i8.as_slice();
        let stride = self.padded_d_out;
        let gamma = self.gamma;

        if let Some(pool) = use_pool {
            pool.parallel_for_output_chunks(out, 64, |j_start, out_chunk| {
                accumulate_binary_chunk(
                    weights,
                    stride,
                    j_start,
                    out_chunk,
                    active_pos,
                    active_neg,
                    gamma,
                );
            });
        } else {
            accumulate_binary_chunk(weights, stride, 0, out, active_pos, active_neg, gamma);
        }
    }

    fn dispatch_isn_events(
        &self,
        active_pos: &[u32],
        active_neg: &[u32],
        active_weighted: &[(u32, i64)],
        max_spike_level: u32,
        out: &mut [f32],
        pool: Option<&CpuThreadPool>,
    ) {
        let total_active = active_pos.len() + active_neg.len() + active_weighted.len();
        let fits_i32 = (self.d_in as u64).saturating_mul(max_spike_level as u64) <= i32::MAX as u64;
        let use_pool = pool.filter(|p| {
            p.num_threads() > 1
                && self.d_out >= 128
                && total_active.saturating_mul(self.d_out) >= SPIKE_PARALLEL_WORK_THRESHOLD
        });

        let weights = self.weights_i8.as_slice();
        let stride = self.padded_d_out;
        let gamma = self.gamma;

        if let Some(pool) = use_pool {
            pool.parallel_for_output_chunks(out, 64, |j_start, out_chunk| {
                accumulate_isn_chunk(
                    weights,
                    stride,
                    j_start,
                    out_chunk,
                    active_pos,
                    active_neg,
                    active_weighted,
                    fits_i32,
                    gamma,
                );
            });
        } else {
            accumulate_isn_chunk(
                weights,
                stride,
                0,
                out,
                active_pos,
                active_neg,
                active_weighted,
                fits_i32,
                gamma,
            );
        }
    }
}

#[inline]
fn accumulate_binary_chunk(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    gamma: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && j_start.is_multiple_of(16) {
            // SAFETY: AVX2 is verified at runtime; `j_start` is 16-aligned and `padded_d_out`
            // is 32-aligned so every 16-byte SIMD load within `j_start..j_start + chunk_len`
            // stays strictly within `padded_d_out`.
            unsafe {
                accumulate_binary_chunk_avx2(
                    weights_i8,
                    padded_d_out,
                    j_start,
                    out_chunk,
                    active_pos,
                    active_neg,
                    gamma,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if j_start.is_multiple_of(16) {
            // SAFETY: NEON is always available on aarch64; alignment bounds match AVX2.
            unsafe {
                accumulate_binary_chunk_neon(
                    weights_i8,
                    padded_d_out,
                    j_start,
                    out_chunk,
                    active_pos,
                    active_neg,
                    gamma,
                );
            }
            return;
        }
    }
    accumulate_binary_chunk_scalar(
        weights_i8,
        padded_d_out,
        j_start,
        out_chunk,
        active_pos,
        active_neg,
        gamma,
    );
}

fn accumulate_binary_chunk_scalar(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    gamma: f32,
) {
    const TILE: usize = 128;
    let mut acc = [0i32; TILE];
    let mut offset = 0usize;
    let total = out_chunk.len();

    while offset < total {
        let len = (total - offset).min(TILE);
        let col_start = j_start + offset;
        acc[..len].fill(0);

        for &idx in active_pos {
            let row = &weights_i8[(idx as usize) * padded_d_out + col_start..][..len];
            for k in 0..len {
                acc[k] += row[k] as i32;
            }
        }
        for &idx in active_neg {
            let row = &weights_i8[(idx as usize) * padded_d_out + col_start..][..len];
            for k in 0..len {
                acc[k] -= row[k] as i32;
            }
        }
        for k in 0..len {
            out_chunk[offset + k] = (acc[k] as f32) * gamma;
        }
        offset += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_binary_chunk_avx2(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    gamma: f32,
) {
    use std::arch::x86_64::*;

    let w_base = weights_i8.as_ptr();
    let total = out_chunk.len();
    let v_gamma = _mm256_set1_ps(gamma);
    let fast_i16 = active_pos.len() + active_neg.len() <= SPIKE_I16_FLUSH_BLOCK;

    let mut offset = 0usize;

    // 128-output tile (8 x 16 i16 registers kept live across all active spikes).
    while offset + 128 <= total {
        let col = j_start + offset;
        if fast_i16 {
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut a4 = _mm256_setzero_si256();
            let mut a5 = _mm256_setzero_si256();
            let mut a6 = _mm256_setzero_si256();
            let mut a7 = _mm256_setzero_si256();

            for &idx in active_pos {
                unsafe {
                    let row = w_base.add((idx as usize) * padded_d_out + col);
                    a0 = _mm256_add_epi16(
                        a0,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                    );
                    a1 = _mm256_add_epi16(
                        a1,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16) as *const __m128i)),
                    );
                    a2 = _mm256_add_epi16(
                        a2,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(32) as *const __m128i)),
                    );
                    a3 = _mm256_add_epi16(
                        a3,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(48) as *const __m128i)),
                    );
                    a4 = _mm256_add_epi16(
                        a4,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(64) as *const __m128i)),
                    );
                    a5 = _mm256_add_epi16(
                        a5,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(80) as *const __m128i)),
                    );
                    a6 = _mm256_add_epi16(
                        a6,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(96) as *const __m128i)),
                    );
                    a7 = _mm256_add_epi16(
                        a7,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(112) as *const __m128i)),
                    );
                }
            }
            for &idx in active_neg {
                unsafe {
                    let row = w_base.add((idx as usize) * padded_d_out + col);
                    a0 = _mm256_sub_epi16(
                        a0,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                    );
                    a1 = _mm256_sub_epi16(
                        a1,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16) as *const __m128i)),
                    );
                    a2 = _mm256_sub_epi16(
                        a2,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(32) as *const __m128i)),
                    );
                    a3 = _mm256_sub_epi16(
                        a3,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(48) as *const __m128i)),
                    );
                    a4 = _mm256_sub_epi16(
                        a4,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(64) as *const __m128i)),
                    );
                    a5 = _mm256_sub_epi16(
                        a5,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(80) as *const __m128i)),
                    );
                    a6 = _mm256_sub_epi16(
                        a6,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(96) as *const __m128i)),
                    );
                    a7 = _mm256_sub_epi16(
                        a7,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(112) as *const __m128i)),
                    );
                }
            }

            unsafe {
                let dst = out_chunk.as_mut_ptr().add(offset);
                store_i16x16_scaled_avx2(a0, v_gamma, dst);
                store_i16x16_scaled_avx2(a1, v_gamma, dst.add(16));
                store_i16x16_scaled_avx2(a2, v_gamma, dst.add(32));
                store_i16x16_scaled_avx2(a3, v_gamma, dst.add(48));
                store_i16x16_scaled_avx2(a4, v_gamma, dst.add(64));
                store_i16x16_scaled_avx2(a5, v_gamma, dst.add(80));
                store_i16x16_scaled_avx2(a6, v_gamma, dst.add(96));
                store_i16x16_scaled_avx2(a7, v_gamma, dst.add(112));
            }
        } else {
            let mut acc32 = [_mm256_setzero_si256(); 16];
            for chunk in active_pos.chunks(SPIKE_I16_FLUSH_BLOCK) {
                let mut a = [_mm256_setzero_si256(); 8];
                for &idx in chunk {
                    unsafe {
                        let row = w_base.add((idx as usize) * padded_d_out + col);
                        for (k, ak) in a.iter_mut().enumerate() {
                            let v8 = _mm_loadu_si128(row.add(k * 16) as *const __m128i);
                            *ak = _mm256_add_epi16(*ak, _mm256_cvtepi8_epi16(v8));
                        }
                    }
                }
                for (k, &ak) in a.iter().enumerate() {
                    let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(ak));
                    let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(ak));
                    acc32[k * 2] = _mm256_add_epi32(acc32[k * 2], lo);
                    acc32[k * 2 + 1] = _mm256_add_epi32(acc32[k * 2 + 1], hi);
                }
            }
            for chunk in active_neg.chunks(SPIKE_I16_FLUSH_BLOCK) {
                let mut a = [_mm256_setzero_si256(); 8];
                for &idx in chunk {
                    unsafe {
                        let row = w_base.add((idx as usize) * padded_d_out + col);
                        for (k, ak) in a.iter_mut().enumerate() {
                            let v8 = _mm_loadu_si128(row.add(k * 16) as *const __m128i);
                            *ak = _mm256_add_epi16(*ak, _mm256_cvtepi8_epi16(v8));
                        }
                    }
                }
                for (k, &ak) in a.iter().enumerate() {
                    let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(ak));
                    let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(ak));
                    acc32[k * 2] = _mm256_sub_epi32(acc32[k * 2], lo);
                    acc32[k * 2 + 1] = _mm256_sub_epi32(acc32[k * 2 + 1], hi);
                }
            }
            unsafe {
                let dst = out_chunk.as_mut_ptr().add(offset);
                for (k, &v32) in acc32.iter().enumerate() {
                    let vf = _mm256_mul_ps(_mm256_cvtepi32_ps(v32), v_gamma);
                    _mm256_storeu_ps(dst.add(k * 8), vf);
                }
            }
        }
        offset += 128;
    }

    // Remaining outputs in 16-element SIMD steps (padded row loads are always in-bounds).
    while offset < total {
        let col = j_start + offset;
        let rem = total - offset;
        let (lo32, hi32) = if fast_i16 {
            let mut a = _mm256_setzero_si256();
            for &idx in active_pos {
                unsafe {
                    let row = w_base.add((idx as usize) * padded_d_out + col);
                    a = _mm256_add_epi16(
                        a,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                    );
                }
            }
            for &idx in active_neg {
                unsafe {
                    let row = w_base.add((idx as usize) * padded_d_out + col);
                    a = _mm256_sub_epi16(
                        a,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                    );
                }
            }
            (
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)),
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)),
            )
        } else {
            let mut lo = _mm256_setzero_si256();
            let mut hi = _mm256_setzero_si256();
            for chunk in active_pos.chunks(SPIKE_I16_FLUSH_BLOCK) {
                let mut a = _mm256_setzero_si256();
                for &idx in chunk {
                    unsafe {
                        let row = w_base.add((idx as usize) * padded_d_out + col);
                        a = _mm256_add_epi16(
                            a,
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                        );
                    }
                }
                lo = _mm256_add_epi32(lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
                hi = _mm256_add_epi32(
                    hi,
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)),
                );
            }
            for chunk in active_neg.chunks(SPIKE_I16_FLUSH_BLOCK) {
                let mut a = _mm256_setzero_si256();
                for &idx in chunk {
                    unsafe {
                        let row = w_base.add((idx as usize) * padded_d_out + col);
                        a = _mm256_add_epi16(
                            a,
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                        );
                    }
                }
                lo = _mm256_sub_epi32(lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
                hi = _mm256_sub_epi32(
                    hi,
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)),
                );
            }
            (lo, hi)
        };

        let f_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(lo32), v_gamma);
        let f_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(hi32), v_gamma);
        if rem >= 16 {
            unsafe {
                let dst = out_chunk.as_mut_ptr().add(offset);
                _mm256_storeu_ps(dst, f_lo);
                _mm256_storeu_ps(dst.add(8), f_hi);
            }
            offset += 16;
        } else {
            let mut tmp = [0.0f32; 16];
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), f_lo);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), f_hi);
            }
            out_chunk[offset..offset + rem].copy_from_slice(&tmp[..rem]);
            break;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_i16x16_scaled_avx2(
    acc16: std::arch::x86_64::__m256i,
    v_gamma: std::arch::x86_64::__m256,
    dst: *mut f32,
) {
    use std::arch::x86_64::*;
    let lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16));
    let hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16));
    let f_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(lo32), v_gamma);
    let f_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(hi32), v_gamma);
    unsafe {
        _mm256_storeu_ps(dst, f_lo);
        _mm256_storeu_ps(dst.add(8), f_hi);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn accumulate_binary_chunk_neon(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    gamma: f32,
) {
    use std::arch::aarch64::*;

    let w_base = weights_i8.as_ptr();
    let total = out_chunk.len();
    let v_gamma = vdupq_n_f32(gamma);
    let fast_i16 = active_pos.len() + active_neg.len() <= SPIKE_I16_FLUSH_BLOCK;

    let mut offset = 0usize;
    while offset < total {
        let col = j_start + offset;
        let rem = total - offset;
        let (a0, a1, a2, a3) = if fast_i16 {
            let mut lo16 = vdupq_n_s16(0);
            let mut hi16 = vdupq_n_s16(0);
            for &idx in active_pos {
                unsafe {
                    let v8 = vld1q_s8(w_base.add((idx as usize) * padded_d_out + col));
                    lo16 = vaddq_s16(lo16, vmovl_s8(vget_low_s8(v8)));
                    hi16 = vaddq_s16(hi16, vmovl_high_s8(v8));
                }
            }
            for &idx in active_neg {
                unsafe {
                    let v8 = vld1q_s8(w_base.add((idx as usize) * padded_d_out + col));
                    lo16 = vsubq_s16(lo16, vmovl_s8(vget_low_s8(v8)));
                    hi16 = vsubq_s16(hi16, vmovl_high_s8(v8));
                }
            }
            (
                vmovl_s16(vget_low_s16(lo16)),
                vmovl_high_s16(lo16),
                vmovl_s16(vget_low_s16(hi16)),
                vmovl_high_s16(hi16),
            )
        } else {
            let mut s0 = vdupq_n_s32(0);
            let mut s1 = vdupq_n_s32(0);
            let mut s2 = vdupq_n_s32(0);
            let mut s3 = vdupq_n_s32(0);
            for chunk in active_pos.chunks(SPIKE_I16_FLUSH_BLOCK) {
                let mut lo16 = vdupq_n_s16(0);
                let mut hi16 = vdupq_n_s16(0);
                for &idx in chunk {
                    unsafe {
                        let v8 = vld1q_s8(w_base.add((idx as usize) * padded_d_out + col));
                        lo16 = vaddq_s16(lo16, vmovl_s8(vget_low_s8(v8)));
                        hi16 = vaddq_s16(hi16, vmovl_high_s8(v8));
                    }
                }
                s0 = vaddq_s32(s0, vmovl_s16(vget_low_s16(lo16)));
                s1 = vaddq_s32(s1, vmovl_high_s16(lo16));
                s2 = vaddq_s32(s2, vmovl_s16(vget_low_s16(hi16)));
                s3 = vaddq_s32(s3, vmovl_high_s16(hi16));
            }
            for chunk in active_neg.chunks(SPIKE_I16_FLUSH_BLOCK) {
                let mut lo16 = vdupq_n_s16(0);
                let mut hi16 = vdupq_n_s16(0);
                for &idx in chunk {
                    unsafe {
                        let v8 = vld1q_s8(w_base.add((idx as usize) * padded_d_out + col));
                        lo16 = vaddq_s16(lo16, vmovl_s8(vget_low_s8(v8)));
                        hi16 = vaddq_s16(hi16, vmovl_high_s8(v8));
                    }
                }
                s0 = vsubq_s32(s0, vmovl_s16(vget_low_s16(lo16)));
                s1 = vsubq_s32(s1, vmovl_high_s16(lo16));
                s2 = vsubq_s32(s2, vmovl_s16(vget_low_s16(hi16)));
                s3 = vsubq_s32(s3, vmovl_high_s16(hi16));
            }
            (s0, s1, s2, s3)
        };

        let f0 = vmulq_f32(vcvtq_f32_s32(a0), v_gamma);
        let f1 = vmulq_f32(vcvtq_f32_s32(a1), v_gamma);
        let f2 = vmulq_f32(vcvtq_f32_s32(a2), v_gamma);
        let f3 = vmulq_f32(vcvtq_f32_s32(a3), v_gamma);

        if rem >= 16 {
            unsafe {
                let dst = out_chunk.as_mut_ptr().add(offset);
                vst1q_f32(dst, f0);
                vst1q_f32(dst.add(4), f1);
                vst1q_f32(dst.add(8), f2);
                vst1q_f32(dst.add(12), f3);
            }
            offset += 16;
        } else {
            let mut tmp = [0.0f32; 16];
            unsafe {
                vst1q_f32(tmp.as_mut_ptr(), f0);
                vst1q_f32(tmp.as_mut_ptr().add(4), f1);
                vst1q_f32(tmp.as_mut_ptr().add(8), f2);
                vst1q_f32(tmp.as_mut_ptr().add(12), f3);
            }
            out_chunk[offset..offset + rem].copy_from_slice(&tmp[..rem]);
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_isn_chunk(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    active_weighted: &[(u32, i64)],
    fits_i32: bool,
    gamma: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if fits_i32 && std::arch::is_x86_feature_detected!("avx2") && j_start.is_multiple_of(16) {
            // SAFETY: AVX2 is verified at runtime; `fits_i32` guarantees `i32` cannot overflow;
            // 16-alignment ensures padded row loads stay in-bounds.
            unsafe {
                accumulate_isn_chunk_avx2(
                    weights_i8,
                    padded_d_out,
                    j_start,
                    out_chunk,
                    active_pos,
                    active_neg,
                    active_weighted,
                    gamma,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if fits_i32 && j_start.is_multiple_of(16) {
            // SAFETY: NEON is always available on aarch64; `fits_i32` guarantees no overflow.
            unsafe {
                accumulate_isn_chunk_neon(
                    weights_i8,
                    padded_d_out,
                    j_start,
                    out_chunk,
                    active_pos,
                    active_neg,
                    active_weighted,
                    gamma,
                );
            }
            return;
        }
    }

    let _ = fits_i32;
    accumulate_isn_chunk_scalar(
        weights_i8,
        padded_d_out,
        j_start,
        out_chunk,
        active_pos,
        active_neg,
        active_weighted,
        gamma,
    );
}

#[allow(clippy::too_many_arguments)]
fn accumulate_isn_chunk_scalar(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    active_weighted: &[(u32, i64)],
    gamma: f32,
) {
    const TILE: usize = 128;
    let mut acc = [0i64; TILE];
    let mut offset = 0usize;
    let total = out_chunk.len();

    while offset < total {
        let len = (total - offset).min(TILE);
        let col_start = j_start + offset;
        acc[..len].fill(0);

        for &idx in active_pos {
            let row = &weights_i8[(idx as usize) * padded_d_out + col_start..][..len];
            for k in 0..len {
                acc[k] += row[k] as i64;
            }
        }
        for &idx in active_neg {
            let row = &weights_i8[(idx as usize) * padded_d_out + col_start..][..len];
            for k in 0..len {
                acc[k] -= row[k] as i64;
            }
        }
        for &(idx, level) in active_weighted {
            let row = &weights_i8[(idx as usize) * padded_d_out + col_start..][..len];
            for k in 0..len {
                acc[k] += (row[k] as i64) * level;
            }
        }
        for k in 0..len {
            out_chunk[offset + k] = (acc[k] as f32) * gamma;
        }
        offset += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_isn_chunk_avx2(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    active_weighted: &[(u32, i64)],
    gamma: f32,
) {
    use std::arch::x86_64::*;

    let w_base = weights_i8.as_ptr();
    let total = out_chunk.len();
    let v_gamma = _mm256_set1_ps(gamma);
    let mut offset = 0usize;

    while offset < total {
        let col = j_start + offset;
        let rem = total - offset;
        let mut lo32 = _mm256_setzero_si256();
        let mut hi32 = _mm256_setzero_si256();

        for chunk in active_pos.chunks(SPIKE_I16_FLUSH_BLOCK) {
            let mut a16 = _mm256_setzero_si256();
            for &idx in chunk {
                unsafe {
                    let row = w_base.add((idx as usize) * padded_d_out + col);
                    a16 = _mm256_add_epi16(
                        a16,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                    );
                }
            }
            lo32 = _mm256_add_epi32(lo32, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16)));
            hi32 = _mm256_add_epi32(
                hi32,
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a16)),
            );
        }

        for chunk in active_neg.chunks(SPIKE_I16_FLUSH_BLOCK) {
            let mut a16 = _mm256_setzero_si256();
            for &idx in chunk {
                unsafe {
                    let row = w_base.add((idx as usize) * padded_d_out + col);
                    a16 = _mm256_add_epi16(
                        a16,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i)),
                    );
                }
            }
            lo32 = _mm256_sub_epi32(lo32, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16)));
            hi32 = _mm256_sub_epi32(
                hi32,
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a16)),
            );
        }

        for &(idx, level) in active_weighted {
            let v_lvl = _mm256_set1_epi32(level as i32);
            unsafe {
                let row = w_base.add((idx as usize) * padded_d_out + col);
                let v8_lo = _mm_loadl_epi64(row as *const __m128i);
                let v8_hi = _mm_loadl_epi64(row.add(8) as *const __m128i);
                let w_lo = _mm256_cvtepi8_epi32(v8_lo);
                let w_hi = _mm256_cvtepi8_epi32(v8_hi);
                lo32 = _mm256_add_epi32(lo32, _mm256_mullo_epi32(w_lo, v_lvl));
                hi32 = _mm256_add_epi32(hi32, _mm256_mullo_epi32(w_hi, v_lvl));
            }
        }

        let f_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(lo32), v_gamma);
        let f_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(hi32), v_gamma);
        if rem >= 16 {
            unsafe {
                let dst = out_chunk.as_mut_ptr().add(offset);
                _mm256_storeu_ps(dst, f_lo);
                _mm256_storeu_ps(dst.add(8), f_hi);
            }
            offset += 16;
        } else {
            let mut tmp = [0.0f32; 16];
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), f_lo);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), f_hi);
            }
            out_chunk[offset..offset + rem].copy_from_slice(&tmp[..rem]);
            break;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_isn_chunk_neon(
    weights_i8: &[i8],
    padded_d_out: usize,
    j_start: usize,
    out_chunk: &mut [f32],
    active_pos: &[u32],
    active_neg: &[u32],
    active_weighted: &[(u32, i64)],
    gamma: f32,
) {
    use std::arch::aarch64::*;

    let w_base = weights_i8.as_ptr();
    let total = out_chunk.len();
    let v_gamma = vdupq_n_f32(gamma);
    let mut offset = 0usize;

    while offset < total {
        let col = j_start + offset;
        let rem = total - offset;
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);

        for chunk in active_pos.chunks(SPIKE_I16_FLUSH_BLOCK) {
            let mut lo16 = vdupq_n_s16(0);
            let mut hi16 = vdupq_n_s16(0);
            for &idx in chunk {
                unsafe {
                    let v8 = vld1q_s8(w_base.add((idx as usize) * padded_d_out + col));
                    lo16 = vaddq_s16(lo16, vmovl_s8(vget_low_s8(v8)));
                    hi16 = vaddq_s16(hi16, vmovl_high_s8(v8));
                }
            }
            s0 = vaddq_s32(s0, vmovl_s16(vget_low_s16(lo16)));
            s1 = vaddq_s32(s1, vmovl_high_s16(lo16));
            s2 = vaddq_s32(s2, vmovl_s16(vget_low_s16(hi16)));
            s3 = vaddq_s32(s3, vmovl_high_s16(hi16));
        }

        for chunk in active_neg.chunks(SPIKE_I16_FLUSH_BLOCK) {
            let mut lo16 = vdupq_n_s16(0);
            let mut hi16 = vdupq_n_s16(0);
            for &idx in chunk {
                unsafe {
                    let v8 = vld1q_s8(w_base.add((idx as usize) * padded_d_out + col));
                    lo16 = vaddq_s16(lo16, vmovl_s8(vget_low_s8(v8)));
                    hi16 = vaddq_s16(hi16, vmovl_high_s8(v8));
                }
            }
            s0 = vsubq_s32(s0, vmovl_s16(vget_low_s16(lo16)));
            s1 = vsubq_s32(s1, vmovl_high_s16(lo16));
            s2 = vsubq_s32(s2, vmovl_s16(vget_low_s16(hi16)));
            s3 = vsubq_s32(s3, vmovl_high_s16(hi16));
        }

        for &(idx, level) in active_weighted {
            let v_lvl = vdupq_n_s32(level as i32);
            unsafe {
                let v8 = vld1q_s8(w_base.add((idx as usize) * padded_d_out + col));
                let lo16 = vmovl_s8(vget_low_s8(v8));
                let hi16 = vmovl_high_s8(v8);
                s0 = vmlaq_s32(s0, vmovl_s16(vget_low_s16(lo16)), v_lvl);
                s1 = vmlaq_s32(s1, vmovl_high_s16(lo16), v_lvl);
                s2 = vmlaq_s32(s2, vmovl_s16(vget_low_s16(hi16)), v_lvl);
                s3 = vmlaq_s32(s3, vmovl_high_s16(hi16), v_lvl);
            }
        }

        let f0 = vmulq_f32(vcvtq_f32_s32(s0), v_gamma);
        let f1 = vmulq_f32(vcvtq_f32_s32(s1), v_gamma);
        let f2 = vmulq_f32(vcvtq_f32_s32(s2), v_gamma);
        let f3 = vmulq_f32(vcvtq_f32_s32(s3), v_gamma);

        if rem >= 16 {
            unsafe {
                let dst = out_chunk.as_mut_ptr().add(offset);
                vst1q_f32(dst, f0);
                vst1q_f32(dst.add(4), f1);
                vst1q_f32(dst.add(8), f2);
                vst1q_f32(dst.add(12), f3);
            }
            offset += 16;
        } else {
            let mut tmp = [0.0f32; 16];
            unsafe {
                vst1q_f32(tmp.as_mut_ptr(), f0);
                vst1q_f32(tmp.as_mut_ptr().add(4), f1);
                vst1q_f32(tmp.as_mut_ptr().add(8), f2);
                vst1q_f32(tmp.as_mut_ptr().add(12), f3);
            }
            out_chunk[offset..offset + rem].copy_from_slice(&tmp[..rem]);
            break;
        }
    }
}

// ============================================================================
// 4. Dense INT8-Activation Ternary Kernel
// ============================================================================

/// Minimum `d_in * d_out` elements before engaging multi-threaded dispatch for dense GEMVs.
const DENSE_PARALLEL_WORK_THRESHOLD: usize = 32_768;

/// Dense INT8-activation ternary linear layer storing unpacked `{-1, 0, +1}` weights in
/// output-major `i8` layout (`[d_out, padded_d_in]`, padded to 32 bytes with trailing zeros).
#[derive(Clone, Debug)]
pub struct FastInt8BitLinear {
    d_in: usize,
    d_out: usize,
    padded_d_in: usize,
    gamma: f32,
    weights_i8: Vec<i8>,
}

impl FastInt8BitLinear {
    /// Unpacks 2-bit column-major ternary bit-planes (`pos_masks`, `neg_masks`) into output-major
    /// `[d_out, padded_d_in]` `i8` rows padded to 32 bytes with trailing zeros.
    pub fn from_packed_parts(
        d_in: usize,
        d_out: usize,
        words_per_col: usize,
        gamma: f32,
        pos_masks: &[u32],
        neg_masks: &[u32],
    ) -> Self {
        assert_eq!(
            words_per_col,
            d_in.div_ceil(32),
            "words_per_col ({words_per_col}) != ceil(d_in / 32) ({})",
            d_in.div_ceil(32)
        );
        assert_eq!(
            pos_masks.len(),
            d_out * words_per_col,
            "pos_masks len {} != d_out * words_per_col ({})",
            pos_masks.len(),
            d_out * words_per_col
        );
        assert_eq!(
            neg_masks.len(),
            d_out * words_per_col,
            "neg_masks len {} != d_out * words_per_col ({})",
            neg_masks.len(),
            d_out * words_per_col
        );

        let padded_d_in = d_in.next_multiple_of(32);
        let mut weights_i8 = vec![0i8; d_out * padded_d_in];

        for j in 0..d_out {
            let mask_base = j * words_per_col;
            let row_base = j * padded_d_in;
            for w in 0..words_per_col {
                let pos = pos_masks[mask_base + w];
                let neg = neg_masks[mask_base + w];
                if (pos | neg) == 0 {
                    continue;
                }
                let i_base = w * 32;
                let max_b = (d_in - i_base).min(32);
                for b in 0..max_b {
                    let p = ((pos >> b) & 1) as i8;
                    let n = ((neg >> b) & 1) as i8;
                    let val = p - n;
                    if val != 0 {
                        weights_i8[row_base + i_base + b] = val;
                    }
                }
            }
        }

        Self {
            d_in,
            d_out,
            padded_d_in,
            gamma,
            weights_i8,
        }
    }

    /// Input feature dimension `d_in`.
    #[inline]
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Output feature dimension `d_out`.
    #[inline]
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// AbsMean ternary scaling factor `gamma`.
    #[inline]
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Unpacked `i8` weight buffer size in bytes.
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weights_i8.len()
    }

    /// Quantizes `x` identically to [`crate::quantize_int8_absmax_cpu`] (`x_q in [-127, 127]`,
    /// `scale = (alpha / 127.0) * gamma`) and computes the multiplication-free ternary projection
    /// into `out`.
    pub fn forward_into(&self, x: &[f32], out: &mut [f32], pool: Option<&CpuThreadPool>) {
        assert_eq!(x.len(), self.d_in, "x len {} != d_in {}", x.len(), self.d_in);
        assert_eq!(
            out.len(),
            self.d_out,
            "out len {} != d_out {}",
            out.len(),
            self.d_out
        );

        if self.d_out == 0 {
            return;
        }
        if self.d_in == 0 {
            out.fill(0.0);
            return;
        }

        let alpha = x
            .iter()
            .fold(0.0_f32, |m, &v| m.max(v.abs()))
            .max(INT8_ACT_EPS);
        let mut x_q_buf = SmallI8Buf::zeroed(self.padded_d_in);
        let x_q_mut = x_q_buf.as_mut_slice();
        for (dst, &v) in x_q_mut[..self.d_in].iter_mut().zip(x.iter()) {
            // Since `alpha >= max(|x|)`, `|v * 127.0 / alpha| <= 127.0` for all finite inputs,
            // so clamping to `[-127.0, 127.0]` matches `quantize_int8_absmax_cpu` identically
            // while guaranteeing `x_q != i8::MIN` for `_mm256_sign_epi8`.
            *dst = ((v * INT8_ACT_QMAX) / alpha)
                .round_ties_even()
                .clamp(-127.0_f32, 127.0_f32) as i8;
        }

        let x_q = x_q_buf.as_slice();
        let scale = (alpha / INT8_ACT_QMAX) * self.gamma;
        let weights = self.weights_i8.as_slice();
        let stride = self.padded_d_in;

        let use_pool = pool.filter(|p| {
            p.num_threads() > 1
                && self.d_out >= 32
                && self.d_in.saturating_mul(self.d_out) >= DENSE_PARALLEL_WORK_THRESHOLD
        });

        if let Some(pool) = use_pool {
            pool.parallel_for_output_chunks(out, 32, |j_start, out_chunk| {
                int8_ternary_rows(weights, stride, x_q, j_start, out_chunk, scale);
            });
        } else {
            int8_ternary_rows(weights, stride, x_q, 0, out, scale);
        }
    }

    /// Allocates and returns the INT8-activation ternary projection `[d_out]`.
    pub fn forward(&self, x: &[f32], pool: Option<&CpuThreadPool>) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.d_out];
        self.forward_into(x, &mut out, pool);
        out
    }
}

#[inline]
fn int8_ternary_rows(
    weights_i8: &[i8],
    padded_d_in: usize,
    x_q: &[i8],
    j_start: usize,
    out_chunk: &mut [f32],
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is verified at runtime; `padded_d_in` is a multiple of 32 and
            // `x_q.len() == padded_d_in`.
            unsafe {
                int8_ternary_rows_avx2(weights_i8, padded_d_in, x_q, j_start, out_chunk, scale);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64; `padded_d_in` is a multiple of 32.
        unsafe {
            int8_ternary_rows_neon(weights_i8, padded_d_in, x_q, j_start, out_chunk, scale);
        }
        return;
    }
    #[allow(unreachable_code)]
    int8_ternary_rows_scalar(weights_i8, padded_d_in, x_q, j_start, out_chunk, scale);
}

fn int8_ternary_rows_scalar(
    weights_i8: &[i8],
    padded_d_in: usize,
    x_q: &[i8],
    j_start: usize,
    out_chunk: &mut [f32],
    scale: f32,
) {
    for (local_j, dst) in out_chunk.iter_mut().enumerate() {
        let row = &weights_i8[(j_start + local_j) * padded_d_in..][..padded_d_in];
        let mut acc: i32 = 0;
        for (&xv, &wv) in x_q.iter().zip(row.iter()) {
            acc += (xv as i32) * (wv as i32);
        }
        *dst = (acc as f32) * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    let sum32 = _mm_add_epi32(sum64, shuf2);
    _mm_cvtsi128_si32(sum32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn int8_ternary_rows_avx2(
    weights_i8: &[i8],
    padded_d_in: usize,
    x_q: &[i8],
    j_start: usize,
    out_chunk: &mut [f32],
    scale: f32,
) {
    use std::arch::x86_64::*;

    // Flush `acc16` into `acc32` every 64 vector steps (64 * 254 = 16256 <= 32767).
    const FLUSH_STEP_BYTES: usize = 64 * 32;

    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let x_ptr = x_q.as_ptr();
    let w_base = weights_i8.as_ptr();
    let total_rows = out_chunk.len();
    let mut local_j = 0usize;

    // 4-row unrolled kernel reusing `vx` in registers across 4 output rows.
    while local_j + 4 <= total_rows {
        let j0 = j_start + local_j;
        let (r0, r1, r2, r3) = unsafe {
            (
                w_base.add(j0 * padded_d_in),
                w_base.add((j0 + 1) * padded_d_in),
                w_base.add((j0 + 2) * padded_d_in),
                w_base.add((j0 + 3) * padded_d_in),
            )
        };

        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc32_2 = _mm256_setzero_si256();
        let mut acc32_3 = _mm256_setzero_si256();

        let mut block = 0usize;
        while block < padded_d_in {
            let block_end = (block + FLUSH_STEP_BYTES).min(padded_d_in);
            let mut acc16_0 = _mm256_setzero_si256();
            let mut acc16_1 = _mm256_setzero_si256();
            let mut acc16_2 = _mm256_setzero_si256();
            let mut acc16_3 = _mm256_setzero_si256();

            let mut k = block;
            while k < block_end {
                unsafe {
                    let vx = _mm256_loadu_si256(x_ptr.add(k) as *const __m256i);

                    let w0 = _mm256_loadu_si256(r0.add(k) as *const __m256i);
                    let s0 = _mm256_sign_epi8(vx, w0);
                    acc16_0 = _mm256_add_epi16(acc16_0, _mm256_maddubs_epi16(ones_u8, s0));

                    let w1 = _mm256_loadu_si256(r1.add(k) as *const __m256i);
                    let s1 = _mm256_sign_epi8(vx, w1);
                    acc16_1 = _mm256_add_epi16(acc16_1, _mm256_maddubs_epi16(ones_u8, s1));

                    let w2 = _mm256_loadu_si256(r2.add(k) as *const __m256i);
                    let s2 = _mm256_sign_epi8(vx, w2);
                    acc16_2 = _mm256_add_epi16(acc16_2, _mm256_maddubs_epi16(ones_u8, s2));

                    let w3 = _mm256_loadu_si256(r3.add(k) as *const __m256i);
                    let s3 = _mm256_sign_epi8(vx, w3);
                    acc16_3 = _mm256_add_epi16(acc16_3, _mm256_maddubs_epi16(ones_u8, s3));
                }
                k += 32;
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_madd_epi16(acc16_0, ones_i16));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_madd_epi16(acc16_1, ones_i16));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_madd_epi16(acc16_2, ones_i16));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_madd_epi16(acc16_3, ones_i16));
            block = block_end;
        }

        unsafe {
            out_chunk[local_j] = (hsum_epi32_avx2(acc32_0) as f32) * scale;
            out_chunk[local_j + 1] = (hsum_epi32_avx2(acc32_1) as f32) * scale;
            out_chunk[local_j + 2] = (hsum_epi32_avx2(acc32_2) as f32) * scale;
            out_chunk[local_j + 3] = (hsum_epi32_avx2(acc32_3) as f32) * scale;
        }
        local_j += 4;
    }

    // Remainder rows.
    while local_j < total_rows {
        let r0 = unsafe { w_base.add((j_start + local_j) * padded_d_in) };
        let mut acc32 = _mm256_setzero_si256();
        let mut block = 0usize;
        while block < padded_d_in {
            let block_end = (block + FLUSH_STEP_BYTES).min(padded_d_in);
            let mut acc16 = _mm256_setzero_si256();
            let mut k = block;
            while k < block_end {
                unsafe {
                    let vx = _mm256_loadu_si256(x_ptr.add(k) as *const __m256i);
                    let w0 = _mm256_loadu_si256(r0.add(k) as *const __m256i);
                    let s0 = _mm256_sign_epi8(vx, w0);
                    acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(ones_u8, s0));
                }
                k += 32;
            }
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(acc16, ones_i16));
            block = block_end;
        }
        out_chunk[local_j] = (unsafe { hsum_epi32_avx2(acc32) } as f32) * scale;
        local_j += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn int8_ternary_rows_neon(
    weights_i8: &[i8],
    padded_d_in: usize,
    x_q: &[i8],
    j_start: usize,
    out_chunk: &mut [f32],
    scale: f32,
) {
    use std::arch::aarch64::*;

    const FLUSH_STEP_BYTES: usize = 64 * 16;

    let zero = vdupq_n_s8(0);
    let x_ptr = x_q.as_ptr();
    let w_base = weights_i8.as_ptr();

    for (local_j, dst) in out_chunk.iter_mut().enumerate() {
        let row = unsafe { w_base.add((j_start + local_j) * padded_d_in) };
        let mut acc32 = vdupq_n_s32(0);
        let mut block = 0usize;
        while block < padded_d_in {
            let block_end = (block + FLUSH_STEP_BYTES).min(padded_d_in);
            let mut acc16 = vdupq_n_s16(0);
            let mut k = block;
            while k < block_end {
                unsafe {
                    let vx = vld1q_s8(x_ptr.add(k));
                    let vw = vld1q_s8(row.add(k));
                    let pos_mask = vreinterpretq_s8_u8(vcgtq_s8(vw, zero));
                    let neg_mask = vreinterpretq_s8_u8(vcltq_s8(vw, zero));
                    let signed = vsubq_s8(vandq_s8(vx, pos_mask), vandq_s8(vx, neg_mask));
                    acc16 = vpadalq_s8(acc16, signed);
                }
                k += 16;
            }
            acc32 = vpadalq_s16(acc32, acc16);
            block = block_end;
        }
        *dst = (vaddvq_s32(acc32) as f32) * scale;
    }
}

// ============================================================================
// 5. Fast `lm_head` FP32 & Per-Row INT8 SIMD Kernels
// ============================================================================

/// Fast SIMD FP32 dense matrix-vector projection (`[vocab_size, padded_d]`, padded to 8 floats).
///
/// Suitable for `lm_head` as well as any dense FP32 `CpuLinear` layer.
#[derive(Clone, Debug)]
pub struct FastLmHeadF32 {
    vocab_size: usize,
    d_model: usize,
    padded_d: usize,
    weights: Vec<f32>,
}

impl FastLmHeadF32 {
    /// Builds from row-major `[vocab_size, d_model]` weights.
    pub fn from_row_major(weight_vocab_by_d: &[f32], vocab_size: usize, d_model: usize) -> Self {
        assert_eq!(
            weight_vocab_by_d.len(),
            vocab_size * d_model,
            "weight len {} != vocab_size * d_model ({})",
            weight_vocab_by_d.len(),
            vocab_size * d_model
        );
        let padded_d = d_model.next_multiple_of(8);
        let mut weights = vec![0.0_f32; vocab_size * padded_d];
        for v in 0..vocab_size {
            weights[v * padded_d..v * padded_d + d_model]
                .copy_from_slice(&weight_vocab_by_d[v * d_model..(v + 1) * d_model]);
        }
        Self {
            vocab_size,
            d_model,
            padded_d,
            weights,
        }
    }

    /// Builds from column-major `[d_model, vocab_size]` linear weights by transposing at load time.
    pub fn from_col_major_linear(
        weight_d_by_vocab: &[f32],
        d_model: usize,
        vocab_size: usize,
    ) -> Self {
        assert_eq!(
            weight_d_by_vocab.len(),
            d_model * vocab_size,
            "weight len {} != d_model * vocab_size ({})",
            weight_d_by_vocab.len(),
            d_model * vocab_size
        );
        let padded_d = d_model.next_multiple_of(8);
        let mut weights = vec![0.0_f32; vocab_size * padded_d];
        for i in 0..d_model {
            let src_row = &weight_d_by_vocab[i * vocab_size..(i + 1) * vocab_size];
            for (v, &val) in src_row.iter().enumerate() {
                weights[v * padded_d + i] = val;
            }
        }
        Self {
            vocab_size,
            d_model,
            padded_d,
            weights,
        }
    }

    /// Output dimension (`vocab_size`).
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Input dimension (`d_model`).
    #[inline]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Padded FP32 weight storage size in bytes.
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weights.len() * std::mem::size_of::<f32>()
    }

    /// Computes `out = W @ x` into `out[0..vocab_size]` using AVX2/FMA, NEON, or scalar fallback.
    pub fn forward_into(&self, x: &[f32], out: &mut [f32], pool: Option<&CpuThreadPool>) {
        assert_eq!(
            x.len(),
            self.d_model,
            "x len {} != d_model {}",
            x.len(),
            self.d_model
        );
        assert_eq!(
            out.len(),
            self.vocab_size,
            "out len {} != vocab_size {}",
            out.len(),
            self.vocab_size
        );

        if self.vocab_size == 0 {
            return;
        }
        if self.d_model == 0 {
            out.fill(0.0);
            return;
        }

        let mut x_pad_buf;
        let x_padded: &[f32] = if self.padded_d == self.d_model {
            x
        } else {
            x_pad_buf = SmallF32Buf::zeroed(self.padded_d);
            x_pad_buf.as_mut_slice()[..self.d_model].copy_from_slice(x);
            x_pad_buf.as_slice()
        };

        let weights = self.weights.as_slice();
        let stride = self.padded_d;

        let use_pool = pool.filter(|p| {
            p.num_threads() > 1
                && self.vocab_size >= 64
                && self.vocab_size.saturating_mul(self.d_model) >= DENSE_PARALLEL_WORK_THRESHOLD
        });

        if let Some(pool) = use_pool {
            pool.parallel_for_output_chunks(out, 64, |v_start, out_chunk| {
                lm_head_f32_rows(weights, stride, x_padded, v_start, out_chunk);
            });
        } else {
            lm_head_f32_rows(weights, stride, x_padded, 0, out);
        }
    }

    /// Allocates and returns `W @ x` (`[vocab_size]`).
    pub fn forward(&self, x: &[f32], pool: Option<&CpuThreadPool>) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.vocab_size];
        self.forward_into(x, &mut out, pool);
        out
    }
}

#[inline]
fn lm_head_f32_rows(
    weights: &[f32],
    padded_d: usize,
    x_padded: &[f32],
    v_start: usize,
    out_chunk: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            if std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 and FMA verified at runtime; `padded_d` is a multiple of 8.
                unsafe {
                    lm_head_f32_rows_avx2_fma(weights, padded_d, x_padded, v_start, out_chunk);
                }
            } else {
                // SAFETY: AVX2 verified at runtime; `padded_d` is a multiple of 8.
                unsafe {
                    lm_head_f32_rows_avx2(weights, padded_d, x_padded, v_start, out_chunk);
                }
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64; `padded_d` is a multiple of 8.
        unsafe {
            lm_head_f32_rows_neon(weights, padded_d, x_padded, v_start, out_chunk);
        }
        return;
    }
    #[allow(unreachable_code)]
    lm_head_f32_rows_scalar(weights, padded_d, x_padded, v_start, out_chunk);
}

fn lm_head_f32_rows_scalar(
    weights: &[f32],
    padded_d: usize,
    x_padded: &[f32],
    v_start: usize,
    out_chunk: &mut [f32],
) {
    for (local_v, dst) in out_chunk.iter_mut().enumerate() {
        let row = &weights[(v_start + local_v) * padded_d..][..padded_d];
        let mut sum0 = 0.0_f32;
        let mut sum1 = 0.0_f32;
        let mut sum2 = 0.0_f32;
        let mut sum3 = 0.0_f32;
        let mut k = 0usize;
        while k + 4 <= padded_d {
            sum0 += row[k] * x_padded[k];
            sum1 += row[k + 1] * x_padded[k + 1];
            sum2 += row[k + 2] * x_padded[k + 2];
            sum3 += row[k + 3] * x_padded[k + 3];
            k += 4;
        }
        let mut sum = (sum0 + sum1) + (sum2 + sum3);
        while k < padded_d {
            sum += row[k] * x_padded[k];
            k += 1;
        }
        *dst = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let total = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lm_head_f32_rows_avx2_fma(
    weights: &[f32],
    padded_d: usize,
    x_padded: &[f32],
    v_start: usize,
    out_chunk: &mut [f32],
) {
    use std::arch::x86_64::*;

    let x_ptr = x_padded.as_ptr();
    let w_base = weights.as_ptr();
    let total = out_chunk.len();
    let mut local_v = 0usize;

    while local_v + 4 <= total {
        let v0 = v_start + local_v;
        let (r0, r1, r2, r3) = unsafe {
            (
                w_base.add(v0 * padded_d),
                w_base.add((v0 + 1) * padded_d),
                w_base.add((v0 + 2) * padded_d),
                w_base.add((v0 + 3) * padded_d),
            )
        };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = _mm256_loadu_ps(x_ptr.add(k));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k)), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(k)), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(k)), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(k)), vx, a3);
            }
            k += 8;
        }
        unsafe {
            out_chunk[local_v] = hsum_ps_avx2(a0);
            out_chunk[local_v + 1] = hsum_ps_avx2(a1);
            out_chunk[local_v + 2] = hsum_ps_avx2(a2);
            out_chunk[local_v + 3] = hsum_ps_avx2(a3);
        }
        local_v += 4;
    }

    while local_v < total {
        let r0 = unsafe { w_base.add((v_start + local_v) * padded_d) };
        let mut a0 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = _mm256_loadu_ps(x_ptr.add(k));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k)), vx, a0);
            }
            k += 8;
        }
        out_chunk[local_v] = unsafe { hsum_ps_avx2(a0) };
        local_v += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lm_head_f32_rows_avx2(
    weights: &[f32],
    padded_d: usize,
    x_padded: &[f32],
    v_start: usize,
    out_chunk: &mut [f32],
) {
    use std::arch::x86_64::*;

    let x_ptr = x_padded.as_ptr();
    let w_base = weights.as_ptr();
    let total = out_chunk.len();
    let mut local_v = 0usize;

    while local_v + 4 <= total {
        let v0 = v_start + local_v;
        let (r0, r1, r2, r3) = unsafe {
            (
                w_base.add(v0 * padded_d),
                w_base.add((v0 + 1) * padded_d),
                w_base.add((v0 + 2) * padded_d),
                w_base.add((v0 + 3) * padded_d),
            )
        };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = _mm256_loadu_ps(x_ptr.add(k));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(r0.add(k)), vx));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(r1.add(k)), vx));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_loadu_ps(r2.add(k)), vx));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_loadu_ps(r3.add(k)), vx));
            }
            k += 8;
        }
        unsafe {
            out_chunk[local_v] = hsum_ps_avx2(a0);
            out_chunk[local_v + 1] = hsum_ps_avx2(a1);
            out_chunk[local_v + 2] = hsum_ps_avx2(a2);
            out_chunk[local_v + 3] = hsum_ps_avx2(a3);
        }
        local_v += 4;
    }

    while local_v < total {
        let r0 = unsafe { w_base.add((v_start + local_v) * padded_d) };
        let mut a0 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = _mm256_loadu_ps(x_ptr.add(k));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(r0.add(k)), vx));
            }
            k += 8;
        }
        out_chunk[local_v] = unsafe { hsum_ps_avx2(a0) };
        local_v += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn lm_head_f32_rows_neon(
    weights: &[f32],
    padded_d: usize,
    x_padded: &[f32],
    v_start: usize,
    out_chunk: &mut [f32],
) {
    use std::arch::aarch64::*;

    let x_ptr = x_padded.as_ptr();
    let w_base = weights.as_ptr();
    let total = out_chunk.len();
    let mut local_v = 0usize;

    while local_v + 4 <= total {
        let v0 = v_start + local_v;
        let (r0, r1, r2, r3) = unsafe {
            (
                w_base.add(v0 * padded_d),
                w_base.add((v0 + 1) * padded_d),
                w_base.add((v0 + 2) * padded_d),
                w_base.add((v0 + 3) * padded_d),
            )
        };
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = vld1q_f32(x_ptr.add(k));
                a0 = vfmaq_f32(a0, vld1q_f32(r0.add(k)), vx);
                a1 = vfmaq_f32(a1, vld1q_f32(r1.add(k)), vx);
                a2 = vfmaq_f32(a2, vld1q_f32(r2.add(k)), vx);
                a3 = vfmaq_f32(a3, vld1q_f32(r3.add(k)), vx);
            }
            k += 4;
        }
        out_chunk[local_v] = vaddvq_f32(a0);
        out_chunk[local_v + 1] = vaddvq_f32(a1);
        out_chunk[local_v + 2] = vaddvq_f32(a2);
        out_chunk[local_v + 3] = vaddvq_f32(a3);
        local_v += 4;
    }

    while local_v < total {
        let r0 = unsafe { w_base.add((v_start + local_v) * padded_d) };
        let mut a0 = vdupq_n_f32(0.0);
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = vld1q_f32(x_ptr.add(k));
                a0 = vfmaq_f32(a0, vld1q_f32(r0.add(k)), vx);
            }
            k += 4;
        }
        out_chunk[local_v] = vaddvq_f32(a0);
        local_v += 1;
    }
}

/// Load-time per-row symmetric INT8 (`[-127, 127]`) quantized `lm_head` with SIMD dot products.
///
/// Reduces weight memory bandwidth by ~4x vs FP32 while keeping cosine similarity > 0.999 and
/// avoiding `i8::MIN` / `i16` saturation by restricting both weights and activations to `[-127, 127]`.
#[derive(Clone, Debug)]
pub struct FastLmHeadInt8 {
    vocab_size: usize,
    d_model: usize,
    padded_d: usize,
    weights_i8: Vec<i8>,
    row_scales: Vec<f32>,
}

impl FastLmHeadInt8 {
    /// Quantizes row-major `[vocab_size, d_model]` FP32 weights symmetrically per row into `i8`.
    pub fn from_row_major(weight_vocab_by_d: &[f32], vocab_size: usize, d_model: usize) -> Self {
        assert_eq!(
            weight_vocab_by_d.len(),
            vocab_size * d_model,
            "weight len {} != vocab_size * d_model ({})",
            weight_vocab_by_d.len(),
            vocab_size * d_model
        );
        let padded_d = d_model.next_multiple_of(32);
        let mut weights_i8 = vec![0i8; vocab_size * padded_d];
        let mut row_scales = vec![0.0_f32; vocab_size];

        for v in 0..vocab_size {
            let src = &weight_vocab_by_d[v * d_model..(v + 1) * d_model];
            let max_abs = src.iter().fold(0.0_f32, |m, &val| m.max(val.abs()));
            if max_abs > 0.0_f32 {
                row_scales[v] = max_abs / 127.0_f32;
                let inv_scale = 127.0_f32 / max_abs;
                let dst = &mut weights_i8[v * padded_d..v * padded_d + d_model];
                for (d, &val) in dst.iter_mut().zip(src.iter()) {
                    *d = (val * inv_scale)
                        .round_ties_even()
                        .clamp(-127.0_f32, 127.0_f32) as i8;
                }
            }
        }

        Self {
            vocab_size,
            d_model,
            padded_d,
            weights_i8,
            row_scales,
        }
    }

    /// Transposes and quantizes column-major `[d_model, vocab_size]` weights symmetrically per row.
    pub fn from_col_major_linear(
        weight_d_by_vocab: &[f32],
        d_model: usize,
        vocab_size: usize,
    ) -> Self {
        assert_eq!(
            weight_d_by_vocab.len(),
            d_model * vocab_size,
            "weight len {} != d_model * vocab_size ({})",
            weight_d_by_vocab.len(),
            d_model * vocab_size
        );
        let padded_d = d_model.next_multiple_of(32);
        let mut weights_i8 = vec![0i8; vocab_size * padded_d];
        let mut row_max = vec![0.0_f32; vocab_size];

        for i in 0..d_model {
            let src_row = &weight_d_by_vocab[i * vocab_size..(i + 1) * vocab_size];
            for (v, &val) in src_row.iter().enumerate() {
                let a = val.abs();
                if a > row_max[v] {
                    row_max[v] = a;
                }
            }
        }

        let mut row_scales = vec![0.0_f32; vocab_size];
        let mut inv_scales = vec![0.0_f32; vocab_size];
        for v in 0..vocab_size {
            if row_max[v] > 0.0_f32 {
                row_scales[v] = row_max[v] / 127.0_f32;
                inv_scales[v] = 127.0_f32 / row_max[v];
            }
        }

        for i in 0..d_model {
            let src_row = &weight_d_by_vocab[i * vocab_size..(i + 1) * vocab_size];
            for (v, &val) in src_row.iter().enumerate() {
                let inv = inv_scales[v];
                if inv > 0.0_f32 {
                    weights_i8[v * padded_d + i] =
                        (val * inv).round_ties_even().clamp(-127.0_f32, 127.0_f32) as i8;
                }
            }
        }

        Self {
            vocab_size,
            d_model,
            padded_d,
            weights_i8,
            row_scales,
        }
    }

    /// Output dimension (`vocab_size`).
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Input dimension (`d_model`).
    #[inline]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Quantized `i8` weight plus per-row `f32` scale storage size in bytes.
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weights_i8.len() + self.row_scales.len() * std::mem::size_of::<f32>()
    }

    /// Quantizes `x` symmetrically to `i8` (`[-127, 127]`) and computes per-row scaled `i8 * i8`
    /// dot products into `out[0..vocab_size]`.
    pub fn forward_into(&self, x: &[f32], out: &mut [f32], pool: Option<&CpuThreadPool>) {
        assert_eq!(
            x.len(),
            self.d_model,
            "x len {} != d_model {}",
            x.len(),
            self.d_model
        );
        assert_eq!(
            out.len(),
            self.vocab_size,
            "out len {} != vocab_size {}",
            out.len(),
            self.vocab_size
        );

        if self.vocab_size == 0 {
            return;
        }
        if self.d_model == 0 {
            out.fill(0.0);
            return;
        }

        let x_max = x.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        if x_max == 0.0_f32 {
            out.fill(0.0);
            return;
        }

        let x_scale = x_max / 127.0_f32;
        let inv_x = 127.0_f32 / x_max;
        let mut x_q_buf = SmallI8Buf::zeroed(self.padded_d);
        let x_q_mut = x_q_buf.as_mut_slice();
        for (dst, &v) in x_q_mut[..self.d_model].iter_mut().zip(x.iter()) {
            *dst = (v * inv_x).round_ties_even().clamp(-127.0_f32, 127.0_f32) as i8;
        }
        let x_q = x_q_buf.as_slice();

        let weights = self.weights_i8.as_slice();
        let row_scales = self.row_scales.as_slice();
        let stride = self.padded_d;

        let use_pool = pool.filter(|p| {
            p.num_threads() > 1
                && self.vocab_size >= 64
                && self.vocab_size.saturating_mul(self.d_model) >= DENSE_PARALLEL_WORK_THRESHOLD
        });

        if let Some(pool) = use_pool {
            pool.parallel_for_output_chunks(out, 64, |v_start, out_chunk| {
                lm_head_int8_rows(weights, row_scales, stride, x_q, x_scale, v_start, out_chunk);
            });
        } else {
            lm_head_int8_rows(weights, row_scales, stride, x_q, x_scale, 0, out);
        }
    }

    /// Allocates and returns the INT8-quantized projection `[vocab_size]`.
    pub fn forward(&self, x: &[f32], pool: Option<&CpuThreadPool>) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.vocab_size];
        self.forward_into(x, &mut out, pool);
        out
    }
}

#[inline]
fn lm_head_int8_rows(
    weights_i8: &[i8],
    row_scales: &[f32],
    padded_d: usize,
    x_q: &[i8],
    x_scale: f32,
    v_start: usize,
    out_chunk: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified at runtime; `padded_d` is a multiple of 32; both `x_q` and
            // `weights_i8` are strictly in `[-127, 127]` so `_mm256_maddubs_epi16` cannot saturate.
            unsafe {
                lm_head_int8_rows_avx2(
                    weights_i8, row_scales, padded_d, x_q, x_scale, v_start, out_chunk,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64; `padded_d` is a multiple of 32.
        unsafe {
            lm_head_int8_rows_neon(
                weights_i8, row_scales, padded_d, x_q, x_scale, v_start, out_chunk,
            );
        }
        return;
    }
    #[allow(unreachable_code)]
    lm_head_int8_rows_scalar(
        weights_i8, row_scales, padded_d, x_q, x_scale, v_start, out_chunk,
    );
}

fn lm_head_int8_rows_scalar(
    weights_i8: &[i8],
    row_scales: &[f32],
    padded_d: usize,
    x_q: &[i8],
    x_scale: f32,
    v_start: usize,
    out_chunk: &mut [f32],
) {
    for (local_v, dst) in out_chunk.iter_mut().enumerate() {
        let v = v_start + local_v;
        let row = &weights_i8[v * padded_d..][..padded_d];
        let mut acc: i32 = 0;
        for (&xv, &wv) in x_q.iter().zip(row.iter()) {
            acc += (xv as i32) * (wv as i32);
        }
        *dst = (acc as f32) * (row_scales[v] * x_scale);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lm_head_int8_rows_avx2(
    weights_i8: &[i8],
    row_scales: &[f32],
    padded_d: usize,
    x_q: &[i8],
    x_scale: f32,
    v_start: usize,
    out_chunk: &mut [f32],
) {
    use std::arch::x86_64::*;

    let ones_i16 = _mm256_set1_epi16(1);
    let x_ptr = x_q.as_ptr();
    let w_base = weights_i8.as_ptr();
    let total = out_chunk.len();
    let mut local_v = 0usize;

    // 4-row unrolled kernel reusing `vx` and `ax = |vx|` across 4 rows.
    // Because both `x_q` and `w_q` are strictly in `[-127, 127]`, `|x_q[2k]*w_q[2k] +
    // x_q[2k+1]*w_q[2k+1]| <= 2 * 127 * 127 = 32258 <= 32767`, so `_mm256_maddubs_epi16`
    // is exact with zero saturation.
    while local_v + 4 <= total {
        let v0 = v_start + local_v;
        let (r0, r1, r2, r3) = unsafe {
            (
                w_base.add(v0 * padded_d),
                w_base.add((v0 + 1) * padded_d),
                w_base.add((v0 + 2) * padded_d),
                w_base.add((v0 + 3) * padded_d),
            )
        };
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        let mut k = 0usize;

        while k < padded_d {
            unsafe {
                let vx = _mm256_loadu_si256(x_ptr.add(k) as *const __m256i);
                let ax = _mm256_abs_epi8(vx);

                let w0 = _mm256_loadu_si256(r0.add(k) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w0, vx));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p0, ones_i16));

                let w1 = _mm256_loadu_si256(r1.add(k) as *const __m256i);
                let p1 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w1, vx));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p1, ones_i16));

                let w2 = _mm256_loadu_si256(r2.add(k) as *const __m256i);
                let p2 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w2, vx));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(p2, ones_i16));

                let w3 = _mm256_loadu_si256(r3.add(k) as *const __m256i);
                let p3 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w3, vx));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(p3, ones_i16));
            }
            k += 32;
        }

        unsafe {
            out_chunk[local_v] = (hsum_epi32_avx2(a0) as f32) * (row_scales[v0] * x_scale);
            out_chunk[local_v + 1] =
                (hsum_epi32_avx2(a1) as f32) * (row_scales[v0 + 1] * x_scale);
            out_chunk[local_v + 2] =
                (hsum_epi32_avx2(a2) as f32) * (row_scales[v0 + 2] * x_scale);
            out_chunk[local_v + 3] =
                (hsum_epi32_avx2(a3) as f32) * (row_scales[v0 + 3] * x_scale);
        }
        local_v += 4;
    }

    while local_v < total {
        let v = v_start + local_v;
        let r0 = unsafe { w_base.add(v * padded_d) };
        let mut a0 = _mm256_setzero_si256();
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = _mm256_loadu_si256(x_ptr.add(k) as *const __m256i);
                let ax = _mm256_abs_epi8(vx);
                let w0 = _mm256_loadu_si256(r0.add(k) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w0, vx));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p0, ones_i16));
            }
            k += 32;
        }
        out_chunk[local_v] = (unsafe { hsum_epi32_avx2(a0) } as f32) * (row_scales[v] * x_scale);
        local_v += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn lm_head_int8_rows_neon(
    weights_i8: &[i8],
    row_scales: &[f32],
    padded_d: usize,
    x_q: &[i8],
    x_scale: f32,
    v_start: usize,
    out_chunk: &mut [f32],
) {
    use std::arch::aarch64::*;

    let x_ptr = x_q.as_ptr();
    let w_base = weights_i8.as_ptr();

    for (local_v, dst) in out_chunk.iter_mut().enumerate() {
        let v = v_start + local_v;
        let row = unsafe { w_base.add(v * padded_d) };
        let mut acc32 = vdupq_n_s32(0);
        let mut k = 0usize;
        while k < padded_d {
            unsafe {
                let vx = vld1q_s8(x_ptr.add(k));
                let vw = vld1q_s8(row.add(k));
                let p_lo = vmull_s8(vget_low_s8(vx), vget_low_s8(vw));
                let p_hi = vmull_high_s8(vx, vw);
                acc32 = vpadalq_s16(acc32, p_lo);
                acc32 = vpadalq_s16(acc32, p_hi);
            }
            k += 16;
        }
        *dst = (vaddvq_s32(acc32) as f32) * (row_scales[v] * x_scale);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitplane_gemv::{
        bitplane_gemv_cpu, bitplane_gemv_isn_cpu, bitplane_int8_gemv_cpu, pack_isn_spikes_cpu,
        pack_spikes_cpu, pack_ternary_weights_cpu, quantize_int8_absmax_cpu,
    };

    #[inline]
    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_ternary_weights(d_in: usize, d_out: usize, seed: u64) -> (Vec<i8>, Vec<u32>, Vec<u32>, usize) {
        let mut rng = seed;
        let weights_q: Vec<i8> = (0..(d_in * d_out))
            .map(|_| match next_u64(&mut rng) % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let (pos, neg, wpc) = pack_ternary_weights_cpu(&weights_q, d_in, d_out);
        (weights_q, pos, neg, wpc)
    }

    fn gen_binary_spikes(d_in: usize, rate: f64, seed: u64) -> Vec<f32> {
        let mut rng = seed;
        let threshold = (rate * 10_000.0).round() as u64;
        (0..d_in)
            .map(|_| if (next_u64(&mut rng) % 10_000) < threshold { 1.0 } else { 0.0 })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn reference_bipolar_gemv(
        spikes: &[f32],
        max_spike_level: u32,
        weights_q: &[i8],
        d_out: usize,
        gamma: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; d_out];
        for (j, out_j) in out.iter_mut().enumerate() {
            let mut acc: i64 = 0;
            for (i, &s) in spikes.iter().enumerate() {
                let lvl: i64 = if max_spike_level <= 1 {
                    if s > 0.5 {
                        1
                    } else if s < -0.5 {
                        -1
                    } else {
                        0
                    }
                } else if s > 0.0 {
                    (s.round() as u32).min(max_spike_level) as i64
                } else if s < 0.0 {
                    -(((-s).round() as u32).min(max_spike_level) as i64)
                } else {
                    0
                };
                acc += lvl * (weights_q[i * d_out + j] as i64);
            }
            *out_j = (acc as f32) * gamma;
        }
        out
    }

    #[test]
    fn isa_and_default_threads_are_valid() {
        let isa = active_simd_isa();
        assert!(
            matches!(isa, "avx2" | "neon" | "scalar"),
            "unexpected ISA string: {isa}"
        );
        let threads = default_cpu_threads();
        assert!(
            (1..=8).contains(&threads),
            "default threads out of 1..=8: {threads}"
        );
        println!("cpu_fast host SIMD ISA={isa}, default_cpu_threads={threads}");
    }

    #[test]
    fn fast_col_major_bitlinear_binary_parity_across_rates_dims_and_threads() {
        let dims = [(32, 32), (256, 512), (768, 768), (2688, 768), (47, 73)];
        let rates = [0.05, 0.08, 0.15, 1.00];
        let thread_counts = [1usize, 2, 4];
        let pools: Vec<CpuThreadPool> = thread_counts.iter().map(|&t| CpuThreadPool::new(t)).collect();
        let gamma = 0.1875_f32;

        for (dim_idx, &(d_in, d_out)) in dims.iter().enumerate() {
            let (_, pos, neg, wpc) =
                gen_ternary_weights(d_in, d_out, 0x1111_0000 + dim_idx as u64);
            let fast = FastColMajorBitLinear::from_packed_parts(d_in, d_out, wpc, gamma, &pos, &neg);
            assert_eq!(fast.d_in(), d_in);
            assert_eq!(fast.d_out(), d_out);
            assert_eq!(fast.gamma(), gamma);
            assert_eq!(fast.weight_bytes(), d_in * d_out.next_multiple_of(32));

            for (r_idx, &rate) in rates.iter().enumerate() {
                let spikes =
                    gen_binary_spikes(d_in, rate, 0x2222_0000 + (dim_idx * 16 + r_idx) as u64);
                let spike_words = pack_spikes_cpu(&spikes);
                let expected = bitplane_gemv_cpu(&spike_words, &pos, &neg, d_out, wpc, gamma);

                // Scalar reference of internal path vs SIMD path parity.
                let mut scalar_out = vec![0.0_f32; d_out];
                let active_pos: Vec<u32> = spikes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &s)| (s > 0.5).then_some(i as u32))
                    .collect();
                accumulate_binary_chunk_scalar(
                    &fast.weights_i8,
                    fast.padded_d_out,
                    0,
                    &mut scalar_out,
                    &active_pos,
                    &[],
                    gamma,
                );
                assert!(
                    max_abs_diff(&scalar_out, &expected) < 1e-5,
                    "scalar mismatch dim=({d_in},{d_out}) rate={rate}"
                );

                // Single-threaded None pool
                let mut out_none = vec![0.0_f32; d_out];
                fast.forward_spike_words_into(&spike_words, &mut out_none, None);
                assert!(
                    max_abs_diff(&out_none, &expected) < 1e-5,
                    "words None mismatch dim=({d_in},{d_out}) rate={rate}"
                );
                let out_spikes_none = fast.forward_spikes(&spikes, 1, false, None);
                assert!(
                    max_abs_diff(&out_spikes_none, &expected) < 1e-5,
                    "spikes None mismatch dim=({d_in},{d_out}) rate={rate}"
                );

                for pool in &pools {
                    let mut out_words = vec![0.0_f32; d_out];
                    fast.forward_spike_words_into(&spike_words, &mut out_words, Some(pool));
                    let diff_w = max_abs_diff(&out_words, &expected);
                    assert!(
                        diff_w < 1e-5,
                        "words pool({}) mismatch dim=({d_in},{d_out}) rate={rate}: {diff_w}",
                        pool.num_threads()
                    );

                    let out_spikes = fast.forward_spikes(&spikes, 1, false, Some(pool));
                    let diff_s = max_abs_diff(&out_spikes, &expected);
                    assert!(
                        diff_s < 1e-5,
                        "spikes pool({}) mismatch dim=({d_in},{d_out}) rate={rate}: {diff_s}",
                        pool.num_threads()
                    );
                }
            }
        }
    }

    #[test]
    fn fast_col_major_bitlinear_isn_and_bipolar_parity() {
        let dims = [(32, 32), (256, 512), (768, 768), (2688, 768)];
        let pool4 = CpuThreadPool::new(4);
        let gamma = 0.23_f32;

        for (dim_idx, &(d_in, d_out)) in dims.iter().enumerate() {
            let (weights_q, pos, neg, wpc) =
                gen_ternary_weights(d_in, d_out, 0x3333_0000 + dim_idx as u64);
            let fast = FastColMajorBitLinear::from_packed_parts(d_in, d_out, wpc, gamma, &pos, &neg);

            // Unipolar ISN (D = 4, ~12% active) vs bitplane_gemv_isn_cpu
            let mut rng = 0x4444_0000 + dim_idx as u64;
            let isn_spikes: Vec<f32> = (0..d_in)
                .map(|_| {
                    let r = next_u64(&mut rng) % 100;
                    if r < 12 {
                        ((r % 4) + 1) as f32
                    } else {
                        0.0
                    }
                })
                .collect();
            let planes = pack_isn_spikes_cpu(&isn_spikes, 4);
            let expected_isn = bitplane_gemv_isn_cpu(&planes, &pos, &neg, d_out, wpc, gamma);
            let got_isn_1 = fast.forward_spikes(&isn_spikes, 4, false, None);
            let got_isn_4 = fast.forward_spikes(&isn_spikes, 4, false, Some(&pool4));
            assert!(max_abs_diff(&got_isn_1, &expected_isn) < 1e-5);
            assert!(max_abs_diff(&got_isn_4, &expected_isn) < 1e-5);

            // Bipolar binary (D = 1, ~10% active)
            let bipolar_bin: Vec<f32> = (0..d_in)
                .map(|_| {
                    let r = next_u64(&mut rng) % 100;
                    if r < 5 {
                        1.0
                    } else if r < 10 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let expected_bp1 = reference_bipolar_gemv(&bipolar_bin, 1, &weights_q, d_out, gamma);
            let got_bp1_a = fast.forward_spikes(&bipolar_bin, 1, true, Some(&pool4));
            let got_bp1_b = fast.forward_spikes(&bipolar_bin, 1, false, Some(&pool4));
            assert!(max_abs_diff(&got_bp1_a, &expected_bp1) < 1e-5);
            assert!(max_abs_diff(&got_bp1_b, &expected_bp1) < 1e-5);

            // Bipolar ISN (D = 7, ~15% active)
            let bipolar_isn: Vec<f32> = (0..d_in)
                .map(|_| {
                    let r = next_u64(&mut rng) % 100;
                    if r < 8 {
                        ((r % 7) + 1) as f32
                    } else if r < 15 {
                        -(((r % 7) + 1) as f32)
                    } else {
                        0.0
                    }
                })
                .collect();
            let expected_bp7 = reference_bipolar_gemv(&bipolar_isn, 7, &weights_q, d_out, gamma);
            let got_bp7 = fast.forward_spikes(&bipolar_isn, 7, true, Some(&pool4));
            assert!(max_abs_diff(&got_bp7, &expected_bp7) < 1e-5);
        }
    }

    #[test]
    fn fast_int8_bitlinear_parity_across_dims_and_threads() {
        let dims = [
            (32, 32),
            (48, 48),
            (96, 67),
            (256, 512),
            (768, 768),
            (2688, 768),
        ];
        let pools = [
            CpuThreadPool::new(1),
            CpuThreadPool::new(2),
            CpuThreadPool::new(4),
        ];
        let gamma = 0.3125_f32;

        for (dim_idx, &(d_in, d_out)) in dims.iter().enumerate() {
            let (_, pos, neg, wpc) =
                gen_ternary_weights(d_in, d_out, 0x5555_0000 + dim_idx as u64);
            let fast = FastInt8BitLinear::from_packed_parts(d_in, d_out, wpc, gamma, &pos, &neg);
            assert_eq!(fast.d_in(), d_in);
            assert_eq!(fast.d_out(), d_out);
            assert_eq!(fast.gamma(), gamma);
            assert_eq!(fast.weight_bytes(), d_out * d_in.next_multiple_of(32));

            let mut rng = 0x6666_0000 + dim_idx as u64;
            let x: Vec<f32> = (0..d_in)
                .map(|_| {
                    let u = (next_u64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * 3.5
                })
                .collect();
            let (x_q_ref, act_scale) = quantize_int8_absmax_cpu(&x);
            let expected =
                bitplane_int8_gemv_cpu(&x_q_ref, act_scale, &pos, &neg, d_in, d_out, wpc, gamma);

            // Check scalar path parity directly.
            let x_q_i8: Vec<i8> = x_q_ref
                .iter()
                .map(|&v| v as i8)
                .chain(std::iter::repeat_n(0i8, fast.padded_d_in - d_in))
                .collect();
            let mut scalar_out = vec![0.0_f32; d_out];
            int8_ternary_rows_scalar(
                &fast.weights_i8,
                fast.padded_d_in,
                &x_q_i8,
                0,
                &mut scalar_out,
                act_scale * gamma,
            );
            assert!(
                max_abs_diff(&scalar_out, &expected) < 1e-5,
                "int8 scalar mismatch dim=({d_in},{d_out})"
            );

            let got_none = fast.forward(&x, None);
            assert!(
                max_abs_diff(&got_none, &expected) < 1e-5,
                "int8 None mismatch dim=({d_in},{d_out}): {}",
                max_abs_diff(&got_none, &expected)
            );

            for pool in &pools {
                let got = fast.forward(&x, Some(pool));
                let diff = max_abs_diff(&got, &expected);
                assert!(
                    diff < 1e-5,
                    "int8 pool({}) mismatch dim=({d_in},{d_out}): {diff}",
                    pool.num_threads()
                );
            }
        }
    }

    #[test]
    fn fast_lm_head_f32_and_int8_accuracy() {
        let vocab_size = 1029;
        let d_model = 269;
        let mut rng = 0x7777_8888_9999_AAAAu64;

        let mut weights_row = Vec::with_capacity(vocab_size * d_model);
        for _ in 0..(vocab_size * d_model) {
            let u = (next_u64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
            weights_row.push((u * 2.0 - 1.0) * 0.4);
        }

        // Build column-major transpose `[d_model, vocab_size]` to verify both constructors.
        let mut weights_col = vec![0.0_f32; d_model * vocab_size];
        for v in 0..vocab_size {
            for i in 0..d_model {
                weights_col[i * vocab_size + v] = weights_row[v * d_model + i];
            }
        }

        let mut x: Vec<f32> = (0..d_model)
            .map(|_| {
                let u = (next_u64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * 1.5
            })
            .collect();
        // Inject a clear realistic top-1 logit margin at token 517.
        for i in 0..d_model {
            weights_row[517 * d_model + i] = x[i] * 0.1;
            weights_col[i * vocab_size + 517] = x[i] * 0.1;
        }
        x[0] += 0.25;

        let expected: Vec<f32> = (0..vocab_size)
            .map(|v| {
                let row = &weights_row[v * d_model..(v + 1) * d_model];
                row.iter()
                    .zip(x.iter())
                    .map(|(&w, &xv)| (w as f64) * (xv as f64))
                    .sum::<f64>() as f32
            })
            .collect();

        let pool4 = CpuThreadPool::new(4);

        let f32_row = FastLmHeadF32::from_row_major(&weights_row, vocab_size, d_model);
        let f32_col = FastLmHeadF32::from_col_major_linear(&weights_col, d_model, vocab_size);
        assert_eq!(f32_row.vocab_size(), vocab_size);
        assert_eq!(f32_row.d_model(), d_model);
        assert_eq!(f32_row.weight_bytes(), f32_col.weight_bytes());

        let out_f32_1 = f32_row.forward(&x, None);
        let out_f32_4 = f32_col.forward(&x, Some(&pool4));
        let diff_f32_1 = max_abs_diff(&out_f32_1, &expected);
        let diff_f32_4 = max_abs_diff(&out_f32_4, &expected);
        assert!(
            diff_f32_1 < 1e-5,
            "FastLmHeadF32 single-thread max_abs_diff={diff_f32_1} >= 1e-5"
        );
        assert!(
            diff_f32_4 < 1e-5,
            "FastLmHeadF32 4-thread max_abs_diff={diff_f32_4} >= 1e-5"
        );

        let i8_row = FastLmHeadInt8::from_row_major(&weights_row, vocab_size, d_model);
        let i8_col = FastLmHeadInt8::from_col_major_linear(&weights_col, d_model, vocab_size);
        assert_eq!(i8_row.vocab_size(), vocab_size);
        assert_eq!(i8_row.d_model(), d_model);
        assert_eq!(i8_row.weight_bytes(), i8_col.weight_bytes());
        assert!(i8_row.weight_bytes() < f32_row.weight_bytes() / 3);

        let out_i8_1 = i8_row.forward(&x, None);
        let out_i8_4 = i8_col.forward(&x, Some(&pool4));
        assert!(
            max_abs_diff(&out_i8_1, &out_i8_4) < 1e-5,
            "row vs col INT8 constructors diverged"
        );

        // Cosine similarity > 0.999 and exact top-1 argmax agreement
        let dot: f64 = expected
            .iter()
            .zip(out_i8_4.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let norm_a: f64 = expected.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let norm_b: f64 = out_i8_4.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cosine = dot / (norm_a * norm_b);
        assert!(cosine > 0.999, "FastLmHeadInt8 cosine {cosine} <= 0.999");

        let argmax_ref = expected
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let argmax_i8 = out_i8_4
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(argmax_ref, argmax_i8, "FastLmHeadInt8 top-1 argmax mismatch");
        assert_eq!(argmax_i8, 517);
    }

    #[test]
    fn cpu_thread_pool_stress_edge_cases_and_clean_drop() {
        for &n in &[0usize, 1, 2, 4] {
            let pool = CpuThreadPool::new(n);
            assert_eq!(pool.num_threads(), n.max(1));

            // total == 0
            let calls = AtomicUsize::new(0);
            pool.parallel_for_chunks(0, 1, |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(calls.load(Ordering::Relaxed), 0);

            // total < num_threads
            let mut small = vec![0.0_f32; 3];
            pool.parallel_for_output_chunks(&mut small, 1, |start, chunk| {
                for (i, dst) in chunk.iter_mut().enumerate() {
                    *dst = (start + i) as f32 * 2.0 + 1.0;
                }
            });
            assert_eq!(small, vec![1.0, 3.0, 5.0]);

            // Repeated stress dispatches covering both aligned (>= 16) and unaligned min_chunk.
            for iter in 0..200usize {
                let len = (iter * 37) % 513;
                let min_chunk = if iter % 2 == 0 { 16 } else { 3 };
                let mut out = vec![-1.0_f32; len];
                pool.parallel_for_output_chunks(&mut out, min_chunk, |start, chunk| {
                    for (k, dst) in chunk.iter_mut().enumerate() {
                        *dst = (start + k + iter) as f32;
                    }
                });
                for (idx, &val) in out.iter().enumerate() {
                    assert_eq!(val, (idx + iter) as f32);
                }
            }
        }
    }
}
