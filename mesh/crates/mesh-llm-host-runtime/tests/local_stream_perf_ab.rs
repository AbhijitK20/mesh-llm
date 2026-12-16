//! Interleaved A/B latency, throughput, and heap-allocation benchmark for
//! `--experimental-streaming` (`LocalStreamMode::Legacy` vs `ExperimentalStreaming`).
//!
//! Uses a binary-local `#[global_allocator]` (`CountingAllocator`), safe because
//! Rust compiles each `tests/*.rs` file into its own standalone test executable.

use mesh_llm_host_runtime::__local_stream_bench::{
    LocalStreamBenchHarness, LocalStreamBenchSample,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::time::Duration;

struct CountingAllocator;

static MEASURING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static PEAK_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn record_alloc(size: usize) {
    ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    ALLOC_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    let live = LIVE_BYTES.fetch_add(size as u64, Ordering::Relaxed) + size as u64;
    PEAK_LIVE_BYTES.fetch_max(live, Ordering::Relaxed);
}

fn record_dealloc(size: usize) {
    let sub = size as u64;
    let mut cur = LIVE_BYTES.load(Ordering::Relaxed);
    while let Err(next) = LIVE_BYTES.compare_exchange_weak(
        cur,
        cur.saturating_sub(sub),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = next;
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && MEASURING.load(Ordering::Acquire) {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() && MEASURING.load(Ordering::Acquire) {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if MEASURING.load(Ordering::Acquire) {
            record_dealloc(layout.size());
        }
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() && MEASURING.load(Ordering::Acquire) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
            if new_size >= layout.size() {
                let live = LIVE_BYTES
                    .fetch_add((new_size - layout.size()) as u64, Ordering::Relaxed)
                    + (new_size - layout.size()) as u64;
                PEAK_LIVE_BYTES.fetch_max(live, Ordering::Relaxed);
            } else {
                record_dealloc(layout.size() - new_size);
            }
        }
        new_ptr
    }
}

struct MemRoundSample {
    alloc_count: u64,
    alloc_bytes: u64,
    peak_live_bytes: u64,
}

fn begin_mem_window() {
    ALLOC_COUNT.store(0, Ordering::Release);
    ALLOC_BYTES.store(0, Ordering::Release);
    LIVE_BYTES.store(0, Ordering::Release);
    PEAK_LIVE_BYTES.store(0, Ordering::Release);
    fence(Ordering::SeqCst);
    MEASURING.store(true, Ordering::Release);
}

fn end_mem_window() -> MemRoundSample {
    MEASURING.store(false, Ordering::Release);
    fence(Ordering::SeqCst);
    MemRoundSample {
        alloc_count: ALLOC_COUNT.load(Ordering::Acquire),
        alloc_bytes: ALLOC_BYTES.load(Ordering::Acquire),
        peak_live_bytes: PEAK_LIVE_BYTES.load(Ordering::Acquire),
    }
}

#[derive(Default)]
struct ArmSamples {
    ttft_us: Vec<u64>,
    inter_chunk_us: Vec<u64>,
    total_us: Vec<u64>,
    chunk_count: u64,
    wall_secs: f64,
    req_count: u64,
    alloc_count: u64,
    alloc_bytes: u64,
    peak_live_bytes: Vec<u64>,
}

impl ArmSamples {
    fn record_round(
        &mut self,
        samples: Vec<LocalStreamBenchSample>,
        wall_secs: f64,
        mem: MemRoundSample,
    ) {
        self.wall_secs += wall_secs;
        self.req_count += samples.len() as u64;
        self.alloc_count += mem.alloc_count;
        self.alloc_bytes += mem.alloc_bytes;
        self.peak_live_bytes.push(mem.peak_live_bytes);
        for sample in samples {
            if let Some(ttft) = sample.ttft_us {
                self.ttft_us.push(ttft);
            }
            self.inter_chunk_us.extend(sample.inter_chunk_us);
            self.total_us.push(sample.total_us);
            self.chunk_count += sample.chunk_count;
        }
    }
}

fn percentile(values: &mut [u64], pct: f64) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let idx = (((values.len() - 1) as f64) * (pct / 100.0)).round() as usize;
    values[idx.min(values.len() - 1)]
}

fn pct_delta(a: f64, b: f64) -> String {
    if a == 0.0 {
        return "n/a".to_owned();
    }
    format!("{:+.1}%", ((b - a) / a) * 100.0)
}

fn print_scenario_report(
    concurrency: usize,
    chunks: usize,
    delay_us: u64,
    arm_a: &mut ArmSamples,
    arm_b: &mut ArmSamples,
) {
    let tput_a = arm_a.chunk_count as f64 / arm_a.wall_secs.max(f64::EPSILON);
    let tput_b = arm_b.chunk_count as f64 / arm_b.wall_secs.max(f64::EPSILON);
    println!(
        "\n=== Local Streaming A/B (concurrency={concurrency}, chunks={chunks}, delay_us={delay_us}) ==="
    );
    println!(
        "{:<18} {:>12} {:>12} {:>10}",
        "Metric", "Legacy (A)", "Stream (B)", "Delta"
    );
    for (label, a, b) in [
        (
            "TTFT p50 (us)",
            percentile(&mut arm_a.ttft_us, 50.0),
            percentile(&mut arm_b.ttft_us, 50.0),
        ),
        (
            "TTFT p95 (us)",
            percentile(&mut arm_a.ttft_us, 95.0),
            percentile(&mut arm_b.ttft_us, 95.0),
        ),
        (
            "TTFT p99 (us)",
            percentile(&mut arm_a.ttft_us, 99.0),
            percentile(&mut arm_b.ttft_us, 99.0),
        ),
        (
            "Chunk p50 (us)",
            percentile(&mut arm_a.inter_chunk_us, 50.0),
            percentile(&mut arm_b.inter_chunk_us, 50.0),
        ),
        (
            "Chunk p95 (us)",
            percentile(&mut arm_a.inter_chunk_us, 95.0),
            percentile(&mut arm_b.inter_chunk_us, 95.0),
        ),
        (
            "Chunk p99 (us)",
            percentile(&mut arm_a.inter_chunk_us, 99.0),
            percentile(&mut arm_b.inter_chunk_us, 99.0),
        ),
        (
            "Total p50 (us)",
            percentile(&mut arm_a.total_us, 50.0),
            percentile(&mut arm_b.total_us, 50.0),
        ),
        (
            "Total p95 (us)",
            percentile(&mut arm_a.total_us, 95.0),
            percentile(&mut arm_b.total_us, 95.0),
        ),
    ] {
        println!(
            "{:<18} {:>12} {:>12} {:>10}",
            label,
            a,
            b,
            pct_delta(a as f64, b as f64)
        );
    }
    println!(
        "{:<18} {:>12.1} {:>12.1} {:>10}",
        "Chunks/sec",
        tput_a,
        tput_b,
        pct_delta(tput_a, tput_b)
    );
    let allocs_a = arm_a.alloc_count as f64 / arm_a.req_count.max(1) as f64;
    let allocs_b = arm_b.alloc_count as f64 / arm_b.req_count.max(1) as f64;
    let alloc_kib_a = arm_a.alloc_bytes as f64 / arm_a.req_count.max(1) as f64 / 1024.0;
    let alloc_kib_b = arm_b.alloc_bytes as f64 / arm_b.req_count.max(1) as f64 / 1024.0;
    let peak_p50_kib_a = percentile(&mut arm_a.peak_live_bytes, 50.0) as f64 / 1024.0;
    let peak_p50_kib_b = percentile(&mut arm_b.peak_live_bytes, 50.0) as f64 / 1024.0;
    let peak_max_kib_a = arm_a.peak_live_bytes.iter().copied().max().unwrap_or(0) as f64 / 1024.0;
    let peak_max_kib_b = arm_b.peak_live_bytes.iter().copied().max().unwrap_or(0) as f64 / 1024.0;
    for (label, a, b) in [
        ("Allocs/req", allocs_a, allocs_b),
        ("Alloc KiB/req", alloc_kib_a, alloc_kib_b),
        ("Peak live p50 KiB", peak_p50_kib_a, peak_p50_kib_b),
        ("Peak live max KiB", peak_max_kib_a, peak_max_kib_b),
    ] {
        println!(
            "{:<18} {:>12.1} {:>12.1} {:>10}",
            label,
            a,
            b,
            pct_delta(a, b)
        );
    }
}

async fn run_scenario(concurrency: usize, chunks: usize, delay_us: u64) {
    let delay = Duration::from_micros(delay_us);
    let arm_a_harness = LocalStreamBenchHarness::new(false, chunks, delay).await;
    let arm_b_harness = LocalStreamBenchHarness::new(true, chunks, delay).await;
    let raw_request = arm_a_harness.make_chat_request();

    const WARMUP_PAIRS: usize = 4;
    const MEASURED_PAIRS: usize = 20;

    for _ in 0..WARMUP_PAIRS {
        let _ = arm_a_harness.run_round(&raw_request, concurrency).await;
        let _ = arm_b_harness.run_round(&raw_request, concurrency).await;
    }

    let mut arm_a = ArmSamples::default();
    let mut arm_b = ArmSamples::default();
    for pair in 0..MEASURED_PAIRS {
        if pair % 2 == 0 {
            tokio::task::yield_now().await;
            begin_mem_window();
            let (samples_a, secs_a) = arm_a_harness.run_round(&raw_request, concurrency).await;
            arm_a.record_round(samples_a, secs_a, end_mem_window());

            tokio::task::yield_now().await;
            begin_mem_window();
            let (samples_b, secs_b) = arm_b_harness.run_round(&raw_request, concurrency).await;
            arm_b.record_round(samples_b, secs_b, end_mem_window());
        } else {
            tokio::task::yield_now().await;
            begin_mem_window();
            let (samples_b, secs_b) = arm_b_harness.run_round(&raw_request, concurrency).await;
            arm_b.record_round(samples_b, secs_b, end_mem_window());

            tokio::task::yield_now().await;
            begin_mem_window();
            let (samples_a, secs_a) = arm_a_harness.run_round(&raw_request, concurrency).await;
            arm_a.record_round(samples_a, secs_a, end_mem_window());
        }
    }

    print_scenario_report(concurrency, chunks, delay_us, &mut arm_a, &mut arm_b);
    arm_a_harness.shutdown().await;
    arm_b_harness.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn local_stream_perf_ab() {
    for (concurrency, chunks, delay_us) in [(1, 64, 0), (8, 64, 0), (8, 64, 500)] {
        run_scenario(concurrency, chunks, delay_us).await;
    }
}
