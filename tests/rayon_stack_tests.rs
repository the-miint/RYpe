//! Regression tests for rayon worker stack overflow in parallel minimizer
//! extraction (#28).
//!
//! Rayon nests `bridge_producer_consumer::helper` frames on a worker's stack
//! when the worker steals work while it waits in a join, and concurrent
//! callers into one pool deepen that nesting. `extract_batch_minimizers` keeps
//! a `MinimizerWorkspace` in each of those frames through `map_init`, so the
//! workspace's size multiplies by the nesting depth. With the workspace's ring
//! buffers inline (8 KiB) these frames were ~25 KiB and overflowed rayon's
//! 2 MiB default worker stack on hosts with 32 or more cores.
//!
//! A stack overflow aborts the process, so a regression shows up as this test
//! binary dying with "has overflowed its stack", not as a failed assertion.

use rype::{extract_batch_minimizers, MinimizerWorkspace, QueryRecord};

/// The workspace must stay small: rayon holds one per nested `map_init` frame.
/// Inline ring buffers made it 8 KiB.
#[test]
fn test_minimizer_workspace_is_small() {
    let size = std::mem::size_of::<MinimizerWorkspace>();
    assert!(
        size <= 256,
        "MinimizerWorkspace is {size} bytes; keep large buffers on the heap"
    );
}

/// Concurrent callers into an 8-thread pool with a 512 KiB worker stack. With
/// the 8 KiB workspace inline this overflowed on every run (debug and
/// release); with it boxed, debug builds pass with half that stack.
#[test]
fn test_extract_batch_minimizers_fits_small_worker_stack() {
    const WORKER_STACK_BYTES: usize = 512 * 1024;
    const THREADS: usize = 8;
    const CALLERS: usize = 4;
    const ROUNDS: usize = 20;

    let seqs: Vec<Vec<u8>> = (0..4096usize)
        .map(|i| {
            (0..150usize)
                .map(|j| b"ACGT"[(i * 7 + j * j * 31 + j / 3) % 4])
                .collect()
        })
        .collect();
    let records: Vec<QueryRecord> = seqs
        .iter()
        .enumerate()
        .map(|(i, s)| (i as i64, s.as_slice(), None))
        .collect();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .stack_size(WORKER_STACK_BYTES)
        .build()
        .unwrap();

    std::thread::scope(|scope| {
        for _ in 0..CALLERS {
            scope.spawn(|| {
                for _ in 0..ROUNDS {
                    let out = pool.install(|| extract_batch_minimizers(64, 20, 1, None, &records));
                    assert_eq!(out.len(), records.len());
                    assert!(out
                        .iter()
                        .all(|(fwd, rc)| !fwd.is_empty() && !rc.is_empty()));
                }
            });
        }
    });
}
