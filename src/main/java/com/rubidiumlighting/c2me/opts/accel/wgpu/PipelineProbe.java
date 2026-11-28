/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2026 RubidiumLighting
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

package com.rubidiumlighting.c2me.opts.accel.wgpu;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Counters behind the two {@code debug_stage_timing} lines that explain where
 * a batch's time went ({@code [pipe]} and {@code [batch]}).
 *
 * <p>Split out of {@link WgpuBatchCoordinator}: the coordinator knows when
 * each stage starts and calls the matching method here, while this class owns
 * the atomics and the per-window reset. That keeps the two log formats in one
 * place and lets the coordinator read as queue → batch → submit → complete.
 *
 * <p>The counters are atomic because the batch and completion threads write
 * them concurrently. A window is drained with {@code getAndSet(0)}, so the
 * probe is self-resetting; it only runs when {@code debug_stage_timing} is on.
 */
final class PipelineProbe {

    private static final Logger LOGGER = LoggerFactory.getLogger("c2me-wgpu-batch");

    // Splits the batch thread's wall time by where it went. The two-sided
    // split is the point: queue/fill wait means the coordinator had no work
    // (C2ME-bound), permit wait means the pipeline was full (GPU-bound).
    private final AtomicLong queueWaitNs = new AtomicLong();
    private final AtomicLong fillWaitNs = new AtomicLong();
    private final AtomicLong permitWaitNs = new AtomicLong();
    private final AtomicLong externalNs = new AtomicLong();
    private final AtomicLong submitNs = new AtomicLong();

    /** Batch lifetime (submit -> blob taken), split into the four stretches
     *  that a Java-side observer can tell apart. {@code batchMs} alone mixes
     *  them, which is why a smaller batch looked like "the Rust boundary got
     *  expensive": it is {@code drain} (this batch waiting in the Java queue
     *  behind another) plus {@code poll} (waiting for the GPU), and only the
     *  latter is compute. */
    private final AtomicLong drainNs = new AtomicLong();
    private final AtomicLong pollNs = new AtomicLong();
    private final AtomicLong pollCount = new AtomicLong();
    private final AtomicLong takeNs = new AtomicLong();
    private final AtomicLong fanoutNs = new AtomicLong();

    /** Sum of positive gaps between "a batch completed" and "the next one was
     *  submitted" — time the pipeline held zero batches. Gaps over 1 s are
     *  dropped as world loads / dimension switches, not pipeline bubbles. */
    private final AtomicLong idleNs = new AtomicLong();
    private final AtomicLong queueDepthSum = new AtomicLong();
    private final AtomicLong queueDepthMax = new AtomicLong();

    /** Completion time of the last batch, 0 until the first one lands. */
    private volatile long lastCompleteNs;

    void queueWait(long nanos) {
        queueWaitNs.addAndGet(nanos);
    }

    void fillWait(long nanos, int queueDepth) {
        fillWaitNs.addAndGet(nanos);
        queueDepthSum.addAndGet(queueDepth);
        queueDepthMax.accumulateAndGet(queueDepth, Math::max);
    }

    void permitWait(long nanos) {
        permitWaitNs.addAndGet(nanos);
    }

    void external(long nanos) {
        externalNs.addAndGet(nanos);
    }

    void submit(long nanos) {
        submitNs.addAndGet(nanos);
    }

    void drain(long nanos) {
        drainNs.addAndGet(nanos);
    }

    void poll(long nanos, long polls) {
        pollNs.addAndGet(nanos);
        pollCount.addAndGet(polls);
    }

    void take(long nanos) {
        takeNs.addAndGet(nanos);
    }

    void fanout(long nanos) {
        fanoutNs.addAndGet(nanos);
    }

    /** Remember when a batch finished, for the next idle-gap measurement. */
    void completed(long nowNanos) {
        lastCompleteNs = nowNanos;
    }

    /**
     * Account for time the pipeline held zero batches.
     *
     * <p>Only a real bubble when this is the only batch in flight: with two
     * batches pipelined, {@code now - lastComplete} is positive even though
     * the GPU is busy with the other one. Gaps over 1 s are world loads /
     * dimension switches, not bubbles.
     *
     * @param submitT0       when the batch about to be queued was submitted
     * @param activeRequests batches currently submitted to the GPU
     */
    void idleGap(long submitT0, int activeRequests) {
        long prev = lastCompleteNs;
        if (prev != 0L && activeRequests == 1) {
            long gap = submitT0 - prev;
            if (gap > 0L && gap < 1_000_000_000L) {
                idleNs.addAndGet(gap);
            }
        }
    }

    /**
     * Emit both debug lines for one stats window and reset the counters.
     *
     * <p>All figures are ms per batch; {@code idle} is the share of the
     * window with zero batches occupying the pipeline.
     */
    void emit(long windowNs, long batches) {
        double perBatch = batches > 0 ? batches : 1;
        long qw = queueWaitNs.getAndSet(0);
        long fill = fillWaitNs.getAndSet(0);
        long perm = permitWaitNs.getAndSet(0);
        long ext = externalNs.getAndSet(0);
        long sub = submitNs.getAndSet(0);
        long drain = drainNs.getAndSet(0);
        long poll = pollNs.getAndSet(0);
        long polls = pollCount.getAndSet(0);
        long take = takeNs.getAndSet(0);
        long fan = fanoutNs.getAndSet(0);
        long idle = idleNs.getAndSet(0);
        long qdSum = queueDepthSum.getAndSet(0);
        long qdMax = queueDepthMax.getAndSet(0);
        double idlePct = windowNs > 0 ? 100.0 * idle / windowNs : 0.0;
        LOGGER.info(String.format(
                "[pipe] qwait=%.1f fill=%.1f perm=%.1f ext=%.1f submit=%.1f ms/batch  "
                + "idle=%.0f%%  qdepth=%.1f/%d  b=%d",
                qw / 1e6 / perBatch, fill / 1e6 / perBatch,
                perm / 1e6 / perBatch, ext / 1e6 / perBatch,
                sub / 1e6 / perBatch, idlePct, qdSum / perBatch, qdMax, batches));
        // Batch lifetime, split: drain (queued behind another batch in Java),
        // poll (waiting for the GPU), take (blob handle + readback), fan-out
        // (completing chunk futures). Sums to batchMs.
        LOGGER.info(String.format(
                "[batch] drain=%.1f poll=%.1f take=%.1f fan=%.1f ms/batch  "
                + "polls=%.1f/batch  (sum=%.1f ms/batch)",
                drain / 1e6 / perBatch, poll / 1e6 / perBatch,
                take / 1e6 / perBatch, fan / 1e6 / perBatch,
                polls / perBatch,
                (drain + poll + take + fan) / 1e6 / perBatch));
    }
}
