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

package com.rubidiumlighting.c2me.opts.accel.wgpu.diag;

import com.rubidiumlighting.c2me.opts.accel.wgpu.config.Config;

import net.minecraft.block.BlockState;
import net.minecraft.world.gen.chunk.BlockColumn;
import net.minecraft.world.gen.surfacebuilder.MaterialRules;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Measures {@code SurfaceBuilder.buildSurface} for DEVELOPMENT.md S-0.
 *
 * <p>The question is whether moving SURFACE to the GPU is worth it, and the
 * gate is <b>total buildSurface time per chunk</b>: below 0.5 ms/chunk the
 * idea is dead, at 1.5 ms/chunk or more S-1 starts, and in between the
 * four-way split decides. The probe therefore always measures the chunk total
 * once, and samples the segments:
 *
 * <ul>
 *   <li><b>biome</b> — every {@code BiomeAccess.getBiome}, both the direct
 *       per-column call and the lazy calls a biome predicate makes through
 *       {@code initVerticalContext}'s memoized supplier;</li>
 *   <li><b>rules</b> — the top-level {@code BlockStateRule.tryApply} per
 *       stone block, <i>exclusive</i> of the biome time spent inside it.
 *       Nested rule calls are not wrapped: the redirect only matches the one
 *       call site in {@code buildSurface}, so the measured call is naturally
 *       inclusive of the whole rule tree;</li>
 *   <li><b>scan</b> — {@code BlockColumn.getState} / {@code setState};</li>
 *   <li><b>other</b> — the remainder (heightmap sampling, horizontal/vertical
 *       context setup, badlands pillars, icebergs).</li>
 * </ul>
 *
 * <p>A second report line buckets the top-level rule calls by
 * {@code stoneDepthAbove} and prints the null rate per bucket, followed by a
 * third line with the inclusive rule time per bucket split into
 * null-returning and matching calls (the time still includes biome lookups
 * made inside the rule tree). That is the input for deciding whether a CPU
 * fast path can skip deep-stone rule evaluation before any WGSL work starts.
 *
 * <p>Enabled by {@code debug_stage_timing}, read once at class load like the
 * other probes. Hot calls are sampled so {@code System.nanoTime()} does not
 * become part of the workload; the chunk total is always measured once.
 * {@code getState} is sampled by Y stride (the call cost is uniform in Y), so
 * the 60k+ calls per chunk cost two branches each instead of a timer.
 *
 * <p>No generation path changes: the mixins only observe, and when the flag
 * is off the redirects fall straight through to the vanilla method.
 */
public final class SurfaceProbe {

    private static final Logger LOGGER = LoggerFactory.getLogger("c2me-wgpu-surface");

    private static final boolean ENABLED = Config.get().debugStageTiming;

    /** 1/16 sampling for biome and rule calls; see the class comment. */
    private static final int SAMPLE_SHIFT = 4;
    private static final int SAMPLE_MASK = (1 << SAMPLE_SHIFT) - 1;
    private static final int SAMPLE_FACTOR = 1 << SAMPLE_SHIFT;

    /** 1/64 Y-stride sampling for {@code getState}. */
    private static final int GET_STATE_MASK = 63;
    private static final int GET_STATE_FACTOR = 64;

    /**
     * Histogram of the {@code stoneDepthAbove} value rules actually see. The
     * interesting part is not the raw distribution but the null rate per
     * bucket: a large share of deep-stone calls returning null is the CPU
     * fast-path opportunity.
     */
    private static final String[] DEPTH_LABELS = {
            "0", "1", "2", "3", "4", "5", "6", "7", "8",
            "9-16", "17-32", "33-64", "65-128", "129+"
    };
    private static final int DEPTH_BUCKETS = DEPTH_LABELS.length;

    private static final int REPORT_EVERY_CHUNKS = 128;
    private static final long REPORT_INTERVAL_NS = 2_000_000_000L;

    /**
     * Cheap global gate for the one mixin that fires outside the surface
     * stage ({@code BiomeAccess.getBiome}). Zero means no thread is inside
     * {@code buildSurface}, so the handler can return without touching the
     * thread-local state.
     */
    private static final AtomicInteger ACTIVE = new AtomicInteger();

    private static final ThreadLocal<State> STATE = ThreadLocal.withInitial(State::new);

    private static final LongAdder CHUNKS = new LongAdder();
    private static final LongAdder SURFACE_NANOS = new LongAdder();
    private static final LongAdder BIOME_NANOS = new LongAdder();
    private static final LongAdder BIOME_IN_RULE_NANOS = new LongAdder();
    private static final LongAdder RULE_NANOS = new LongAdder();
    private static final LongAdder GET_STATE_NANOS = new LongAdder();
    private static final LongAdder SET_STATE_NANOS = new LongAdder();
    private static final LongAdder BIOME_CALLS = new LongAdder();
    private static final LongAdder RULE_CALLS = new LongAdder();
    private static final LongAdder SET_STATE_CALLS = new LongAdder();
    private static final LongAdder[] DEPTH_CALLS = newAdders();
    private static final LongAdder[] DEPTH_NULLS = newAdders();
    private static final LongAdder[] DEPTH_NANOS = newAdders();
    private static final LongAdder[] DEPTH_NULL_NANOS = newAdders();
    private static final AtomicLong MAX_SURFACE_NANOS = new AtomicLong();
    private static final AtomicLong LAST_REPORT_CHUNKS = new AtomicLong();
    private static volatile long lastReportWall = System.nanoTime();

    private SurfaceProbe() {
    }

    private static final class State {
        boolean inChunk;
        boolean inRule;
        long chunkStart;
        long biomeNanos;
        long biomeInRuleNanos;
        long ruleNanos;
        long getStateNanos;
        long setStateNanos;
        long biomeStart;
        int biomeCalls;
        int biomeSample;
        int ruleCalls;
        int ruleSample;
        int setStateCalls;
        int stoneDepthAbove;
        final long[] depthCalls = new long[DEPTH_BUCKETS];
        final long[] depthNulls = new long[DEPTH_BUCKETS];
        final long[] depthNanos = new long[DEPTH_BUCKETS];
        final long[] depthNullNanos = new long[DEPTH_BUCKETS];

        void reset() {
            inRule = false;
            biomeNanos = 0L;
            biomeInRuleNanos = 0L;
            ruleNanos = 0L;
            getStateNanos = 0L;
            setStateNanos = 0L;
            biomeStart = 0L;
            biomeCalls = 0;
            biomeSample = 0;
            ruleCalls = 0;
            ruleSample = 0;
            setStateCalls = 0;
            stoneDepthAbove = 0;
            Arrays.fill(depthCalls, 0L);
            Arrays.fill(depthNulls, 0L);
            Arrays.fill(depthNanos, 0L);
            Arrays.fill(depthNullNanos, 0L);
        }
    }

    private static LongAdder[] newAdders() {
        LongAdder[] adders = new LongAdder[DEPTH_BUCKETS];
        for (int i = 0; i < adders.length; i++) {
            adders[i] = new LongAdder();
        }
        return adders;
    }

    /** HEAD of {@code SurfaceBuilder.buildSurface}. */
    public static void beginChunk() {
        if (!ENABLED) {
            return;
        }
        State s = STATE.get();
        s.reset();
        s.inChunk = true;
        s.chunkStart = System.nanoTime();
        ACTIVE.incrementAndGet();
    }

    /** RETURN of {@code SurfaceBuilder.buildSurface}. */
    public static void endChunk() {
        if (!ENABLED) {
            return;
        }
        State s = STATE.get();
        if (!s.inChunk) {
            return;
        }
        long total = System.nanoTime() - s.chunkStart;
        s.inChunk = false;
        s.inRule = false;
        ACTIVE.decrementAndGet();

        CHUNKS.increment();
        SURFACE_NANOS.add(total);
        BIOME_NANOS.add(s.biomeNanos);
        BIOME_IN_RULE_NANOS.add(s.biomeInRuleNanos);
        RULE_NANOS.add(s.ruleNanos);
        GET_STATE_NANOS.add(s.getStateNanos);
        SET_STATE_NANOS.add(s.setStateNanos);
        BIOME_CALLS.add(s.biomeCalls);
        RULE_CALLS.add(s.ruleCalls);
        SET_STATE_CALLS.add(s.setStateCalls);
        for (int i = 0; i < DEPTH_BUCKETS; i++) {
            DEPTH_CALLS[i].add(s.depthCalls[i]);
            DEPTH_NULLS[i].add(s.depthNulls[i]);
            DEPTH_NANOS[i].add(s.depthNanos[i]);
            DEPTH_NULL_NANOS[i].add(s.depthNullNanos[i]);
        }
        MAX_SURFACE_NANOS.accumulateAndGet(total, Math::max);

        maybeReport();
    }

    /** HEAD of {@code BiomeAccess.getBiome}, any caller. */
    public static void beginBiome() {
        if (!ENABLED || ACTIVE.get() == 0) {
            return;
        }
        State s = STATE.get();
        if (!s.inChunk) {
            return;
        }
        s.biomeCalls++;
        int n = ++s.biomeSample;
        if ((n & SAMPLE_MASK) != 0) {
            s.biomeStart = 0L;
            return;
        }
        s.biomeStart = System.nanoTime();
    }

    /** RETURN of {@code BiomeAccess.getBiome}. */
    public static void endBiome() {
        if (!ENABLED) {
            return;
        }
        State s = STATE.get();
        if (!s.inChunk || s.biomeStart == 0L) {
            return;
        }
        long elapsed = System.nanoTime() - s.biomeStart;
        s.biomeStart = 0L;
        long scaled = elapsed * SAMPLE_FACTOR;
        s.biomeNanos += scaled;
        if (s.inRule) {
            s.biomeInRuleNanos += scaled;
        }
    }

    /** Replaces {@code blockColumn.getState(y)} inside {@code buildSurface}. */
    public static BlockState timeGetState(BlockColumn column, int y) {
        if (!ENABLED || (y & GET_STATE_MASK) != 0) {
            return column.getState(y);
        }
        State s = STATE.get();
        if (!s.inChunk) {
            return column.getState(y);
        }
        long start = System.nanoTime();
        try {
            return column.getState(y);
        } finally {
            s.getStateNanos += (System.nanoTime() - start) * GET_STATE_FACTOR;
        }
    }

    /** Replaces {@code blockColumn.setState(y, state)} inside {@code buildSurface}. */
    public static void timeSetState(BlockColumn column, int y, BlockState state) {
        if (!ENABLED) {
            column.setState(y, state);
            return;
        }
        State s = STATE.get();
        if (!s.inChunk) {
            column.setState(y, state);
            return;
        }
        s.setStateCalls++;
        long start = System.nanoTime();
        try {
            column.setState(y, state);
        } finally {
            s.setStateNanos += System.nanoTime() - start;
        }
    }

    /**
     * Replaces {@code MaterialRuleContext.initVerticalContext(stoneDepthAbove,
     * ...)} inside {@code buildSurface}. The value is captured so the next
     * top-level rule call can be bucketed by the exact depth rules observe.
     */
    public static void recordVerticalContext(int stoneDepthAbove) {
        if (!ENABLED) {
            return;
        }
        State s = STATE.get();
        if (s.inChunk) {
            s.stoneDepthAbove = stoneDepthAbove;
        }
    }

    /**
     * Replaces the top-level {@code blockStateRule.tryApply(x, y, z)} inside
     * {@code buildSurface}. Nested rule calls are not redirected, so the
     * measured span covers the whole tree and {@link State#inRule} is a
     * correct "are we evaluating rules" flag for the biome split.
     */
    public static BlockState timeRule(MaterialRules.BlockStateRule rule, int x, int y, int z) {
        if (!ENABLED) {
            return rule.tryApply(x, y, z);
        }
        State s = STATE.get();
        if (!s.inChunk) {
            return rule.tryApply(x, y, z);
        }
        int n = ++s.ruleCalls;
        int bucket = depthBucket(s.stoneDepthAbove);
        boolean wasInRule = s.inRule;
        s.inRule = true;
        BlockState result;
        long sampledNanos = 0L;
        try {
            if ((n & SAMPLE_MASK) != 0) {
                result = rule.tryApply(x, y, z);
            } else {
                long start = System.nanoTime();
                try {
                    result = rule.tryApply(x, y, z);
                } finally {
                    sampledNanos = (System.nanoTime() - start) * SAMPLE_FACTOR;
                    s.ruleNanos += sampledNanos;
                    s.depthNanos[bucket] += sampledNanos;
                }
            }
        } finally {
            s.inRule = wasInRule;
        }
        s.depthCalls[bucket]++;
        if (result == null) {
            s.depthNulls[bucket]++;
            s.depthNullNanos[bucket] += sampledNanos;
        }
        return result;
    }

    private static int depthBucket(int depth) {
        if (depth <= 8) {
            return Math.max(0, depth);
        }
        if (depth <= 16) {
            return 9;
        }
        if (depth <= 32) {
            return 10;
        }
        if (depth <= 64) {
            return 11;
        }
        if (depth <= 128) {
            return 12;
        }
        return 13;
    }

    private static void maybeReport() {
        long chunks = CHUNKS.sum();
        long last = LAST_REPORT_CHUNKS.get();
        long now = System.nanoTime();
        boolean byChunks = chunks - last >= REPORT_EVERY_CHUNKS;
        boolean byTime = now - lastReportWall >= REPORT_INTERVAL_NS;
        if (!byChunks && !byTime) {
            return;
        }
        if (!LAST_REPORT_CHUNKS.compareAndSet(last, chunks)) {
            return;
        }
        lastReportWall = now;
        report(chunks);
    }

    private static void report(long chunks) {
        if (chunks <= 0L) {
            return;
        }
        double surface = msPerChunk(SURFACE_NANOS.sum(), chunks);
        double biome = msPerChunk(BIOME_NANOS.sum(), chunks);
        double rulesInclusive = msPerChunk(RULE_NANOS.sum(), chunks);
        double biomeInRule = msPerChunk(BIOME_IN_RULE_NANOS.sum(), chunks);
        double rules = Math.max(0.0, rulesInclusive - biomeInRule);
        double scan = msPerChunk(GET_STATE_NANOS.sum() + SET_STATE_NANOS.sum(), chunks);
        double other = Math.max(0.0, surface - biome - rules - scan);
        double max = MAX_SURFACE_NANOS.get() / 1_000_000.0;
        double biomeCalls = (double) BIOME_CALLS.sum() / chunks;
        double ruleCalls = (double) RULE_CALLS.sum() / chunks;
        double setCalls = (double) SET_STATE_CALLS.sum() / chunks;

        LOGGER.info("[c2me-wgpu-surface] chunks={} avg={}ms max={}ms | "
                        + "biome={}ms({}%) rules={}ms({}%) scan={}ms({}%) other={}ms({}%) | "
                        + "calls/chunk biome={} rule={} setState={}",
                chunks, f3(surface), f3(max),
                f3(biome), f1(pct(biome, surface)),
                f3(rules), f1(pct(rules, surface)),
                f3(scan), f1(pct(scan, surface)),
                f3(other), f1(pct(other, surface)),
                f1(biomeCalls), f1(ruleCalls), f1(setCalls));
        reportDepth(chunks);
    }

    private static void reportDepth(long chunks) {
        long total = 0L;
        long totalNanos = 0L;
        long nullNanos = 0L;
        for (int i = 0; i < DEPTH_BUCKETS; i++) {
            total += DEPTH_CALLS[i].sum();
            totalNanos += DEPTH_NANOS[i].sum();
            nullNanos += DEPTH_NULL_NANOS[i].sum();
        }
        if (total == 0L) {
            return;
        }
        StringBuilder sb = new StringBuilder(DEPTH_BUCKETS * 14);
        for (int i = 0; i < DEPTH_BUCKETS; i++) {
            long calls = DEPTH_CALLS[i].sum();
            if (calls == 0L) {
                continue;
            }
            long nulls = DEPTH_NULLS[i].sum();
            if (sb.length() > 0) {
                sb.append(' ');
            }
            sb.append(DEPTH_LABELS[i]).append('=')
                    .append(f1(calls / 1000.0 / chunks)).append("k/")
                    .append(f1(100.0 * nulls / calls)).append('%');
        }
        LOGGER.info("[c2me-wgpu-surface-depth] ruleCalls={}k/chunk | bucket=calls(k)/null% | {}",
                f1(total / 1000.0 / chunks), sb);

        double ruleIncl = msPerChunk(totalNanos, chunks);
        double nullMs = msPerChunk(nullNanos, chunks);
        double matchMs = Math.max(0.0, ruleIncl - nullMs);
        StringBuilder tb = new StringBuilder(DEPTH_BUCKETS * 18);
        for (int i = 0; i < DEPTH_BUCKETS; i++) {
            if (DEPTH_CALLS[i].sum() == 0L) {
                continue;
            }
            if (tb.length() > 0) {
                tb.append(' ');
            }
            tb.append(DEPTH_LABELS[i]).append('=')
                    .append(f2(msPerChunk(DEPTH_NANOS[i].sum(), chunks))).append('/')
                    .append(f2(msPerChunk(DEPTH_NULL_NANOS[i].sum(), chunks)));
        }
        LOGGER.info("[c2me-wgpu-surface-depth-time] ruleIncl={}ms null={}ms({}%) match={}ms({}%) | "
                        + "bucket=totalMs/nullMs | {}",
                f2(ruleIncl), f2(nullMs), f1(pct(nullMs, ruleIncl)),
                f2(matchMs), f1(pct(matchMs, ruleIncl)), tb);
    }

    private static double msPerChunk(long nanos, long chunks) {
        return nanos / 1_000_000.0 / chunks;
    }

    private static double pct(double part, double total) {
        return total > 0.0 ? 100.0 * part / total : 0.0;
    }

    private static String f1(double value) {
        return String.format(Locale.ROOT, "%.1f", value);
    }

    private static String f2(double value) {
        return String.format(Locale.ROOT, "%.2f", value);
    }

    private static String f3(double value) {
        return String.format(Locale.ROOT, "%.3f", value);
    }
}
