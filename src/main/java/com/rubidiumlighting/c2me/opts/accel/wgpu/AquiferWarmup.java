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

import com.rubidiumlighting.c2me.opts.accel.wgpu.mixin.AquiferImplAccessor;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.random.Random;
import net.minecraft.util.math.random.RandomSplitter;
import net.minecraft.world.gen.chunk.AquiferSampler;

/**
 * Eagerly populates {@link AquiferSampler.Impl}'s lazily-filled per-cell
 * tables so the full grid can be uploaded to the GPU.
 *
 * <p>In 1.21.11, {@code getWaterLevel(int)} reads {@code blockPositions[i]}
 * directly; those positions are only initialized when {@code apply} scans a
 * 12-cell neighborhood. Calling {@code getWaterLevel} on a fresh instance
 * therefore samples {@code Long.MAX_VALUE}'s unpacked coordinates for every
 * cell. Reproduce the same per-cell RNG split that {@code apply} uses before
 * warming {@code waterLevels}.
 */
final class AquiferWarmup {
    private AquiferWarmup() {}

    static void warm(AquiferImplAccessor a) {
        AquiferSampler.FluidLevel[] waterLevels = a.getWaterLevels();
        long[] blockPositions = a.getBlockPositions();
        RandomSplitter splitter = a.getRandomDeriver();
        int startX = a.getStartX();
        int startY = a.getStartY();
        int startZ = a.getStartZ();
        int sizeX = a.getSizeX();
        int sizeZ = a.getSizeZ();
        int plane = sizeX * sizeZ;

        for (int idx = 0; idx < waterLevels.length; idx++) {
            if (blockPositions[idx] == Long.MAX_VALUE) {
                int ci = idx % sizeX;
                int ck = (idx / sizeX) % sizeZ;
                int cj = idx / plane;
                int cellX = startX + ci;
                int cellY = startY + cj;
                int cellZ = startZ + ck;
                Random random = splitter.split(cellX, cellY, cellZ);
                blockPositions[idx] = BlockPos.asLong(
                        (cellX << 4) + random.nextInt(10),
                        cellY * 12 + random.nextInt(9),
                        (cellZ << 4) + random.nextInt(10));
            }
            if (waterLevels[idx] == null) {
                a.invokeGetWaterLevel(idx);
            }
        }
    }
}
