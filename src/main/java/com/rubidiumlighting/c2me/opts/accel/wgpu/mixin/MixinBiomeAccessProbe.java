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

package com.rubidiumlighting.c2me.opts.accel.wgpu.mixin;

import com.rubidiumlighting.c2me.opts.accel.wgpu.diag.SurfaceProbe;

import net.minecraft.registry.entry.RegistryEntry;
import net.minecraft.util.math.BlockPos;
import net.minecraft.world.biome.Biome;
import net.minecraft.world.biome.source.BiomeAccess;

import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * S-0 probe: count and time every {@code BiomeAccess.getBiome} that happens
 * while {@code SurfaceBuilder.buildSurface} is on the stack.
 *
 * <p>This covers both the direct per-column call and the lazy calls made by a
 * biome rule predicate. Calls outside the surface stage are ignored by the
 * probe's thread-local guard.
 */
@Mixin(BiomeAccess.class)
public abstract class MixinBiomeAccessProbe {

    @Inject(method = "getBiome", at = @At("HEAD"))
    private void c2meWgpu$biomeBegin(BlockPos pos, CallbackInfoReturnable<RegistryEntry<Biome>> cir) {
        SurfaceProbe.beginBiome();
    }

    @Inject(method = "getBiome", at = @At("RETURN"))
    private void c2meWgpu$biomeEnd(BlockPos pos, CallbackInfoReturnable<RegistryEntry<Biome>> cir) {
        SurfaceProbe.endBiome();
    }
}
