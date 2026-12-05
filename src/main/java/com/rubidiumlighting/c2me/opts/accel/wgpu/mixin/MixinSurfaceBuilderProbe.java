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

import net.minecraft.block.BlockState;
import net.minecraft.registry.Registry;
import net.minecraft.world.biome.Biome;
import net.minecraft.world.biome.source.BiomeAccess;
import net.minecraft.world.chunk.Chunk;
import net.minecraft.world.gen.HeightContext;
import net.minecraft.world.gen.chunk.BlockColumn;
import net.minecraft.world.gen.chunk.ChunkNoiseSampler;
import net.minecraft.world.gen.noise.NoiseConfig;
import net.minecraft.world.gen.surfacebuilder.MaterialRules;
import net.minecraft.world.gen.surfacebuilder.SurfaceBuilder;

import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * S-0 probe: time {@code SurfaceBuilder.buildSurface} and split it into
 * biome / rules / scan / other.
 *
 * <p>See {@link SurfaceProbe} and DEVELOPMENT.md S-0. The redirects fall
 * straight through when {@code debug_stage_timing} is off, so the only
 * production cost is one static call per scanned block.
 */
@Mixin(SurfaceBuilder.class)
public abstract class MixinSurfaceBuilderProbe {

    @Inject(method = "buildSurface", at = @At("HEAD"))
    private void c2meWgpu$surfaceBegin(NoiseConfig noiseConfig, BiomeAccess biomeAccess,
                                       Registry<Biome> biomeRegistry, boolean useLegacyRandom,
                                       HeightContext heightContext, Chunk chunk,
                                       ChunkNoiseSampler chunkNoiseSampler,
                                       MaterialRules.MaterialRule materialRule,
                                       CallbackInfo ci) {
        SurfaceProbe.beginChunk();
    }

    @Inject(method = "buildSurface", at = @At("RETURN"))
    private void c2meWgpu$surfaceEnd(NoiseConfig noiseConfig, BiomeAccess biomeAccess,
                                     Registry<Biome> biomeRegistry, boolean useLegacyRandom,
                                     HeightContext heightContext, Chunk chunk,
                                     ChunkNoiseSampler chunkNoiseSampler,
                                     MaterialRules.MaterialRule materialRule,
                                     CallbackInfo ci) {
        SurfaceProbe.endChunk();
    }

    @Redirect(method = "buildSurface",
            at = @At(value = "INVOKE", ordinal = 0,
                    target = "Lnet/minecraft/world/gen/chunk/BlockColumn;getState(I)Lnet/minecraft/block/BlockState;"))
    private static BlockState c2meWgpu$getStateMain(BlockColumn column, int y) {
        return SurfaceProbe.timeGetState(column, y);
    }

    @Redirect(method = "buildSurface",
            at = @At(value = "INVOKE", ordinal = 1,
                    target = "Lnet/minecraft/world/gen/chunk/BlockColumn;getState(I)Lnet/minecraft/block/BlockState;"))
    private static BlockState c2meWgpu$getStateStoneDepth(BlockColumn column, int y) {
        return SurfaceProbe.timeGetState(column, y);
    }

    @Redirect(method = "buildSurface",
            at = @At(value = "INVOKE",
                    target = "Lnet/minecraft/world/gen/chunk/BlockColumn;setState(ILnet/minecraft/block/BlockState;)V"))
    private static void c2meWgpu$setState(BlockColumn column, int y, BlockState state) {
        SurfaceProbe.timeSetState(column, y, state);
    }

    @Redirect(method = "buildSurface",
            at = @At(value = "INVOKE",
                    target = "Lnet/minecraft/world/gen/surfacebuilder/MaterialRules$BlockStateRule;tryApply(III)Lnet/minecraft/block/BlockState;"))
    private static BlockState c2meWgpu$tryApply(MaterialRules.BlockStateRule rule, int x, int y, int z) {
        return SurfaceProbe.timeRule(rule, x, y, z);
    }

    @Redirect(method = "buildSurface",
            at = @At(value = "INVOKE",
                    target = "Lnet/minecraft/world/gen/surfacebuilder/MaterialRules$MaterialRuleContext;initVerticalContext(IIIIII)V"))
    private static void c2meWgpu$initVerticalContext(MaterialRules.MaterialRuleContext context,
                                                     int stoneDepthAbove, int stoneDepthBelow,
                                                     int fluidHeight, int x, int y, int z) {
        SurfaceProbe.recordVerticalContext(stoneDepthAbove);
        context.initVerticalContext(stoneDepthAbove, stoneDepthBelow, fluidHeight, x, y, z);
    }
}
