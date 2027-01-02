pub mod aquifer;
pub mod beardifier;
pub mod binary;
pub mod biome_tree;
pub mod cache_like;
pub mod constant;
pub mod coordinate;
pub mod end_islands;
pub mod external_input;
pub mod find_top_surface;
pub mod interval_select;
pub mod noise_interpolated;
pub mod noise_simplex;
pub mod range_choice;

pub mod root;
pub mod shift;
pub mod spline;
pub mod unary;
pub mod y_clamped_gradient;

use crate::ast::AstNode;
use crate::codegen::wgsl_gen::GenCtx;
use anyhow::Result;

/// Emit a full MC `DoublePerlinNoiseSampler` (or single `OctavePerlinNoiseSampler`):
/// sample each octave stack with Kahan summation, sum the two stacks, scale by
/// `amplitude`. Coordinates are pre-scaled by `xz_scale` / `y_scale` (which Java
/// already multiplied by MC's DOMAIN_SCALE=1.0181268882175227).
fn emit_noise_sampler(
    ctx: &mut GenCtx,
    first: &crate::ast::OctaveSampler,
    second: Option<&crate::ast::OctaveSampler>,
    amplitude: f32,
    xz_scale: f32,
    y_scale: f32,
) -> Result<String> {
    // MC's DoublePerlinNoiseSampler applies DOMAIN_SCALE only to the SECOND
    // stack: first.sample(x,y,z) + second.sample(x*D, y*D, z*D).
    const DOMAIN_SCALE: f32 = 1.0181268882175227;
    let v_first = emit_octave_stack(ctx, first, "first", xz_scale, y_scale, 1.0);
    let total = if let Some(sec) = second {
        let v_second = emit_octave_stack(ctx, sec, "second", xz_scale, y_scale, DOMAIN_SCALE);
        let var = ctx.fresh_var("nsum");
        ctx.emit(format!("let {var}: f32 = {v_first} + {v_second};"));
        var
    } else {
        v_first
    };
    let var = ctx.fresh_var("ns");
    ctx.emit(format!("let {var}: f32 = {total} * {:.9e};", amplitude));
    Ok(var)
}

fn emit_octave_stack(
    ctx: &mut GenCtx,
    oct: &crate::ast::OctaveSampler,
    tag: &str,
    xz_scale: f32,
    y_scale: f32,
    domain_scale: f32,
) -> String {
    let n = oct.amplitudes.len();
    assert!(n <= 16, "octave stack longer than 16 (octave_stack's array bound)");
    let n_u32 = n as u32;
    let amps_name = ctx.fresh_var(&format!("amps_{tag}"));
    let out_name = ctx.fresh_var(&format!("os_{tag}"));

    // Pad to 16; the loop bound `n` means padding never affects the result.
    let mut amp_vals: Vec<String> = oct.amplitudes.iter().map(|v| format!("{v:.9e}")).collect();
    amp_vals.resize(16, "0.000000000e0".to_string());
    ctx.emit(format!(
        "let {amps_name}: array<f32, 16> = array<f32, 16>({});",
        amp_vals.join(", ")
    ));
    let eff_xz = xz_scale * domain_scale;
    let eff_y = y_scale * domain_scale;
    // One call instead of the ~13-line inline expansion (see math_lib.wgsl).
    ctx.emit(format!(
        "let {out_name}: f32 = octave_stack(cell_x, cell_y, cell_z, {base}i, {n_u32}u, {amps_name}, {freq:.9e}, {ac:.9e}, {sxz:.9e}, {sy:.9e});",
        base = oct.perm_offset,
        freq = oct.initial_freq,
        ac = oct.persistence,
        sxz = eff_xz,
        sy = eff_y,
    ));
    out_name
}

/// MC `WeirdScaledSampler`: scale = mapper(input); result = scale *
/// abs(noise.sample(x/scale, y/scale, z/scale)).
fn emit_weird_scaled(
    ctx: &mut GenCtx,
    mapper: u8,
    input: &AstNode,
    noise: &AstNode,
) -> Result<String> {
    let input_var = emit_node(input, ctx)?;
    let scale_var = ctx.fresh_var("ws_scale");
    let fn_name = if mapper == 1 { "scale_tunnels" } else { "scale_caves" };
    ctx.emit(format!("let {scale_var}: f32 = {fn_name}({input_var});"));

    // Noise is sampled at (x/scale, y/scale, z/scale); shadow coords.
    let result = ctx.fresh_var("ws");
    ctx.emit(format!("var {result}: f32 = 0.0;"));
    let saved = ctx.in_shadow;
    ctx.in_shadow = true;
    ctx.emit("{".to_string());
    ctx.emit(format!("  let cell_x: f32 = cell_x / {scale_var};"));
    ctx.emit(format!("  let cell_y: f32 = cell_y / {scale_var};"));
    ctx.emit(format!("  let cell_z: f32 = cell_z / {scale_var};"));
    let n = emit_node(noise, ctx)?;
    ctx.emit(format!("  {result} = abs({n}) * {scale_var};"));
    ctx.emit("}".to_string());
    ctx.in_shadow = saved;
    Ok(result)
}

/// 统一节点分发函数。每个 emitter 模块都必须实现 `pub fn emit(node: &AstNode, ctx: &mut GenCtx) -> Result<String>`。
pub fn emit_node(node: &AstNode, ctx: &mut GenCtx) -> Result<String> {
    // ── Memoization ────────────────────────────────────────────────
    // MC's density tree is a DAG: the same subexpression (e.g. the
    // `depth` / `offset` references) appears dozens of times. Without
    // sharing, the emitter expands it every time -> 100k+ lines of WGSL.
    // We key by AST fingerprint; disabled while coordinates are shadowed
    // (Shift/ShiftedNoise/Cache) because then the same AST yields a
    // different value.
    // Always memoize. Cross-shadow reuse is prevented by the scope-stack
    // boundary flag (see GenCtx::memo_get), NOT by disabling memo here —
    // disabling it re-expands the whole subtree and blows WGSL up to
    // ~100k lines.
    let memo_key: Option<u64> = {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        node.hash(&mut h);
        Some(h.finish())
    };
    if let Some(k) = memo_key {
        if let Some(v) = ctx.memo_get(k) {
            return Ok(v.clone());
        }
    }

    let result = match node {
        AstNode::NoiseSampler { first, second, amplitude, xz_scale, y_scale, .. } => {
            emit_noise_sampler(ctx, first, second.as_ref(), *amplitude, *xz_scale, *y_scale)
        }
        AstNode::InnerRef(i) => {
            // Pass E (§15.2.2): evaluate the per-block outer tree. `InnerRef(i)` means
            // "read the trilinear corner value stored in channel 16+i".
            let var = ctx.fresh_var("inner");
            ctx.emit(format!(
                "let {var}: f32 = tri_at(cbase + {}u * cpc, ix, iy, iz, ccx, s, tx, ty, tz);",
                16 + i
            ));
            Ok(var)
        }
        AstNode::Constant(_) => constant::emit(node, ctx),
        AstNode::InputX | AstNode::InputY | AstNode::InputZ => coordinate::emit(node, ctx),
        AstNode::Add(_, _)
        | AstNode::Sub(_, _)
        | AstNode::Mul(_, _)
        | AstNode::Div(_, _)
        | AstNode::Min(_, _)
        | AstNode::Max(_, _)
        | AstNode::FloorDiv(_, _) => binary::emit(node, ctx),
        AstNode::Abs(_) | AstNode::Square(_) | AstNode::Cube(_) | AstNode::Sqrt(_) => {
            unary::emit(node, ctx)
        }
        AstNode::Squeeze(x) => {
            let v = emit_node(x, ctx)?;
            let var = ctx.fresh_var("sq");
            ctx.emit(format!("let {var}: f32 = squeeze({v});"));
            Ok(var)
        }
        AstNode::SimplexNoise2D { .. } | AstNode::SimplexNoise3D { .. } => {
            noise_simplex::emit(node, ctx)
        }
        AstNode::InterpolatedNoiseSampler { .. } => noise_interpolated::emit(node, ctx),
        AstNode::Shift { .. } | AstNode::ShiftedNoise { .. } => shift::emit(node, ctx),
        AstNode::WeirdScaledSampler { mapper, input, noise } => {
            emit_weird_scaled(ctx, *mapper, input, noise)
        }
        AstNode::InterpNoiseSampler {
            xz_scale, y_scale, xz_factor, y_factor, smear,
            lower_base, lower_count, upper_base, upper_count,
            interp_base, interp_count,
        } => {
            let var = ctx.fresh_var("ins");
            // Java evaluates this sampler in double precision: in particular
            // `blockCoord * (684.412 * xzScale)` reaches ~5e9 at large world
            // positions, where narrowing to f32 destroys the fractional
            // coordinate and shifts the Perlin lattice. Ship the scale-derived
            // constants as f32 hi/lo pairs so WGSL can recover the fractional
            // part with double-float arithmetic before entering the f32
            // Perlin core.
            let split = |v: f64| -> (f32, f32) {
                let hi = v as f32;
                let lo = (v - hi as f64) as f32;
                (hi, lo)
            };
            let sxz = 684.412_f64 * *xz_scale;
            let sy = 684.412_f64 * *y_scale;
            let gx = sxz / *xz_factor;
            let hy = sy / *y_factor;
            let k = (sy * *smear) / *y_factor;
            let smr = sy * *smear;
            let (sxz_hi, sxz_lo) = split(sxz);
            let (sy_hi, sy_lo) = split(sy);
            let (gx_hi, gx_lo) = split(gx);
            let (hy_hi, hy_lo) = split(hy);
            let (k_hi, k_lo) = split(k);
            let (smr_hi, smr_lo) = split(smr);
            ctx.emit(format!(
                "let {var}: f32 = interp_noise_sampler({lb}i, {lc}i, {ub}i, {uc}i, {ib}i, {ic}i, cell_x, cell_y, cell_z, {sxz_hi:.9e}, {sxz_lo:.9e}, {sy_hi:.9e}, {sy_lo:.9e}, {gx_hi:.9e}, {gx_lo:.9e}, {hy_hi:.9e}, {hy_lo:.9e}, {k_hi:.9e}, {k_lo:.9e}, {smr_hi:.9e}, {smr_lo:.9e});",
                lb = lower_base, lc = lower_count,
                ub = upper_base, uc = upper_count,
                ib = interp_base, ic = interp_count,
            ));
            Ok(var)
        }
        AstNode::Beardifier { .. } => beardifier::emit(node, ctx),
        AstNode::Spline { .. } => spline::emit(node, ctx),
        AstNode::RangeChoice { .. } => range_choice::emit(node, ctx),
        AstNode::IntervalSelect { .. } => interval_select::emit(node, ctx),
        AstNode::YClampedGradient { .. } => y_clamped_gradient::emit(node, ctx),
        AstNode::CacheFlat(_) | AstNode::Cache2D(_) | AstNode::CacheInterpolated(_) => {
            cache_like::emit(node, ctx)
        }
        AstNode::EndIslands { .. } => end_islands::emit(node, ctx),
        AstNode::FindTopSurface { .. } => find_top_surface::emit(node, ctx),
        AstNode::Aquifer { .. } => aquifer::emit(node, ctx),
        AstNode::BiomeTree { .. } => biome_tree::emit(node, ctx),
        AstNode::ExternalInput { .. } => external_input::emit(node, ctx),
        AstNode::Root(_) => unreachable!("Root should be handled by root::emit"),
    };

    if let (Some(k), Ok(v)) = (memo_key, &result) {
        ctx.memo_put(k, v.clone());
    }
    result
}
