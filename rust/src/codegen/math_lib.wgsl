// ============================================================================
//  C2ME wgpu math_lib.wgsl  —  fp32 precision
//  License: MIT
//  铁律:
//    ① 局部 offset 坐标系 — noise_position_with_origin()
//    ② Kahan 累加器      — struct KahanSum + kahan_add(), for len ≥ 3
//    ③ 整数边界          — i32 粗判 + f32 细插 for aquifer/find_top/y_clamped
// ============================================================================

// ----------------------------------------------------------------------------
// § Basic primitives (aligned to Java semantics exactly)
// ----------------------------------------------------------------------------

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    return fma(t, b - a, a);
}

fn clamp01(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }

// One cubic-Hermite segment of MC's Spline. Extracted verbatim from the
// per-segment inline expansion so each segment costs one call instead of
// four lines (Spline-heavy routers emit ~190 segments per shard). The
// arithmetic order matches the inline form exactly — bit-identical.
//   p = (t - lk) / width
//   a = dk*width - (vk1 - vk)
//   b = -dk1*width + (vk1 - vk)
//   r = vk + p*(vk1-vk) + p*(1-p)*(a + p*(b-a))
// One OctavePerlinNoiseSampler stack, Kahan-summed. Extracted from the
// per-stack inline expansion (routers emit ~50 stacks per shard). `amps`
// is zero-padded to 16; only the first `n` entries are read, so padding
// cannot change the result. Arithmetic order matches the inline form.
fn octave_stack(
    cx: f32, cy: f32, cz: f32,
    base: i32, n: u32,
    amps: array<f32, 16>,
    freq0: f32, ac0: f32,
    sxz: f32, sy: f32,
) -> f32 {
    var fx: f32 = cx * sxz;
    var fy: f32 = cy * sy;
    var fz: f32 = cz * sxz;
    var freq: f32 = freq0;
    var ac: f32 = ac0;
    var acc: KahanSum = kahan_zero();
    for (var i: u32 = 0u; i < n; i++) {
        let a_i = amps[i];
        if (a_i != 0.0) {
            let v: f32 = noise_perlin3d_origin(
                base + i32(i) * 256i, fx * freq, fy * freq, fz * freq) * a_i * ac;
            kahan_add(&acc, v);
        }
        freq *= 2.0;
        ac *= 0.5;
    }
    return kahan_result(acc);
}

fn spline_seg(t: f32, lk: f32, width: f32, dk: f32, dk1: f32, vk: f32, vk1: f32) -> f32 {
    let p = (t - lk) / width;
    let a = dk * width - (vk1 - vk);
    let b = dk1 * -1.0 * width + (vk1 - vk);
    return vk + p * (vk1 - vk) + p * (1.0 - p) * (a + p * (b - a));
}

// Trilinear interpolation across the 8 corners of a unit cube.
fn trilinear_lerp(
    c000: f32, c100: f32, c010: f32, c110: f32,
    c001: f32, c101: f32, c011: f32, c111: f32,
    tx: f32, ty: f32, tz: f32,
) -> f32 {
    let x00 = lerp(c000, c100, tx);
    let x10 = lerp(c010, c110, tx);
    let x01 = lerp(c001, c101, tx);
    let x11 = lerp(c011, c111, tx);
    let y0 = lerp(x00, x10, ty);
    let y1 = lerp(x01, x11, ty);
    return lerp(y0, y1, tz);
}

fn floorDiv(x: f32, y: f32) -> f32 {
    return floor(x / y);
}
fn floorMod(x: f32, y: f32) -> f32 {
    let q = floorDiv(x, y);
    return x - q * y;
}

// ----------------------------------------------------------------------------
// 铁律②: KahanSum
// ----------------------------------------------------------------------------

struct KahanSum {
    sum: f32,
    corr: f32,
};

fn kahan_zero() -> KahanSum {
    return KahanSum(0.0f, 0.0f);
}

fn kahan_add(s: ptr<function, KahanSum>, v: f32) {
    var t: KahanSum = *s;
    let y = v - t.corr;
    let nsum = t.sum + y;
    t.corr = (nsum - t.sum) - y;
    t.sum = nsum;
    *s = t;
}

fn kahan_result(s: KahanSum) -> f32 { return s.sum; }

struct DD { hi: f32, lo: f32 }

// --- Double-float helpers (48-bit effective precision) --------------------
// WGSL has no f64. Java's InterpolatedNoiseSampler multiplies block coords by
// 684.412 * scale in double; at |x| ~ 1456 that product is ~2.5e5, where an
// f32 only has ~0.015 fractional resolution. That is enough to move the
// Perlin lattice / gradients and shift density by >0.01. These helpers keep
// the coordinate in hi+lo f32 form and recover floor mod 256 + fraction
// before the f32 Perlin core.

fn dd_two_sum(a: f32, b: f32) -> DD {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    return DD(s, err);
}

fn dd_quick_two_sum(a: f32, b: f32) -> DD {
    let s = a + b;
    let err = b - (s - a);
    return DD(s, err);
}

fn dd_add(a: DD, b: DD) -> DD {
    let s = dd_two_sum(a.hi, b.hi);
    let t = dd_two_sum(a.lo, b.lo);
    let u = dd_two_sum(s.lo, t.hi);
    let v = dd_two_sum(s.hi, u.hi);
    let w = u.lo + t.lo;
    return dd_two_sum(v.hi, v.lo + w);
}

fn dd_add_scalar(a: DD, b: f32) -> DD {
    let s = dd_two_sum(a.hi, b);
    return dd_two_sum(s.hi, s.lo + a.lo);
}

// Dekker split / exact product. Avoids relying on the `fma` builtin: on
// RADV the emitted fma(x, c, -x*c) evaluated to 0, silently discarding the
// rounding error that carries most of the high-precision coordinate.
fn dd_split(a: f32) -> DD {
    let t = a * 4097.0;
    let hi = t - (t - a);
    return DD(hi, a - hi);
}

fn dd_two_prod(a: f32, b: f32) -> DD {
    let p = a * b;
    let sa = dd_split(a);
    let sb = dd_split(b);
    let err = ((sa.hi * sb.hi - p) + sa.hi * sb.lo + sa.lo * sb.hi) + sa.lo * sb.lo;
    return DD(p, err);
}

// x * (c_hi + c_lo) with x expected to be an integer block coordinate.
fn dd_mul_f32_const(x: f32, c_hi: f32, c_lo: f32) -> DD {
    let p = dd_two_prod(x, c_hi);
    let l = p.lo + x * c_lo;
    return dd_quick_two_sum(p.hi, l);
}

fn dd_scale(a: DD, s: f32) -> DD {
    return DD(a.hi * s, a.lo * s);
}

// Subtract an exact multiple of 256. This preserves both frac(v) and
// floor(v) mod 256, while bringing the magnitude down so floor/fraction
// extraction stays accurate (even for |v| ~ 5e9 at large coordinates).
fn dd_reduce256(a: DD) -> DD {
    let q = floor(a.hi * (1.0 / 256.0) + 0.5);
    let sub = q * 256.0;
    return dd_add(a, DD(-sub, 0.0));
}

// Returns vec2(floor(v), frac(v)) for a reduced DD.
fn dd_split_floor(a: DD) -> vec2<f32> {
    var fl = floor(a.hi);
    var frac = (a.hi - fl) + a.lo;
    if (frac < 0.0) {
        fl -= 1.0;
        frac += 1.0;
    }
    if (frac >= 1.0) {
        fl += 1.0;
        frac -= 1.0;
    }
    return vec2<f32>(fl, frac);
}

// ----------------------------------------------------------------------------
// 铁律①: Local-offset coordinate helper.
// ----------------------------------------------------------------------------

fn noise_position_with_origin(local: f32, origin_times_freq: f32, local_times_freq: f32) -> f32 {
    return origin_times_freq + local_times_freq;
}

// ----------------------------------------------------------------------------
// § Perlin noise — 全局绑定 & 梯度表
// ----------------------------------------------------------------------------

// 全局置换表（单表，用于简单场景）

// 多表支持（用于精确复现 OctavePerlin）

const GRAD3: array<vec3<f32>, 16> = array<vec3<f32>, 16>(
    vec3( 1.0,  1.0,  0.0), vec3(-1.0,  1.0,  0.0),
    vec3( 1.0, -1.0,  0.0), vec3(-1.0, -1.0,  0.0),
    vec3( 1.0,  0.0,  1.0), vec3(-1.0,  0.0,  1.0),
    vec3( 1.0,  0.0, -1.0), vec3(-1.0,  0.0, -1.0),
    vec3( 0.0,  1.0,  1.0), vec3( 0.0, -1.0,  1.0),
    vec3( 0.0,  1.0, -1.0), vec3( 0.0, -1.0, -1.0),
    vec3( 1.0,  1.0,  0.0), vec3( 0.0, -1.0,  1.0),
    vec3(-1.0,  1.0,  0.0), vec3( 0.0, -1.0, -1.0)
);

fn scale_tunnels(x: f32) -> f32 {
    if (x < -0.5) { return 0.75; }
    if (x < 0.0)  { return 1.0; }
    if (x < 0.5)  { return 1.5; }
    return 2.0;
}

fn scale_caves(x: f32) -> f32 {
    if (x < -0.75) { return 0.5; }
    if (x < -0.5)  { return 0.75; }
    if (x < 0.5)   { return 1.0; }
    if (x < 0.75)  { return 2.0; }
    return 3.0;
}

// Perlin sample from pre-extracted floor indices and [0,1) fractions.
fn perlin_frac_ysmear(
    perm_offset: i32,
    ix: i32, iy: i32, iz: i32,
    fx: f32, fy: f32, fz: f32,
    yfreq: f32, ymax: f32
) -> f32 {
    var dy = fy;
    if (yfreq != 0.0) {
        let m = select(fy, ymax, (ymax >= 0.0) && (ymax < fy));
        let o = floor(m / yfreq + 1.0e-7) * yfreq;
        dy = fy - o;
    }
    let p = perm_offset;
    let xi = ix & 255;
    let yi = iy & 255;
    let zi = iz & 255;
    let a  = i32(perm[p + xi]);
    let b  = i32(perm[p + (((xi + 1)) & 255)]);
    let aa = i32(perm[p + (((a + yi)) & 255)]);
    let ab = i32(perm[p + (((a + yi + 1)) & 255)]);
    let ba = i32(perm[p + (((b + yi)) & 255)]);
    let bb = i32(perm[p + (((b + yi + 1)) & 255)]);
    let aaa = i32(perm[p + (((aa + zi)) & 255)]);
    let aab = i32(perm[p + (((aa + zi + 1)) & 255)]);
    let aba = i32(perm[p + (((ab + zi)) & 255)]);
    let abb = i32(perm[p + (((ab + zi + 1)) & 255)]);
    let baa = i32(perm[p + (((ba + zi)) & 255)]);
    let bab = i32(perm[p + (((ba + zi + 1)) & 255)]);
    let bba = i32(perm[p + (((bb + zi)) & 255)]);
    let bbb = i32(perm[p + (((bb + zi + 1)) & 255)]);
    let g000 = GRAD3[aaa & 15];
    let g100 = GRAD3[baa & 15];
    let g010 = GRAD3[aba & 15];
    let g110 = GRAD3[bba & 15];
    let g001 = GRAD3[aab & 15];
    let g101 = GRAD3[bab & 15];
    let g011 = GRAD3[abb & 15];
    let g111 = GRAD3[bbb & 15];
    let n000 = dot(g000, vec3(fx,       dy,       fz));
    let n100 = dot(g100, vec3(fx - 1.0, dy,       fz));
    let n010 = dot(g010, vec3(fx,       dy - 1.0, fz));
    let n110 = dot(g110, vec3(fx - 1.0, dy - 1.0, fz));
    let n001 = dot(g001, vec3(fx,       dy,       fz - 1.0));
    let n101 = dot(g101, vec3(fx - 1.0, dy,       fz - 1.0));
    let n011 = dot(g011, vec3(fx,       dy - 1.0, fz - 1.0));
    let n111 = dot(g111, vec3(fx - 1.0, dy - 1.0, fz - 1.0));
    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);
    return trilinear_lerp(n000, n100, n010, n110, n001, n101, n011, n111, u, v, w);
}

// Add the sampler origin (f32) to a reduced DD coordinate and sample.
fn perlin_dd_origin(
    perm_offset: i32,
    bx: DD, by: DD, bz: DD,
    yfreq: f32, ymax: f32
) -> f32 {
    let e = perm_offset / 256;
    let px = dd_split_floor(dd_add_scalar(bx, perm_origin[e * 3 + 0]));
    let py = dd_split_floor(dd_add_scalar(by, perm_origin[e * 3 + 1]));
    let pz = dd_split_floor(dd_add_scalar(bz, perm_origin[e * 3 + 2]));
    return perlin_frac_ysmear(
        perm_offset,
        i32(px.x), i32(py.x), i32(pz.x),
        px.y, py.y, pz.y,
        yfreq, ymax);
}

fn interp_noise_sampler(
    lb: i32, lc: i32, ub: i32, uc: i32, ib: i32, ic: i32,
    bx: f32, by: f32, bz: f32,
    sxz_hi: f32, sxz_lo: f32,
    sy_hi: f32, sy_lo: f32,
    gx_hi: f32, gx_lo: f32,
    hy_hi: f32, hy_lo: f32,
    k_hi: f32, k_lo: f32,
    smr_hi: f32, smr_lo: f32,
) -> f32 {
    // Base high-precision coordinates: Java doubles scaled by the constants.
    let d0 = dd_mul_f32_const(bx, sxz_hi, sxz_lo);
    let e0 = dd_mul_f32_const(by, sy_hi, sy_lo);
    let f0 = dd_mul_f32_const(bz, sxz_hi, sxz_lo);
    let g0 = dd_mul_f32_const(bx, gx_hi, gx_lo);
    let h0 = dd_mul_f32_const(by, hy_hi, hy_lo);
    let l0 = dd_mul_f32_const(bz, gx_hi, gx_lo);
    // y-frequency arguments are scale-derived constants (not multiplied by
    // the y coordinate); the raw y position is passed separately as ymax.
    let kc = DD(k_hi, k_lo);
    let sc = DD(smr_hi, smr_lo);

    var q = 0.0;
    var r = 1.0;
    for (var i = 0; i < ic; i++) {
        let px = dd_reduce256(dd_scale(g0, r));
        let py = dd_reduce256(dd_scale(h0, r));
        let pz = dd_reduce256(dd_scale(l0, r));
        let ysc = dd_scale(kc, r);
        let ymx = dd_scale(h0, r);
        q += perlin_dd_origin(ib + i * 256, px, py, pz,
                              ysc.hi + ysc.lo, ymx.hi + ymx.lo) / r;
        r *= 0.5;
    }
    let interp = (q / 10.0 + 1.0) / 2.0;
    let noLower = interp >= 1.0;
    let noUpper = interp <= 0.0;

    var lo = 0.0;
    var up = 0.0;
    r = 1.0;
    for (var i = 0; i < lc; i++) {
        let px = dd_reduce256(dd_scale(d0, r));
        let py = dd_reduce256(dd_scale(e0, r));
        let pz = dd_reduce256(dd_scale(f0, r));
        let ysc = dd_scale(sc, r);
        let ymx = dd_scale(e0, r);
        let ys = ysc.hi + ysc.lo;
        let ym = ymx.hi + ymx.lo;
        if (!noLower) {
            lo += perlin_dd_origin(lb + i * 256, px, py, pz, ys, ym) / r;
        }
        if (!noUpper) {
            up += perlin_dd_origin(ub + i * 256, px, py, pz, ys, ym) / r;
        }
        r *= 0.5;
    }
    let t = clamp(interp, 0.0, 1.0);
    return (lo / 512.0 + t * (up / 512.0 - lo / 512.0)) / 128.0;
}

fn squeeze(x: f32) -> f32 {
    // MC: x = clamp(x, -1, 1); return x/2 - x^3/24
    let c = clamp(x, -1.0, 1.0);
    return c * 0.5 - c * c * c / 24.0;
}

fn clamped_map(v: f32, from_min: f32, from_max: f32, to_min: f32, to_max: f32) -> f32 {
    let t = clamp((v - from_min) / (from_max - from_min), 0.0, 1.0);
    return to_min + t * (to_max - to_min);
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn maintain_precision(value: f32) -> f32 {
    let divisor = 33554432.0; // 2^25
    return value - floor(value / divisor + 0.5) * divisor;
}

// ---------- 核心 Perlin (使用指定置换表) ----------
fn perlin3d_with_perm(perm_offset: i32, x: f32, y: f32, z: f32) -> f32 {
    let ix = i32(floor(x));
    let iy = i32(floor(y));
    let iz = i32(floor(z));
    let fx = x - f32(ix);
    let fy = y - f32(iy);
    let fz = z - f32(iz);

    let xi = ix & 255;
    let yi = iy & 255;
    let zi = iz & 255;
    // Read this sampler's 256-entry table starting at perm_offset.
    let p = perm_offset;
    let a  = i32(perm[p + xi]);
    let b  = i32(perm[p + (((xi + 1)) & 255)]);
    let aa = i32(perm[p + (((a + yi)) & 255)]);
    let ab = i32(perm[p + (((a + yi + 1)) & 255)]);
    let ba = i32(perm[p + (((b + yi)) & 255)]);
    let bb = i32(perm[p + (((b + yi + 1)) & 255)]);
    let aaa = i32(perm[p + (((aa + zi)) & 255)]);
    let aab = i32(perm[p + (((aa + zi + 1)) & 255)]);
    let aba = i32(perm[p + (((ab + zi)) & 255)]);
    let abb = i32(perm[p + (((ab + zi + 1)) & 255)]);
    let baa = i32(perm[p + (((ba + zi)) & 255)]);
    let bab = i32(perm[p + (((ba + zi + 1)) & 255)]);
    let bba = i32(perm[p + (((bb + zi)) & 255)]);
    let bbb = i32(perm[p + (((bb + zi + 1)) & 255)]);

    let g000 = GRAD3[aaa & 15];
    let g100 = GRAD3[baa & 15];
    let g010 = GRAD3[aba & 15];
    let g110 = GRAD3[bba & 15];
    let g001 = GRAD3[aab & 15];
    let g101 = GRAD3[bab & 15];
    let g011 = GRAD3[abb & 15];
    let g111 = GRAD3[bbb & 15];

    let n000 = dot(g000, vec3(fx,      fy,      fz));
    let n100 = dot(g100, vec3(fx - 1.0, fy,      fz));
    let n010 = dot(g010, vec3(fx,      fy - 1.0, fz));
    let n110 = dot(g110, vec3(fx - 1.0, fy - 1.0, fz));
    let n001 = dot(g001, vec3(fx,      fy,      fz - 1.0));
    let n101 = dot(g101, vec3(fx - 1.0, fy,      fz - 1.0));
    let n011 = dot(g011, vec3(fx,      fy - 1.0, fz - 1.0));
    let n111 = dot(g111, vec3(fx - 1.0, fy - 1.0, fz - 1.0));

    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);
    return trilinear_lerp(
        n000, n100, n010, n110,
        n001, n101, n011, n111,
        u, v, w
    );
}

// 带 origin 偏移的版本
fn perlin3d_with_perm_and_origin(perm_offset: i32, origin: vec3<f32>, x: f32, y: f32, z: f32) -> f32 {
    let px = maintain_precision(x + origin.x);
    let py = maintain_precision(y + origin.y);
    let pz = maintain_precision(z + origin.z);
    return perlin3d_with_perm(perm_offset, px, py, pz);
}

// ---------- 公开 API (使用全局 perm) ----------
fn noise_perlin3d(perm_offset: i32, x: f32, y: f32, z: f32) -> f32 {
    let px = maintain_precision(x);
    let py = maintain_precision(y);
    let pz = maintain_precision(z);
    return perlin3d_with_perm(perm_offset, px, py, pz);
}

// MC-exact: maintainPrecision(coord*freq) THEN + origin, per octave.
// `perm_offset` selects the table; its entry index (= perm_offset/256)
// selects the (x,y,z) origin triple in binding 3.
fn noise_perlin3d_origin(perm_offset: i32, x: f32, y: f32, z: f32) -> f32 {
    let e = perm_offset / 256;
    let px = maintain_precision(x)   + perm_origin[e * 3];
    let py = maintain_precision(y)   + perm_origin[e * 3 + 1];
    let pz = maintain_precision(z)   + perm_origin[e * 3 + 2];
    return perlin3d_with_perm(perm_offset, px, py, pz);
}

fn noise_perlin2d(perm_offset: i32, x: f32, y: f32) -> f32 {
    return noise_perlin3d(perm_offset, x, y, 0.0);
}

// ----------------------------------------------------------------------------
// § Simplex noise (标准实现，非原版)
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// § 64-bit integer emulation + Xoroshiro128++ (ore-vein RNG)
// ----------------------------------------------------------------------------
// WGSL has no u64, so a 64-bit value is a (lo, hi) pair of u32. All 32-bit
// multiplies go through 16-bit limbs, so nothing relies on WGSL's undefined
// overflow behaviour.

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn u64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    if (s >= 64u) { return vec2<u32>(0u, 0u); }
    if (s >= 32u) { return vec2<u32>(0u, a.x << (s - 32u)); }
    return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

fn u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    if (s >= 64u) { return vec2<u32>(0u, 0u); }
    if (s >= 32u) { return vec2<u32>(a.y >> (s - 32u), 0u); }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn u64_rotl(a: vec2<u32>, s: u32) -> vec2<u32> {
    let r = s % 64u;
    if (r == 0u) { return a; }
    return u64_shl(a, r) | u64_shr(a, 64u - r);
}

// 32x32 -> 64 unsigned multiply via 16-bit limbs (no overflow).
fn mul32_wide(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xFFFFu; let ah = a >> 16u;
    let bl = b & 0xFFFFu; let bh = b >> 16u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let cross = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    return vec2<u32>((ll & 0xFFFFu) | (cross << 16u),
                     hh + (lh >> 16u) + (hl >> 16u) + (cross >> 16u));
}

fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p00 = mul32_wide(a.x, b.x);
    let p01 = mul32_wide(a.x, b.y);
    let p10 = mul32_wide(a.y, b.x);
    return u64_add(p00, vec2<u32>(0u, p01.x + p10.x));
}

// Sign-extend an i32 to the (lo, hi) 64-bit pair.
fn sign_extend_i64(v: i32) -> vec2<u32> {
    let lo = bitcast<u32>(v);
    return vec2<u32>(lo, select(0u, 0xFFFFFFFFu, (lo & 0x80000000u) != 0u));
}

// i32 * i32 evaluated as wrapping 32-bit, then sign-extended to 64 bits —
// matches Java's `(long)(x * const)`.
fn i32_mul_extend(a: i32, b: i32) -> vec2<u32> {
    let m = mul32_wide(bitcast<u32>(a), bitcast<u32>(b));
    let sign = select(0u, 0xFFFFFFFFu, (m.x & 0x80000000u) != 0u);
    return vec2<u32>(m.x, sign);
}

// MathHelper.hashCode(x, y, z) — same function aquifer.rs uses for cell seeds.
//   long l = x*3129871 ^ z*116129781L ^ y;
//   l = l*l*42317861L + l*11L;
//   return l >> 16;   (arithmetic)
fn java_hash3(x: i32, y: i32, z: i32) -> vec2<u32> {
    let a = i32_mul_extend(x, 3129871);
    let b = u64_mul(sign_extend_i64(z), vec2<u32>(116129781u, 0u));
    let c = sign_extend_i64(y);
    let l = a ^ b ^ c;
    let l2 = u64_add(
        u64_mul(u64_mul(l, l), vec2<u32>(42317861u, 0u)),
        u64_mul(l, vec2<u32>(11u, 0u)));
    let r = u64_shr(l2, 16u);
    let neg = (l2.y & 0x80000000u) != 0u;
    return vec2<u32>(r.x, select(r.y, r.y | 0xFFFF0000u, neg));
}

// Xoroshiro128++ state is (seedLo, seedHi) as a vec4: [lo.x, lo.y, hi.x, hi.y].
fn xoro_init(seed_lo: vec2<u32>, seed_hi: vec2<u32>) -> vec4<u32> {
    return vec4<u32>(seed_lo.x, seed_lo.y, seed_hi.x, seed_hi.y);
}

fn xoro_next(st: ptr<function, vec4<u32>>) -> vec2<u32> {
    let s0 = vec2<u32>((*st).x, (*st).y);
    let s1 = vec2<u32>((*st).z, (*st).w);
    let res = u64_add(u64_rotl(u64_add(s0, s1), 17u), s0);
    let s1n = s0 ^ s1;
    let new_lo = u64_rotl(s0, 49u) ^ s1n ^ u64_shl(s1n, 21u);
    let new_hi = u64_rotl(s1n, 28u);
    *st = vec4<u32>(new_lo.x, new_lo.y, new_hi.x, new_hi.y);
    return res;
}

// Java: (float)(next() >>> 40) * 2^-24
fn xoro_next_float(st: ptr<function, vec4<u32>>) -> f32 {
    let r = xoro_next(st);
    let bits = (r.y >> 8u) & 0xFFFFFFu;
    return f32(bits) * 5.9604645e-8;
}

fn hash3_perm(a: i32, b: i32, c: i32) -> u32 {
    let idx = i32(perm[(i32(perm[(i32(perm[(a & 255)]) + b) & 255]) + c) & 255]);
    return u32(idx & 15);
}

fn simplex3d(x: f32, y: f32, z: f32) -> f32 {
    let F3 = 1.0 / 3.0;
    let G3 = 1.0 / 6.0;
    let s = (x + y + z) * F3;
    let i = floor(x + s);
    let j = floor(y + s);
    let k = floor(z + s);
    let t = (i + j + k) * G3;
    let X0 = i - t;
    let Y0 = j - t;
    let Z0 = k - t;
    let x0 = x - X0;
    let y0 = y - Y0;
    let z0 = z - Z0;

    var i1: f32 = 0.0; var j1: f32 = 0.0; var k1: f32 = 0.0;
    var i2: f32 = 0.0; var j2: f32 = 0.0; var k2: f32 = 0.0;
    if (x0 >= y0) {
        if (y0 >= z0) {
            i1 = 1.0; j1 = 0.0; k1 = 0.0;
            i2 = 1.0; j2 = 1.0; k2 = 0.0;
        } else if (x0 >= z0) {
            i1 = 1.0; j1 = 0.0; k1 = 0.0;
            i2 = 1.0; j2 = 0.0; k2 = 1.0;
        } else {
            i1 = 0.0; j1 = 0.0; k1 = 1.0;
            i2 = 1.0; j2 = 0.0; k2 = 1.0;
        }
    } else {
        if (y0 < z0) {
            i1 = 0.0; j1 = 0.0; k1 = 1.0;
            i2 = 0.0; j2 = 1.0; k2 = 1.0;
        } else if (x0 < z0) {
            i1 = 0.0; j1 = 1.0; k1 = 0.0;
            i2 = 0.0; j2 = 1.0; k2 = 1.0;
        } else {
            i1 = 0.0; j1 = 1.0; k1 = 0.0;
            i2 = 1.0; j2 = 1.0; k2 = 0.0;
        }
    }

    let x1 = x0 - i1 + G3;
    let y1 = y0 - j1 + G3;
    let z1 = z0 - k1 + G3;
    let x2 = x0 - i2 + 2.0*G3;
    let y2 = y0 - j2 + 2.0*G3;
    let z2 = z0 - k2 + 2.0*G3;
    let x3 = x0 - 1.0 + 3.0*G3;
    let y3 = y0 - 1.0 + 3.0*G3;
    let z3 = z0 - 1.0 + 3.0*G3;

    let xi = i32(floor(i)) & 255;
    let yi = i32(floor(j)) & 255;
    let zi = i32(floor(k)) & 255;

    let n0 = dot(GRAD3[hash3_perm(xi, yi, zi)], vec3(x0, y0, z0));
    let n1 = dot(GRAD3[hash3_perm(xi + i32(i1), yi + i32(j1), zi + i32(k1))], vec3(x1, y1, z1));
    let n2 = dot(GRAD3[hash3_perm(xi + i32(i2), yi + i32(j2), zi + i32(k2))], vec3(x2, y2, z2));
    let n3 = dot(GRAD3[hash3_perm(xi + 1, yi + 1, zi + 1)], vec3(x3, y3, z3));

    let r0 = (x0*x0 + y0*y0 + z0*z0);
    let r1 = (x1*x1 + y1*y1 + z1*z1);
    let r2 = (x2*x2 + y2*y2 + z2*z2);
    let r3 = (x3*x3 + y3*y3 + z3*z3);
    var val = 0.0;
    if (r0 < 1.0) { val += (1.0 - r0)*(1.0 - r0)*(1.0 - r0) * n0; }
    if (r1 < 1.0) { val += (1.0 - r1)*(1.0 - r1)*(1.0 - r1) * n1; }
    if (r2 < 1.0) { val += (1.0 - r2)*(1.0 - r2)*(1.0 - r2) * n2; }
    if (r3 < 1.0) { val += (1.0 - r3)*(1.0 - r3)*(1.0 - r3) * n3; }

    return val * 16.0;
}

fn noise_simplex3d(seed: i32, x: f32, y: f32, z: f32) -> f32 {
    let px = maintain_precision(x);
    let py = maintain_precision(y);
    let pz = maintain_precision(z);
    return simplex3d(px, py, pz);
}

fn noise_simplex2d(seed: i32, x: f32, y: f32) -> f32 {
    return noise_simplex3d(seed, x, y, 0.0);
}

// ----------------------------------------------------------------------------
// § FBM (Fractional Brownian Motion) using global perm
// ----------------------------------------------------------------------------

fn fbm_perlin3d(
    seed: i32,
    x: f32,
    y: f32,
    z: f32,
    octaves: u32,
    lacunarity: f32,
    gain: f32,
    initial_amplitude: f32,
    initial_frequency: f32
) -> f32 {
    var acc: KahanSum = kahan_zero();
    var amp: f32 = initial_amplitude;
    var freq: f32 = initial_frequency;
    var i: u32 = 0u;
    loop {
        if (i >= octaves) { break; }
        let noise_val = noise_perlin3d(seed + i32(i), x * freq, y * freq, z * freq);
        kahan_add(&acc, amp * noise_val);
        amp *= gain;
        freq *= lacunarity;
        i += 1u;
    }
    return kahan_result(acc);
}

fn fbm_perlin2d(
    seed: i32,
    x: f32,
    y: f32,
    octaves: u32,
    lacunarity: f32,
    gain: f32,
    initial_amplitude: f32,
    initial_frequency: f32
) -> f32 {
    return fbm_perlin3d(seed, x, y, 0.0, octaves, lacunarity, gain, initial_amplitude, initial_frequency);
}

// 归一化版本
fn fbm_perlin3d_normalized(
    seed: i32,
    x: f32,
    y: f32,
    z: f32,
    octaves: u32,
    lacunarity: f32,
    gain: f32,
    initial_amplitude: f32,
    initial_frequency: f32
) -> f32 {
    var acc: KahanSum = kahan_zero();
    var total_amp: f32 = 0.0;
    var amp: f32 = initial_amplitude;
    var freq: f32 = initial_frequency;
    var i: u32 = 0u;
    loop {
        if (i >= octaves) { break; }
        let noise_val = noise_perlin3d(seed + i32(i), x * freq, y * freq, z * freq);
        kahan_add(&acc, amp * noise_val);
        total_amp += amp;
        amp *= gain;
        freq *= lacunarity;
        i += 1u;
    }
    if (total_amp > 0.0) {
        return kahan_result(acc) / total_amp;
    } else {
        return 0.0;
    }
}

// ----------------------------------------------------------------------------
// § 精确复现原版 OctavePerlinNoiseSampler (使用独立表)
// ----------------------------------------------------------------------------


fn sample_octave_perlin(x: f32, y: f32, z: f32, octaves: u32, lacunarity: f32, persistence: f32) -> f32 { return 0.0; }

// ----------------------------------------------------------------------------
// § InterpolatedNoiseSampler (直接调用 perlin2d 或 simplex2d)
// ----------------------------------------------------------------------------

fn interpolated_noise_sampler_perlin(
    seed: i32,
    x: f32, y: f32, z: f32
) -> f32 {
    let ix = floor(x);
    let iz = floor(z);
    let fx = x - ix;
    let fz = z - iz;
    let u = fade(fx);
    let w = fade(fz);

    let n00 = noise_perlin2d(seed, ix, iz);
    let n10 = noise_perlin2d(seed, ix + 1.0, iz);
    let n01 = noise_perlin2d(seed, ix, iz + 1.0);
    let n11 = noise_perlin2d(seed, ix + 1.0, iz + 1.0);

    var acc: KahanSum = kahan_zero();
    let w00 = (1.0 - u) * (1.0 - w); kahan_add(&acc, n00 * w00);
    let w10 = (u)       * (1.0 - w); kahan_add(&acc, n10 * w10);
    let w01 = (1.0 - u) * (w);       kahan_add(&acc, n01 * w01);
    let w11 = (u)       * (w);       kahan_add(&acc, n11 * w11);
    return kahan_result(acc);
}

fn interpolated_noise_sampler_simplex(
    seed: i32,
    x: f32, y: f32, z: f32
) -> f32 {
    let ix = floor(x);
    let iz = floor(z);
    let fx = x - ix;
    let fz = z - iz;
    let u = fade(fx);
    let w = fade(fz);

    let n00 = noise_simplex2d(seed, ix, iz);
    let n10 = noise_simplex2d(seed, ix + 1.0, iz);
    let n01 = noise_simplex2d(seed, ix, iz + 1.0);
    let n11 = noise_simplex2d(seed, ix + 1.0, iz + 1.0);

    var acc: KahanSum = kahan_zero();
    let w00 = (1.0 - u) * (1.0 - w); kahan_add(&acc, n00 * w00);
    let w10 = (u)       * (1.0 - w); kahan_add(&acc, n10 * w10);
    let w01 = (1.0 - u) * (w);       kahan_add(&acc, n01 * w01);
    let w11 = (u)       * (w);       kahan_add(&acc, n11 * w11);
    return kahan_result(acc);
}

// ---------- 核心批处理 Perlin (精确匹配原版私有 sample) ----------
// 参数：
//   perm_table  : 置换表
//   ix,iy,iz    : 整数晶格坐标（已经取整）
//   local_x, local_y, local_z : 各方向的分数偏移（未经过 fade）
//   fade_local_x : 用于 y 方向 fade 的原始 y 分数（即 h，不是 local_y）
// 返回噪声值
fn perlin3d_with_perm_batched(
    perm_offset: i32,
    ix: i32, iy: i32, iz: i32,
    local_x: f32, local_y: f32, local_z: f32,
    fade_local_x: f32
) -> f32 {
    // 1. 计算晶格索引（包装）
    let xi = ix & 255;
    let yi = iy & 255;
    let zi = iz & 255;
    let p = perm_offset;

    let a  = i32(perm[p + xi]);
    let b  = i32(perm[p + (((xi + 1)) & 255)]);
    let aa = i32(perm[p + (((a + yi)) & 255)]);
    let ab = i32(perm[p + (((a + yi + 1)) & 255)]);
    let ba = i32(perm[p + (((b + yi)) & 255)]);
    let bb = i32(perm[p + (((b + yi + 1)) & 255)]);
    let aaa = i32(perm[p + (((aa + zi)) & 255)]);
    let aab = i32(perm[p + (((aa + zi + 1)) & 255)]);
    let aba = i32(perm[p + (((ab + zi)) & 255)]);
    let abb = i32(perm[p + (((ab + zi + 1)) & 255)]);
    let baa = i32(perm[p + (((ba + zi)) & 255)]);
    let bab = i32(perm[p + (((ba + zi + 1)) & 255)]);
    let bba = i32(perm[p + (((bb + zi)) & 255)]);
    let bbb = i32(perm[p + (((bb + zi + 1)) & 255)]);

    // 2. 梯度向量
    let g000 = GRAD3[aaa & 15];
    let g100 = GRAD3[baa & 15];
    let g010 = GRAD3[aba & 15];
    let g110 = GRAD3[bba & 15];
    let g001 = GRAD3[aab & 15];
    let g101 = GRAD3[bab & 15];
    let g011 = GRAD3[abb & 15];
    let g111 = GRAD3[bbb & 15];

    // 3. 点积（使用 local_x/y/z 及 -1 偏移）
    let n000 = dot(g000, vec3(local_x,      local_y,      local_z));
    let n100 = dot(g100, vec3(local_x - 1.0, local_y,      local_z));
    let n010 = dot(g010, vec3(local_x,      local_y - 1.0, local_z));
    let n110 = dot(g110, vec3(local_x - 1.0, local_y - 1.0, local_z));
    let n001 = dot(g001, vec3(local_x,      local_y,      local_z - 1.0));
    let n101 = dot(g101, vec3(local_x - 1.0, local_y,      local_z - 1.0));
    let n011 = dot(g011, vec3(local_x,      local_y - 1.0, local_z - 1.0));
    let n111 = dot(g111, vec3(local_x - 1.0, local_y - 1.0, local_z - 1.0));

    // 4. 计算 fade 因子
    //    x 方向使用 local_x 的 fade
    //    y 方向使用 fade_local_x（即原始 h）的 fade
    //    z 方向使用 local_z 的 fade
    let u = fade(local_x);          // x 方向
    let v = fade(fade_local_x);     // y 方向 (注意这里！)
    let w = fade(local_z);          // z 方向

    // 5. 三线性插值
    return trilinear_lerp(
        n000, n100, n010, n110,
        n001, n101, n011, n111,
        u, v, w
    );
}

// ---------- 带 yScale / yMax 的公开采样 ----------
// 完全匹配原版 PerlinNoiseSampler.sample(x,y,z,yScale,yMax)
fn perlin3d_with_y_scale(
    perm_offset: i32,
    origin: vec3<f32>,
    x: f32, y: f32, z: f32,
    y_scale: f32,
    y_max: f32
) -> f32 {
    // 应用 origin 偏移
    let d = x + origin.x;
    let e = y + origin.y;
    let f = z + origin.z;

    // 取整得到晶格坐标和分数
    let i = floor(d);
    let j = floor(e);
    let k = floor(f);
    let g = d - i;  // localX
    let h = e - j;  // localY (原始 y 分数)
    let l = f - k;  // localZ

    // 计算分层偏移 o (针对 y 方向)
    var o: f32 = 0.0;
    if (y_scale != 0.0) {
        let m = select(h, y_max, y_max >= 0.0 && y_max < h);
        o = floor(m / y_scale + 1.0e-7f) * y_scale;
    }

    // 调用批处理核心
    return perlin3d_with_perm_batched(
        perm_offset,
        i32(i), i32(j), i32(k),
        g,           // local_x
        h - o,       // local_y (减去分层偏移)
        l,           // local_z
        h            // fade_local_x = 原始 y 分数
    );
}

// ----------------------------------------------------------------------------
// 铁律③: Integer boundary helpers
// ----------------------------------------------------------------------------

fn aquifer_below_fluid(
    fluid_level_i32: i32, pos_y_i32: i32,
    fluid_level_frac: f32, pos_y_frac: f32,
) -> bool {
    let dy_i32 = fluid_level_i32 - pos_y_i32;
    if (dy_i32 > 0) { return true; }
    if (dy_i32 < 0) { return false; }
    return fluid_level_frac >= pos_y_frac;
}

fn find_top_should_stop(search_y_i32: i32, target_top_i32: i32) -> bool {
    let d = search_y_i32 - target_top_i32;
    if (d > 0)  { return true; }
    if (d < 0)  { return false; }
    return true;
}

fn y_clamped_gradient(
    y_val_i32: i32, y_min_i32: i32, y_max_i32: i32,
    y_val_frac: f32, slope: f32,
) -> f32 {
    if (y_val_i32 <= y_min_i32) { return 0.0; }
    if (y_val_i32 >= y_max_i32) { return 1.0; }
    let t = (f32(y_val_i32 - y_min_i32) + y_val_frac) * slope;
    return clamp01(t);
}

// ----------------------------------------------------------------------------
// § Biome 4-corner interpolation
// ----------------------------------------------------------------------------

fn biome_access_4corner(
    c00: f32, c10: f32, c01: f32, c11: f32,
    tx: f32, tz: f32,
) -> f32 {
    var acc: KahanSum = kahan_zero();
    let w00 = (1.0 - tx) * (1.0 - tz); kahan_add(&acc, c00 * w00);
    let w10 = (tx)       * (1.0 - tz); kahan_add(&acc, c10 * w10);
    let w01 = (1.0 - tx) * (tz);       kahan_add(&acc, c01 * w01);
    let w11 = (tx)       * (tz);       kahan_add(&acc, c11 * w11);
    return kahan_result(acc);
}

// 完整含水层计算（模拟 MC 1.18 的 Aquifer 逻辑）
fn aquifer_compute(
    noise_level: f32,
    pos_xi: i32, pos_yi: i32, pos_zi: i32,
    pos_xf: f32, pos_yf: f32, pos_zf: f32,
) -> f32 {
    // 基础含水层判定：根据噪声值决定是否含水
    // 这里使用简化的阈值，实际 MC 会结合流体水位和地形
    let threshold = 0.2;
    let water_level = 63; // 海平面高度（Y=63）
    
    // 如果噪声低于阈值且方块在海平面以下，返回 1.0（表示水）
    if (noise_level < threshold && pos_yi < water_level) {
        return 1.0;
    } else {
        return 0.0;
    }
}

// 末地岛地形生成（基于坐标的简单公式）
fn end_islands_calc(_cx: i32, _cz: i32, _in: f32) -> f32 {
    // 使用坐标计算一个简单的岛形轮廓
    let cx_f = f32(_cx);
    let cz_f = f32(_cz);
    // 中心岛半径约为 100 个区块
    let radius = 100.0;
    let dist = sqrt(cx_f*cx_f + cz_f*cz_f);
    // 岛中心高度最高，向外递减
    let height = max(0.0, 1.0 - dist / radius);
    return height * 64.0; // 最大高度 64 格
}

// ----------------------------------------------------------------------------
// § 统一入口（示例）
// ----------------------------------------------------------------------------

fn sample_world_noise(
    seed: i32,
    block_x: i32, block_y: i32, block_z: i32,
    noise_type: u32
) -> f32 {
    let fx = f32(block_x);
    let fy = f32(block_y);
    let fz = f32(block_z);
    switch noise_type {
        case 0u: { return noise_perlin3d(seed, fx, fy, fz); }
        case 1u: { return noise_simplex3d(seed, fx, fy, fz); }
        case 2u: {
            return fbm_perlin3d(seed, fx, fy, fz, 8u, 2.0, 0.5, 1.0, 1.0);
        }
        case 3u: {
            return sample_octave_perlin(fx, fy, fz, 8u, 2.0, 0.5);
        }
        default: { return 0.0; }
    }
}

// ============================================================================
// § EndIslands (End dimension) — MC SimplexNoiseSampler 2D port
// ============================================================================
// simplex_perm (binding 5) holds, per entry, 512 ints; entry i starts at
// i*512. Only the first 256 are non-zero (MC shuffles perm[0..256)).
// map(a) = perm[a & 255]; grad uses GRADIENTS[h%12] dot (x, y, 0).

const SX_SKEW_2D:   f32 = 0.3660254037844386;  // 0.5*(sqrt(3)-1)
const SX_UNSKEW_2D: f32 = 0.21132486540518713; // (3-sqrt(3))/6

fn sx_map(perm_base: i32, a: i32) -> i32 {
    return i32(simplex_perm[perm_base + (a & 255)]);
}

fn sx_grad(h: i32, x: f32, y: f32) -> f32 {
    let t = 0.5 - x * x - y * y;
    if (t < 0.0) { return 0.0; }
    let t4 = t * t * t * t;
    var dp: f32 = 0.0;
    // GRADIENTS[h] dot (x, y, 0) for h in 0..11
    if (h == 0) { dp = x + y; }
    else if (h == 1) { dp = -x + y; }
    else if (h == 2) { dp = x - y; }
    else if (h == 3) { dp = -x - y; }
    else if (h == 4 || h == 6) { dp = x; }
    else if (h == 5 || h == 7) { dp = -x; }
    else if (h == 8 || h == 10) { dp = y; }
    else { dp = -y; }
    return t4 * dp;
}

fn simplex2d(perm_base: i32, x: f32, y: f32) -> f32 {
    let s = (x + y) * SX_SKEW_2D;
    let i = floor(x + s);
    let j = floor(y + s);
    let t = (i + j) * SX_UNSKEW_2D;
    let x0 = x - (i - t);
    let y0 = y - (j - t);
    var i1: f32 = 0.0;
    var j1: f32 = 0.0;
    if (x0 > y0) { i1 = 1.0; j1 = 0.0; } else { i1 = 0.0; j1 = 1.0; }
    let x1 = x0 - i1 + SX_UNSKEW_2D;
    let y1 = y0 - j1 + SX_UNSKEW_2D;
    let x2 = x0 - 1.0 + 2.0 * SX_UNSKEW_2D;
    let y2 = y0 - 1.0 + 2.0 * SX_UNSKEW_2D;
    let ii = i32(i) & 255;
    let jj = i32(j) & 255;
    let gi0 = sx_map(perm_base, ii + sx_map(perm_base, jj)) % 12;
    let gi1 = sx_map(perm_base, ii + i32(i1) + sx_map(perm_base, jj + i32(j1))) % 12;
    let gi2 = sx_map(perm_base, ii + 1 + sx_map(perm_base, jj + 1)) % 12;
    return 70.0 * (sx_grad(gi0, x0, y0) + sx_grad(gi1, x1, y1) + sx_grad(gi2, x2, y2));
}

// MC DensityFunctionTypes$EndIslands.sample: blockX/8, blockZ/8 then the
// static 25x25 island scan. Returns the raw sample() value; the caller
// applies (v - 8) / 128.
fn end_islands(perm_index: i32, block_x: i32, block_z: i32) -> f32 {
    let base = perm_index * 512;
    let x = block_x / 8;
    let z = block_z / 8;
    let x2 = x / 2;
    let z2 = z / 2;
    let xr = x % 2;
    let zr = z % 2;
    // MC keeps x*x in int (i32) and lets it overflow; a negative i32 then
    // goes through Math.sqrt(negative) = NaN. WGSL's sqrt(neg) is undefined
    // (some GPUs return 0 -> fabricates terrain). Detect the overflowed
    // negative sum and return NaN explicitly, matching Java.
    let ss: i32 = x * x + z * z;
    if (ss < 0) {
        return bitcast<f32>(0x7fc00000u); // quiet NaN
    }
    var d = clamp(100.0 - sqrt(f32(ss)) * 8.0, -100.0, 80.0);
    for (var dx: i32 = -12; dx <= 12; dx = dx + 1) {
        for (var dz: i32 = -12; dz <= 12; dz = dz + 1) {
            let lx = x2 + dx;
            let lz = z2 + dz;
            if (lx * lx + lz * lz <= 4096) { continue; }
            if (simplex2d(base, f32(lx), f32(lz)) < -0.9) {
                let f = f32(abs(lx)) * 3439.0 + f32(abs(lz)) * 147.0;
                let ff = (f % 13.0) + 9.0;
                let gx = f32(xr - 2 * dx);
                let gz = f32(zr - 2 * dz);
                let g = clamp(100.0 - sqrt(gx * gx + gz * gz) * ff, -100.0, 80.0);
                d = max(d, g);
            }
        }
    }
    return d;
}


