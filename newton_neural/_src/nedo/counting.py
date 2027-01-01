# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright 2026 Jingyu Zhou, Chenyang Zhou, Anka He Chen
# SPDX-License-Identifier: Apache-2.0

"""Build two-level VT and EE candidate lists for SolverNeDO on the current Warp stream.

Adapted from zhojyu/nedo collision/counting.py at b857e45 and the G11 inference
port. Both levels share a histogram. The coarse level takes primitives that grow
past the fine threshold. Newton's row filters are compiled once at bind time.
The consumer groups each list into Newton rows before the next query reuses it.
"""

import torch
import warp as wp


def from_torch(tensor, *, dtype=None):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False)


def warp_stream(device):
    return wp.get_stream(wp.device_from_torch(device))


wp.set_module_options({"enable_backward": False, "fast_math": False})


_CUDA_COMMON = r"""
struct _CH {
    static __device__ __forceinline__ int reserve(int* counter, int n, int cap) {
        // Keep overflow visible even when the Cartesian product exceeds INT_MAX.
        int slot = atomicAdd(counter, n);
        if (slot > cap) {
            atomicMin(counter, cap + 1);
            return cap;
        }
        return slot;
    }

    static __device__ __forceinline__ uint16_t rd_h(float v) {
        uint16_t r;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
        return r;
    }
    static __device__ __forceinline__ uint16_t ru_h(float v) {
        uint16_t r;
        asm("cvt.rp.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
        return r;
    }
    static __device__ __forceinline__ float h_to_f(uint16_t h) {
        float r;
        asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
        return r;
    }
    static __device__ __forceinline__ bool in_adj8(int v, const int4* __restrict__ adj8, int row) {
        int4 a0 = __ldg(adj8 + row * 2);
        if (v == a0.x || v == a0.y || v == a0.z || v == a0.w) return true;
        int4 a1 = __ldg(adj8 + row * 2 + 1);
        return v == a1.x || v == a1.y || v == a1.z || v == a1.w;
    }

    static __device__ __forceinline__ bool in_sorted_i64(const int64_t* __restrict__ arr, int len, int64_t key) {
        int lo = 0, hi = len;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            int64_t val = __ldg(arr + mid);
            if (val < key) lo = mid + 1;
            else if (val > key) hi = mid;
            else return true;
        }
        return false;
    }

    static __device__ __forceinline__ bool is_filtered(
        int src, int other, uint64_t b0, uint64_t b1,
        const int* __restrict__ flt_off, const int* __restrict__ flt_col
    ) {
        uint32_t u = (uint32_t)other;
        if ((b0 & (1ULL << (u & 63u))) == 0ULL) return false;
        uint32_t h = (u * 2654435761u) >> 26u;
        if ((b1 & (1ULL << (h & 63u))) == 0ULL) return false;
        int lo = __ldg(flt_off + src);
        int hi = __ldg(flt_off + src + 1);
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            int val = __ldg(flt_col + mid);
            if (val < other) lo = mid + 1;
            else if (val > other) hi = mid;
            else return true;
        }
        return false;
    }

    static __device__ __forceinline__ int map_strip_idx(int strip_start, int strip_prefix, int idx) {
        int g = 0;
        #pragma unroll
        for (int shift = 4; shift >= 0; --shift) {
            int probe = g + (1 << shift);
            int bound = __shfl_sync(0xFFFFFFFFu, strip_prefix, probe - 1);
            if (bound <= idx) g = probe;
        }
        int prev = __shfl_sync(0xFFFFFFFFu, strip_prefix, max(g - 1, 0));
        if (g == 0) prev = 0;
        int st = __shfl_sync(0xFFFFFFFFu, strip_start, g);
        return st + (idx - prev);
    }

};
"""


@wp.func_native(r"""
    int i = gid;
    int r = rows.data[i];
    uint32_t u = (uint32_t)cols.data[i];
    uint32_t h = (u * 2654435761u) >> 26u;
    atomicOr((unsigned long long*)(b0.data + r), 1ULL << (u & 63u));
    atomicOr((unsigned long long*)(b1.data + r), 1ULL << (h & 63u));
""")
def _build_bloom_impl(
    gid: wp.int32, rows: wp.array[wp.int32], cols: wp.array[wp.int32], b0: wp.array[wp.uint64], b1: wp.array[wp.uint64]
): ...


@wp.func_native(
    _CUDA_COMMON
    + r"""
    int u = gid;
    if (u >= n_verts || !ok_flag.data[0]) return;
    const int* adj = adj8.data + u * 8;
    const int* faces_p = faces.data;
    const int* off = v2f_off.data;
    const int* fid = v2f_id.data;
    const int64_t* flt = flt_sorted.data;
    for (int k = 0; k < 8; ++k) {
        int w = adj[k];
        if (w < 0) break;
        int lo = off[w], hi = off[w + 1];
        for (int p = lo; p < hi; ++p) {
            int f = fid[p];
            if (src_split >= 0 && u >= src_split && f >= dst_split) continue;
            int v0 = faces_p[f * 3], v1 = faces_p[f * 3 + 1], v2 = faces_p[f * 3 + 2];
            if (u == v0 || u == v1 || u == v2) continue;
            int64_t key = (int64_t)u * (int64_t)nf + (int64_t)f;
            if (!_CH::in_sorted_i64(flt, n_flt, key)) {
                ok_flag.data[0] = 0;
                return;
            }
        }
    }
"""
)
def _verify_adj8_vt_impl(
    gid: wp.int32,
    n_verts: wp.int32,
    nf: wp.int32,
    n_flt: wp.int32,
    adj8: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    v2f_off: wp.array[wp.int32],
    v2f_id: wp.array[wp.int32],
    flt_sorted: wp.array[wp.int64],
    ok_flag: wp.array[wp.int32],
    src_split: wp.int32,
    dst_split: wp.int32,
): ...


@wp.func_native(
    _CUDA_COMMON
    + r"""
    int e = gid;
    if (e >= ne || !ok_flag.data[0]) return;
    int2 ep = ((const int2*)edges.data)[e];
    int verts[2] = {ep.x, ep.y};
    const int* adj_all = adj8.data;
    const int2* edges_p = (const int2*)edges.data;
    const int* off = v2e_off.data;
    const int* eid = v2e_id.data;
    const int64_t* flt = flt_sorted.data;
    for (int side = 0; side < 2; ++side) {
        const int* adj = adj_all + verts[side] * 8;
        for (int k = 0; k < 8; ++k) {
            int w = adj[k];
            if (w < 0) break;
            int lo = off[w], hi = off[w + 1];
            for (int p = lo; p < hi; ++p) {
                int e2 = eid[p];
                if (src_split >= 0 && e >= src_split && e2 >= dst_split) continue;
                int2 ep2 = edges_p[e2];
                if (ep.x == ep2.x || ep.x == ep2.y || ep.y == ep2.x || ep.y == ep2.y) continue;
                int64_t key = (int64_t)e * (int64_t)ne + (int64_t)e2;
                if (!_CH::in_sorted_i64(flt, n_flt, key)) {
                    ok_flag.data[0] = 0;
                    return;
                }
            }
        }
    }
"""
)
def _verify_adj8_ee_impl(
    gid: wp.int32,
    ne: wp.int32,
    n_flt: wp.int32,
    adj8: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    v2e_off: wp.array[wp.int32],
    v2e_id: wp.array[wp.int32],
    flt_sorted: wp.array[wp.int64],
    ok_flag: wp.array[wp.int32],
    src_split: wp.int32,
    dst_split: wp.int32,
): ...


@wp.func_native(
    _CUDA_COMMON
    + r"""
    int i = gid;
    if (i < V) {
        const float* xd = (const float*)x.data;
        ((float4*)pos4.data)[i] = make_float4(__ldg(xd + i * 3), __ldg(xd + i * 3 + 1), __ldg(xd + i * 3 + 2), 0.0f);
    }
    if (i < nb2) counts_both.data[i] = 0;
    if (i < 8) scalars.data[i] = 0;
"""
)
def _reset_pack_impl(
    gid: wp.int32,
    x: wp.array[wp.vec3],
    pos4: wp.array[wp.vec4],
    counts_both: wp.array[wp.int32],
    scalars: wp.array[wp.int32],
    V: wp.int32,
    nb2: wp.int32,
): ...


@wp.func_native(
    _CUDA_COMMON
    + r"""
    int lane = threadIdx.x & 31;
    int tg = blockIdx.x;
    int f_blocks = (nf + 255) >> 8;
    bool is_f = (tg < f_blocks);
    int i = (is_f ? tg : (tg - f_blocks)) * 256 + threadIdx.x;
    int N = is_f ? nf : ne;
    float ext = 0.0f;
    if (i < N) {
        const float4* p4 = (const float4*)pos4.data;
        float lx, hx, ly, hy, lz, hz;
        if (is_f) {
            const int* pr = faces.data + i * 3;
            float4 a = __ldg(p4 + __ldg(pr)), b = __ldg(p4 + __ldg(pr + 1)), c = __ldg(p4 + __ldg(pr + 2));
            lx = fminf(a.x, fminf(b.x, c.x)); hx = fmaxf(a.x, fmaxf(b.x, c.x));
            ly = fminf(a.y, fminf(b.y, c.y)); hy = fmaxf(a.y, fmaxf(b.y, c.y));
            lz = fminf(a.z, fminf(b.z, c.z)); hz = fmaxf(a.z, fmaxf(b.z, c.z));
            f_hx_raw.data[i] = (uint32_t)_CH::rd_h(lx) | ((uint32_t)_CH::ru_h(hx) << 16);
            ((uint2*)f_hyz_raw.data)[i] = make_uint2(
                (uint32_t)_CH::rd_h(ly) | ((uint32_t)_CH::ru_h(hy) << 16),
                (uint32_t)_CH::rd_h(lz) | ((uint32_t)_CH::ru_h(hz) << 16));
        } else {
            int2 e = __ldg(((const int2*)edges.data) + i);
            float4 a = __ldg(p4 + e.x), b = __ldg(p4 + e.y);
            lx = fminf(a.x, b.x); hx = fmaxf(a.x, b.x);
            ly = fminf(a.y, b.y); hy = fmaxf(a.y, b.y);
            lz = fminf(a.z, b.z); hz = fmaxf(a.z, b.z);
            e_hx_raw.data[i] = (uint32_t)_CH::rd_h(lx) | ((uint32_t)_CH::ru_h(hx) << 16);
            ((uint2*)e_hyz_raw.data)[i] = make_uint2(
                (uint32_t)_CH::rd_h(ly) | ((uint32_t)_CH::ru_h(hy) << 16),
                (uint32_t)_CH::rd_h(lz) | ((uint32_t)_CH::ru_h(hz) << 16));
        }
        ext = fmaxf(hx - lx, fmaxf(hy - ly, hz - lz));
        float cx = 0.5f * (lx + hx), cy = 0.5f * (ly + hy), cz = 0.5f * (lz + hz);
        float threshold = is_f ? f_threshold : e_threshold;
        if (ext <= threshold) {
            float inv_cell = is_f ? f_inv_c0 : e_inv_c0;
            int dst_split = is_f ? f_split : e_split;
            int is_body = (dst_split >= 0 && i >= dst_split) ? 1 : 0;
            int mask = side0 - 1;
            int kx = ((int)floorf(cx * inv_cell)) & mask;
            int ky = ((int)floorf(cy * inv_cell)) & mask;
            int kz = ((int)floorf(cz * inv_cell)) & mask;
            int key = is_body * (side0 * side0 * side0) + kx + side0 * (ky + side0 * kz);
            if (is_f) { f_keys.data[i] = key; f_ranks.data[i] = atomicAdd(counts_both.data + key, 1); }
            else { e_keys.data[i] = key; e_ranks.data[i] = atomicAdd(counts_both.data + nb + key, 1); }
        } else {
            int slot = atomicAdd(scalars.data + (is_f ? 6 : 7), 1);
            if (is_f) {
                f_large_id.data[slot] = i;
                ((float*)f_large_ctr.data)[slot * 3 + 0] = cx;
                ((float*)f_large_ctr.data)[slot * 3 + 1] = cy;
                ((float*)f_large_ctr.data)[slot * 3 + 2] = cz;
            } else {
                e_large_id.data[slot] = i;
                ((float*)e_large_ctr.data)[slot * 3 + 0] = cx;
                ((float*)e_large_ctr.data)[slot * 3 + 1] = cy;
                ((float*)e_large_ctr.data)[slot * 3 + 2] = cz;
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) ext = fmaxf(ext, __shfl_down_sync(0xFFFFFFFFu, ext, offset));
    if (lane == 0) atomicMax(scalars.data + (is_f ? 0 : 1), __float_as_int(ext));
"""
)
def _prep_count_t0_impl(
    gid: wp.int32,
    pos4: wp.array[wp.vec4],
    faces: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    f_hx_raw: wp.array[wp.uint32],
    f_hyz_raw: wp.array[wp.vec2ui],
    e_hx_raw: wp.array[wp.uint32],
    e_hyz_raw: wp.array[wp.vec2ui],
    counts_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32],
    f_ranks: wp.array[wp.int32],
    e_keys: wp.array[wp.int32],
    e_ranks: wp.array[wp.int32],
    f_large_id: wp.array[wp.int32],
    f_large_ctr: wp.array[wp.vec3],
    e_large_id: wp.array[wp.int32],
    e_large_ctr: wp.array[wp.vec3],
    scalars: wp.array[wp.int32],
    nf: wp.int32,
    ne: wp.int32,
    nb: wp.int32,
    f_threshold: wp.float32,
    e_threshold: wp.float32,
    f_inv_c0: wp.float32,
    e_inv_c0: wp.float32,
    side0: wp.int32,
    f_split: wp.int32,
    e_split: wp.int32,
): ...


@wp.func_native(
    _CUDA_COMMON
    + r"""
    int n_lf = scalars.data[6], n_le = scalars.data[7];
    int stride = gridDim.x * blockDim.x;
    int s0_vol = side0 * side0 * side0;
    const int s1 = 16;
    const int s1_vol = 4096;
    const int mask = 15;
    if (n_lf > 0) {
        float bound = __int_as_float(scalars.data[0]);
        float inv_cell = 1.0f / ((radius + 0.5f * bound) * 0.675f * 1.001f + 1.0e-6f);
        int base_off = (f_split >= 0 ? 2 : 1) * s0_vol;
        for (int k = gid; k < n_lf; k += stride) {
            int i = f_large_id.data[k];
            const float* ctr = (const float*)f_large_ctr.data + k * 3;
            int is_body = (f_split >= 0 && i >= f_split) ? 1 : 0;
            int kx = ((int)floorf(ctr[0] * inv_cell)) & mask;
            int ky = ((int)floorf(ctr[1] * inv_cell)) & mask;
            int kz = ((int)floorf(ctr[2] * inv_cell)) & mask;
            int key = base_off + is_body * s1_vol + kx + s1 * (ky + s1 * kz);
            f_keys.data[i] = key;
            f_ranks.data[i] = atomicAdd(counts_both.data + key, 1);
        }
    }
    if (n_le > 0) {
        float bound = __int_as_float(scalars.data[1]);
        float inv_cell = 1.0f / ((radius + bound) * 0.675f * 1.001f + 1.0e-6f);
        int base_off = (e_split >= 0 ? 2 : 1) * s0_vol;
        for (int k = gid; k < n_le; k += stride) {
            int i = e_large_id.data[k];
            const float* ctr = (const float*)e_large_ctr.data + k * 3;
            int is_body = (e_split >= 0 && i >= e_split) ? 1 : 0;
            int kx = ((int)floorf(ctr[0] * inv_cell)) & mask;
            int ky = ((int)floorf(ctr[1] * inv_cell)) & mask;
            int kz = ((int)floorf(ctr[2] * inv_cell)) & mask;
            int key = base_off + is_body * s1_vol + kx + s1 * (ky + s1 * kz);
            e_keys.data[i] = key;
            e_ranks.data[i] = atomicAdd(counts_both.data + nb + key, 1);
        }
    }
"""
)
def _count_t1_impl(
    gid: wp.int32,
    scalars: wp.array[wp.int32],
    counts_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32],
    f_ranks: wp.array[wp.int32],
    e_keys: wp.array[wp.int32],
    e_ranks: wp.array[wp.int32],
    f_large_id: wp.array[wp.int32],
    f_large_ctr: wp.array[wp.vec3],
    e_large_id: wp.array[wp.int32],
    e_large_ctr: wp.array[wp.vec3],
    nb: wp.int32,
    radius: wp.float32,
    side0: wp.int32,
    f_split: wp.int32,
    e_split: wp.int32,
): ...


@wp.func_native(
    _CUDA_COMMON
    + r"""
    int tg = blockIdx.x;
    int f_blocks = (nf + 255) >> 8;
    bool is_f = (tg < f_blocks);
    int i = (is_f ? tg : (tg - f_blocks)) * 256 + threadIdx.x;
    int N = is_f ? nf : ne;
    if (i >= N) return;
    if (is_f) {
        int dst = offsets_both.data[f_keys.data[i]] + f_ranks.data[i];
        const int* pr = faces.data + i * 3;
        ((int4*)f_meta.data)[dst] = make_int4(__ldg(pr), __ldg(pr + 1), __ldg(pr + 2), i);
        f_hx.data[dst] = f_hx_raw.data[i];
        ((uint2*)f_hyz.data)[dst] = ((const uint2*)f_hyz_raw.data)[i];
    } else {
        int e_base = offsets_both.data[nb];
        int dst = (offsets_both.data[nb + e_keys.data[i]] - e_base) + e_ranks.data[i];
        int2 ev = __ldg(((const int2*)edges.data) + i);
        ((int4*)e_meta.data)[dst] = make_int4(ev.x, ev.y, i, 0);
        e_hx.data[dst] = e_hx_raw.data[i];
        ((uint2*)e_hyz.data)[dst] = ((const uint2*)e_hyz_raw.data)[i];
    }
"""
)
def _scatter_both_impl(
    gid: wp.int32,
    faces: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    offsets_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32],
    f_ranks: wp.array[wp.int32],
    f_hx_raw: wp.array[wp.uint32],
    f_hyz_raw: wp.array[wp.vec2ui],
    f_meta: wp.array[wp.vec4i],
    f_hx: wp.array[wp.uint32],
    f_hyz: wp.array[wp.vec2ui],
    e_keys: wp.array[wp.int32],
    e_ranks: wp.array[wp.int32],
    e_hx_raw: wp.array[wp.uint32],
    e_hyz_raw: wp.array[wp.vec2ui],
    e_meta: wp.array[wp.vec4i],
    e_hx: wp.array[wp.uint32],
    e_hyz: wp.array[wp.vec2ui],
    nf: wp.int32,
    ne: wp.int32,
    nb: wp.int32,
): ...


def _make_broad_vt_code(side0: int) -> str:
    s0_bits = 6 if side0 == 64 else 5
    s0_vol = side0**3
    return (
        _CUDA_COMMON
        + f"""
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    __shared__ int s_dst[4 * 64];
    const int wbase = warp_in_blk * 64;
    const int src = gid >> 5;
    if (src >= nrows) return;

    const float4 pv4 = __ldg(((const float4*)pos4.data) + src);
    const float px = pv4.x, py = pv4.y, pz = pv4.z;
    const float r_aabb = radius + 1.0e-6f;
    const float r_aabb_sq = r_aabb * r_aabb;

    const uint64_t b0 = has_res ? __ldg(bloom0.data + src) : 0ULL;
    const uint64_t b1 = (b0 != 0ULL) ? __ldg(bloom1.data + src) : 0ULL;
    const int4* adj_p = (const int4*)adj8.data;
    const int* off = offsets.data;
    const int4* meta = (const int4*)f_meta.data;
    const uint32_t* hx_p = p_hx.data;
    const uint2* hyz_p = (const uint2*)p_hyz.data;

    const int groups = (dst_split >= 0) ? 4 : 2;
    const float max_ext = __int_as_float(scalars.data[0]);
    int buf_n = 0;

    for (int group = 0; group < groups; ++group) {{
        int tier = (dst_split >= 0) ? (group >> 1) : group;
        int part = (dst_split >= 0) ? (group & 1) : 0;
        int s = tier ? 16 : {side0};
        int vol = tier ? 4096 : {s0_vol};
        int g_off = tier ? ((dst_split >= 0 ? 2 : 1) * {s0_vol} + part * 4096) : (part * {s0_vol});
        if (__ldg(off + g_off + vol) <= __ldg(off + g_off)) continue;
        if (dst_split >= 0 && part == 1 && src >= src_split) continue;

        int mask = s - 1;
        float bound = tier ? max_ext : threshold;
        float cell = (radius + 0.5f * bound) * 0.675f * 1.001f + 1.0e-6f;
        float inv_cell = 1.0f / cell;
        float margin = (radius + 0.5f * bound) * 1.0001f + 1.0e-7f;

        int x0 = (int)floorf((px - margin) * inv_cell), x1 = (int)floorf((px + margin) * inv_cell);
        int y0 = (int)floorf((py - margin) * inv_cell), y1 = (int)floorf((py + margin) * inv_cell);
        int z0 = (int)floorf((pz - margin) * inv_cell), z1 = (int)floorf((pz + margin) * inv_cell);

        int sx = min(x1 - x0 + 1, s), sy = min(y1 - y0 + 1, s), sz = min(z1 - z0 + 1, s);
        int fx0 = x0 & mask, x_end0 = min(fx0 + sx, s), x_wrap = max(fx0 + sx - s, 0);

        int s_start = 0, s_len = 0, half_lane = lane >> 1, seg = lane & 1;
        if (half_lane < sy * sz) {{
            int dy = half_lane % sy, dz = half_lane / sy;
            int yz_base = g_off + ((((z0 + dz) & mask) << (tier ? 4 : {s0_bits})) + ((y0 + dy) & mask)) * s;
            if (seg == 0) {{ s_start = __ldg(off + yz_base + fx0); s_len = __ldg(off + yz_base + x_end0) - s_start; }}
            else if (x_wrap > 0) {{ s_start = __ldg(off + yz_base); s_len = __ldg(off + yz_base + x_wrap) - s_start; }}
        }}
        int prefix = s_len;
        #pragma unroll
        for (int shift = 1; shift < 32; shift <<= 1) {{
            int n = __shfl_up_sync(0xFFFFFFFFu, prefix, shift);
            if (lane >= shift) prefix += n;
        }}
        int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);

        for (int base = 0; base < total; base += 32) {{
            int idx = base + lane;
            bool ok = (idx < total);
            int j = _CH::map_strip_idx(s_start, prefix, ok ? idx : 0);
            if (ok) {{
                uint32_t hx = __ldg(hx_p + j);
                float lx = _CH::h_to_f((uint16_t)(hx & 0xFFFFu)), ux = _CH::h_to_f((uint16_t)(hx >> 16));
                if (px + r_aabb < lx || px - r_aabb > ux) ok = false;
                else {{
                    uint2 hyz = __ldg(hyz_p + j);
                    float ly = _CH::h_to_f((uint16_t)(hyz.x & 0xFFFFu)), uy = _CH::h_to_f((uint16_t)(hyz.x >> 16));
                    float lz = _CH::h_to_f((uint16_t)(hyz.y & 0xFFFFu)), uz = _CH::h_to_f((uint16_t)(hyz.y >> 16));
                    if (py + r_aabb < ly || py - r_aabb > uy || pz + r_aabb < lz || pz - r_aabb > uz) ok = false;
                    else {{
                        float gx = fmaxf(fmaxf(lx - px, px - ux), 0.0f);
                        float gy = fmaxf(fmaxf(ly - py, py - uy), 0.0f);
                        float gz = fmaxf(fmaxf(lz - pz, pz - uz), 0.0f);
                        if (fmaf(gx, gx, fmaf(gy, gy, gz * gz)) >= r_aabb_sq) ok = false;
                    }}
                }}
            }}
            if (ok) {{
                int4 fm = __ldg(meta + j);
                int v0 = fm.x, v1 = fm.y, v2 = fm.z;
                if (src == v0 || src == v1 || src == v2) ok = false;
                else if (use_adj8 && (
                    _CH::in_adj8(v0, adj_p, src) ||
                    _CH::in_adj8(v1, adj_p, src) ||
                    _CH::in_adj8(v2, adj_p, src))) ok = false;
                else if (b0 != 0ULL && _CH::is_filtered(src, fm.w, b0, b1, flt_off.data, flt_col.data)) ok = false;
            }}
            unsigned ok_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok_mask) {{
                int k = __popc(ok_mask);
                int r = __popc(ok_mask & ((1u << lane) - 1u));
                if (ok) s_dst[wbase + buf_n + r] = j;
                __syncwarp();
                buf_n += k;
                if (buf_n >= 32) {{
                    int slot_base = 0;
                    if (lane == 0) slot_base = _CH::reserve(scalars.data + 2, 32, cand_cap);
                    slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
                    if (slot_base + lane < cand_cap) {{
                        cand_src.data[slot_base + lane] = src;
                        cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
                    }}
                    __syncwarp();
                    buf_n -= 32;
                    if (lane < buf_n) s_dst[wbase + lane] = s_dst[wbase + 32 + lane];
                }}
            }}
        }}
    }}
    if (buf_n > 0) {{
        int slot_base = 0;
        if (lane == 0) slot_base = _CH::reserve(scalars.data + 2, buf_n, cand_cap);
        slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
        if (lane < buf_n && slot_base + lane < cand_cap) {{
            cand_src.data[slot_base + lane] = src;
            cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
        }}
    }}
"""
    )


def _make_broad_ee_code(side0: int) -> str:
    s0_bits = 6 if side0 == 64 else 5
    s0_vol = side0**3
    return (
        _CUDA_COMMON
        + f"""
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    __shared__ int s_dst[4 * 64];
    const int wbase = warp_in_blk * 64;
    const int row = gid >> 5;
    if (row >= nrows) return;

    const int* off = offsets.data + nb;
    const int e_base = offsets.data[nb];
    const int4* meta = (const int4*)e_meta.data;
    const uint32_t* hx_p = p_hx.data;
    const uint2* hyz_p = (const uint2*)p_hyz.data;

    const int4 qm = __ldg(meta + row);
    const int ea = qm.x, eb = qm.y, src = qm.z;
    const float4* p4 = (const float4*)pos4.data;
    const float4 pa = __ldg(p4 + ea), pb = __ldg(p4 + eb);
    const float qlx = fminf(pa.x, pb.x), qhx_f = fmaxf(pa.x, pb.x);
    const float qly = fminf(pa.y, pb.y), qhy_f = fmaxf(pa.y, pb.y);
    const float qlz = fminf(pa.z, pb.z), qhz_f = fmaxf(pa.z, pb.z);

    const float r_aabb = radius + 1.0e-6f;
    const float r_aabb_sq = r_aabb * r_aabb;

    const uint64_t b0 = has_res ? __ldg(bloom0.data + src) : 0ULL;
    const uint64_t b1 = (b0 != 0ULL) ? __ldg(bloom1.data + src) : 0ULL;
    const int4* adj_p = (const int4*)adj8.data;

    const int groups = (dst_split >= 0) ? 4 : 2;
    const float max_ext = __int_as_float(scalars.data[1]);
    int buf_n = 0;

    for (int group = 0; group < groups; ++group) {{
        int tier = (dst_split >= 0) ? (group >> 1) : group;
        int part = (dst_split >= 0) ? (group & 1) : 0;
        int s = tier ? 16 : {side0};
        int vol = tier ? 4096 : {s0_vol};
        int g_off = tier ? ((dst_split >= 0 ? 2 : 1) * {s0_vol} + part * 4096) : (part * {s0_vol});
        int g_end = __ldg(off + g_off + vol) - e_base;
        if (g_end <= (__ldg(off + g_off) - e_base) || row >= g_end) continue;
        if (dst_split >= 0 && part == 1 && src >= src_split) continue;

        int mask = s - 1;
        float bound = tier ? max_ext : threshold;
        float cell = (radius + bound) * 0.675f * 1.001f + 1.0e-6f;
        float inv_cell = 1.0f / cell;
        float margin = (radius + 0.5f * bound) * 1.0001f + 1.0e-7f;

        int x0 = (int)floorf((qlx - margin) * inv_cell), x1 = (int)floorf((qhx_f + margin) * inv_cell);
        int y0 = (int)floorf((qly - margin) * inv_cell), y1 = (int)floorf((qhy_f + margin) * inv_cell);
        int z0 = (int)floorf((qlz - margin) * inv_cell), z1 = (int)floorf((qhz_f + margin) * inv_cell);

        int sx = min(x1 - x0 + 1, s), sy = min(y1 - y0 + 1, s), sz = min(z1 - z0 + 1, s);
        int fx0 = x0 & mask, x_end0 = min(fx0 + sx, s), x_wrap = max(fx0 + sx - s, 0);

        int s_start = 0, s_len = 0, half_lane = lane >> 1, seg = lane & 1;
        if (half_lane < sy * sz) {{
            int dy = half_lane % sy, dz = half_lane / sy;
            int yz_base = g_off + ((((z0 + dz) & mask) << (tier ? 4 : {s0_bits})) + ((y0 + dy) & mask)) * s;
            if (seg == 0) {{
                s_start = max(__ldg(off + yz_base + fx0) - e_base, row + 1);
                s_len = max((__ldg(off + yz_base + x_end0) - e_base) - s_start, 0);
            }} else if (x_wrap > 0) {{
                s_start = max(__ldg(off + yz_base) - e_base, row + 1);
                s_len = max((__ldg(off + yz_base + x_wrap) - e_base) - s_start, 0);
            }}
        }}
        int prefix = s_len;
        #pragma unroll
        for (int shift = 1; shift < 32; shift <<= 1) {{
            int n = __shfl_up_sync(0xFFFFFFFFu, prefix, shift);
            if (lane >= shift) prefix += n;
        }}
        int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);

        for (int base = 0; base < total; base += 32) {{
            int idx = base + lane;
            bool ok = (idx < total);
            int j = _CH::map_strip_idx(s_start, prefix, ok ? idx : 0);
            if (ok) {{
                uint32_t hx = __ldg(hx_p + j);
                float lx = _CH::h_to_f((uint16_t)(hx & 0xFFFFu)), ux = _CH::h_to_f((uint16_t)(hx >> 16));
                if (qhx_f + r_aabb < lx || qlx - r_aabb > ux) ok = false;
                else {{
                    uint2 hyz = __ldg(hyz_p + j);
                    float ly = _CH::h_to_f((uint16_t)(hyz.x & 0xFFFFu)), uy = _CH::h_to_f((uint16_t)(hyz.x >> 16));
                    float lz = _CH::h_to_f((uint16_t)(hyz.y & 0xFFFFu)), uz = _CH::h_to_f((uint16_t)(hyz.y >> 16));
                    if (qhy_f + r_aabb < ly || qly - r_aabb > uy ||
                        qhz_f + r_aabb < lz || qlz - r_aabb > uz) ok = false;
                    else {{
                        float gx = fmaxf(fmaxf(lx - qhx_f, qlx - ux), 0.0f);
                        float gy = fmaxf(fmaxf(ly - qhy_f, qly - uy), 0.0f);
                        float gz = fmaxf(fmaxf(lz - qhz_f, qlz - uz), 0.0f);
                        if (fmaf(gx, gx, fmaf(gy, gy, gz * gz)) >= r_aabb_sq) ok = false;
                    }}
                }}
            }}
            if (ok) {{
                int4 cm = __ldg(meta + j);
                int c0 = cm.x, c1 = cm.y;
                if (ea == c0 || ea == c1 || eb == c0 || eb == c1) ok = false;
                else if (use_adj8 && (
                    _CH::in_adj8(c0, adj_p, ea) || _CH::in_adj8(c1, adj_p, ea) ||
                    _CH::in_adj8(c0, adj_p, eb) || _CH::in_adj8(c1, adj_p, eb))) ok = false;
                else {{
                    // Spatial order can disagree with the canonical edge ID order.
                    // Keep both visibility bits until the shared distance test.
                    bool fwd = (directed || src < cm.z) &&
                        !(b0 && _CH::is_filtered(src, cm.z, b0, b1, flt_off.data, flt_col.data));
                    bool rev = directed || src > cm.z;
                    if (rev && has_res) {{
                        uint64_t rb0 = __ldg(bloom0.data + cm.z);
                        if (rb0 && _CH::is_filtered(cm.z, src, rb0, __ldg(bloom1.data + cm.z),
                                                    flt_off.data, flt_col.data)) rev = false;
                    }}
                    ok = fwd || rev;
                    j = (int)((uint32_t)j | (fwd ? 0x40000000u : 0u) | (rev ? 0x80000000u : 0u));
                }}
            }}
            unsigned ok_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok_mask) {{
                int k = __popc(ok_mask);
                int r = __popc(ok_mask & ((1u << lane) - 1u));
                if (ok) s_dst[wbase + buf_n + r] = j;
                __syncwarp();
                buf_n += k;
                if (buf_n >= 32) {{
                    int slot_base = 0;
                    if (lane == 0) slot_base = _CH::reserve(scalars.data + 3, 32, cand_cap);
                    slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
                    if (slot_base + lane < cand_cap) {{
                        cand_src.data[slot_base + lane] = row;
                        cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
                    }}
                    __syncwarp();
                    buf_n -= 32;
                    if (lane < buf_n) s_dst[wbase + lane] = s_dst[wbase + 32 + lane];
                }}
            }}
        }}
    }}
    if (buf_n > 0) {{
        int slot_base = 0;
        if (lane == 0) slot_base = _CH::reserve(scalars.data + 3, buf_n, cand_cap);
        slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
        if (lane < buf_n && slot_base + lane < cand_cap) {{
            cand_src.data[slot_base + lane] = row;
            cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
        }}
    }}
"""
    )


@wp.func_native(_make_broad_vt_code(64))
def _broad_vt64_impl(
    gid: wp.int32,
    nrows: wp.int32,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    f_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32,
    radius: wp.float32,
    threshold: wp.float32,
    use_adj8: wp.int32,
    has_res: wp.int32,
    src_split: wp.int32,
    dst_split: wp.int32,
): ...


@wp.func_native(_make_broad_vt_code(32))
def _broad_vt32_impl(
    gid: wp.int32,
    nrows: wp.int32,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    f_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32,
    radius: wp.float32,
    threshold: wp.float32,
    use_adj8: wp.int32,
    has_res: wp.int32,
    src_split: wp.int32,
    dst_split: wp.int32,
): ...


@wp.func_native(_make_broad_ee_code(64))
def _broad_ee64_impl(
    gid: wp.int32,
    nrows: wp.int32,
    nb: wp.int32,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    e_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32,
    radius: wp.float32,
    threshold: wp.float32,
    use_adj8: wp.int32,
    has_res: wp.int32,
    directed: wp.int32,
    src_split: wp.int32,
    dst_split: wp.int32,
): ...


@wp.func_native(_make_broad_ee_code(32))
def _broad_ee32_impl(
    gid: wp.int32,
    nrows: wp.int32,
    nb: wp.int32,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    e_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32,
    radius: wp.float32,
    threshold: wp.float32,
    use_adj8: wp.int32,
    has_res: wp.int32,
    directed: wp.int32,
    src_split: wp.int32,
    dst_split: wp.int32,
): ...


@wp.kernel(grid_stride=False)
def _k_build_bloom(
    rows: wp.array[wp.int32], cols: wp.array[wp.int32], b0: wp.array[wp.uint64], b1: wp.array[wp.uint64]
):
    _build_bloom_impl(wp.tid(), rows, cols, b0, b1)


@wp.kernel(grid_stride=False)
def _k_verify_adj8_vt(
    n_verts: int,
    nf: int,
    n_flt: int,
    adj8: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    v2f_off: wp.array[wp.int32],
    v2f_id: wp.array[wp.int32],
    flt_sorted: wp.array[wp.int64],
    ok_flag: wp.array[wp.int32],
    src_split: int,
    dst_split: int,
):
    _verify_adj8_vt_impl(
        wp.tid(), n_verts, nf, n_flt, adj8, faces, v2f_off, v2f_id, flt_sorted, ok_flag, src_split, dst_split
    )


@wp.kernel(grid_stride=False)
def _k_verify_adj8_ee(
    ne: int,
    n_flt: int,
    adj8: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    v2e_off: wp.array[wp.int32],
    v2e_id: wp.array[wp.int32],
    flt_sorted: wp.array[wp.int64],
    ok_flag: wp.array[wp.int32],
    src_split: int,
    dst_split: int,
):
    _verify_adj8_ee_impl(wp.tid(), ne, n_flt, adj8, edges, v2e_off, v2e_id, flt_sorted, ok_flag, src_split, dst_split)


@wp.kernel(grid_stride=False)
def _k_reset_pack(
    x: wp.array[wp.vec3],
    pos4: wp.array[wp.vec4],
    counts_both: wp.array[wp.int32],
    scalars: wp.array[wp.int32],
    V: int,
    nb2: int,
):
    _reset_pack_impl(wp.tid(), x, pos4, counts_both, scalars, V, nb2)


@wp.kernel(grid_stride=False)
def _k_prep_count_t0(
    pos4: wp.array[wp.vec4],
    faces: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    f_hx_raw: wp.array[wp.uint32],
    f_hyz_raw: wp.array[wp.vec2ui],
    e_hx_raw: wp.array[wp.uint32],
    e_hyz_raw: wp.array[wp.vec2ui],
    counts_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32],
    f_ranks: wp.array[wp.int32],
    e_keys: wp.array[wp.int32],
    e_ranks: wp.array[wp.int32],
    f_large_id: wp.array[wp.int32],
    f_large_ctr: wp.array[wp.vec3],
    e_large_id: wp.array[wp.int32],
    e_large_ctr: wp.array[wp.vec3],
    scalars: wp.array[wp.int32],
    nf: int,
    ne: int,
    nb: int,
    f_threshold: float,
    e_threshold: float,
    f_inv_c0: float,
    e_inv_c0: float,
    side0: int,
    f_split: int,
    e_split: int,
):
    _prep_count_t0_impl(
        wp.tid(),
        pos4,
        faces,
        edges,
        f_hx_raw,
        f_hyz_raw,
        e_hx_raw,
        e_hyz_raw,
        counts_both,
        f_keys,
        f_ranks,
        e_keys,
        e_ranks,
        f_large_id,
        f_large_ctr,
        e_large_id,
        e_large_ctr,
        scalars,
        nf,
        ne,
        nb,
        f_threshold,
        e_threshold,
        f_inv_c0,
        e_inv_c0,
        side0,
        f_split,
        e_split,
    )


@wp.kernel(grid_stride=False)
def _k_count_t1(
    scalars: wp.array[wp.int32],
    counts_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32],
    f_ranks: wp.array[wp.int32],
    e_keys: wp.array[wp.int32],
    e_ranks: wp.array[wp.int32],
    f_large_id: wp.array[wp.int32],
    f_large_ctr: wp.array[wp.vec3],
    e_large_id: wp.array[wp.int32],
    e_large_ctr: wp.array[wp.vec3],
    nb: int,
    radius: float,
    side0: int,
    f_split: int,
    e_split: int,
):
    _count_t1_impl(
        wp.tid(),
        scalars,
        counts_both,
        f_keys,
        f_ranks,
        e_keys,
        e_ranks,
        f_large_id,
        f_large_ctr,
        e_large_id,
        e_large_ctr,
        nb,
        radius,
        side0,
        f_split,
        e_split,
    )


@wp.kernel(grid_stride=False)
def _k_scatter_both(
    faces: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    offsets_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32],
    f_ranks: wp.array[wp.int32],
    f_hx_raw: wp.array[wp.uint32],
    f_hyz_raw: wp.array[wp.vec2ui],
    f_meta: wp.array[wp.vec4i],
    f_hx: wp.array[wp.uint32],
    f_hyz: wp.array[wp.vec2ui],
    e_keys: wp.array[wp.int32],
    e_ranks: wp.array[wp.int32],
    e_hx_raw: wp.array[wp.uint32],
    e_hyz_raw: wp.array[wp.vec2ui],
    e_meta: wp.array[wp.vec4i],
    e_hx: wp.array[wp.uint32],
    e_hyz: wp.array[wp.vec2ui],
    nf: int,
    ne: int,
    nb: int,
):
    _scatter_both_impl(
        wp.tid(),
        faces,
        edges,
        offsets_both,
        f_keys,
        f_ranks,
        f_hx_raw,
        f_hyz_raw,
        f_meta,
        f_hx,
        f_hyz,
        e_keys,
        e_ranks,
        e_hx_raw,
        e_hyz_raw,
        e_meta,
        e_hx,
        e_hyz,
        nf,
        ne,
        nb,
    )


@wp.kernel(grid_stride=False)
def _k_broad_vt64(
    nrows: int,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    f_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: int,
    radius: float,
    threshold: float,
    use_adj8: int,
    has_res: int,
    src_split: int,
    dst_split: int,
):
    _broad_vt64_impl(
        wp.tid(),
        nrows,
        pos4,
        scalars,
        offsets,
        f_meta,
        p_hx,
        p_hyz,
        adj8,
        bloom0,
        bloom1,
        flt_off,
        flt_col,
        cand_src,
        cand_dst,
        cand_cap,
        radius,
        threshold,
        use_adj8,
        has_res,
        src_split,
        dst_split,
    )


@wp.kernel(grid_stride=False)
def _k_broad_vt32(
    nrows: int,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    f_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: int,
    radius: float,
    threshold: float,
    use_adj8: int,
    has_res: int,
    src_split: int,
    dst_split: int,
):
    _broad_vt32_impl(
        wp.tid(),
        nrows,
        pos4,
        scalars,
        offsets,
        f_meta,
        p_hx,
        p_hyz,
        adj8,
        bloom0,
        bloom1,
        flt_off,
        flt_col,
        cand_src,
        cand_dst,
        cand_cap,
        radius,
        threshold,
        use_adj8,
        has_res,
        src_split,
        dst_split,
    )


@wp.kernel(grid_stride=False)
def _k_broad_ee64(
    nrows: int,
    nb: int,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    e_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: int,
    radius: float,
    threshold: float,
    use_adj8: int,
    has_res: int,
    directed: int,
    src_split: int,
    dst_split: int,
):
    _broad_ee64_impl(
        wp.tid(),
        nrows,
        nb,
        pos4,
        scalars,
        offsets,
        e_meta,
        p_hx,
        p_hyz,
        adj8,
        bloom0,
        bloom1,
        flt_off,
        flt_col,
        cand_src,
        cand_dst,
        cand_cap,
        radius,
        threshold,
        use_adj8,
        has_res,
        directed,
        src_split,
        dst_split,
    )


@wp.kernel(grid_stride=False)
def _k_broad_ee32(
    nrows: int,
    nb: int,
    pos4: wp.array[wp.vec4],
    scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    e_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32],
    p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32],
    bloom0: wp.array[wp.uint64],
    bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32],
    flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32],
    cand_dst: wp.array[wp.int32],
    cand_cap: int,
    radius: float,
    threshold: float,
    use_adj8: int,
    has_res: int,
    directed: int,
    src_split: int,
    dst_split: int,
):
    _broad_ee32_impl(
        wp.tid(),
        nrows,
        nb,
        pos4,
        scalars,
        offsets,
        e_meta,
        p_hx,
        p_hyz,
        adj8,
        bloom0,
        bloom1,
        flt_off,
        flt_col,
        cand_src,
        cand_dst,
        cand_cap,
        radius,
        threshold,
        use_adj8,
        has_res,
        directed,
        src_split,
        dst_split,
    )


def _vertex_adj8(edges: torch.Tensor, n_verts: int) -> torch.Tensor:
    """Build fixed-width (n_verts, 8) 1-ring neighbor table padded with -1."""
    device = edges.device
    if not len(edges) or not n_verts:
        return torch.full((max(n_verts, 1), 8), -1, dtype=torch.int32, device=device)
    e0, e1 = edges[:, 0].long(), edges[:, 1].long()
    u = torch.cat((e0, e1))
    v = torch.cat((e1, e0))
    order = (u * n_verts + v).argsort()
    u, v = u[order], v[order]
    # Deduplicate parallel edges so each slot holds a distinct neighbor.
    uniq = torch.ones(len(u), dtype=torch.bool, device=device)
    if len(u) > 1:
        uniq[1:] = (u[1:] != u[:-1]) | (v[1:] != v[:-1])
    u, v = u[uniq], v[uniq]
    deg = torch.bincount(u, minlength=n_verts)
    starts = torch.zeros(n_verts + 1, dtype=torch.long, device=device)
    torch.cumsum(deg, 0, out=starts[1:])
    pos = torch.arange(len(u), device=device) - starts[u]
    keep = pos < 8
    adj8 = torch.full((n_verts, 8), -1, dtype=torch.int32, device=device)
    adj8[u[keep], pos[keep]] = v[keep].to(torch.int32)
    return adj8


def _vertex_to_prim_csr(prim: torch.Tensor, n_verts: int):
    device = prim.device
    n, k = prim.shape
    v_flat = prim.reshape(-1).long()
    p_ids = torch.arange(n, dtype=torch.int32, device=device).repeat_interleave(k)
    order = v_flat.argsort()
    v_sorted = v_flat[order]
    p_sorted = p_ids[order].contiguous()
    deg = torch.bincount(v_sorted, minlength=n_verts)
    off = torch.zeros(n_verts + 1, dtype=torch.int32, device=device)
    torch.cumsum(deg, 0, dtype=torch.int32, out=off[1:])
    return off, p_sorted


def build_filter_tables(
    kind: str,
    prim: torch.Tensor,
    edges: torch.Tensor,
    flt: torch.Tensor,
    n_verts: int,
    nrows: int,
    adj8: torch.Tensor | None = None,
    splits: tuple[int, int] = (-1, -1),
):
    """Build exact 1-ring vertex adjacency flag + 128-bit Bloom/CSR residual filter tables.

    Any pair excluded by `adj8` is verified to be present in `flt` (modulo `splits` body-body
    pruning), so `adj8` + residual Bloom/CSR matches `flt` with zero false positives or misses.
    """
    device = prim.device
    n = len(prim)
    is_vt = kind == "vt"
    empty_adj = torch.full((1, 8), -1, dtype=torch.int32, device=device)
    empty_b = torch.zeros(1, dtype=torch.int64, device=device)
    empty_i = torch.zeros(1, dtype=torch.int32, device=device)
    if not flt.numel() or not n or not nrows:
        return empty_adj, 0, 0, empty_b, empty_b, empty_i, empty_i

    flt_sorted = flt.long().unique(sorted=True).contiguous()
    first = flt_sorted // n
    second = flt_sorted % n
    if is_vt:
        extra = (first[:, None] != prim[second]).all(dim=1)
    else:
        a, b = prim[first].unbind(1)
        c, d = prim[second].unbind(1)
        extra = (a != c) & (a != d) & (b != c) & (b != d)
    if not extra.any():
        return empty_adj, 0, 0, empty_b, empty_b, empty_i, empty_i

    use_adj8 = 0
    if len(edges) > 0:
        wp.init()
        if adj8 is None:
            adj8 = _vertex_adj8(edges, n_verts)
        v2p_off, v2p_id = _vertex_to_prim_csr(prim, n_verts)
        ok_flag = torch.ones(1, dtype=torch.int32, device=device)
        st = warp_stream(device)
        if is_vt:
            wp.launch(
                _k_verify_adj8_vt,
                n_verts,
                block_dim=256,
                inputs=[
                    n_verts,
                    n,
                    len(flt_sorted),
                    from_torch(adj8.reshape(-1)),
                    from_torch(prim.reshape(-1)),
                    from_torch(v2p_off),
                    from_torch(v2p_id),
                    from_torch(flt_sorted),
                    from_torch(ok_flag),
                    splits[0],
                    splits[1],
                ],
                stream=st,
            )
        else:
            wp.launch(
                _k_verify_adj8_ee,
                n,
                block_dim=256,
                inputs=[
                    n,
                    len(flt_sorted),
                    from_torch(adj8.reshape(-1)),
                    from_torch(prim.reshape(-1)),
                    from_torch(v2p_off),
                    from_torch(v2p_id),
                    from_torch(flt_sorted),
                    from_torch(ok_flag),
                    splits[0],
                    splits[1],
                ],
                stream=st,
            )
        use_adj8 = int(ok_flag.item())

    rows_ex = first[extra]
    cols_ex = second[extra]
    if use_adj8:
        if is_vt:
            fa, fb, fc = prim[cols_ex].unbind(1)
            ar = adj8[rows_ex]
            covered = ((ar == fa[:, None]) | (ar == fb[:, None]) | (ar == fc[:, None])).any(dim=1)
        else:
            ea, eb = prim[rows_ex].unbind(1)
            ec, ed = prim[cols_ex].unbind(1)
            aa, ab = adj8[ea], adj8[eb]
            covered = ((aa == ec[:, None]) | (aa == ed[:, None]) | (ab == ec[:, None]) | (ab == ed[:, None])).any(dim=1)
        keep = ~covered
        rows_ex = rows_ex[keep]
        cols_ex = cols_ex[keep]
    else:
        adj8 = empty_adj

    has_res = 1 if rows_ex.numel() else 0
    if not has_res:
        return adj8, use_adj8, 0, empty_b, empty_b, empty_i, empty_i

    r32 = rows_ex.to(torch.int32).contiguous()
    c32 = cols_ex.to(torch.int32).contiguous()
    wp.init()
    cnts = torch.bincount(r32.long(), minlength=nrows)
    flt_off = torch.zeros(nrows + 1, dtype=torch.int32, device=device)
    torch.cumsum(cnts, 0, dtype=torch.int32, out=flt_off[1:])
    bloom0 = torch.zeros(nrows, dtype=torch.int64, device=device)
    bloom1 = torch.zeros(nrows, dtype=torch.int64, device=device)
    wp.launch(
        _k_build_bloom,
        len(r32),
        block_dim=256,
        inputs=[
            from_torch(r32),
            from_torch(c32),
            from_torch(bloom0, dtype=wp.uint64),
            from_torch(bloom1, dtype=wp.uint64),
        ],
        stream=warp_stream(device),
    )
    return adj8, use_adj8, has_res, bloom0, bloom1, flt_off, c32


def _extent_threshold(positions: torch.Tensor, prim: torch.Tensor) -> float:
    if not len(prim):
        return 1.0e-6
    pts = positions[prim]
    ext = (pts.amax(1) - pts.amin(1)).amax(1)
    if ext.numel() > 1_000_000:
        ext = ext[:: max(ext.numel() // 1_000_000, 1)]
    return max(1.0e-6, float(ext.quantile(0.95)) * 1.15)


class CountingEngine:
    """Fused two-stage VT + EE spatial-hash detector with flat pair buffers."""

    def __init__(
        self,
        positions: torch.Tensor,
        faces: torch.Tensor,
        edges: torch.Tensor,
        vt_filters: torch.Tensor,
        ee_filters: torch.Tensor,
        capacities: tuple[int, int],
        *,
        directed: bool,
    ):
        if len(edges) >= 1 << 30:
            raise ValueError("Counting grid needs two free bits in each edge index")
        self.directed = directed
        wp.init()
        device = positions.device
        self.device = device
        self.V = len(positions)
        self.faces = faces.int().contiguous()
        self.edges = edges.int().contiguous()
        self.nf = len(self.faces)
        self.ne = len(self.edges)

        self.vt_splits = (-1, -1)
        self.ee_splits = (-1, -1)
        self.side = 64 if max(self.nf, self.ne) >= 8192 else 32
        self._k_broad_vt = _k_broad_vt64 if self.side == 64 else _k_broad_vt32
        self._k_broad_ee = _k_broad_ee64 if self.side == 64 else _k_broad_ee32
        self.nb = self.side**3 + 4096
        self.nb2 = 2 * self.nb

        self.f_threshold = _extent_threshold(positions, self.faces)
        self.e_threshold = _extent_threshold(positions, self.edges)
        self.both_blocks = ((self.nf + 255) // 256) + ((self.ne + 255) // 256)
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 1
        self.blocks = sm_count * 6
        self.pos4 = torch.empty((max(self.V, 1), 4), dtype=torch.float32, device=device)
        # Device counters for extents, candidates and large primitives.
        self.scalars = torch.zeros(8, dtype=torch.int32, device=device)
        self.counts_both = torch.empty(self.nb2, dtype=torch.int32, device=device)
        self.offsets_both = torch.zeros(self.nb2 + 1, dtype=torch.int32, device=device)

        nf_alloc = max(self.nf, 1)
        ne_alloc = max(self.ne, 1)
        self.f_hx_raw = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_hyz_raw = torch.empty((nf_alloc, 2), dtype=torch.int32, device=device)
        self.f_large_id = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_large_ctr = torch.empty((nf_alloc, 3), dtype=torch.float32, device=device)
        self.f_keys = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_ranks = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_meta = torch.empty((nf_alloc, 4), dtype=torch.int32, device=device)
        self.f_hx = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_hyz = torch.empty((nf_alloc, 2), dtype=torch.int32, device=device)

        self.e_hx_raw = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_hyz_raw = torch.empty((ne_alloc, 2), dtype=torch.int32, device=device)
        self.e_large_id = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_large_ctr = torch.empty((ne_alloc, 3), dtype=torch.float32, device=device)
        self.e_keys = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_ranks = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_meta = torch.empty((ne_alloc, 4), dtype=torch.int32, device=device)
        self.e_hx = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_hyz = torch.empty((ne_alloc, 2), dtype=torch.int32, device=device)

        self.allocate_pairs(capacities)
        shared_adj8 = _vertex_adj8(self.edges, self.V) if (vt_filters.numel() or ee_filters.numel()) else None
        self.vt_flt = build_filter_tables(
            "vt", self.faces, self.edges, vt_filters, self.V, self.V, shared_adj8, self.vt_splits
        )
        self.ee_flt = build_filter_tables(
            "ee", self.edges, self.edges, ee_filters, self.V, self.ne, shared_adj8, self.ee_splits
        )

    def allocate_pairs(self, capacities):
        # Both queries reuse this storage. If it fills, query_contacts uses a
        # tiled exhaustive scan on the device, preserving the complete counts.
        self.cand_cap = min(1 << 30, max(65536, 2 * max(capacities)))
        self.cand_src = torch.empty(self.cand_cap, dtype=torch.int32, device=self.device)
        self.cand_dst = torch.empty_like(self.cand_src)

    def run(self, positions: torch.Tensor, radius: float, consume):
        self.radius = radius
        self.f_inv_c0 = 1.0 / ((self.radius + 0.5 * self.f_threshold) * 0.675 * 1.001 + 1.0e-6)
        self.e_inv_c0 = 1.0 / ((self.radius + self.e_threshold) * 0.675 * 1.001 + 1.0e-6)
        st = warp_stream(self.device)
        p4_wp = from_torch(self.pos4, dtype=wp.vec4)
        scalars_wp = from_torch(self.scalars)

        wp.launch(
            _k_reset_pack,
            max(self.V, self.nb2, 8),
            block_dim=256,
            inputs=[
                from_torch(positions, dtype=wp.vec3),
                p4_wp,
                from_torch(self.counts_both),
                scalars_wp,
                self.V,
                self.nb2,
            ],
            stream=st,
        )
        wp.launch(
            _k_prep_count_t0,
            self.both_blocks * 256,
            block_dim=256,
            inputs=[
                p4_wp,
                from_torch(self.faces.reshape(-1)),
                from_torch(self.edges.reshape(-1)),
                from_torch(self.f_hx_raw, dtype=wp.uint32),
                from_torch(self.f_hyz_raw, dtype=wp.vec2ui),
                from_torch(self.e_hx_raw, dtype=wp.uint32),
                from_torch(self.e_hyz_raw, dtype=wp.vec2ui),
                from_torch(self.counts_both),
                from_torch(self.f_keys),
                from_torch(self.f_ranks),
                from_torch(self.e_keys),
                from_torch(self.e_ranks),
                from_torch(self.f_large_id),
                from_torch(self.f_large_ctr, dtype=wp.vec3),
                from_torch(self.e_large_id),
                from_torch(self.e_large_ctr, dtype=wp.vec3),
                scalars_wp,
                self.nf,
                self.ne,
                self.nb,
                self.f_threshold,
                self.e_threshold,
                self.f_inv_c0,
                self.e_inv_c0,
                self.side,
                self.vt_splits[1],
                self.ee_splits[1],
            ],
            stream=st,
        )
        wp.launch(
            _k_count_t1,
            32 * 256,
            block_dim=256,
            inputs=[
                scalars_wp,
                from_torch(self.counts_both),
                from_torch(self.f_keys),
                from_torch(self.f_ranks),
                from_torch(self.e_keys),
                from_torch(self.e_ranks),
                from_torch(self.f_large_id),
                from_torch(self.f_large_ctr, dtype=wp.vec3),
                from_torch(self.e_large_id),
                from_torch(self.e_large_ctr, dtype=wp.vec3),
                self.nb,
                self.radius,
                self.side,
                self.vt_splits[1],
                self.ee_splits[1],
            ],
            stream=st,
        )
        torch.cumsum(self.counts_both, 0, dtype=torch.int32, out=self.offsets_both[1:])
        wp.launch(
            _k_scatter_both,
            self.both_blocks * 256,
            block_dim=256,
            inputs=[
                from_torch(self.faces.reshape(-1)),
                from_torch(self.edges.reshape(-1)),
                from_torch(self.offsets_both),
                from_torch(self.f_keys),
                from_torch(self.f_ranks),
                from_torch(self.f_hx_raw, dtype=wp.uint32),
                from_torch(self.f_hyz_raw, dtype=wp.vec2ui),
                from_torch(self.f_meta, dtype=wp.vec4i),
                from_torch(self.f_hx, dtype=wp.uint32),
                from_torch(self.f_hyz, dtype=wp.vec2ui),
                from_torch(self.e_keys),
                from_torch(self.e_ranks),
                from_torch(self.e_hx_raw, dtype=wp.uint32),
                from_torch(self.e_hyz_raw, dtype=wp.vec2ui),
                from_torch(self.e_meta, dtype=wp.vec4i),
                from_torch(self.e_hx, dtype=wp.uint32),
                from_torch(self.e_hyz, dtype=wp.vec2ui),
                self.nf,
                self.ne,
                self.nb,
            ],
            stream=st,
        )

        if self.nf > 0 and self.V > 0:
            adj8, use_adj8, has_res, b0, b1, filter_offsets, filter_columns = self.vt_flt
            wp.launch(
                self._k_broad_vt,
                self.V * 32,
                block_dim=128,
                inputs=[
                    self.V,
                    p4_wp,
                    scalars_wp,
                    from_torch(self.offsets_both),
                    from_torch(self.f_meta, dtype=wp.vec4i),
                    from_torch(self.f_hx, dtype=wp.uint32),
                    from_torch(self.f_hyz, dtype=wp.vec2ui),
                    from_torch(adj8.reshape(-1)),
                    from_torch(b0, dtype=wp.uint64),
                    from_torch(b1, dtype=wp.uint64),
                    from_torch(filter_offsets),
                    from_torch(filter_columns),
                    from_torch(self.cand_src),
                    from_torch(self.cand_dst),
                    self.cand_cap,
                    self.radius,
                    self.f_threshold,
                    use_adj8,
                    has_res,
                    self.vt_splits[0],
                    self.vt_splits[1],
                ],
                stream=st,
            )
            consume(0, self.f_meta)

        if self.ne > 0:
            adj8, use_adj8, has_res, b0, b1, filter_offsets, filter_columns = self.ee_flt
            wp.launch(
                self._k_broad_ee,
                self.ne * 32,
                block_dim=128,
                inputs=[
                    self.ne,
                    self.nb,
                    p4_wp,
                    scalars_wp,
                    from_torch(self.offsets_both),
                    from_torch(self.e_meta, dtype=wp.vec4i),
                    from_torch(self.e_hx, dtype=wp.uint32),
                    from_torch(self.e_hyz, dtype=wp.vec2ui),
                    from_torch(adj8.reshape(-1)),
                    from_torch(b0, dtype=wp.uint64),
                    from_torch(b1, dtype=wp.uint64),
                    from_torch(filter_offsets),
                    from_torch(filter_columns),
                    from_torch(self.cand_src),
                    from_torch(self.cand_dst),
                    self.cand_cap,
                    self.radius,
                    self.e_threshold,
                    use_adj8,
                    has_res,
                    int(self.directed),
                    self.ee_splits[0],
                    self.ee_splits[1],
                ],
                stream=st,
            )
            consume(1, self.e_meta)
