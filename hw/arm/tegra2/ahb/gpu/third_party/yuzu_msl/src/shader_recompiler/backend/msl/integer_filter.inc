        /*
         * (swvm) Integer textures filtered as the console filters them (measured, tools/gputest ops_probe filter_2d,
         * filter_3d, filter_cube), of components T, uint or int: coordinates to 1/256 of a texel, the nearest, levels to
         * 1/256, down. A weight of 256 is shared out: by the level, then at each by z, x and y, each time to 1/256, halves as swvm_shared has them.
         * The sum of the weighted texels is rounded as swvm_ifilt1's.
         *
         * swvm_ifilt_lod: at level @lod of texture @t; @k its border's coverage, @c the coordinates, @l the array's
         * layer, @o the offset, @b the border, @fl swvm_ifilt's flags, @md kSamplerFilters', @r the sampler's levels. Each texel is sampled at its
         * centre, for the sampler to repeat, clamp or mirror; a cube's at its centre on its face, or past the face's edge
         * (on the face there), where not each face is filtered by itself.
         */
        header += R"(template <typename T>
inline float3 swvm_isize(texture2d<T> t, uint l) { return float3(t.get_width(l), t.get_height(l), 1); }
template <typename T>
inline float3 swvm_isize(texture2d_array<T> t, uint l) { return float3(t.get_width(l), t.get_height(l), 1); }
template <typename T>
inline float3 swvm_isize(texture3d<T> t, uint l) { return float3(t.get_width(l), t.get_height(l), t.get_depth(l)); }
template <typename T>
inline float3 swvm_isize(texturecube<T> t, uint l) { return float3(t.get_width(l), t.get_width(l), 1); }
template <typename T>
inline float3 swvm_isize(texturecube_array<T> t, uint l) { return float3(t.get_width(l), t.get_width(l), 1); }
inline float3 swvm_iface(float3 d, thread int& k) {
  const float3 a = abs(d);
  float3 r;
  if (a.z >= a.x && a.z >= a.y) { k = d.z < 0.0f ? 5 : 4; r = float3(d.z < 0.0f ? -d.x : d.x, -d.y, a.z); }
  else if (a.y >= a.x) { k = d.y < 0.0f ? 3 : 2; r = float3(d.x, d.y < 0.0f ? -d.z : d.z, a.y); }
  else { k = d.x < 0.0f ? 1 : 0; r = float3(d.x < 0.0f ? d.z : -d.z, -d.y, a.x); }
  return float3(r.xy / r.z * 0.5f + 0.5f, 0.5f);
}
inline float3 swvm_idirection(int k, float2 p) {
  const float2 s = p * 2.0f - 1.0f;
  switch (k) {
  case 0: return float3(1.0f, -s.y, -s.x);
  case 1: return float3(-1.0f, -s.y, s.x);
  case 2: return float3(s.x, 1.0f, s.y);
  case 3: return float3(s.x, -1.0f, -s.y);
  case 4: return float3(s.x, -s.y, 1.0f);
  default: return float3(-s.x, -s.y, -1.0f);
  }
}
struct swvm_icell { float3 at; int face; };
template <typename T> inline swvm_icell swvm_istart(texture2d<T>, float3 c) { return { float3(c.xy, 0.5f), 0 }; }
template <typename T> inline swvm_icell swvm_istart(texture2d_array<T>, float3 c) { return { float3(c.xy, 0.5f), 0 }; }
template <typename T> inline swvm_icell swvm_istart(texture3d<T>, float3 c) { return { c, 0 }; }
template <typename T>
inline swvm_icell swvm_istart(texturecube<T>, float3 c) { int k; const float3 p = swvm_iface(c, k); return { p, k }; }
template <typename T>
inline swvm_icell swvm_istart(texturecube_array<T>, float3 c) { int k; const float3 p = swvm_iface(c, k); return { p, k }; }
inline float3 swvm_iinside(int k, int3 q, float n, uint md) {
  if (md & 16u) { q.xy = int2(float2(q.xy) - floor(float2(q.xy) / n) * n); }
  if (md & 32u) { q.xy = clamp(q.xy, int2(0), int2(int(n) - 1)); }
  return swvm_idirection(k, (float2(q.xy) + 0.5f) / n);
}
template <typename T>
inline vec<T, 4> swvm_itexel(texture2d<T> t, sampler s, int, uint, int3 q, float3 n, uint lv, uint) {
  return t.sample(s, (float2(q.xy) + 0.5f) / n.xy, level(float(lv)));
}
template <typename T>
inline vec<T, 4> swvm_itexel(texture2d_array<T> t, sampler s, int, uint l, int3 q, float3 n, uint lv, uint) {
  return t.sample(s, (float2(q.xy) + 0.5f) / n.xy, l, level(float(lv)));
}
template <typename T>
inline vec<T, 4> swvm_itexel(texture3d<T> t, sampler s, int, uint, int3 q, float3 n, uint lv, uint) {
  return t.sample(s, (float3(q) + 0.5f) / n, level(float(lv)));
}
template <typename T>
inline vec<T, 4> swvm_itexel(texturecube<T> t, sampler s, int k, uint, int3 q, float3 n, uint lv, uint md) {
  return t.sample(s, swvm_iinside(k, q, n.x, md), level(float(lv)));
}
template <typename T>
inline vec<T, 4> swvm_itexel(texturecube_array<T> t, sampler s, int k, uint l, int3 q, float3 n, uint lv, uint md) {
  return t.sample(s, swvm_iinside(k, q, n.x, md), l, level(float(lv)));
}
/* @w shared between two texels, the second @f 256ths of the way: the @upper one's share is rounded, halves up, or else the
 * lower one's; the other has the rest. */
inline int2 swvm_shared(int w, int f, bool upper) {
  const int r = (w * (upper ? f : 256 - f) + 128) >> 8;
  return upper ? int2(w - r, r) : int2(r, w - r);
}
template <typename T, typename K>
inline float4 swvm_ifilt_lod(T t, K k, sampler s, float3 c, uint l, int3 o, float4 b, uint fl, uint md, float2 r,
                             float lod) {
  lod = min(max(lod, r.x), r.y);
  const uint last = t.get_num_mip_levels() - 1u;
  const bool linear = (md & (lod > 0.0f ? 2u : 1u)) != 0u;
  const float at = clamp(lod, 0.0f, float(last));
  const int fixed_lod = (md & 8u) ? int(at * 256.0f) : (md & 4u) ? int(at + 0.5f) * 256 : 0;
  const swvm_icell from = swvm_istart(t, c);
  long4 sum = long4(0);
  for (int m = 0; m < 2; m++) {
    const int share = m ? fixed_lod & 255 : 256 - (fixed_lod & 255);
    if (share == 0) { continue; }
    const uint lv = min(uint(fixed_lod >> 8) + uint(m), last);
    const float3 n = swvm_isize(t, lv), p = from.at * n;
    const int3 q = int3(floor((p - 0.5f) * 256.0f + 0.5f));
    const int3 f = linear ? q & 255 : int3(0), cell = (linear ? q >> 8 : int3(floor(p))) + o;
    const int2 z = swvm_shared(share, f.z, false);
    for (int i = 0; i < 8; i++) {
      const int2 x = swvm_shared(z[i >> 2], f.x, true);
      const int w = swvm_shared(x[i & 1], f.y, (i & 1) != 0)[(i >> 1) & 1];
      if (w == 0) { continue; }
      const int3 qi = cell + int3(i & 1, (i >> 1) & 1, i >> 2);
      uint4 v = as_type<uint4>(swvm_itexel(t, s, from.face, l, qi, n, lv, md));
      if ((fl & 1u) && float(swvm_itexel(k, s, from.face, l, qi, n, lv, md).x) < 0.5f) { v = as_type<uint4>(b); }
      sum += long(w) * ((fl & 2u) ? long4(as_type<int4>(v)) : long4(v));
    }
  }
  return as_type<float4>(uint4((sum + ((fl & 4u) ? 0l : 128l)) >> 8l));
}
/* The level of a gradient, of coordinates across @n texels. */
inline float swvm_ilevel(float3 dx, float3 dy, float3 n) {
  dx *= n; dy *= n;
  return 0.5f * log2(max(dot(dx, dx), dot(dy, dy)));
}
)";
