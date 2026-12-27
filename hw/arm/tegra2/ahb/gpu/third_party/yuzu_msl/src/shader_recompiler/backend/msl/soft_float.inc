/* (swvm) Doubles, which Metal has none of, and singles rounded another way than to nearest: exact, in integers. A double
 * is the ulong of its bits. The text is Metal and C++ both: the emitter takes it as a string (SOFT_FLOAT makes one of
 * it), tests/unit/soft_float.cpp as code. No loops.
 *
 * Rounding: 0 to nearest even, 1 down, 2 up, 3 towards zero (the instructions' own numbers).
 *
 * As measured on the console (tools/gputest/probes/ops_probe.py: doubles, rounded). Of a * b + c's operands that are not
 * a number b goes first, then c.
 *
 * ROUNDED_PRODUCT: FMUL alone, in floats, as fragment programs divide texture coordinates with it (.RZ). */
ROUNDED_PRODUCT(

/* The nearest, moved a step if it lies on the wrong side of the product: their difference is exact (a denormal
 * one Metal takes for zero: of products below 2^-79 the nearest stays now and then, below 2^-102 always). Zero times anything is 0. */
inline float swvm_product(float a, float b, uint mode) {
    if (a == 0.0f || b == 0.0f) return 0.0f;
    float r = a * b;
    float left = fma(a, b, -r);
    bool past = mode == 1u || (mode == 3u && r > 0.0f) ? left < 0.0f : left > 0.0f;
    bool away = mode != 3u && (r < 0.0f) == (mode == 1u);
    return past ? utof(ftou(r) + (away ? 1u : 0xffffffffu)) : r;
}
)
SOFT_FLOAT(

inline bool swvm_disnan(ulong a) { return (a & 0x7ffffffffffffffful) > 0x7ff0000000000000ul; }

/* @hi:@lo shifted right, what falls out kept as the last bit */
inline ulong2 swvm_dshr(ulong2 v, int n) {
    if (n <= 0) return v;
    if (n >= 128) return ulong2(0ul, ulong((v.x | v.y) != 0ul));
    if (n >= 64) {
        ulong out = v.y | (n > 64 ? v.x << (128 - n) : 0ul);
        return ulong2(0ul, (n > 64 ? v.x >> (n - 64) : v.x) | ulong(out != 0ul));
    }
    return ulong2(v.x >> n, (v.y >> n) | (v.x << (64 - n)) | ulong((v.y << (64 - n)) != 0ul));
}

inline ulong2 swvm_mul128(ulong a, ulong b) {
    ulong al = a & 0xfffffffful; ulong ah = a >> 32;
    ulong bl = b & 0xfffffffful; ulong bh = b >> 32;
    ulong ll = al * bl; ulong lh = al * bh; ulong hl = ah * bl;
    ulong mid = (ll >> 32) + (lh & 0xfffffffful) + (hl & 0xfffffffful);
    return ulong2(ah * bh + (lh >> 32) + (hl >> 32) + (mid >> 32), (mid << 32) | (ll & 0xfffffffful));
}

/* 1 if the @low bits (of which @half is the first) round @m away from zero */
inline ulong swvm_dround(bool neg, ulong m, ulong low, ulong half_, uint mode) {
    bool up = mode == 0u ? (low > half_ || (low == half_ && (m & 1ul) != 0ul)) : low != 0ul && mode == (neg ? 1u : 2u);
    return ulong(up);
}

/* The double nearest +-@m * 2^(@e - 63), @m with its top bit set (its last standing for all below it) */
inline ulong swvm_dpack(bool neg, int e, ulong m, uint mode) {
    int be = e + 1023;
    ulong sign = ulong(neg) << 63;
    if (be >= 2047) return sign | (mode == 0u || mode == (neg ? 1u : 2u) ? 0x7ff0000000000000ul : 0x7feffffffffffffful);
    if (be <= 0) {
        m = swvm_dshr(ulong2(0ul, m), 1 - be).y;
        be = 1;
    }
    ulong top = m >> 11;
    return sign | ((ulong(be - 1) << 52) + top + swvm_dround(neg, top, m & 0x7fful, 0x400ul, mode));
}

/* The same, a single; @ftz: none too small for a normal one */
inline uint swvm_fpack(bool neg, int e, ulong m, uint mode, bool ftz) {
    int be = e + 127;
    uint sign = uint(neg) << 31;
    if (be >= 255) return sign | (mode == 0u || mode == (neg ? 1u : 2u) ? 0x7f800000u : 0x7f7fffffu);
    if (be <= 0) {
        if (ftz) return sign;
        m = swvm_dshr(ulong2(0ul, m), 1 - be).y;
        be = 1;
    }
    ulong top = m >> 40;
    return sign | uint((ulong(be - 1) << 23) + top + swvm_dround(neg, top, m & 0xfffffffffful, 0x8000000000ul, mode));
}

struct swvm_dval { bool neg; int e; ulong m; };

/* A finite double's exponent, and its mantissa with bit 52 set (0: zero) */
inline swvm_dval swvm_dopen(ulong a) {
    swvm_dval r;
    r.neg = (a >> 63) != 0ul;
    int be = int((a >> 52) & 0x7fful);
    r.m = a & 0xffffffffffffful;
    if (be != 0) {
        r.m |= 0x10000000000000ul;
        r.e = be - 1023;
    } else if (r.m != 0ul) {
        int n = int(clz(r.m)) - 11;
        r.m <<= n;
        r.e = -1022 - n;
    } else {
        r.e = -5000;
    }
    return r;
}

/* a * b + c, all finite: as swvm_dpack takes it (@m 0: zero) */
inline swvm_dval swvm_dfused(ulong a, ulong b, ulong c, uint mode) {
    swvm_dval x = swvm_dopen(a); swvm_dval y = swvm_dopen(b); swvm_dval z = swvm_dopen(c);
    bool neg = x.neg != y.neg;
    swvm_dval r;
    ulong2 p = swvm_mul128(x.m << 10, y.m << 10);
    int ep = x.e + y.e;
    ulong2 q = ulong2(z.m << 8, 0ul);
    if (z.m == 0ul) {
        r.e = ep;
    } else if (x.m == 0ul || y.m == 0ul) {
        r.e = z.e;
    } else {
        r.e = max(ep, z.e);
        p = swvm_dshr(p, r.e - ep);
        q = swvm_dshr(q, r.e - z.e);
    }
    ulong2 s;
    if (neg == z.neg) {
        s.y = p.y + q.y;
        s.x = p.x + q.x + ulong(s.y < p.y);
        r.neg = neg;
    } else {
        bool less = p.x < q.x || (p.x == q.x && p.y < q.y);
        ulong2 big = less ? q : p; ulong2 small = less ? p : q;
        s.y = big.y - small.y;
        s.x = big.x - small.x - ulong(big.y < small.y);
        r.neg = less ? z.neg : neg;
    }
    if ((s.x | s.y) == 0ul) {
        r.m = 0ul;
        r.neg = neg == z.neg ? neg : mode == 1u;
        return r;
    }
    int n = s.x != 0ul ? int(clz(s.x)) : 64 + int(clz(s.y));
    r.e += 3 - n;
    ulong m = n >= 64 ? s.y << (n - 64) : (n != 0 ? (s.x << n) | (s.y >> (64 - n)) : s.x);
    r.m = m | ulong(n < 64 && (s.y << n) != 0ul);
    return r;
}

inline ulong swvm_dnan(ulong a) { return a | 0x8000000000000ul; }

inline bool swvm_disinf(ulong a) { return (a & 0x7ffffffffffffffful) == 0x7ff0000000000000ul; }

/* What a * b + c is if not all of them are finite, else 0 */
inline ulong swvm_dspecial(ulong a, ulong b, ulong c) {
    if (swvm_disnan(b)) return swvm_dnan(b);
    if (swvm_disnan(c)) return swvm_dnan(c);
    if (swvm_disnan(a)) return swvm_dnan(a);
    ulong sign = (a ^ b) & 0x8000000000000000ul;
    if (swvm_disinf(a) || swvm_disinf(b)) {
        if ((a << 1) == 0ul || (b << 1) == 0ul || (swvm_disinf(c) && ((c ^ sign) >> 63) != 0ul)) return 0x7ffffffffffffffful;
        return sign | 0x7ff0000000000000ul;
    }
    return swvm_disinf(c) ? c : 0ul;
}

inline ulong swvm_dfma(ulong a, ulong b, ulong c, uint mode) {
    ulong special = swvm_dspecial(a, b, c);
    if (special != 0ul) return special;
    swvm_dval r = swvm_dfused(a, b, c, mode);
    return r.m == 0ul ? ulong(r.neg) << 63 : swvm_dpack(r.neg, r.e, r.m, mode);
}
inline ulong swvm_dadd(ulong a, ulong b, uint mode) { return swvm_dfma(a, 0x3ff0000000000000ul, b, mode); }
/* (Plus a zero of the product's own sign: nothing.) */
inline ulong swvm_dmul(ulong a, ulong b, uint mode) { return swvm_dfma(a, b, (a ^ b) & 0x8000000000000000ul, mode); }

/* A single's bits as a double, exactly */
inline ulong swvm_f2d(uint a) {
    ulong sign = ulong(a >> 31) << 63;
    uint be = (a >> 23) & 0xffu;
    uint m = a & 0x7fffffu;
    if (be == 0xffu) return sign | 0x7ff0000000000000ul | (ulong(m) << 29) | (m != 0u ? 0x8000000000000ul : 0ul);
    if (be != 0u) return sign | (ulong(be + 896u) << 52) | (ulong(m) << 29);
    if (m == 0u) return sign;
    uint n = clz(m) - 8u;
    return sign | (ulong(897u - n) << 52) | ((ulong(m << n) & 0x7ffffful) << 29);
}

inline uint swvm_d2f(ulong a, uint mode, bool ftz) {
    uint sign = uint(a >> 63) << 31;
    if (swvm_disnan(a)) return sign | 0x7fc00000u | (uint(a >> 29) & 0x3fffffu);
    if (swvm_disinf(a)) return sign | 0x7f800000u;
    swvm_dval x = swvm_dopen(a);
    return x.m == 0ul ? sign : swvm_fpack(x.neg, x.e, x.m << 11, mode, ftz);
}

inline uint swvm_fflush(uint a) { return (a & 0x7f800000u) == 0u ? a & 0x80000000u : a; }

/* a * b + c of singles' bits, rounded once. @ftz: denormals are zeros, given and as a result. */
inline uint swvm_ffma(uint a, uint b, uint c, uint mode, bool ftz) {
    if (ftz) {
        a = swvm_fflush(a);
        b = swvm_fflush(b);
        c = swvm_fflush(c);
    }
    ulong x = swvm_f2d(a); ulong y = swvm_f2d(b); ulong z = swvm_f2d(c);
    ulong special = swvm_dspecial(x, y, z);
    if (special != 0ul) return swvm_disnan(special) ? 0x7fffffffu : swvm_d2f(special, mode, ftz);
    swvm_dval r = swvm_dfused(x, y, z, mode);
    return r.m == 0ul ? uint(r.neg) << 31 : swvm_fpack(r.neg, r.e, r.m, mode, ftz);
}
inline uint swvm_fadd(uint a, uint b, uint mode, bool ftz) { return swvm_ffma(a, 0x3f800000u, b, mode, ftz); }
/* As FFMA has it: denormals are zeros, and zero times anything is +0 */
inline bool swvm_fzero(uint a) { return (a & 0x7f800000u) == 0u; }
inline uint swvm_ffma_z(uint a, uint b, uint c, uint mode) {
    bool zero = swvm_fzero(a) || swvm_fzero(b);
    return swvm_ffma(zero ? 0u : a, zero ? 0u : b, c, mode, true);
}

/* To a whole number, still a double */
inline ulong swvm_dint(ulong a, uint mode) {
    int e = int((a >> 52) & 0x7fful) - 1023;
    ulong sign = a & 0x8000000000000000ul;
    bool neg = sign != 0ul;
    if (e >= 52) return swvm_disnan(a) ? swvm_dnan(a) : a;
    if ((a << 1) == 0ul) return a;
    if (e < 0) {
        bool one = mode == 0u ? (a & 0x7ffffffffffffffful) > 0x3fe0000000000000ul : mode == (neg ? 1u : 2u);
        return sign | (one ? 0x3ff0000000000000ul : 0ul);
    }
    int n = 52 - e;
    ulong low = a & ((1ul << n) - 1ul);
    ulong m = a - low;
    /* (The last bit of the whole part: at e 0 the leading one, not among the bits.) */
    return m + (swvm_dround(neg, e == 0 ? 1ul : m >> n, low, 1ul << (n - 1), mode) << n);
}

/* The whole number a double is, below 2^64: its magnitude, negated if it is negative */
inline ulong swvm_d2i(ulong a) {
    swvm_dval x = swvm_dopen(a);
    ulong m = x.e < 0 || x.e > 63 ? 0ul : (x.e >= 52 ? x.m << (x.e - 52) : x.m >> (52 - x.e));
    return x.neg ? 0ul - m : m;
}
inline ulong swvm_u2d(ulong a, bool neg, uint mode) {
    if (a == 0ul) return 0ul;
    int n = int(clz(a));
    return swvm_dpack(neg, 63 - n, a << n, mode);
}
inline ulong swvm_i2d(ulong a, uint mode) {
    bool neg = (a >> 63) != 0ul;
    return swvm_u2d(neg ? 0ul - a : a, neg, mode);
}
inline uint swvm_u2f(ulong a, bool neg, uint mode) {
    if (a == 0ul) return 0u;
    int n = int(clz(a));
    return swvm_fpack(neg, 63 - n, a << n, mode, false);
}
inline uint swvm_i2f(ulong a, uint mode) {
    bool neg = (a >> 63) != 0ul;
    return swvm_u2f(neg ? 0ul - a : a, neg, mode);
}

/* -1, 0, 1; 2: unordered */
inline int swvm_dcmp(ulong a, ulong b) {
    if (swvm_disnan(a) || swvm_disnan(b)) return 2;
    if (((a | b) << 1) == 0ul) return 0;
    long x = long((a >> 63) != 0ul ? 0x8000000000000000ul - a : a);
    long y = long((b >> 63) != 0ul ? 0x8000000000000000ul - b : b);
    return x < y ? -1 : int(x > y);
}
/* The other operand of one that is not a number; -0 is below +0 */
inline ulong swvm_dpick(ulong a, ulong b, bool larger) {
    if (swvm_disnan(a)) return swvm_disnan(b) ? swvm_dnan(b) : b;
    if (swvm_disnan(b)) return a;
    long x = long((a >> 63) != 0ul ? 0x7ffffffffffffffful - (a & 0x7ffffffffffffffful) + 0x8000000000000000ul : a);
    long y = long((b >> 63) != 0ul ? 0x7ffffffffffffffful - (b & 0x7ffffffffffffffful) + 0x8000000000000000ul : b);
    return (x < y) != larger ? a : b;
}
/* A 32-bit whole number as a single, not to nearest (@neg: minus @a) */
inline uint swvm_u2f32(uint a, bool neg, uint mode) {
    if (a == 0u) return 0u;
    uint n = clz(a);
    a <<= n;
    return (uint(neg) << 31) + ((157u - n) << 23) + (a >> 8) + uint((a & 0xffu) != 0u && mode == (neg ? 1u : 2u));
}
inline uint swvm_i2f32(uint a, uint mode) {
    bool neg = (a >> 31) != 0u;
    return swvm_u2f32(neg ? 0u - a : a, neg, mode);
}

/* A single as one that a half float holds (@ftz: denormals are zeros given, not as a result) */
inline uint swvm_fhalf(uint a, uint mode, bool ftz) {
    uint sign = a & 0x80000000u;
    bool neg = sign != 0u;
    a = (ftz ? swvm_fflush(a) : a) ^ sign;
    if (a == 0u || a >= 0x7f800000u) return sign | a;
    int be = int(a >> 23) - 112;
    if (be >= 31) return sign | (mode == 0u || mode == (neg ? 1u : 2u) ? 0x7f800000u : 0x477fe000u);
    uint m = (a & 0x7fffffu) | 0x800000u;
    int drop = 13 + max(0, 1 - be);
    if (drop > 24) return sign | (mode == (neg ? 1u : 2u) ? 0x33800000u : 0u);
    uint low = m & ((1u << drop) - 1u);
    uint top = m >> drop;
    top += uint(swvm_dround(neg, ulong(top), ulong(low), 1ul << (drop - 1), mode));
    if (be >= 1) {
        uint r = (uint(be + 111) << 23) + (top << 13);
        return sign | (r > 0x477fe000u ? (mode == 0u || mode == (neg ? 1u : 2u) ? 0x7f800000u : 0x477fe000u) : r);
    }
    return sign | (top == 0u ? 0u : ftou(float(top)) - (24u << 23));
}

/* RCP64H and RSQ64H: of the double of @h's upper word, the result's; denormals are zeros, given and as a result */
inline uint swvm_rcp64h(uint h) {
    uint sign = h & 0x80000000u;
    int be = int((h >> 20) & 0x7ffu);
    if (be == 0) return sign | 0x7ff00000u;
    if (be == 0x7ff) return (h & 0xfffffu) != 0u ? 0x7fffffffu : sign;
    uint r = ftou(1.0f / utof(0x3f800000u | ((h & 0xfffffu) << 3)));
    be = 2046 - be + int(r >> 23) - 127;
    return be <= 0 ? sign : sign | (uint(be) << 20) | ((r >> 3) & 0xfffffu);
}
inline uint swvm_rsq64h(uint h) {
    uint sign = h & 0x80000000u;
    int be = int((h >> 20) & 0x7ffu);
    if (be == 0) return sign | 0x7ff00000u;
    if (sign != 0u || h > 0x7ff00000u) return 0x7fffffffu;
    if (be == 0x7ff) return 0u;
    /* (be - 1023 is odd where be is even) */
    uint r = ftou(rsqrt(utof(((be & 1) != 0 ? 0x3f800000u : 0x40000000u) | ((h & 0xfffffu) << 3))));
    be = 1023 - ((be - 1023) >> 1) + int(r >> 23) - 127;
    return (uint(be) << 20) | ((r >> 3) & 0xfffffu);
}
)
