#version 330 core
// Bakes one planet's surface into an equirectangular texture.
//
// Every pattern is evaluated on the unit sphere (z is the planet's pole), so
// the map has no seam at the date line and no smearing at the poles beyond
// what the equirectangular layout itself imposes.
//
// Output: rgb = display albedo, a = emission mask (melt, for lava worlds).
//
// Nothing here knows a temperature or a size. The pattern and palette were
// chosen by assets/surfaces.py from the catalogue; this only draws them.

in vec2 v_uv;

uniform int u_pattern;          // index into renderer.SURFACE_PATTERNS
uniform vec3 u_seed;            // noise-domain offset, per planet
uniform vec3 u_color_a;         // light: zones / highlands / ice
uniform vec3 u_color_b;         // dark: belts / lowlands / crust
uniform vec3 u_color_c;         // accent: storms / regolith / lineae
uniform float u_band_frequency;
uniform float u_contrast;
uniform float u_turbulence;
uniform float u_features;

out vec4 frag_color;

const float PI = 3.14159265359;

// -- noise ---------------------------------------------------------------
// PCG3D (Jarzynski & Olano 2020): an integer hash, so the pattern does not
// band or repeat the way sin()-based hashes do far from the origin.
uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

vec3 hash3(ivec3 cell) {
    return vec3(pcg3d(uvec3(cell + ivec3(65536)))) * (1.0 / 4294967295.0);
}

float gradient_noise(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n[8];
    for (int k = 0; k < 8; ++k) {
        ivec3 o = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        vec3 g = hash3(i + o) * 2.0 - 1.0;
        n[k] = dot(g, f - vec3(o));
    }
    return mix(mix(mix(n[0], n[1], u.x), mix(n[2], n[3], u.x), u.y),
               mix(mix(n[4], n[5], u.x), mix(n[6], n[7], u.x), u.y), u.z);
}

float fbm(vec3 p, int octaves) {
    float total = 0.0;
    float amplitude = 0.5;
    for (int k = 0; k < octaves; ++k) {
        total += amplitude * gradient_noise(p);
        p = p * 2.03 + vec3(1.7, 9.2, 3.1);
        amplitude *= 0.5;
    }
    return total;  // roughly [-0.6, 0.6]
}

float ridged(vec3 p, int octaves) {
    float total = 0.0;
    float amplitude = 0.5;
    for (int k = 0; k < octaves; ++k) {
        total += amplitude * (1.0 - abs(gradient_noise(p) * 2.0));
        p = p * 2.11 + vec3(4.3, 1.1, 7.7);
        amplitude *= 0.5;
    }
    return total;  // [0, 1)
}

// Distance to the nearest feature point (F1) and that point's cell hash.
vec2 worley(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    float best = 8.0;
    float id = 0.0;
    for (int z = -1; z <= 1; ++z)
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
        ivec3 o = ivec3(x, y, z);
        vec3 h = hash3(i + o);
        float d = length(vec3(o) + h - f);
        if (d < best) { best = d; id = fract(h.x * 7.13 + h.y * 3.71); }
    }
    return vec2(best, id);
}

// Impact craters: dark floor, bright raised rim, fading ejecta.
float craters(vec3 p, float scale, float density) {
    vec2 w = worley(p * scale);
    if (w.y > density) return 1.0;
    float r = 0.28 + 0.12 * fract(w.y * 13.7);
    float floor_dark = 1.0 - 0.18 * (1.0 - smoothstep(r * 0.7, r * 0.95, w.x));
    float rim = 0.20 * exp(-pow((w.x - r) / (0.08 * r + 0.02), 2.0));
    return floor_dark + rim;
}

// -- patterns ------------------------------------------------------------
vec3 banded(vec3 d) {
    vec3 q = d * 1.6 + u_seed;
    vec3 warp = vec3(fbm(q, 4), fbm(q + 5.2, 4), fbm(q + 9.7, 4));
    float lat = asin(clamp(d.z, -1.0, 1.0));
    float lat_w = lat + u_turbulence * 0.10 * fbm(d * 3.5 + warp * 2.0 + u_seed, 5);

    // Bands of irregular width: three incommensurate harmonics.
    float f = max(u_band_frequency, 1.0);
    float b = 0.55 * sin(lat_w * f + u_seed.x)
            + 0.30 * sin(lat_w * f * 2.31 + u_seed.y)
            + 0.25 * sin(lat_w * f * 0.53 + u_seed.z);
    // Zonal streaks: noise stretched along longitude by squashing the pole axis.
    float streak = fbm(vec3(d.xy * 2.5, d.z * 26.0) + warp * 0.8 + u_seed, 5);
    // Belts (dark) and zones (light) with crisp, turbulent edges.
    float t = 0.5 + 0.42 * b + streak * 0.45;
    float edge = 0.30 * (1.0 - u_contrast) + 0.04;
    vec3 color = mix(u_color_b, u_color_a, smoothstep(0.5 - edge, 0.5 + edge, t));
    // Tint within belts and zones, so neighbouring bands are not identical.
    float tint = fbm(vec3(0.0, 0.0, lat_w * 3.0) + u_seed.zxy, 3);
    color = mix(color, u_color_c, clamp(tint * 1.2, 0.0, 0.35));
    color *= 0.94 + 0.12 * fbm(vec3(d.xy * 6.0, d.z * 40.0) + warp + u_seed, 3);

    // Vortices: a few seeded ovals, wider than tall, with a lighter rim.
    for (int k = 0; k < 4; ++k) {
        vec3 h = hash3(ivec3(int(u_seed.x) + 31 * k, int(u_seed.y) + 7 * k, k));
        if (h.z > u_features) continue;
        float s_lat = (h.x * 2.0 - 1.0) * 0.9;
        float s_lon = h.y * 2.0 * PI;
        float lon = atan(d.y, d.x);
        float dlon = mod(lon - s_lon + PI, 2.0 * PI) - PI;
        vec2 e = vec2(dlon * cos(lat) / 2.1, (lat_w - s_lat));
        float size = 0.05 + 0.10 * fract(h.x * 11.3 + h.y);
        float r = length(e) / size;
        float swirl = fbm(vec3(e * 9.0 / size, float(k)) + u_seed, 3);
        float core = 1.0 - smoothstep(0.55, 1.0, r + 0.15 * swirl);
        float ring = exp(-pow((r - 1.0) * 4.0, 2.0));
        color = mix(color, u_color_c, core * 0.85);
        color = mix(color, u_color_a * 1.05, ring * 0.35);
    }

    // Polar regions lose the banding and darken slightly.
    float polar = smoothstep(0.78, 0.98, abs(d.z));
    color = mix(color, mix(u_color_b, u_color_a, 0.45) * 0.85, polar * 0.7);
    return color;
}

vec3 ice_giant(vec3 d) {
    float lat = asin(clamp(d.z, -1.0, 1.0));
    float soft = fbm(d * 1.4 + u_seed, 4);
    float b = sin((lat + 0.05 * soft) * max(u_band_frequency, 1.0) + u_seed.x);
    vec3 color = mix(u_color_b, u_color_a, 0.5 + 0.5 * b * u_contrast);
    color *= 0.95 + 0.1 * fbm(vec3(d.xy * 2.0, d.z * 14.0) + u_seed, 4);

    // Bright, thin methane-ice cloud streaks at a few latitudes.
    float streaks = ridged(vec3(d.xy * 3.0, d.z * 30.0) + u_seed + 2.0, 4);
    float lane = smoothstep(0.55, 0.0, abs(fract(lat * 2.2 + u_seed.y) - 0.5) * 2.0);
    color = mix(color, u_color_c, smoothstep(0.62, 0.9, streaks) * lane * u_features * 1.6);

    // One dark oval, if the seed asks for one.
    vec3 h = hash3(ivec3(u_seed));
    if (h.z < u_features) {
        float s_lat = (h.x * 2.0 - 1.0) * 0.6;
        float lon = atan(d.y, d.x);
        float dlon = mod(lon - h.y * 2.0 * PI + PI, 2.0 * PI) - PI;
        vec2 e = vec2(dlon * cos(lat) / 1.8, lat - s_lat);
        float spot = 1.0 - smoothstep(0.6, 1.0, length(e) / 0.09);
        color = mix(color, u_color_b * 0.55, spot * 0.8);
    }
    return color;
}

vec3 haze(vec3 d) {
    float lat = asin(clamp(d.z, -1.0, 1.0));
    float warp = fbm(d * 1.2 + u_seed, 4);
    float b = sin((lat + 0.08 * warp) * max(u_band_frequency, 1.0) * 0.7 + u_seed.x);
    vec3 color = mix(u_color_b, u_color_a, 0.5 + 0.5 * b * u_contrast);
    color *= 0.94 + 0.12 * fbm(vec3(d.xy * 2.0, d.z * 10.0) + u_seed, 4);
    // Photochemical haze collects into brighter polar hoods.
    color = mix(color, u_color_c, smoothstep(0.55, 0.95, abs(d.z)) * 0.5);
    return color;
}

vec3 rocky(vec3 d) {
    vec3 q = d + u_seed * 0.01;
    float relief = fbm(q * 1.8 + u_seed, 6) + 0.45 * (ridged(q * 3.5 + u_seed, 5) - 0.5);
    float edge = 0.35 * (1.0 - u_contrast) + 0.05;
    vec3 color = mix(u_color_b, u_color_a, smoothstep(-edge, edge, relief));
    // Lighter regolith and darker basalt flows.
    float patches = fbm(q * 5.0 + u_seed + 3.3, 4);
    color = mix(color, u_color_c, smoothstep(0.08, 0.35, patches) * 0.45);
    color *= 0.86 + 0.28 * (0.5 + fbm(q * 28.0 + u_seed, 3));

    float density = u_features;
    color *= craters(q + u_seed * 0.1, 5.0, density * 0.5);
    color *= craters(q + u_seed * 0.2, 11.0, density * 0.7);
    color *= craters(q + u_seed * 0.3, 23.0, density * 0.9);
    return color;
}

vec3 icy(vec3 d) {
    vec3 q = d + u_seed * 0.01;
    float tone = fbm(q * 2.2 + u_seed, 5);
    vec3 color = mix(u_color_a, u_color_b, smoothstep(-0.1, 0.35, tone) * u_contrast);
    // Lineae: long, thin fractures.
    float cracks = ridged(q * 2.6 + u_seed + 7.0, 5);
    color = mix(color, u_color_c, smoothstep(0.80, 0.95, cracks) * 0.65);
    color *= 0.94 + 0.12 * (0.5 + fbm(q * 30.0 + u_seed, 3));
    color *= craters(q + u_seed * 0.2, 8.0, u_features * 0.35);
    return color;
}

vec4 lava(vec3 d) {
    vec3 q = d + u_seed * 0.01;
    float crust = fbm(q * 2.5 + u_seed, 5);
    vec3 color = mix(u_color_b, u_color_a, smoothstep(-0.3, 0.3, crust));
    color = mix(color, u_color_c, smoothstep(0.2, 0.5, fbm(q * 7.0 + u_seed + 1.0, 4)) * 0.3);

    // Melt: a crack network everywhere, plus pools and seas that grow with
    // u_contrast (the fraction of the surface that is molten).
    float cracks = smoothstep(0.86, 0.97, ridged(q * 3.0 + u_seed + 4.0, 5));
    float seas = smoothstep(0.35 - u_contrast * 0.9, 0.42 - u_contrast * 0.9,
                            fbm(q * 1.6 + u_seed + 8.0, 5));
    float melt = clamp(max(cracks, seas), 0.0, 1.0);
    float flicker = 0.75 + 0.25 * (0.5 + fbm(q * 18.0 + u_seed, 3));
    color = mix(color, vec3(0.30, 0.08, 0.03), melt);
    return vec4(color, melt * flicker);
}

vec3 plain(vec3 d) {
    float tone = fbm(d * 1.5 + u_seed, 3);
    return mix(u_color_b, u_color_a, 0.5 + tone * u_contrast);
}

void main() {
    float lon = (v_uv.x - 0.5) * 2.0 * PI;
    float lat = (v_uv.y - 0.5) * PI;
    vec3 d = vec3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));

    vec4 result;
    if (u_pattern == 1)      result = vec4(banded(d), 0.0);
    else if (u_pattern == 2) result = vec4(ice_giant(d), 0.0);
    else if (u_pattern == 3) result = vec4(haze(d), 0.0);
    else if (u_pattern == 4) result = vec4(rocky(d), 0.0);
    else if (u_pattern == 5) result = vec4(icy(d), 0.0);
    else if (u_pattern == 6) result = lava(d);
    else                     result = vec4(plain(d), 0.0);

    frag_color = vec4(clamp(result.rgb, 0.0, 1.0), clamp(result.a, 0.0, 1.0));
}
