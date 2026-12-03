#version 330 core
// Star fragment shader: limb darkening, granulation and HDR emission.
// The colour arrives already derived from effective temperature by the
// science layer; this shader never computes it.
//
// Limb darkening is applied per channel. Real limb darkening is stronger at
// shorter wavelengths, which is why the edge of the Sun is redder as well as
// dimmer; the blue coefficient is u_limb_darkening and red and green are
// scaled down from it. Granulation is a cellular pattern - bright convective
// cells, dark lanes between them - evolving slowly with u_time. There are no
// starspots: nothing in the catalogue says where they would be.

in vec3 v_normal;
in vec3 v_view_direction;
in vec3 v_color;

uniform float u_limb_darkening;   // linear-law coefficient, typically 0.6
uniform float u_granulation;      // 0 disables the texture entirely
uniform float u_exposure;
uniform float u_time;

out vec4 frag_color;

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

float value_noise(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n[8];
    for (int k = 0; k < 8; ++k) {
        n[k] = hash3(i + ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1)).x;
    }
    return mix(mix(mix(n[0], n[1], f.x), mix(n[2], n[3], f.x), f.y),
               mix(mix(n[4], n[5], f.x), mix(n[6], n[7], f.x), f.y), f.z);
}

// F2 - F1 of a jittered grid: ~0 on the lanes between cells, larger inside.
float cells(vec3 p, float t) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    float f1 = 8.0;
    float f2 = 8.0;
    for (int z = -1; z <= 1; ++z)
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
        ivec3 o = ivec3(x, y, z);
        vec3 h = hash3(i + o);
        // Feature points drift, so the granules slowly churn.
        vec3 point = vec3(o) + 0.5 + 0.4 * sin(t * (0.4 + h) + 6.2831 * h);
        float d = length(point - f);
        if (d < f1) { f2 = f1; f1 = d; } else if (d < f2) { f2 = d; }
    }
    return f2 - f1;
}

void main() {
    vec3 normal = normalize(v_normal);
    float mu = clamp(dot(normal, normalize(v_view_direction)), 0.0, 1.0);

    // Linear law per channel: I(mu)/I(1) = 1 - a(1 - mu).
    vec3 a = u_limb_darkening * vec3(0.62, 0.82, 1.0);
    vec3 limb = vec3(1.0) - a * (1.0 - mu);

    float texture_term = 1.0;
    if (u_granulation > 0.0) {
        float t = u_time * 0.08;
        // Warp the lookup a little so the cells are irregular, not a honeycomb.
        vec3 warp = vec3(value_noise(normal * 9.0), value_noise(normal * 9.0 + 4.1),
                         value_noise(normal * 9.0 + 8.3)) - 0.5;
        float granules = smoothstep(0.0, 0.55, cells(normal * 34.0 + warp * 1.2, t));
        float mottling = value_noise(normal * 5.0 + vec3(0.0, 0.0, t * 0.05));
        float grain = value_noise(normal * 140.0);
        float pattern = 0.70 + 0.24 * granules + 0.06 * grain;
        pattern *= 0.88 + 0.24 * mottling;
        // Granulation contrast falls towards the limb, where the line of
        // sight grazes the photosphere.
        texture_term = mix(1.0, pattern, u_granulation * 1.6 * (0.35 + 0.65 * mu));
    }

    vec3 radiance = v_color * limb * texture_term * u_exposure;

    // Exponential tone map: the star is an HDR emitter, the display is not.
    // It keeps the centre bright without flattening the colour to grey.
    vec3 mapped = vec3(1.0) - exp(-radiance * 1.05);
    frag_color = vec4(mapped, 1.0);
}
