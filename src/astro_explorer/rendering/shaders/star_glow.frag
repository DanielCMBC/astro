#version 330 core
// Additive glow around a star: a bright core where the disc is smaller than
// a pixel, and a soft corona-like halo falling off outside the limb. It is
// glare - an optical effect of looking at something bright - and carries no
// information beyond the star's display colour.

in vec2 v_offset;
in vec3 v_color;
in float v_core;

uniform float u_intensity;

out vec4 frag_color;

void main() {
    float r = length(v_offset);
    if (r > 1.0) discard;

    // 0 at the limb, 1 at the halo's edge.
    float x = clamp((r - v_core) / max(1.0 - v_core, 1e-3), 0.0, 1.0);
    float halo = 0.55 * exp(-x * 5.0) + 0.45 * pow(1.0 - x, 4.0);
    // A star smaller than its halo's core gets a bright, near-white point.
    float point = (1.0 - smoothstep(0.0, 0.35, r)) * (1.0 - smoothstep(0.05, 0.3, v_core));
    float fade = 1.0 - smoothstep(0.85, 1.0, r);

    vec3 color = v_color * halo * fade * u_intensity + mix(v_color, vec3(1.0), 0.25) * point * 0.9;
    frag_color = vec4(color, 1.0);
}
