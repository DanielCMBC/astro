#version 330 core
// A planet drawn with its baked surface texture.
//
// Surfaces live in one texture array (an atlas of equirectangular maps), so
// every textured planet at one level of detail is a single instanced draw.
// Each map is in the planet's own frame, whose pole the scene builder
// aligned with the drawn orbit's normal - zero obliquity, a display
// assumption stated in the inspector. Lighting is Lambert with a little
// wrap for bodies with an atmosphere, a limb-haze rim, and emission: melt
// from the texture's alpha channel and, for the hottest giants, thermal
// glow from the whole photosphere, strongest on the day side.

in vec3 v_normal;
in vec3 v_light_direction;
in vec3 v_view_direction;
in vec3 v_body_direction;
flat in float v_layer;
flat in vec3 v_emission_color;
flat in vec4 v_emission;          // strength, texture-masked, day-side, night glow
flat in vec3 v_haze_color;
flat in vec2 v_haze;              // rim strength, terminator wrap

uniform sampler2DArray u_surfaces;
uniform float u_ambient;
uniform float u_exposure;

out vec4 frag_color;

const float PI = 3.14159265359;

void main() {
    vec3 normal = normalize(v_normal);
    vec3 light = normalize(v_light_direction);
    vec3 view = normalize(v_view_direction);

    vec3 d = normalize(v_body_direction);
    float u1 = atan(d.y, d.x) / (2.0 * PI) + 0.5;
    float v = asin(clamp(d.z, -1.0, 1.0)) / PI + 0.5;

    // Tarini's seam fix: u jumps from 1 to 0 at the date line, and the
    // derivative there would select the smallest mip level. A second u that
    // jumps on the opposite meridian is continuous where the first is not;
    // use whichever has the smaller screen-space derivative.
    float u2 = fract(u1 + 0.5) - 0.5;
    vec2 dx = vec2(dFdx(u1), dFdx(v));
    vec2 dy = vec2(dFdy(u1), dFdy(v));
    if (fwidth(u1) > fwidth(u2) + 1e-6) {
        dx.x = dFdx(u2);
        dy.x = dFdy(u2);
    }
    vec4 surface = textureGrad(u_surfaces, vec3(u1, v, v_layer), dx, dy);

    float n_dot_l = dot(normal, light);
    float wrap = v_haze.y;
    float lit = clamp((n_dot_l + wrap) / (1.0 + wrap), 0.0, 1.0);
    vec3 color = surface.rgb * (lit + u_ambient);

    // Limb haze, on the lit side only.
    float rim = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    color += v_haze_color * rim * v_haze.x * smoothstep(-0.25, 0.35, n_dot_l);

    // Thermal emission. A tidally locked planet is hottest on the
    // hemisphere facing its star, so the glow follows the light: fully for
    // melt, partly for an ultra-hot giant's whole photosphere.
    float day = smoothstep(-0.35, 0.45, n_dot_l);
    float hot_side = mix(0.45 + 0.55 * day, day, v_emission.z);
    float mask = mix(1.0, surface.a, v_emission.y);
    // Cooler, redder melt at the edges of a flow; the emission colour at its core.
    vec3 glow = mix(vec3(0.55, 0.07, 0.02), v_emission_color, mask * mask);
    color += glow * mask * v_emission.x * hot_side * 1.1;

    // Thermal emission from the night side of the hottest giants.
    float night = 1.0 - smoothstep(-0.15, 0.25, n_dot_l);
    color += v_emission_color * v_emission.w * night * 0.45;

    // Exponential tone map: brighter mid-tones than Reinhard, so the
    // surface stays readable; the star remains the only HDR emitter.
    color = vec3(1.0) - exp(-color * u_exposure);
    frag_color = vec4(color, 1.0);
}
