#version 330 core
// Camera-facing glow billboard, one instance per star.
//
// The quad is sized in pixels: a multiple of the star's projected radius,
// but never smaller than a few pixels, so a star too far away to cover a
// pixel still reads as a point of light. Depth is the star's centre, so the
// part of the halo behind the star's own disc is hidden by it.

layout(location = 3) in vec3 instance_position;
layout(location = 4) in float instance_radius;
layout(location = 5) in vec3 instance_color;

uniform mat4 u_view_projection;
uniform vec2 u_viewport;          // pixels
uniform float u_projection_scale; // 1 / tan(fov_y / 2)
uniform float u_glow_scale;       // halo radius / disc radius
uniform float u_min_pixels;       // smallest halo radius, pixels
uniform float u_max_pixels;       // largest halo radius, pixels

out vec2 v_offset;
out vec3 v_color;
out float v_core;

const vec2 CORNERS[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));

void main() {
    vec2 corner = CORNERS[gl_VertexID];
    vec4 clip = u_view_projection * vec4(instance_position, 1.0);
    v_color = instance_color;
    v_offset = corner;
    if (clip.w <= 0.0) {
        v_core = 1.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // behind the camera: off-screen
        return;
    }
    float disc_px = instance_radius * u_projection_scale / clip.w * 0.5 * u_viewport.y;
    float halo_px = clamp(disc_px * u_glow_scale, u_min_pixels, max(u_max_pixels, u_min_pixels));
    halo_px = max(halo_px, disc_px * 1.05);
    v_core = disc_px / halo_px;
    vec2 ndc = corner * halo_px * 2.0 / u_viewport;
    gl_Position = vec4(clip.xy + ndc * clip.w, clip.z, clip.w);
}
