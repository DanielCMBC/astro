#version 330 core
// Vertex stage for textured planets. Instanced like planet.vert, but each
// instance also says which atlas layer it samples, how its texture is
// oriented and how it is lit, so planets with different surfaces still
// share one draw call.

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

in vec3 instance_position;
in float instance_radius;
in float instance_layer;
in vec3 instance_axis_x;
in vec3 instance_axis_y;
in vec3 instance_axis_z;          // the texture's pole
in vec3 instance_emission_color;
in vec4 instance_emission;        // strength, texture-masked, day-side, night glow
in vec3 instance_haze_color;
in vec2 instance_haze;            // rim strength, terminator wrap

uniform mat4 u_view_projection;
uniform vec3 u_camera_position;
uniform vec3 u_star_position;

out vec3 v_normal;
out vec3 v_light_direction;
out vec3 v_view_direction;
out vec3 v_body_direction;
flat out float v_layer;
flat out vec3 v_emission_color;
flat out vec4 v_emission;
flat out vec3 v_haze_color;
flat out vec2 v_haze;

void main() {
    vec3 world_position = instance_position + in_position * instance_radius;
    vec3 p = normalize(in_position);

    v_normal = normalize(in_normal);
    v_light_direction = normalize(u_star_position - world_position);
    v_view_direction = normalize(u_camera_position - world_position);
    // The point's direction in the planet's own frame: z is the pole.
    v_body_direction = vec3(dot(p, instance_axis_x), dot(p, instance_axis_y), dot(p, instance_axis_z));
    v_layer = instance_layer;
    v_emission_color = instance_emission_color;
    v_emission = instance_emission;
    v_haze_color = instance_haze_color;
    v_haze = instance_haze;

    gl_Position = u_view_projection * vec4(world_position, 1.0);
}
