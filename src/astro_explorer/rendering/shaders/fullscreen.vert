#version 330 core
// One triangle that covers the whole target, generated from gl_VertexID so
// no vertex buffer is needed. Used to bake surface textures.

out vec2 v_uv;

void main() {
    // (0,0) (2,0) (0,2) in uv; counter-clockwise, so back-face culling keeps it.
    vec2 uv = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
