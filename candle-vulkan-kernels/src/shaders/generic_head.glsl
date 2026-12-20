#extension GL_EXT_shader_16bit_storage : require

layout (push_constant) uniform parameter
{
    uint KX;
    uint KY;
    float param1;
    float param2;
    float param3;
    float param4;
    // Full 32-bit source element offset (low 16 bits in misalign_offsets,
    // high 16 bits in aoffset_ext), matching generic_unary_head.glsl.
    uint misalign_offsets;
    uint aoffset_ext;
} p;

uint get_aoffset() { return (p.misalign_offsets >> 16) | (p.aoffset_ext << 16); }
