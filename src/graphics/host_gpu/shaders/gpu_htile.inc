uint Bit(uint value, uint bit, uint target) {
	return bitfieldExtract(value, int(bit), 1) << target;
}

uint TileOffset(uint x, uint y) {
	const uint plain = Bit(x, 3u, 2u) | Bit(y, 4u, 3u) | Bit(x, 6u, 4u) | Bit(y, 6u, 5u) |
	                   Bit(x, 7u, 6u) | Bit(y, 7u, 7u) | Bit(x, 8u, 12u) | Bit(y, 8u, 13u) |
	                   Bit(x, 9u, 14u);
	const uint pipes = (Bit(x, 3u, 8u) | Bit(x, 4u, 9u) | Bit(x, 6u, 10u) | Bit(x, 5u, 11u)) ^
	                   (Bit(y, 3u, 8u) | Bit(y, 4u, 9u) | Bit(y, 5u, 10u) | Bit(y, 6u, 11u));
	return plain | pipes;
}

uint WordIndex(uvec2 pixel, uint first_word, uint pitch_blocks, uint slice_xor) {
	const uint block = (pixel.x >> 10u) + pitch_blocks * (pixel.y >> 9u);
	return first_word + block * 8192u + (TileOffset(pixel.x, pixel.y) ^ slice_xor) / 4u;
}
