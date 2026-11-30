#include "common/pkg/kraken/bitReader.h"
#include "common/pkg/kraken/entropyArray.h"
#include "common/pkg/kraken/huffman.h"
#include "common/pkg/packageError.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "KrakenUnitTests: failed: %s\n", text);
		std::abort();
	}
}

void TestBitReader() {
	using namespace Common::Pkg::Kraken;
	// Bytes 0b10110011, 0b01101001 LSB-first: first 3 bits = 011b = 3.
	std::vector<uint8_t> bytes = {0xB3, 0x69};
	ForwardBitReader forward(bytes);
	uint32_t v = 99;
	Check(forward.Take(3, v) && v == 3, "forward 3 bits");
	Check(forward.Take(5, v) && v == 0x16, "forward next 5 bits");
	// Backward reader over same window reads from the end.
	BackwardBitReader backward(bytes);
	Check(backward.Take(8, v) && v == 0x69, "backward last byte");
	Check(backward.Take(8, v) && v == 0xB3, "backward first byte");
	Check(!backward.Take(1, v), "backward EOF fails");
}

void TestHuffman() {
	using namespace Common::Pkg::Kraken;
	// Alphabet {A=0,B=1,C=2} with lengths {1,2,2}: codes A=0,B=10,C=11.
	HuffmanDecoder decoder;
	Check(decoder.Build(std::vector<uint8_t> {1, 2, 2}), "huffman build");
	// Bitstream LSB-first: A,B,C,A = 0 | 10 | 11 | 0 -> bits 0,0,1,1,1,0.
	// Packed LSB-first into bytes: bit order [0,0,1,1,1,0] -> byte 0b00111000? Let's compute:
	// bit0=0,bit1=0 (A=0: single 0), then B=10: bit2=0? Canonical codes MSB-first: B=10 means first bit 1 then 0.
	// Our decoder reads bits MSB-first per code (code=(code<<1)|bit). So stream for A,B,C,A = 0,1,0,1,1,0.
	std::vector<uint8_t> stream = {0b01101000 >> 2}; // placeholder, computed below
	(void)stream;
	// Build exact stream: bits MSB-first packed LSB-first into bytes by Take(1) order:
	// Take(1) consumes LSB of window which was filled from bytes LSB-first, so the first Take returns bit0 of byte0.
	// We want sequence 0,1,0,1,1,0 -> byte0 bits [0,1,0,1,1,0,0,0] = 0b00011010 = 0x1A.
	std::vector<uint8_t> exact = {0x1A};
	ForwardBitReader bits(exact);
	std::vector<uint8_t> out(4, 0xFF);
	Check(decoder.Decode(bits, out), "huffman decode");
	Check(out[0] == 0 && out[1] == 1 && out[2] == 2 && out[3] == 0, "huffman symbols");
	// Invalid: truncated input (9 symbols need >8 bits).
	ForwardBitReader shortBits(std::vector<uint8_t> {0x1A});
	std::vector<uint8_t> out9(9, 0);
	Check(!decoder.Decode(shortBits, out9), "huffman truncated fails");
	// Invalid lengths (over-subscribed): three 1-bit codes.
	HuffmanDecoder bad;
	Check(!bad.Build(std::vector<uint8_t> {1, 1, 1}), "huffman over-subscribed rejected");
}

void TestStoredEntropy() {
	using namespace Common::Pkg::Kraken;
	// Long form: 3-byte header 00 00 03 + "abc", want=3. First byte 0x00 -> type 0 (stored), high bit clear.
	std::vector<uint8_t> input = {0x00, 0x00, 0x03, 'a', 'b', 'c'};
	std::vector<uint8_t> out;
	size_t used = DecodeEntropyArray(input, 3, out);
	Check(used == 6, "stored consumed");
	Check(out == std::vector<uint8_t> {'a', 'b', 'c'}, "stored bytes");
	// Short form: first byte 0x80|type<<4|len-hi. Type 0, len=2: 0x80 | (0<<4) | 0x00 = 0x80, second byte 0x02.
	std::vector<uint8_t> shortInput = {0x80, 0x02, 'x', 'y'};
	out.clear();
	used = DecodeEntropyArray(shortInput, 2, out);
	Check(used == 4 && (out == std::vector<uint8_t> {'x', 'y'}), "stored short form");
	// Size mismatch -> Corrupt.
	bool threw = false;
	try {
		std::vector<uint8_t> tmp;
		DecodeEntropyArray(input, 2, tmp);
	} catch (const Common::Pkg::PkgException& e) {
		threw = e.Code() == Common::Pkg::PkgError::Corrupt;
	}
	Check(threw, "stored size mismatch is corrupt");
	// Huffman -> UnsupportedCompression (phase 2).
	bool unsupported = false;
	try {
		std::vector<uint8_t> tmp;
		// type 2 (Huffman2): first byte bits4..6 = 010, high bit clear, plus 2 more header bytes.
		DecodeEntropyArray(std::vector<uint8_t> {0x20, 0x00, 0x04, 0x00}, 4, tmp);
	} catch (const Common::Pkg::PkgException& e) {
		unsupported = e.Code() == Common::Pkg::PkgError::UnsupportedCompression;
	}
	Check(unsupported, "huffman deferred as unsupported");
}

int Run() {
	TestBitReader();
	TestHuffman();
	TestStoredEntropy();
	std::printf("KrakenUnitTests: all cases passed\n");
	return 0;
}

} // namespace

int main() {
	return Run();
}
