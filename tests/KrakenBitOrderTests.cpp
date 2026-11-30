#ifndef KYTY_KRAKEN_BIT_ORDER_TESTS_CPP_
#define KYTY_KRAKEN_BIT_ORDER_TESTS_CPP_

// Standalone Check tests for bit-reader ordering and cursor arithmetic only.
// NO decoder logic and NO wiring: this file is deliberately NOT registered in
// any CMakeLists.txt.  It is built by hand under /tmp (see build line below).
//
// PROVENANCE (no ROM file I/O; every byte below is a literal):
//   the offline oracle notes §4 records the task-designated TABS KRAKEN[0]
//   block (comp=282, flags=0x2, evenComp=282) with
//       head16 = 6766782d656e61628020046000d15173
//   so payload bytes 14 and 15 (0-based) are 0x51 and 0x73.  The same
//   document's §4.1 records the 8-byte seed (bytes 0..7), the excess control
//   byte at byte 8 (0x80, count 0) and "the four entropy arrays then follow".
//   the offline oracle notes fixes the Lit array: entropy header at bytes
//   9..13 (20 04 60 00 d1), Huffman source beginning at byte 14.
//   No expected value below is derived from running a decoder: all of them
//   are computed by hand from the literal bytes and documented in comments.
//
// Build (from the KytyPS5 source root, output strictly under /tmp): one g++
// invocation with -std=c++20 -Wall -Wextra -Werror -I<root>/src, the two TUs
// tests/KrakenBitOrderTests.cpp and src/common/pkg/kraken/bitReader.cpp, and
// -o build/kyty-bit-order-tests.  Run: build/kyty-bit-order-tests

#include "common/pkg/kraken/bitReader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "KrakenBitOrderTests: failed: %s\n", text);
		std::abort();
	}
}

// CURSOR CONVENTION used by every position check in this file.
// ForwardBitReader prefetches whole bytes into its 64-bit window, so
// BytePos() is the index of the next byte to be *buffered*, not the logical
// cursor.  The logical cursor is
//     consumed = BytePos() * 8 - BitsBuffered()
// (the same rule as AbsoluteBitPos() in codeLengthsNew.h:67-70), rendered as
//     byte = consumed / 8, bit = consumed % 8 .
// Reading n bits therefore advances the cursor by exactly n regardless of
// how many bytes the window happened to prefetch.
std::size_t ConsumedBits(const Common::Pkg::Kraken::ForwardBitReader& bits) {
	return bits.BytePos() * 8 - bits.BitsBuffered();
}

// ---------------------------------------------------------------------------
// (a) Forward Take(1) is LSB-first on TABS bytes 14-15: 0x51, 0x73.
// ---------------------------------------------------------------------------
void TestForwardLsbFirst() {
	using namespace Common::Pkg::Kraken;

	// Hand computation (bit 0 = least significant bit of each byte):
	//   0x51 = 0b0101_0001 -> b0=1 b1=0 b2=0 b3=0 b4=1 b5=0 b6=1 b7=0
	//   0x73 = 0b0111_0011 -> b0=1 b1=1 b2=0 b3=0 b4=1 b5=1 b6=1 b7=0
	// Take(1) drains the window from bit 0 upward, byte 0 before byte 1, so
	// the first sixteen Take(1) results must be exactly:
	constexpr std::array<uint32_t, 16> kExpected = {
	    1, 0, 0, 0, 1, 0, 1, 0, // 0x51, bits 0..7
	    1, 1, 0, 0, 1, 1, 1, 0, // 0x73, bits 0..7
	};
	const std::array<uint8_t, 2> bytes = {0x51, 0x73}; // TABS payload bytes 14,15
	ForwardBitReader bits(bytes);
	for (std::size_t i = 0; i < kExpected.size(); ++i) {
		uint32_t got = 0;
		Check(bits.Take(1, got), "forward Take(1) succeeds for all 16 bits");
		Check(got == kExpected[i], "forward Take(1) is LSB-first");
		// The cursor must equal the number of single bits taken so far,
		// even though Refill() prefetched both bytes at once.
		Check(ConsumedBits(bits) == i + 1, "forward cursor tracks single-bit takes");
	}
	Check(ConsumedBits(bits) == 16, "forward cursor after 16 bits");
	Check(bits.BitsBuffered() == 0, "forward window drained");
	Check(bits.BytePos() == 2, "forward buffered exactly two bytes");

	// Cross-check: the same sixteen bits taken 8 at a time must reconstruct
	// the literal bytes exactly (0x51 = 81, 0x73 = 115).
	ForwardBitReader byteWise(bytes);
	uint32_t value = 0;
	Check(byteWise.Take(8, value) && value == 0x51, "forward Take(8) = first byte");
	Check(byteWise.Take(8, value) && value == 0x73, "forward Take(8) = second byte");
}

// ---------------------------------------------------------------------------
// (b) Cursor after the five-byte Huffman header = byte 19, bit 0.
// ---------------------------------------------------------------------------
void TestFiveByteHeaderCursor() {
	using namespace Common::Pkg::Kraken;

	// First 19 bytes of the TABS target payload, all literals:
	//   [0..7]  seed "gfx-enan"      (67 66 78 2d 65 6e 61 62)
	//   [8]     excess control 0x80, low-six-bit count 0
	//   [9..13] documented 5-byte Lit entropy-array header (20 04 60 00 d1)
	//   [14..18] five bytes of the Lit Huffman source (51 73 08 e1 e5);
	//            these are the five-byte Huffman header under this test's
	//            cursor convention (a cursor fixture only, no format claim).
	const std::array<uint8_t, 19> prefix = {
	    0x67, 0x66, 0x78, 0x2d, 0x65, 0x6e, 0x61, 0x62, // bytes 0..7  (seed)
	    0x80,                                           // byte 8     (control)
	    0x20, 0x04, 0x60, 0x00, 0xd1,                   // bytes 9..13 (entropy header)
	    0x51, 0x73, 0x08, 0xe1, 0xe5,                   // bytes 14..18 (header under test)
	};

	ForwardBitReader bits(prefix);
	uint32_t value = 0;
	// Skip bytes 0..13 as whole bytes: 8 seed + 1 control + 5 entropy-header
	// bytes = 14 bytes = 112 bits.  Under the convention this is byte 14,
	// bit 0, which is where the Lit Huffman source begins (oracle tables).
	for (std::size_t i = 0; i < 14; ++i) {
		Check(bits.Take(8, value), "framing byte available");
	}
	Check(ConsumedBits(bits) == 112, "cursor after 14 framing bytes (byte 14 bit 0)");
	Check(ConsumedBits(bits) / 8 == 14 && ConsumedBits(bits) % 8 == 0,
	      "byte 14 bit 0 before Huffman header");

	// Consume the five header bytes.  14 bytes + 5 bytes = 19 bytes = 152
	// bits, i.e. byte 19 (0x13), bit 0 under the convention above.
	for (std::size_t i = 0; i < 5; ++i) {
		Check(bits.Take(8, value), "Huffman header byte available");
	}
	const std::size_t consumed = ConsumedBits(bits);
	Check(consumed == 152, "cursor after five-byte Huffman header = 152 bits");
	Check(consumed / 8 == 19, "cursor byte = 19 (0x13)");
	Check(consumed % 8 == 0, "cursor bit = 0");

	// Same cursor when the five bytes are taken one bit at a time: ordering
	// of Take widths must not change the logical position.
	ForwardBitReader bitWise(prefix);
	for (std::size_t i = 0; i < 14 * 8; ++i) {
		Check(bitWise.Take(1, value), "framing bit available");
	}
	Check(ConsumedBits(bitWise) == 112, "bit-wise cursor at byte 14 bit 0");
	for (std::size_t i = 0; i < 5 * 8; ++i) {
		Check(bitWise.Take(1, value), "Huffman header bit available");
	}
	Check(ConsumedBits(bitWise) == 152, "bit-wise cursor at byte 19 bit 0");
	Check(ConsumedBits(bitWise) / 8 == 19 && ConsumedBits(bitWise) % 8 == 0,
	      "byte 19 bit 0 is width-independent");
}

// ---------------------------------------------------------------------------
// (c) BackwardBitReader symmetry on the same two bytes.
// ---------------------------------------------------------------------------
void TestBackwardSymmetry() {
	using namespace Common::Pkg::Kraken;

	// Hand computation: BackwardBitReader starts at the end of the window
	// and Refill() loads the LAST byte first, still LSB-first within a byte.
	// So the sixteen Take(1) results are the forward sequence with the two
	// byte groups swapped (not bit-reversed inside either byte):
	//   0x73 -> 1,1,0,0,1,1,1,0    then    0x51 -> 1,0,0,0,1,0,1,0
	constexpr std::array<uint32_t, 16> kExpectedBackward = {
	    1, 1, 0, 0, 1, 1, 1, 0, // 0x73, bits 0..7
	    1, 0, 0, 0, 1, 0, 1, 0, // 0x51, bits 0..7
	};
	const std::array<uint8_t, 2> bytes = {0x51, 0x73};
	BackwardBitReader bits(bytes);
	for (std::size_t i = 0; i < kExpectedBackward.size(); ++i) {
		uint32_t got = 0;
		Check(bits.Take(1, got), "backward Take(1) succeeds for all 16 bits");
		Check(got == kExpectedBackward[i], "backward Take(1) is LSB-first per byte");
	}
	Check(bits.BytePos() == 0, "backward cursor reaches byte 0 after all bits");
	Check(bits.Peek(1) == 0, "backward window drained");

	// Byte-level symmetry: a fresh backward reader returns the bytes in
	// reverse order but each byte's own value is unchanged.
	BackwardBitReader byteWise(bytes);
	uint32_t value = 0;
	Check(byteWise.Take(8, value) && value == 0x73, "backward Take(8) = last byte");
	Check(byteWise.Take(8, value) && value == 0x51, "backward Take(8) = first byte");
}

// ---------------------------------------------------------------------------
// (d) Truncation fails and does not consume anything.
// ---------------------------------------------------------------------------
void TestTruncationDoesNotConsume() {
	using namespace Common::Pkg::Kraken;

	const std::array<uint8_t, 2> bytes = {0x51, 0x73};
	constexpr uint32_t kSentinel = 0xDEADBEEFu;

	// Exhaust a forward reader, then attempt one more bit.
	ForwardBitReader forward(bytes);
	uint32_t value = 0;
	for (std::size_t i = 0; i < 16; ++i) {
		Check(forward.Take(1, value), "forward bit before EOF");
	}
	const std::size_t byteBefore = forward.BytePos();
	const std::size_t bitsBefore = forward.BitsBuffered();
	uint32_t out = kSentinel;
	Check(!forward.Take(1, out), "forward Take(1) at EOF returns false");
	Check(out == kSentinel, "failed forward Take leaves output untouched");
	Check(forward.BytePos() == byteBefore && forward.BitsBuffered() == bitsBefore,
	      "failed forward Take leaves cursor untouched");

	// Partial tail: with two bits left, Take(3) must fail without consuming,
	// and the two remaining bits must still be readable afterwards.
	ForwardBitReader tail(bytes);
	for (std::size_t i = 0; i < 14; ++i) {
		Check(tail.Take(1, value), "forward bit before partial tail");
	}
	Check(ConsumedBits(tail) == 14, "cursor at 14 bits before partial tail");
	out = kSentinel;
	Check(!tail.Take(3, out), "Take(3) with only two bits left returns false");
	Check(out == kSentinel, "failed partial Take leaves output untouched");
	Check(ConsumedBits(tail) == 14, "failed partial Take leaves cursor at 14");
	// 0x73 bit 6 = 1, bit 7 = 0 -> Peek(2) = 1 | (0 << 1) = 1.
	Check(tail.Take(2, value) && value == 1, "remaining two bits still readable");
	Check(ConsumedBits(tail) == 16, "cursor reaches 16 after tail");

	// Same guarantee for the backward reader at its EOF.
	BackwardBitReader backward(bytes);
	for (std::size_t i = 0; i < 16; ++i) {
		Check(backward.Take(1, value), "backward bit before EOF");
	}
	const std::size_t backByteBefore = backward.BytePos();
	// BackwardBitReader exposes no BitsBuffered(), so Peek(1) is the only
	// non-mutating observable of its window state; at EOF both are stable.
	const uint32_t backPeekBefore = backward.Peek(1);
	out = kSentinel;
	Check(!backward.Take(1, out), "backward Take(1) at EOF returns false");
	Check(out == kSentinel, "failed backward Take leaves output untouched");
	Check(backward.BytePos() == backByteBefore && backward.Peek(1) == backPeekBefore,
	      "failed backward Take leaves cursor untouched");
}

int Run() {
	TestForwardLsbFirst();
	TestFiveByteHeaderCursor();
	TestBackwardSymmetry();
	TestTruncationDoesNotConsume();
	std::printf("KrakenBitOrderTests: all cases passed\n");
	return 0;
}

} // namespace

int main() {
	return Run();
}

#endif /* KYTY_KRAKEN_BIT_ORDER_TESTS_CPP_ */
