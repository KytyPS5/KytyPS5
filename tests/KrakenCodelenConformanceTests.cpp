#ifndef KYTY_KRAKEN_CODELEN_CONFORMANCE_TESTS_CPP_
#define KYTY_KRAKEN_CODELEN_CONFORMANCE_TESTS_CPP_

// Standalone Check-style conformance SCAFFOLD, pending a general code-length
// parser.  NO decoder logic, NO wiring, NO boot claims, and NO hardcoded
// payload bytes: the source bytes are read from disk at runtime.
//
// This file is deliberately NOT registered in any CMakeLists.txt.  It is built
// and syntax-checked by hand:
//   g++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only tests/KrakenCodelenConformanceTests.cpp
//   g++ -std=c++20 -Wall -Wextra -Werror tests/KrakenCodelenConformanceTests.cpp -o build/kyty-codelen-conformance
//   build/kyty-codelen-conformance
//
// Exit status is 0: SKIP (fixture absent/short) and PENDING (stub exercised)
// are findings, not failures.  Check() aborts only on a genuine harness error.
//
// ACCEPTANCE INTERFACE LOCKED HERE (raw bytes in, results out):
//   bool ParseGeneralCodeLengths(std::span<const uint8_t> raw,
//                                std::array<uint8_t, 256>& lengths,
//                                std::size_t& bitsConsumed);
// `raw` is the uninterpreted payload slice (here bytes 14..40 inclusive of
// build/kyty-target-comp282.bin).  On success it fills all 256 per-symbol code
// lengths (0 = unused symbol) and reports how many bits of `raw` were eaten,
// returning true.  Nothing about the encoding is assumed by this scaffold.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <span>
#include <vector>

namespace {

const char kTargetPath[] = "kyty-target-comp282.bin";
constexpr std::size_t kRawBegin = 14; // first byte of the general code-length source
constexpr std::size_t kRawEnd = 40;   // last byte, inclusive
constexpr std::size_t kRawCount = kRawEnd - kRawBegin + 1;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "KrakenCodelenConformanceTests: HARNESS ERROR: %s\n", text);
		std::abort();
	}
}

// Once the general parser lands, flip this to true: the stub then becomes a
// hard STOP rather than silently masquerading as a parse, and the real
// definition must be linked in its place.  While false, the stub prints
// PENDING and returns false so this standalone TU exits 0 without faking a
// MATCH.  Internal linkage + [[maybe_unused]] keeps it self-contained.
constexpr bool kRequireRealParser = false;

[[maybe_unused]] static bool ParseGeneralCodeLengths(std::span<const uint8_t> raw,
                                                     std::array<uint8_t, 256>& lengths,
                                                     std::size_t& bitsConsumed) {
	(void)raw;
	(void)lengths;
	(void)bitsConsumed;
	if (kRequireRealParser) {
		std::fprintf(stderr,
		             "KrakenCodelenConformanceTests: STOP: general parser required but absent\n");
		std::abort();
	}
	std::printf("KrakenCodelenConformanceTests: PENDING: general code-length parser not landed\n");
	return false;
}

// Read the fixture at runtime; no byte is baked into this translation unit.
bool LoadTarget(std::vector<uint8_t>& out) {
	std::ifstream file(kTargetPath, std::ios::binary);
	if (!file.is_open()) {
		return false;
	}
	out.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
	return !file.bad();
}

int Run() {
	std::vector<uint8_t> payload;
	if (!LoadTarget(payload) || payload.size() <= kRawEnd) {
		std::printf("KrakenCodelenConformanceTests: SKIP: %s unavailable or shorter than %zu bytes\n",
		            kTargetPath, kRawEnd + 1);
		return 0;
	}

	// Bytes 14..40, inclusive, straight from the fixture.  A span keeps the
	// callee on raw bytes only; no reader/table object is constructed here.
	const std::span<const uint8_t> raw(payload.data() + kRawBegin, kRawCount);
	Check(raw.size() == kRawCount, "raw slice is exactly bytes 14..40");

	std::array<uint8_t, 256> lengths{};
	std::array<uint8_t, 256> untouched{};
	std::size_t bitsConsumed = 0;
	const bool parsed = ParseGeneralCodeLengths(raw, lengths, bitsConsumed);

	// PENDING, not MATCH: the stub must refuse to claim a parse and must leave
	// both out-parameters untouched.  A real parser swapped in later would
	// legitimately change these, forcing this scaffold to be reconciled.
	Check(!parsed, "PENDING: stub must not report a successful parse (no MATCH)");
	Check(bitsConsumed == 0, "PENDING: stub consumed no bits");
	Check(lengths == untouched, "PENDING: stub produced no code lengths");

	std::printf("KrakenCodelenConformanceTests: PENDING: %zu raw bytes in, "
	            "%zu lengths + bits-consumed out (interface exercised, not validated)\n",
	            raw.size(), lengths.size());
	std::printf("KrakenCodelenConformanceTests: done (exit 0; PENDING/SKIP are findings)\n");
	return 0;
}

} // namespace

int main() {
	return Run();
}

#endif /* KYTY_KRAKEN_CODELEN_CONFORMANCE_TESTS_CPP_ */
