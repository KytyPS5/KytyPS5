#include "common/pkg/kraken/huffmanTables.h"
#include "common/pkg/kraken/bitReader.h"
#include "common/pkg/packageError.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

// Standalone Check-style differential table comparison. NOT registered in
// CMake. Only the three EXPECTED tables below are data under test; all code
// under test lives in the read-only huffmanTables.{h,cpp} translation unit that
// this driver includes and links unchanged. No decoder logic is implemented or
// exercised here (DecodeSymbol is deliberately not called): the checks are
// histogram/Kraft validation plus structural validation of the canonical LUT
// that BuildCanonicalLUT produces.
//
// Build (from the repository root):
//   g++ -std=c++20 -Isrc -I$BUILD_DIR
//       tests/KrakenTableDiffTests.cpp
//       src/common/pkg/kraken/huffmanTables.cpp
//       src/common/pkg/kraken/bitReader.cpp
//       -o build/kyty-kraken-table-diff-tests
// Run:
//   build/kyty-kraken-table-diff-tests
//
// Exit 0 = every Check passed. A failed Check aborts with a diagnostic on
// stderr and a non-zero exit status. No wiring into any production path and no
// boot/runtime claim is made anywhere in this file.

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "KrakenTableDiffTests: failed: %s\n", text);
		std::abort();
	}
}

using Common::Pkg::PkgError;
using Common::Pkg::PkgException;
using namespace Common::Pkg::Kraken;

template <typename Fn>
bool Throws(PkgError expected, Fn fn, std::string* message = nullptr) {
	try {
		fn();
	} catch (const PkgException& exception) {
		if (message != nullptr) {
			*message = exception.what();
		}
		return exception.Code() == expected;
	}
	return false;
}

constexpr std::size_t kMaxBits = CanonicalLUT::MaxBits;              // 11
constexpr std::size_t kAlphabet = 256;                                // byte symbols
constexpr std::size_t kSlots = std::size_t {1} << kMaxBits;           // 2048

using Histogram = std::array<std::size_t, kMaxBits + 1>;

// ---------------------------------------------------------------------------
// EXPECTED table constants (all values are test data, never decoder state).
// ---------------------------------------------------------------------------

// PROVENANCE: the offline oracle notes, section "Lit Huffman code-length
// observation", line "Nonzero (symbol:length) pairs" (numSyms = 43). Copied
// verbatim from that oracle file; no Huffman code bits or decoded bytes.
constexpr const char* kTabsLitPairs43 =
    "10:6,45:4,48:6,49:5,50:5,51:5,52:6,53:6,54:6,55:7,56:7,57:6,61:5,"
    "65:8,69:8,80:6,83:8,85:8,95:8,97:4,98:6,99:6,100:5,101:4,102:5,103:6,"
    "104:7,105:4,106:8,108:5,109:5,110:5,111:5,112:5,114:5,115:5,116:4,"
    "117:6,118:6,119:7,120:6,121:6,122:7";

// PROVENANCE: the offline oracle notes, same section, line "Lengths per
// symbol" (256 entries, index = byte symbol, 0 = unused). Copied verbatim;
// used here as an independent EXPECTED representation of the same table so the
// 43-pair string can be differentially checked against it.
constexpr const char* kTabsLitLengths256 =
    "0,0,0,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,6,5,5,5,6,6,6,7,7,6,0,0,0,5,0,0,"
    "0,8,0,0,0,8,0,0,0,0,0,0,0,0,0,0,6,0,0,8,0,8,0,0,0,0,0,0,0,0,0,8,0,4,6,6,5,4,5,6,7,4,8,0,5,5,5,5,5,0,5,5,4,6,6,7,6,6,7,0,0,0,0,0,"
    "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,"
    "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0";

// PROVENANCE: synthetic. Eight byte symbols at low indices, all length 3:
// histogram {3:8}, Kraft sum 8/8 = 1. Chosen to differ from the observed TABS
// histogram while remaining a complete prefix code.
constexpr const char* kSynthFlatPairs =
    "0:3,1:3,2:3,3:3,4:3,5:3,6:3,7:3";

// PROVENANCE: synthetic. Mixed lengths placed at sparse symbol indices:
// histogram {2:2, 4:4, 5:8}, Kraft sum 2/4 + 4/16 + 8/32 = 1. A third,
// distinct histogram for the differential comparison.
constexpr const char* kSynthMixedPairs =
    "16:2,17:2,32:4,33:4,34:4,35:4,64:5,65:5,66:5,67:5,68:5,69:5,70:5,71:5";

// PROVENANCE: the offline oracle notes, "Length histogram: 4:5, 5:13,
// 6:14, 7:5, 8:6" (indexed by code length 0..11).
constexpr Histogram kTabsHist = {{0, 0, 0, 0, 5, 13, 14, 5, 6, 0, 0, 0}};
// PROVENANCE: synthetic (derived from kSynthFlatPairs).
constexpr Histogram kSynthFlatHist = {{0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0}};
// PROVENANCE: synthetic (derived from kSynthMixedPairs).
constexpr Histogram kSynthMixedHist = {{0, 0, 2, 0, 4, 8, 0, 0, 0, 0, 0, 0}};

struct TableCase {
	const char* label;
	const char* pairs;
	const char* lengths256; // non-null only where the oracle publishes it
	Histogram histogram;
	std::size_t symbols;
	const char* provenance;
};

constexpr TableCase kTables[] = {
    {"TABS-Lit-43", kTabsLitPairs43, kTabsLitLengths256, kTabsHist, 43,
     "the offline oracle notes"},
    {"synth-flat8", kSynthFlatPairs, nullptr, kSynthFlatHist, 8, "synthetic"},
    {"synth-mixed14", kSynthMixedPairs, nullptr, kSynthMixedHist, 14, "synthetic"},
};

// ---------------------------------------------------------------------------
// Test-local parsing and measurement helpers (no decoder logic).
// ---------------------------------------------------------------------------

std::vector<std::string> Split(const char* text, char separator) {
	std::vector<std::string> tokens;
	std::istringstream in(text);
	std::string token;
	while (std::getline(in, token, separator)) {
		tokens.push_back(token);
	}
	return tokens;
}

std::size_t ParseUnsigned(const std::string& token, const char* what) {
	Check(!token.empty(), what);
	std::size_t value = 0;
	for (char c: token) {
		Check(c >= '0' && c <= '9', what);
		value = value * 10 + static_cast<std::size_t>(c - '0');
		Check(value <= 100000u, what);
	}
	return value;
}

// Expands an EXPECTED "symbol:length,..." string into a 256-entry code-length
// array, as BuildCanonicalLUT expects (index = symbol, 0 = unused).
std::vector<uint8_t> ParsePairs(const char* text) {
	std::vector<uint8_t> lengths(kAlphabet, 0);
	std::size_t count = 0;
	for (const std::string& token: Split(text, ',')) {
		const std::size_t colon = token.find(':');
		Check(colon != std::string::npos, "EXPECTED pair has 'symbol:length' form");
		const std::size_t symbol = ParseUnsigned(token.substr(0, colon), "EXPECTED symbol");
		const std::size_t length = ParseUnsigned(token.substr(colon + 1), "EXPECTED length");
		Check(symbol < kAlphabet, "EXPECTED symbol is in 0..255");
		Check(length >= 1 && length <= kMaxBits, "EXPECTED length is in 1..11");
		Check(lengths[symbol] == 0, "EXPECTED pairs contain no duplicate symbol");
		lengths[symbol] = static_cast<uint8_t>(length);
		++count;
	}
	Check(count > 0, "EXPECTED pairs are non-empty");
	return lengths;
}

std::vector<uint8_t> ParseLengths256(const char* text) {
	const std::vector<std::string> tokens = Split(text, ',');
	Check(tokens.size() == kAlphabet, "EXPECTED 256-entry array has 256 entries");
	std::vector<uint8_t> lengths;
	lengths.reserve(kAlphabet);
	for (const std::string& token: tokens) {
		const std::size_t value = ParseUnsigned(token, "EXPECTED 256-array entry");
		Check(value <= kMaxBits, "EXPECTED 256-array length is in 0..11");
		lengths.push_back(static_cast<uint8_t>(value));
	}
	return lengths;
}

Histogram MeasureHistogram(const std::vector<uint8_t>& lengths) {
	Histogram result {};
	for (uint8_t length: lengths) {
		Check(length <= kMaxBits, "measured length is in 0..11");
		if (length != 0) {
			++result[length];
		}
	}
	return result;
}

std::size_t MeasureNonzero(const std::vector<uint8_t>& lengths) {
	std::size_t count = 0;
	for (uint8_t length: lengths) {
		if (length != 0) {
			++count;
		}
	}
	return count;
}

// Each symbol of length L contributes 2^(11-L)/2^11 -- a power-of-two
// fraction -- so a complete code must sum to 2^11/2^11 = 1.
std::size_t MeasureKraftUnits(const std::vector<uint8_t>& lengths) {
	std::size_t units = 0;
	for (uint8_t length: lengths) {
		if (length != 0) {
			units += std::size_t {1} << (kMaxBits - length);
		}
	}
	return units;
}

// ---------------------------------------------------------------------------
// (a) Differential checks for each of the three known tables.
// ---------------------------------------------------------------------------

void CheckTable(const TableCase& table) {
	std::printf("TABLE %s (%s)\n", table.label, table.provenance);

	const std::vector<uint8_t> lengths = ParsePairs(table.pairs);
	Check(MeasureNonzero(lengths) == table.symbols,
	      "EXPECTED non-zero symbol count matches the pair string");

	// Differential comparison against the oracle's second representation.
	if (table.lengths256 != nullptr) {
		const std::vector<uint8_t> published = ParseLengths256(table.lengths256);
		Check(published == lengths,
		      "EXPECTED 43 pairs match the published 256-entry array element for element");
	}

	// Differential comparison of the measured histogram against the EXPECTED
	// histogram constant, then the power-of-two-fraction sum check.
	const Histogram measured = MeasureHistogram(lengths);
	for (std::size_t length = 0; length <= kMaxBits; ++length) {
		Check(measured[length] == table.histogram[length],
		      "measured histogram entry matches EXPECTED histogram");
	}
	Check(MeasureKraftUnits(lengths) == kSlots,
	      "code-length histogram sums to 2^11/2^11 (power-of-two fraction 1.0)");

	// Canonical LUT build via the read-only huffmanTables translation unit,
	// followed by structural differential checks against the EXPECTED lengths.
	CanonicalLUT lut;
	Check(BuildCanonicalLUT(lengths, lut), "BuildCanonicalLUT accepts the table");
	Check(lut.table.size() == kSlots, "canonical LUT has exactly 2^11 entries");

	std::vector<std::size_t> coverage(lengths.size(), 0);
	std::size_t filled = 0;
	for (const CanonicalLUT::Entry& entry: lut.table) {
		if (entry.length == 0) {
			continue;
		}
		Check(entry.length <= kMaxBits, "LUT entry length is in 1..11");
		Check(entry.symbol < lengths.size(), "LUT entry symbol is in range");
		Check(lengths[entry.symbol] == entry.length,
		      "LUT entry length matches the EXPECTED symbol length");
		++filled;
		++coverage[entry.symbol];
	}
	Check(filled == kSlots, "complete code fills every one of the 2^11 LUT slots");
	for (std::size_t symbol = 0; symbol < lengths.size(); ++symbol) {
		const uint8_t length = lengths[symbol];
		const std::size_t expectedSpan =
		    length == 0 ? 0u : (std::size_t {1} << (kMaxBits - length));
		Check(coverage[symbol] == expectedSpan,
		      "LUT slot span matches the symbol's EXPECTED code length");
	}

	std::printf("  PASS: symbols=%zu histogram=", table.symbols);
	bool first = true;
	for (std::size_t length = 1; length <= kMaxBits; ++length) {
		if (measured[length] == 0) {
			continue;
		}
		std::printf("%s%zu:%zu", first ? "" : ",", length, measured[length]);
		first = false;
	}
	std::printf(" kraft=1.0 lut=%zu slots\n", lut.table.size());
}

// ---------------------------------------------------------------------------
// (b) Malformed-input classes. ParseCodeLengths throws Corrupt for truncated
// runs; BuildCanonicalLUT returns false for an unbuildable alphabet.
// ---------------------------------------------------------------------------

void CheckMalformed() {
	std::printf("MALFORMED INPUT CLASSES\n");

	// Truncated #1: zero bits available, so even the 4-bit code-length symbol
	// cannot be read.
	{
		const std::vector<uint8_t> empty;
		ForwardBitReader bits(empty);
		std::vector<uint8_t> out;
		std::string message;
		Check(Throws(PkgError::Corrupt,
		             [&] { ParseCodeLengths(bits, CodeLengthForm::OldRunLength, 8, out); },
		             &message),
		      "truncated input (empty stream) => Corrupt");
		Check(message.find("truncated") != std::string::npos,
		      "empty-stream Corrupt message identifies truncation");
	}

	// Truncated #2: one byte holds two 4-bit symbols -- literal length 1 in
	// the low nibble, then "repeat previous" (12) in the high nibble -- leaving
	// zero bits buffered for the repeat's two extra bits.
	{
		const std::vector<uint8_t> partial {0xC1};
		ForwardBitReader bits(partial);
		std::vector<uint8_t> out;
		std::string message;
		Check(Throws(PkgError::Corrupt,
		             [&] { ParseCodeLengths(bits, CodeLengthForm::OldRunLength, 8, out); },
		             &message),
		      "truncated repeat-run (missing extra bits) => Corrupt");
		Check(message.find("truncated") != std::string::npos,
		      "repeat-run Corrupt message identifies truncation");
	}

	// Structural corruption #1: symbol 14 ("repeat zero 7..22") with extra 15
	// requests a 22-entry run in an 8-entry table.
	{
		const std::vector<uint8_t> overrun {0xFE};
		ForwardBitReader bits(overrun);
		std::vector<uint8_t> out;
		Check(Throws(PkgError::Corrupt,
		             [&] { ParseCodeLengths(bits, CodeLengthForm::OldRunLength, 8, out); }),
		      "zero-run overrunning the table => Corrupt");
	}

	// Structural corruption #2: "repeat previous" with no previous non-zero
	// length yet.
	{
		const std::vector<uint8_t> noPrevious {0x0C, 0x00};
		ForwardBitReader bits(noPrevious);
		std::vector<uint8_t> out;
		Check(Throws(PkgError::Corrupt,
		             [&] { ParseCodeLengths(bits, CodeLengthForm::OldRunLength, 8, out); }),
		      "repeat-previous with last==0 => Corrupt");
	}

	// Over-subscribed table #1: three codes of length 1 demand 3/2 > 1 of the
	// code space.
	{
		const std::vector<uint8_t> overSubscribed {1, 1, 1};
		CanonicalLUT lut;
		Check(!BuildCanonicalLUT(overSubscribed, lut),
		      "over-subscribed table (3 codes of length 1) => reject");
	}

	// Over-subscribed table #2: five codes of length 2 demand 5/4 > 1.
	{
		const std::vector<uint8_t> overSubscribed(5, 2);
		CanonicalLUT lut;
		Check(!BuildCanonicalLUT(overSubscribed, lut),
		      "over-subscribed table (5 codes of length 2) => reject");
	}

	// Out-of-range length: 12 exceeds the 11-bit limit.
	{
		const std::vector<uint8_t> tooLong {12};
		CanonicalLUT lut;
		Check(!BuildCanonicalLUT(tooLong, lut),
		      "code length beyond 11 bits => reject");
	}

	// Empty alphabet #1: empty span.
	{
		const std::vector<uint8_t> none;
		CanonicalLUT lut;
		Check(!BuildCanonicalLUT(none, lut), "empty alphabet (empty span) => reject");
	}

	// Empty alphabet #2: all-zero lengths (no usable symbol).
	{
		const std::vector<uint8_t> zeros(kAlphabet, 0);
		CanonicalLUT lut;
		Check(!BuildCanonicalLUT(zeros, lut), "empty alphabet (all-zero lengths) => reject");
	}

	std::printf("  PASS: truncated(2), zero-run overrun, repeat-without-previous, "
	            "over-subscribed(2), over-long code, empty alphabet(2)\n");
}

} // namespace

int main() {
	std::printf("KrakenTableDiffTests: 3 EXPECTED tables, differential histogram + "
	            "Kraft + canonical LUT checks\n");
	for (const TableCase& table: kTables) {
		CheckTable(table);
	}
	CheckMalformed();
	std::printf("PASS: all 3 tables validated and all malformed classes rejected; "
	            "no decoder logic, no wiring, no boot claim\n");
	return 0;
}
