#include "common/pkg/kraken/chunkDecode.h"
#include "common/pkg/kraken/chunkFrame.h"
#include "common/pkg/kraken/storedChunk.h"
#include "common/pkg/packageError.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// Standalone Check-style unit tests for the verified stored / bare-entropy
// chunk path plus the DecodeChunk integration seam. Every buffer here is
// generated in-process; no ROM bytes and no reference decoder output are used.
// The TABS newLZ case is asserted to be UnsupportedCompression (PENDING) and
// is reported as explicitly skipped, never as a decode success.
//
// Build (from the repository root):
//   g++ -std=c++20 -Isrc -I$BUILD_DIR
//     tests/KrakenChunkTests.cpp
//     src/common/pkg/kraken/chunkDecode.cpp
//     src/common/pkg/kraken/chunkFrame.cpp
//     src/common/pkg/kraken/storedChunk.cpp
//     src/common/pkg/kraken/entropyArray.cpp
//     -o build/kyty-kraken-chunk-tests
// Run: build/kyty-kraken-chunk-tests

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "KrakenChunkTests: failed: %s\n", text);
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

std::vector<uint8_t> Pattern(size_t count) {
	std::vector<uint8_t> result(count);
	for (size_t i = 0; i < count; ++i) {
		result[i] = static_cast<uint8_t>(0x11u + (i % 7u));
	}
	return result;
}

void TestParseSplit() {
	// One chunk: the whole payload is chunk 0; EvenComp is not consulted.
	StoredChunkInfo one;
	one.logical = 0x1000;
	one.payloadSize = 12;
	one.evenComp = 99;
	one.uncompressedSize = 12;
	one.flags = 0x02;
	StoredChunkSplit split = ParseStoredChunkSplit(one);
	Check(!split.split && split.comp0 == 12 && split.comp1 == 0, "one-chunk stored split");
	Check(split.uncomp0 == 12 && split.uncomp1 == 0, "one-chunk output split");
	Check(split.flags0 == 0x02 && split.flags1 == 0x00, "one-chunk flag nibbles");

	// Two chunks: EvenComp splits the stored payload; the flag nibbles split
	// the flag byte (restart 0x40 becomes 0x04 in chunk 1's nibble).
	StoredChunkInfo two;
	two.logical = 0x2000;
	two.payloadSize = 20;
	two.evenComp = 8;
	two.uncompressedSize = kMaxChunkOutput + 4;
	two.flags = 0x65;
	split = ParseStoredChunkSplit(two);
	Check(split.split && split.comp0 == 8 && split.comp1 == 12, "two-chunk stored split");
	Check(split.uncomp0 == kMaxChunkOutput && split.uncomp1 == 4, "two-chunk output split");
	Check(split.flags0 == 0x05 && split.flags1 == 0x06, "two-chunk flag nibbles");
}

void TestVerbatimOneChunk() {
	const std::vector<uint8_t> payload = Pattern(32);
	StoredChunkInfo info;
	info.logical = 0x3000;
	info.payloadSize = static_cast<uint32_t>(payload.size());
	info.uncompressedSize = static_cast<uint32_t>(payload.size());
	info.flags = 0x02; // newLZ bit set: comp == uncomp still copies verbatim.
	std::vector<uint8_t> dst(payload.size(), 0);
	DecodeStoredChunks(info, payload, dst);
	Check(dst == payload, "verbatim one-chunk copy ignores the newLZ bit");
}

void TestBareEntropyOneChunk() {
	// Short stored array: 0x80 = short form + type 0, length = 3.
	const std::vector<uint8_t> payload = {0x80, 0x03, 'a', 'b', 'c'};
	StoredChunkInfo info;
	info.logical = 0x4000;
	info.payloadSize = static_cast<uint32_t>(payload.size());
	info.uncompressedSize = 3;
	info.flags = 0x00;
	std::vector<uint8_t> dst(3, 0);
	DecodeStoredChunks(info, payload, dst);
	Check(dst == std::vector<uint8_t>({'a', 'b', 'c'}), "bare stored array decodes");

	// An extra stored byte must be rejected rather than silently ignored.
	std::vector<uint8_t> trailing = payload;
	trailing.push_back(0xEE);
	info.payloadSize = static_cast<uint32_t>(trailing.size());
	std::vector<uint8_t> rejected(3, 0);
	Check(Throws(PkgError::Corrupt,
	             [&] { DecodeStoredChunks(info, trailing, rejected); }),
	      "trailing entropy-array bytes are corrupt");
}

void TestSparseZeroFill() {
	StoredChunkInfo info;
	info.logical = 0x5000;
	info.payloadSize = 0;
	info.uncompressedSize = 64;
	info.flags = 0x22; // Sparse wins over both newLZ bits.
	std::vector<uint8_t> dst(64, 0xA5);
	DecodeStoredChunks(info, std::span<const uint8_t>{}, dst);
	Check(std::all_of(dst.begin(), dst.end(), [](uint8_t b) { return b == 0; }),
	      "sparse block zero-fills");

	info.uncompressedSize = 0;
	std::vector<uint8_t> empty;
	DecodeStoredChunks(info, std::span<const uint8_t>{}, empty);
	Check(empty.empty(), "empty sparse block is a no-op");
}

void TestTwoChunkMixed() {
	const size_t first = kMaxChunkOutput;
	std::vector<uint8_t> payload = Pattern(first);
	// Long stored array header (type 0, 18-bit length 4) plus four bytes.
	const std::vector<uint8_t> tail = {0x00, 0x00, 0x04, 'W', 'X', 'Y', 'Z'};
	payload.insert(payload.end(), tail.begin(), tail.end());

	StoredChunkInfo info;
	info.logical = 0x6000;
	info.payloadSize = static_cast<uint32_t>(payload.size());
	info.evenComp = static_cast<uint32_t>(first);
	info.uncompressedSize = static_cast<uint32_t>(first + 4);
	info.flags = 0x02; // chunk 0 newLZ bit set, but chunk 0 is verbatim.
	std::vector<uint8_t> dst(first + 4, 0);
	DecodeStoredChunks(info, payload, dst);

	const std::vector<uint8_t> expected = Pattern(first);
	Check(std::equal(dst.begin(), dst.begin() + first, expected.begin()),
	      "two-chunk verbatim first chunk");
	Check(dst[first] == 'W' && dst[first + 1] == 'X' && dst[first + 2] == 'Y' &&
	          dst[first + 3] == 'Z',
	      "two-chunk bare entropy second chunk");
}

void TestNewLzUnsupportedHasContext() {
	// One-chunk newLZ with a non-verbatim payload.
	std::vector<uint8_t> payload = {1, 2, 3, 4};
	StoredChunkInfo one;
	one.logical = 0x7000;
	one.payloadSize = static_cast<uint32_t>(payload.size());
	one.uncompressedSize = 8;
	one.flags = 0x02;
	std::vector<uint8_t> dst(8, 0);
	std::string message;
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] { DecodeStoredChunks(one, payload, dst); }, &message),
	      "one-chunk newLZ is unsupported");
	Check(message.find("newLZ") != std::string::npos, "newLZ reason is reported");
	Check(message.find("logical=" + std::to_string(one.logical)) != std::string::npos,
	      "logical position is in context");
	Check(message.find("comp=4") != std::string::npos, "chunk comp is in context");
	Check(message.find("flags=0x02") != std::string::npos, "chunk flags are in context");

	// Two-chunk newLZ on chunk 1 only; chunk 0 is small and verbatim.
	const size_t first = kMaxChunkOutput;
	std::vector<uint8_t> twoPayload = Pattern(first);
	twoPayload.push_back(0x01);
	StoredChunkInfo two;
	two.logical = 0x8000;
	two.payloadSize = static_cast<uint32_t>(twoPayload.size());
	two.evenComp = static_cast<uint32_t>(first);
	two.uncompressedSize = static_cast<uint32_t>(first + 4);
	two.flags = 0x20;
	std::vector<uint8_t> twoDst(first + 4, 0);
	message.clear();
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] { DecodeStoredChunks(two, twoPayload, twoDst); }, &message),
	      "two-chunk newLZ on chunk 1 is unsupported");
	Check(message.find("logical=" + std::to_string(two.logical)) != std::string::npos &&
	          message.find("comp=1") != std::string::npos &&
	          message.find("flags=0x02") != std::string::npos &&
	          message.find("blockFlags=0x20") != std::string::npos,
	      "second-chunk context is reported");
}

void TestDeferredEntropyHasContext() {
	// Type 2 (Huffman2) is a bare entropy array, deferred rather than guessed.
	const std::vector<uint8_t> payload = {0x20, 0x00, 0x04, 0x00};
	StoredChunkInfo info;
	info.logical = 0x9000;
	info.payloadSize = static_cast<uint32_t>(payload.size());
	info.uncompressedSize = 8; // comp != uncomp, so the array path is taken.
	info.flags = 0x00;
	std::vector<uint8_t> dst(8, 0);
	std::string message;
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] { DecodeStoredChunks(info, payload, dst); }, &message),
	      "Huffman bare array is unsupported");
	Check(message.find("logical=" + std::to_string(info.logical)) != std::string::npos &&
	          message.find("comp=4") != std::string::npos &&
	          message.find("flags=0x00") != std::string::npos,
	      "deferred entropy array carries context");
}

void TestCorruptGeometry() {
	StoredChunkInfo info;
	info.logical = 0xA000;
	info.payloadSize = 8;
	info.uncompressedSize = 8;
	const std::vector<uint8_t> payload = Pattern(8);

	std::vector<uint8_t> shortDst(7, 0);
	Check(Throws(PkgError::Corrupt,
	             [&] { DecodeStoredChunks(info, payload, shortDst); }),
	      "destination size mismatch is corrupt");

	std::vector<uint8_t> dst(8, 0);
	StoredChunkInfo wrongPayload = info;
	wrongPayload.payloadSize = 9;
	Check(Throws(PkgError::Corrupt,
	             [&] { DecodeStoredChunks(wrongPayload, payload, dst); }),
	      "payload size mismatch is corrupt");

	StoredChunkInfo tooBig = info;
	tooBig.uncompressedSize = 2u * kMaxChunkOutput + 1;
	std::vector<uint8_t> bigDst(tooBig.uncompressedSize, 0);
	Check(Throws(PkgError::Corrupt,
	             [&] { DecodeStoredChunks(tooBig, payload, bigDst); }),
	      "block larger than two chunks is corrupt");

	StoredChunkInfo badEven = info;
	badEven.uncompressedSize = kMaxChunkOutput + 1;
	badEven.evenComp = 9; // greater than the single stored byte available
	badEven.payloadSize = 1;
	std::vector<uint8_t> oneByte(kMaxChunkOutput + 1, 0);
	std::vector<uint8_t> tinyPayload(1, 0x00);
	Check(Throws(PkgError::Corrupt,
	             [&] { DecodeStoredChunks(badEven, tinyPayload, oneByte); }),
	      "EvenComp outside payload is corrupt");

	badEven.evenComp = 0;
	Check(Throws(PkgError::Corrupt,
	             [&] { DecodeStoredChunks(badEven, tinyPayload, oneByte); }),
	      "zero EvenComp on a split block is corrupt");

	badEven.evenComp = 1; // consumes the whole payload, leaving no chunk 1
	Check(Throws(PkgError::Corrupt,
	             [&] { DecodeStoredChunks(badEven, tinyPayload, oneByte); }),
	      "empty second chunk is corrupt");
}

void TestDecodeChunkSingleChunk() {
	// Sparse: an empty payload zero-fills even with both newLZ bits set; there
	// is no stored chunk to classify as newLZ.
	const std::vector<uint8_t> sparse =
	    DecodeChunk(std::span<const uint8_t>{}, 64, 0x22, 0);
	Check(sparse.size() == 64, "DecodeChunk sparse output size");
	Check(std::all_of(sparse.begin(), sparse.end(), [](uint8_t b) { return b == 0; }),
	      "DecodeChunk sparse zero-fills");

	// Verbatim: comp == uncomp wins over the newLZ bit, as in storedChunk.
	const std::vector<uint8_t> payload = Pattern(32);
	const std::vector<uint8_t> verbatim = DecodeChunk(payload, 32, 0x02, 99);
	Check(verbatim == payload, "DecodeChunk verbatim one-chunk copy");

	// Bare entropy: short stored array with no newLZ bit.
	const std::vector<uint8_t> array = {0x80, 0x03, 'a', 'b', 'c'};
	const std::vector<uint8_t> bare = DecodeChunk(array, 3, 0x00, 99);
	Check(bare == std::vector<uint8_t>({'a', 'b', 'c'}),
	      "DecodeChunk bare entropy decodes");
}

void TestDecodeChunkTwoChunk() {
	const size_t first = kMaxChunkOutput;
	std::vector<uint8_t> payload = Pattern(first);
	// Long stored array header (type 0, 18-bit length 4) plus four bytes.
	const std::vector<uint8_t> tail = {0x00, 0x00, 0x04, 'W', 'X', 'Y', 'Z'};
	payload.insert(payload.end(), tail.begin(), tail.end());

	// Chunk 0 is verbatim (newLZ bit set but comp == uncomp); chunk 1 is a
	// bare entropy array. Both halves must land at the right output offset.
	const std::vector<uint8_t> decoded =
	    DecodeChunk(payload, static_cast<uint32_t>(first + 4), 0x02,
	                static_cast<uint32_t>(first));
	const std::vector<uint8_t> expected = Pattern(first);
	Check(decoded.size() == first + 4, "DecodeChunk two-chunk output size");
	Check(std::equal(decoded.begin(), decoded.begin() + first, expected.begin()),
	      "DecodeChunk two-chunk verbatim first chunk");
	Check(decoded[first] == 'W' && decoded[first + 1] == 'X' &&
	          decoded[first + 2] == 'Y' && decoded[first + 3] == 'Z',
	      "DecodeChunk two-chunk bare entropy second chunk");
}

void TestDecodeChunkNewLzAnyPath() {
	// A two-chunk block whose second chunk needs newLZ must be refused even
	// though chunk 0 is verbatim: there is no silent partial success.
	const size_t first = kMaxChunkOutput;
	std::vector<uint8_t> payload = Pattern(first);
	payload.push_back(0x01); // one stored byte for a four-byte chunk 1
	std::string message;
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] {
	                 (void)DecodeChunk(payload, static_cast<uint32_t>(first + 4),
	                                   0x20, static_cast<uint32_t>(first));
	             },
	             &message),
	      "two-chunk newLZ on chunk 1 is refused");
	Check(message.find("split=1") != std::string::npos &&
	          message.find("comp1=1") != std::string::npos &&
	          message.find("flags1=0x02") != std::string::npos,
	      "chunk-1 refusal carries framing geometry");
}

// SHA-256 of the 282-byte *stored* TABS KRAKEN[0] payload, from the read-only
// dump descriptor. It names the PENDING case only: it is not expected decoder
// output and is never used to synthesise decoded bytes. No oracle output is
// embedded in this tree.
constexpr const char* kTabsTargetPayloadSha =
    "f9c3048376d35d24ff14daee72943b54e2df839f800dfc8b589df84d0784211f";

void TestTabsNewLzPending() {
	constexpr uint32_t comp = 282;
	constexpr uint32_t uncomp = 478;
	constexpr uint32_t flags = 0x2;
	constexpr uint32_t evenComp = 282;

	// In-process pattern of the right stored length: no ROM bytes are read and
	// no reference output is supplied. Only the NAPS geometry matters, because
	// DecodeChunk must refuse before interpreting any payload byte.
	const std::vector<uint8_t> payload = Pattern(comp);

	// Framing agrees with the verified single-chunk collapse: EvenComp reaches
	// the payload end and the output is at most one 128 KiB chunk.
	const ChunkGeometry geometry = ParseChunkGeometry(comp, evenComp, uncomp, flags);
	Check(!geometry.split && geometry.comp0 == comp && geometry.comp1 == 0 &&
	          geometry.flags0 == 0x2,
	      "TABS target collapses to one chunk");

	std::string message;
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] { (void)DecodeChunk(payload, uncomp, flags, evenComp); },
	             &message),
	      "TABS newLZ target is UnsupportedCompression, not decoded");
	Check(message.find("newLZ") != std::string::npos &&
	          message.find("PENDING") != std::string::npos,
	      "TABS refusal is labelled newLZ PENDING");
	Check(message.find("comp=282") != std::string::npos &&
	          message.find("uncomp=478") != std::string::npos &&
	          message.find("flags=0x02") != std::string::npos &&
	          message.find("evenComp=282") != std::string::npos,
	      "TABS refusal carries the NAPS geometry");
	Check(message.find("split=0") != std::string::npos &&
	          message.find("comp0=282") != std::string::npos &&
	          message.find("comp1=0") != std::string::npos &&
	          message.find("flags0=0x02") != std::string::npos &&
	          message.find("flags1=0x00") != std::string::npos &&
	          message.find("restart1=0") != std::string::npos,
	      "TABS refusal carries the framing geometry");

	// Deliberately skipped: no decoded bytes are asserted and none are
	// substituted (no zero-filled stand-in), so this cannot be mistaken for a
	// successful decode. The reference SHA identifies the target only.
	std::printf("KrakenChunkTests: TABS KRAKEN[0] comp=%u uncomp=%u flags=0x%02X "
	            "evenComp=%u sha=%s: PENDING (newLZ decode skipped; "
	            "UnsupportedCompression asserted)\n",
	            comp, uncomp, flags, evenComp, kTabsTargetPayloadSha);
}

int Run() {
	TestParseSplit();
	TestVerbatimOneChunk();
	TestBareEntropyOneChunk();
	TestSparseZeroFill();
	TestTwoChunkMixed();
	TestNewLzUnsupportedHasContext();
	TestDeferredEntropyHasContext();
	TestCorruptGeometry();
	std::printf("KrakenChunkTests: existing stored/sparse/bare-entropy/geometry cases passed\n");

	// New: DecodeChunk integration over the read-only framing/stored/entropy
	// stages, then the explicitly skipped TABS newLZ case.
	TestDecodeChunkSingleChunk();
	TestDecodeChunkTwoChunk();
	TestDecodeChunkNewLzAnyPath();
	TestTabsNewLzPending();

	std::printf("KrakenChunkTests: all assertions passed (Kraken newLZ decode PENDING)\n");
	return 0;
}

} // namespace

int main() {
	return Run();
}
