#include "common/pkg/kraken/storedChunk.h"
#include "common/pkg/krakenDecoder.h"
#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/ps5InnerImage.h"
#include "common/pkg/ps5Naps.h"
#include "common/pkg/ps5OuterPfs.h"
#include "common/pkg/ps5Package.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

// Standalone Check-style differential harness for single-chunk stored / bare
// blocks. No Kraken decoder is implemented here: the real package is only
// walked through Ps5InnerImage to locate a verbatim stored block, and Kraken
// blocks are asserted to stay PENDING (UnsupportedCompression).
//
// Build (from the repository root; no CMake registration):
//   g++ -std=c++20 -Isrc -I$BUILD_DIR
//       tests/PkgStoredDifferentialTests.cpp
//       src/common/pkg/kraken/storedChunk.cpp src/common/pkg/kraken/entropyArray.cpp
//       src/common/pkg/packageSource.cpp src/common/pkg/ps5Fih.cpp
//       src/common/pkg/ps5Cnt.cpp src/common/pkg/ps5OuterPfs.cpp
//       src/common/pkg/ps5Naps.cpp src/common/pkg/ps5InnerImage.cpp
//       src/common/pkg/ps5Package.cpp
//       -o build/kyty-pkg-stored-diff
//
// Run:
//   build/kyty-pkg-stored-diff [package.pkg]
//   (default: the TABS fake-signed package under a local FPKG supplied via KYTY_TEST_PKG)
//
// SHA-256 is computed by a small, dependency-free digest helper embedded below
// (OpenSSL/Qt are deliberately not pulled into a standalone harness). The
// pinned EXPECTED digests were produced by an independent oracle
// (`sha256sum` / Python hashlib) over the same bytes; a mismatch means the
// stored path or the package reader changed.

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "PkgStoredDifferentialTests: failed: %s\n", text);
		std::abort();
	}
}

using Common::Pkg::InnerBlockInfo;
using Common::Pkg::InnerBlockKind;
using Common::Pkg::PkgError;
using Common::Pkg::PkgException;
using Common::Pkg::Ps5InnerImage;
using Common::Pkg::Ps5Naps;
using namespace Common::Pkg::Kraken;

template <typename Fn>
bool Throws(PkgError expected, Fn fn) {
	try {
		fn();
	} catch (const PkgException& exception) {
		return exception.Code() == expected;
	}
	return false;
}

// ---------------------------------------------------------------------------
// Dependency-free SHA-256 (test scaffolding only; not decoder logic).
// ---------------------------------------------------------------------------

using Sha256Digest = std::array<uint8_t, 32>;

constexpr std::array<uint32_t, 64> kRoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

uint32_t RotateRight(uint32_t value, int count) {
	return (value >> count) | (value << (32 - count));
}

void ProcessSha256Block(uint32_t* h, const uint8_t* block) {
	uint32_t words[64] = {};
	for (size_t i = 0; i < 16; ++i) {
		words[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
		           (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
		           (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
		           static_cast<uint32_t>(block[4 * i + 3]);
	}
	for (size_t i = 16; i < 64; ++i) {
		const uint32_t s0 = RotateRight(words[i - 15], 7) ^ RotateRight(words[i - 15], 18) ^
		                    (words[i - 15] >> 3);
		const uint32_t s1 = RotateRight(words[i - 2], 17) ^ RotateRight(words[i - 2], 19) ^
		                    (words[i - 2] >> 10);
		words[i] = words[i - 16] + s0 + words[i - 7] + s1;
	}

	uint32_t a = h[0];
	uint32_t b = h[1];
	uint32_t c = h[2];
	uint32_t d = h[3];
	uint32_t e = h[4];
	uint32_t f = h[5];
	uint32_t g = h[6];
	uint32_t hh = h[7];
	for (size_t i = 0; i < 64; ++i) {
		const uint32_t sum1 = RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
		const uint32_t choose = (e & f) ^ (~e & g);
		const uint32_t temp1 = hh + sum1 + choose + kRoundConstants[i] + words[i];
		const uint32_t sum0 = RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
		const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
		const uint32_t temp2 = sum0 + majority;
		hh = g;
		g = f;
		f = e;
		e = d + temp1;
		d = c;
		c = b;
		b = a;
		a = temp1 + temp2;
	}
	h[0] += a;
	h[1] += b;
	h[2] += c;
	h[3] += d;
	h[4] += e;
	h[5] += f;
	h[6] += g;
	h[7] += hh;
}

Sha256Digest Sha256(std::span<const uint8_t> input) {
	uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
	                 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
	size_t offset = 0;
	for (; offset + 64 <= input.size(); offset += 64) {
		ProcessSha256Block(h, input.data() + offset);
	}

	uint8_t tail[128] = {};
	const size_t remaining = input.size() - offset;
	if (remaining > 0) {
		std::memcpy(tail, input.data() + offset, remaining);
	}
	tail[remaining] = 0x80u;
	const size_t padded = remaining + 1 <= 56 ? 64 : 128;
	const uint64_t bits = static_cast<uint64_t>(input.size()) * 8;
	for (size_t i = 0; i < 8; ++i) {
		tail[padded - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
	}
	ProcessSha256Block(h, tail);
	if (padded == 128) {
		ProcessSha256Block(h, tail + 64);
	}

	Sha256Digest digest = {};
	for (size_t i = 0; i < 8; ++i) {
		digest[4 * i] = static_cast<uint8_t>(h[i] >> 24);
		digest[4 * i + 1] = static_cast<uint8_t>(h[i] >> 16);
		digest[4 * i + 2] = static_cast<uint8_t>(h[i] >> 8);
		digest[4 * i + 3] = static_cast<uint8_t>(h[i]);
	}
	return digest;
}

std::string Hex(const Sha256Digest& digest) {
	static constexpr char kDigits[] = "0123456789abcdef";
	std::string result;
	result.reserve(64);
	for (uint8_t byte: digest) {
		result.push_back(kDigits[byte >> 4]);
		result.push_back(kDigits[byte & 0x0Fu]);
	}
	return result;
}

// Independent oracle digests (sha256sum / Python hashlib), pinned here so a
// change in the reader or the stored path is detected rather than silently
// accepted as a new "expected" value.
constexpr const char* kPattern64Sha256 = "e26d9e0c427c766f470b23de78b20688d41a51efa51614796504ceab5b65ce64";
constexpr const char* kZeros64Sha256 = "f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b";
constexpr const char* kAbcSha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
// TABS first stored block: logical=0 onDisk=0 comp=uncomp=12752 (single chunk).
constexpr const char* kTabsFirstStoredSha256 =
    "acb7d999f31ffc73bbfff703c7866455a89f35f8a7f4feebc152edf40f707d50";

std::string DefaultPackagePath() {
	const char* path = std::getenv("KYTY_TEST_PKG");
	return path != nullptr ? std::string(path) : std::string();
}

// ---------------------------------------------------------------------------
// Synthetic single-chunk cases.
// ---------------------------------------------------------------------------

std::vector<uint8_t> Pattern(size_t count) {
	std::vector<uint8_t> result(count);
	for (size_t i = 0; i < count; ++i) {
		result[i] = static_cast<uint8_t>(0x11u + (i % 7u));
	}
	return result;
}

void TestSyntheticStored() {
	const std::vector<uint8_t> payload = Pattern(64);
	InnerBlockInfo info;
	info.kind = InnerBlockKind::Stored;
	info.storedOffset = 0x1000;
	info.storedSize = static_cast<uint32_t>(payload.size());
	info.uncompressedSize = static_cast<uint32_t>(payload.size());
	info.flags = 0;
	info.evenComp = info.storedSize; // single chunk

	std::vector<uint8_t> decoded(payload.size(), 0xA5);
	Common::Pkg::DecodeInnerBlock(info, payload, decoded);
	Check(decoded == payload, "synthetic stored block round-trips");
	Check(Hex(Sha256(decoded)) == kPattern64Sha256,
	      "synthetic stored SHA-256 matches the oracle digest");
	std::printf("SYNTH stored: comp=uncomp=%zu sha256=%s\n", payload.size(),
	            Hex(Sha256(decoded)).c_str());
}

void TestSyntheticSparse() {
	InnerBlockInfo info;
	info.kind = InnerBlockKind::Sparse;
	info.storedSize = 0;
	info.uncompressedSize = 64;
	std::vector<uint8_t> decoded(info.uncompressedSize, 0xA5);
	Common::Pkg::DecodeInnerBlock(info, std::span<const uint8_t>{}, decoded);
	Check(std::all_of(decoded.begin(), decoded.end(), [](uint8_t b) { return b == 0; }),
	      "synthetic sparse block zero-fills");
	Check(Hex(Sha256(decoded)) == kZeros64Sha256,
	      "synthetic sparse SHA-256 matches the oracle digest");
	std::printf("SYNTH sparse: uncomp=%u sha256=%s\n", info.uncompressedSize,
	            Hex(Sha256(decoded)).c_str());
}

void TestSyntheticBareEntropy() {
	// One short stored-array chunk (type 0, length 3): the verified bare path.
	const std::vector<uint8_t> payload = {0x80, 0x03, 'a', 'b', 'c'};
	StoredChunkInfo info;
	info.logical = 0x4000;
	info.payloadSize = static_cast<uint32_t>(payload.size());
	info.uncompressedSize = 3;
	info.flags = 0x00;
	std::vector<uint8_t> decoded(3, 0);
	DecodeStoredChunks(info, payload, decoded);
	Check(decoded == std::vector<uint8_t>({'a', 'b', 'c'}), "single bare stored array decodes");
	Check(Hex(Sha256(decoded)) == kAbcSha256,
	      "bare stored array SHA-256 matches the oracle digest");
	std::printf("SYNTH bare: comp=%zu uncomp=3 sha256=%s\n", payload.size(),
	            Hex(Sha256(decoded)).c_str());
}

void TestKrakenPending() {
	// Synthetic Kraken block: the stub must refuse it, not fabricate bytes.
	InnerBlockInfo info;
	info.kind = InnerBlockKind::Kraken;
	info.storedSize = 4;
	info.uncompressedSize = 8;
	std::vector<uint8_t> decoded(info.uncompressedSize, 0xA5);
	const std::vector<uint8_t> payload = {1, 2, 3, 4};
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] { Common::Pkg::DecodeInnerBlock(info, payload, decoded); }),
	      "synthetic Kraken block is UnsupportedCompression (PENDING)");
	std::printf("SYNTH kraken: PENDING (UnsupportedCompression asserted)\n");
}

// ---------------------------------------------------------------------------
// One real stored block from TABS through the existing Ps5InnerImage walk.
// ---------------------------------------------------------------------------

void TestRealTabsStored(int argc, char** argv) {
	using namespace Common::Pkg;
	const std::string path = argc > 1 ? std::string(argv[1]) : DefaultPackagePath();
	Check(!path.empty(), "a package path is required (or set HOME)");
	std::printf("REAL package=%s\n", path.c_str());

	std::string openError;
	std::shared_ptr<PackageSource> source = PackageSource::Open(path, &openError);
	Check(source != nullptr, "package source opens");
	auto pkg = Ps5Package::Open(source);
	std::printf("REAL contentId=%s pfsOffset=0x%" PRIx64 "\n", pkg->ContentId().c_str(),
	            static_cast<uint64_t>(pkg->Fih().pfsOffset));

	auto imageInode = pkg->Outer().Find("pfs_image.dat");
	auto layoutInode = pkg->Outer().Find("naps_pkg_layout.dat");
	Check(imageInode.has_value(), "outer PFS has pfs_image.dat");
	Check(layoutInode.has_value(), "outer PFS has naps_pkg_layout.dat");
	Ps5OuterFile imageFile = pkg->Outer().OpenFile(*imageInode);
	Ps5OuterFile layoutFile = pkg->Outer().OpenFile(*layoutInode);
	Check(layoutFile.Size() <= (int64_t{256} << 20), "NAPS layout read is bounded");
	const std::vector<uint8_t> layoutBlob = layoutFile.ReadAll();

	Ps5Naps layout = Ps5Naps::Parse(layoutBlob);
	auto inner = Ps5InnerImage::Open(imageFile, layoutBlob);
	Check(inner->BlockCount() > 0, "inner image has blocks");
	Check(inner->Mount() == layout.MountSize(), "inner mount agrees with NAPS");

	// Pick the first verbatim stored block from the vector of walked blocks.
	// No Kraken block is decoded here.
	size_t storedIndex = inner->BlockCount();
	size_t krakenIndex = inner->BlockCount();
	size_t storedCount = 0;
	size_t krakenCount = 0;
	for (size_t index = 0; index < inner->BlockCount(); ++index) {
		const Ps5InnerImage::UBlock& block = inner->GetBlock(index);
		if (block.compressed == 0 || block.compressed != block.uncompressed) {
			if (block.kraken && krakenIndex == inner->BlockCount()) {
				krakenIndex = index;
			}
			if (block.kraken) {
				++krakenCount;
			}
			continue;
		}
		Check(!block.kraken, "a verbatim stored block is not marked kraken");
		++storedCount;
		if (storedIndex == inner->BlockCount()) {
			storedIndex = index;
		}
	}
	Check(storedIndex < inner->BlockCount(), "the image has a stored block");
	Check(storedCount > 0 && krakenCount > 0, "the image has both stored and Kraken blocks");

	const Ps5InnerImage::UBlock& block = inner->GetBlock(storedIndex);
	Check(block.compressed > 0 && block.compressed == block.uncompressed,
	      "real stored block has comp == uncomp");
	Check(block.compressed <= kMaxChunkOutput,
	      "real stored block fits a single chunk");
	Check(block.evenComp == block.compressed,
	      "single stored chunk uses EvenComp == comp");

	// Read the payload directly through PackageSource. SourceEnd(onDisk, 1) - 1
	// is the package offset of the block's first byte; verify the payload is
	// contiguous in the package before handing it to a single positional read.
	const int64_t physicalStart = imageFile.SourceEnd(block.onDisk, 1) - 1;
	const int64_t physicalEnd = imageFile.SourceEnd(block.onDisk, block.compressed);
	Check(physicalEnd - physicalStart == static_cast<int64_t>(block.compressed),
	      "real stored payload is contiguous in the package");
	const std::vector<uint8_t> payload =
	    source->ReadBytes(physicalStart, block.compressed);
	Check(payload.size() == block.compressed, "PackageSource read the full stored payload");

	InnerBlockInfo info;
	info.kind = InnerBlockKind::Stored;
	info.storedOffset = block.onDisk;
	info.storedSize = block.compressed;
	info.uncompressedSize = block.uncompressed;
	info.flags = block.flags;
	info.evenComp = block.evenComp;
	std::vector<uint8_t> decoded(block.uncompressed, 0xA5);
	Common::Pkg::DecodeInnerBlock(info, payload, decoded);
	Check(decoded == payload, "real stored block round-trips through DecodeInnerBlock");
	Check(Hex(Sha256(payload)) == kTabsFirstStoredSha256,
	      "real stored payload SHA-256 matches the oracle digest");
	Check(Hex(Sha256(decoded)) == kTabsFirstStoredSha256,
	      "decoded real stored block SHA-256 matches the payload");
	std::printf("VECTOR[0] stored: index=%zu logical=0x%" PRIx64 " onDisk=0x%" PRIx64
	            " comp=%" PRIu32 " uncomp=%" PRIu32 " flags=0x%" PRIx32
	            " evenComp=%" PRIu32 " phys=0x%" PRIx64 " sha256=%s\n",
	            storedIndex, static_cast<uint64_t>(block.logical),
	            static_cast<uint64_t>(block.onDisk), block.compressed, block.uncompressed,
	            block.flags, block.evenComp, static_cast<uint64_t>(physicalStart),
	            Hex(Sha256(decoded)).c_str());
	std::printf("REAL stored=%zu kraken=%zu blocks=%zu\n", storedCount, krakenCount,
	            inner->BlockCount());

	// A real Kraken block stays PENDING: no decoder, just the explicit refusal.
	Check(krakenIndex < inner->BlockCount(), "the image has a Kraken block");
	const Ps5InnerImage::UBlock& kraken = inner->GetBlock(krakenIndex);
	InnerBlockInfo krakenInfo;
	krakenInfo.kind = InnerBlockKind::Kraken;
	krakenInfo.storedOffset = kraken.onDisk;
	krakenInfo.storedSize = kraken.compressed;
	krakenInfo.uncompressedSize = kraken.uncompressed;
	krakenInfo.flags = kraken.flags;
	krakenInfo.evenComp = kraken.evenComp;
	std::vector<uint8_t> krakenDst(kraken.uncompressed);
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] {
		             Common::Pkg::DecodeInnerBlock(krakenInfo, std::span<const uint8_t>{},
		                                           krakenDst);
	             }),
	      "real Kraken block is UnsupportedCompression (PENDING)");
	std::printf("VECTOR[1] kraken: index=%zu logical=0x%" PRIx64 " comp=%" PRIu32
	            " uncomp=%" PRIu32 " PENDING (UnsupportedCompression asserted)\n",
	            krakenIndex, static_cast<uint64_t>(kraken.logical), kraken.compressed,
	            kraken.uncompressed);
}

int Run(int argc, char** argv) {
	TestSyntheticStored();
	TestSyntheticSparse();
	TestSyntheticBareEntropy();
	TestKrakenPending();
	TestRealTabsStored(argc, argv);
	std::printf("PkgStoredDifferentialTests: all cases passed (Kraken decode PENDING)\n");
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
	return Run(argc, argv);
}
