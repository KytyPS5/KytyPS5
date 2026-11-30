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
#include <string_view>
#include <vector>

// Standalone Check-style harness for the FULL TABS Kraken target block.
//
// This test is NOT registered in CMake. It does not implement a decoder and
// does not embed decoded bytes: it walks the real package with the existing
// read-only Ps5* helpers, asserts the published SHA-256 of the stored target
// payload, asserts that the DecodeInnerBlock stub REFUSES the full block with
// UnsupportedCompression (so no decode is attempted), and prints the published
// reference hashes of the five small genuine-Kraken vectors as PENDING data.
//
// Build (from the repository root; link the existing reader TUs, do not
// duplicate any package parsing):
//   g++ -std=c++20 -Isrc -I$BUILD_DIR \
//     tests/KrakenFullBlockTests.cpp \
//     src/common/pkg/packageSource.cpp src/common/pkg/ps5Fih.cpp \
//     src/common/pkg/ps5Cnt.cpp src/common/pkg/ps5OuterPfs.cpp \
//     src/common/pkg/ps5Naps.cpp src/common/pkg/ps5InnerImage.cpp \
//     src/common/pkg/ps5Package.cpp \
//     -o build/kyty-kraken-full-block-tests
//
// Run:
//   build/kyty-kraken-full-block-tests [package.pkg]
//   (default: the TABS fake-signed package under a local FPKG supplied via KYTY_TEST_PKG)
//
// Syntax check:
//   g++ -std=c++20 -fsyntax-only -Isrc -I$BUILD_DIR \
//       tests/KrakenFullBlockTests.cpp

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "KrakenFullBlockTests: failed: %s\n", text);
		std::abort();
	}
}

using Common::Pkg::InnerBlockInfo;
using Common::Pkg::InnerBlockKind;
using Common::Pkg::PkgError;
using Common::Pkg::PkgException;
using Common::Pkg::Ps5InnerImage;
using Common::Pkg::Ps5Naps;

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
// Dependency-free SHA-256 (test scaffolding only, not decoder logic). The
// pinned digests were produced by an independent oracle (sha256sum / Python
// hashlib); a mismatch means a reader or a stored byte changed.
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

bool IsHexDigits(std::string_view text, size_t digits) {
	if (text.size() != digits) {
		return false;
	}
	for (char c: text) {
		if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
		      (c >= 'A' && c <= 'F'))) {
			return false;
		}
	}
	return true;
}

// ---------------------------------------------------------------------------
// Published references: hashes / first16 / last16 only, no decoded bytes.
// ---------------------------------------------------------------------------

// SHA-256 of the 282-byte STORED TABS KRAKEN[0] payload (comp bytes).
constexpr const char* kTabsTargetPayloadSha =
    "f9c3048376d35d24ff14daee72943b54e2df839f800dfc8b589df84d0784211f";
// Verified decoded-output reference for the same block (annotation only).
constexpr const char* kTabsTargetOutputSha =
    "1258f566e799b42467de22e334e22497e823c824ef0451e56907777af1970f49";
constexpr const char* kTabsTargetFirst16 = "6766782d656e61626c652d6766782d6a";
constexpr const char* kTabsTargetLast16 = "6d2d7073352d6d6f6e6f2d656e763d0a";

// The five smallest genuine Kraken blocks. Keyed by the SHA-256 of their
// stored payload; `outputSha256`/`first16Hex`/`last16Hex` are the published
// decoded-output references. Entries 3 and 4 share a stored payload (same
// onDisk offset), hence the same digest. This build has no decoder, so all
// five are documentation with PENDING status and are never used to fabricate
// decoded bytes.
struct ExpectedVector {
	const char* label = "";
	const char* payloadSha256 = "";
	const char* outputSha256 = "";
	const char* first16Hex = "";
	const char* last16Hex = "";
};

constexpr std::array<ExpectedVector, 5> kExpectedSmallVectors = {{
    {"small-0-comp46",
     "4f28663c3f1fb5de5315825848e9c871d34747da326f06e3ef61856d97f6257e",
     "a9a27ff33346a34a3e9539482d118e2da7a1e9a1a2df764e96a1a2a488db4cbb",
     "0000499224499224e520e400aaaaaaaa", "0000499224499224e520e400aaaaaaaa"},
    {"small-1-comp62",
     "7e09c89793e0750ca495c383bd28966ac5b9ce5ec515264a68a4ac40bc956424",
     "0fae1c9ef8608acc8a62d809eb96080006a7b8e72cccf86d7d037c595116fe50",
     "00000000aaaaaaaa00000000aaaaaaaa", "00000000aaaaaaaa00000000aaaaaaaa"},
    {"small-2-comp62",
     "b5c16747690a5322b189e345e3348a00909b404669e1b36f4dbad390c004c939",
     "295cf6c8ae18e1b99ef5d659aa70f77e6c5a0aaf767e4e52ba8c230ce8ff89e5",
     "b1949294ffffffffb1949294ffffffff", "b1949294ffffffffb1949294ffffffff"},
    {"small-3-comp73",
     "311b7c3f9813bd18fc55fb0c1e3761a62f8f05a08378c688ba84078dc52400c3",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "800000000000000000000000acaaaaaa", "800000000000000000000000acaaaaaa"},
    {"small-4-comp73",
     "311b7c3f9813bd18fc55fb0c1e3761a62f8f05a08378c688ba84078dc52400c3",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "800000000000000000000000acaaaaaa", "800000000000000000000000acaaaaaa"},
}};

void DocumentExpectedVectors() {
	Check(IsHexDigits(kTabsTargetPayloadSha, 64), "target payload SHA is 64 hex digits");
	Check(IsHexDigits(kTabsTargetOutputSha, 64), "target output SHA is 64 hex digits");
	Check(IsHexDigits(kTabsTargetFirst16, 32), "target first16 is 32 hex digits");
	Check(IsHexDigits(kTabsTargetLast16, 32), "target last16 is 32 hex digits");
	for (size_t i = 0; i < kExpectedSmallVectors.size(); ++i) {
		const ExpectedVector& expected = kExpectedSmallVectors[i];
		Check(IsHexDigits(expected.payloadSha256, 64), "vector payload SHA is 64 hex digits");
		Check(IsHexDigits(expected.outputSha256, 64), "vector output SHA is 64 hex digits");
		Check(IsHexDigits(expected.first16Hex, 32), "vector first16 is 32 hex digits");
		Check(IsHexDigits(expected.last16Hex, 32), "vector last16 is 32 hex digits");
	}
	std::printf("KrakenFullBlockTests: target decoded-output reference (hex only): "
	            "sha256=%s first16=%s last16=%s PENDING\n",
	            kTabsTargetOutputSha, kTabsTargetFirst16, kTabsTargetLast16);
	for (size_t i = 0; i < kExpectedSmallVectors.size(); ++i) {
		const ExpectedVector& expected = kExpectedSmallVectors[i];
		std::printf("EXPECTED[%zu] %s payloadSha256=%s outputSha256=%s first16=%s "
		            "last16=%s PENDING\n",
		            i, expected.label, expected.payloadSha256, expected.outputSha256,
		            expected.first16Hex, expected.last16Hex);
	}
}

std::string DefaultPackagePath() {
	const char* path = std::getenv("KYTY_TEST_PKG");
	return path != nullptr ? std::string(path) : std::string();
}

InnerBlockKind KindOf(const Ps5InnerImage::UBlock& block) {
	if (block.compressed == 0) {
		return InnerBlockKind::Sparse;
	}
	if (block.compressed == block.uncompressed) {
		return InnerBlockKind::Stored;
	}
	Check(block.kraken, "a compressed non-stored block must be marked kraken");
	return InnerBlockKind::Kraken;
}

int Run(int argc, char** argv) {
	using namespace Common::Pkg;

	const std::string path = argc > 1 ? std::string(argv[1]) : DefaultPackagePath();
	Check(!path.empty(), "a package path is required (or set HOME)");
	std::printf("KrakenFullBlockTests: package=%s\n", path.c_str());

	// (1) Load the full target block through the existing read-only Ps5* helpers.
	// No package parsing is duplicated here: FIH/CNT/outer PFS/NAPS/walk all
	// come from the linked translation units.
	std::string openError;
	std::shared_ptr<PackageSource> source = PackageSource::Open(path, &openError);
	Check(source != nullptr, "package source opens");
	auto pkg = Ps5Package::Open(source);
	std::printf("KrakenFullBlockTests: contentId=%s\n", pkg->ContentId().c_str());

	auto imageInode = pkg->Outer().Find("pfs_image.dat");
	auto layoutInode = pkg->Outer().Find("naps_pkg_layout.dat");
	Check(imageInode.has_value(), "outer PFS has pfs_image.dat");
	Check(layoutInode.has_value(), "outer PFS has naps_pkg_layout.dat");
	Ps5OuterFile imageFile = pkg->Outer().OpenFile(*imageInode);
	Ps5OuterFile layoutFile = pkg->Outer().OpenFile(*layoutInode);
	Check(layoutFile.Size() <= (int64_t{256} << 20), "NAPS layout read is bounded");
	const std::vector<uint8_t> layoutBlob = layoutFile.ReadAll();

	Ps5Naps layout = Ps5Naps::Parse(layoutBlob);
	Check(layout.MountSize() > 0, "NAPS mount size is positive");
	Check(!layout.Candidates().empty(), "NAPS has a CblockInfo candidate");
	std::unique_ptr<Ps5InnerImage> inner = Ps5InnerImage::Open(imageFile, layoutBlob);
	Check(inner->Mount() == layout.MountSize(), "inner mount agrees with NAPS");
	Check(inner->BlockCount() > 0, "inner image has blocks");

	// KRAKEN[0] is the first Kraken block in NAPS order (the task-designated
	// target), not the numerically smallest by comp.
	size_t targetIndex = inner->BlockCount();
	for (size_t index = 0; index < inner->BlockCount(); ++index) {
		if (KindOf(inner->GetBlock(index)) == InnerBlockKind::Kraken) {
			targetIndex = index;
			break;
		}
	}
	Check(targetIndex < inner->BlockCount(), "the image has a Kraken target block");
	const Ps5InnerImage::UBlock& block = inner->GetBlock(targetIndex);
	Check(block.compressed == 282 && block.uncompressed == 478,
	      "target geometry matches the published 282/478 block");
	Check(block.flags == 0x2 && block.evenComp == 282,
	      "target flags/EvenComp match the published single-chunk framing");
	Check(block.logical == 0x1e78dab && block.onDisk == 0x1ea0000,
	      "target logical/onDisk match the published offsets");

	std::vector<uint8_t> payload(block.compressed);
	imageFile.ReadExactAt(payload.data(), payload.size(), block.onDisk);

	// (2) Assert the published SHA-256 of the stored compressed bytes.
	const std::string payloadSha = Hex(Sha256(payload));
	Check(payloadSha == kTabsTargetPayloadSha,
	      "TABS target stored payload SHA-256 matches f9c30483...4211f");
	std::printf("VECTOR target index=%zu logical=0x%" PRIx64 " onDisk=0x%" PRIx64
	            " comp=%" PRIu32 " uncomp=%" PRIu32 " flags=0x%" PRIx32
	            " evenComp=%" PRIu32 " payloadSha256=%s\n",
	            targetIndex, static_cast<uint64_t>(block.logical),
	            static_cast<uint64_t>(block.onDisk), block.compressed, block.uncompressed,
	            block.flags, block.evenComp, payloadSha.c_str());

	// (3) Attempt NO decode: the stub must refuse the full target block with
	// UnsupportedCompression. It throws on kind before interpreting any byte,
	// so no decoded output is produced or asserted here.
	InnerBlockInfo info;
	info.kind = InnerBlockKind::Kraken;
	info.storedOffset = block.onDisk;
	info.storedSize = block.compressed;
	info.uncompressedSize = block.uncompressed;
	info.flags = block.flags;
	info.evenComp = block.evenComp;
	std::vector<uint8_t> decoded(block.uncompressed, 0xA5);
	Check(Throws(PkgError::UnsupportedCompression,
	             [&] { DecodeInnerBlock(info, payload, decoded); }),
	      "full TABS Kraken target is refused with UnsupportedCompression");
	std::printf("KrakenFullBlockTests: TABS KRAKEN[0] full-block decode PENDING "
	            "(stub rejects with UnsupportedCompression; no bytes decoded)\n");

	// (4) Document the five small-vector references as EXPECTED, PENDING.
	DocumentExpectedVectors();
	std::printf("KrakenFullBlockTests: all checks passed; Kraken full-block decode "
	            "PENDING (no decoder, no decoded output embedded)\n");
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
	return Run(argc, argv);
}
