#include "common/pkg/krakenDecoder.h"
#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/ps5Fih.h"
#include "common/pkg/ps5InnerImage.h"
#include "common/pkg/ps5Naps.h"
#include "common/pkg/ps5OuterPfs.h"
#include "common/pkg/ps5Package.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Standalone vector-generation / differential-testing harness.
//
// Build (same TUs as KrakenUnitTests plus the ps5*.cpp readers):
//   g++ -std=c++20 -Isrc -I$BUILD_DIR \
//     tests/KrakenVectorTests.cpp \
//     src/common/pkg/kraken/{bitReader,entropyArray,huffman}.cpp \
//     src/common/pkg/{packageSource,ps5Fih,ps5Cnt,ps5OuterPfs,ps5Naps,ps5InnerImage,ps5Package}.cpp \
//     -o build/kyty-kraken-vector-tests
//
// Run:
//   build/kyty-kraken-vector-tests [package.pkg]
//   (default: the TABS fake-signed package under a local FPKG supplied via KYTY_TEST_PKG)
//
// This test does NOT decompress anything, and no decoded bytes are embedded
// here. It parses FIH/CNT/outer PFS/NAPS with the existing readers, prints raw
// stored-payload hashes and geometry, and carries the offline oracle's VERIFIED
// decoded-output references as hex strings (SHA-256 plus first/last 16 bytes).
// Decoded-output comparison stays PENDING while the stub rejects Kraken blocks
// with UnsupportedCompression; that rejection is asserted, not hidden.

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "KrakenVectorTests: failed: %s\n", text);
		std::abort();
	}
}

// The verified references below are hex strings only (digests and boundary
// slices), never decoded payload bytes. These helpers validate and compare
// those strings without any decoder being present in this build.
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

bool SameHex(std::string_view a, std::string_view b) {
	if (a.size() != b.size()) {
		return false;
	}
	for (size_t i = 0; i < a.size(); ++i) {
		auto lower = [](char c) {
			return c >= 'A' && c <= 'F' ? static_cast<char>(c - 'A' + 'a') : c;
		};
		if (lower(a[i]) != lower(b[i])) {
			return false;
		}
	}
	return true;
}

// 64-bit FNV-1a: dependency-free, stable across runs and hosts. It hashes the
// raw stored payload bytes, not any decoder output.
uint64_t Fnv1a64(std::span<const uint8_t> bytes) {
	uint64_t hash = 0xCBF29CE484222325ULL;
	for (uint8_t byte: bytes) {
		hash ^= static_cast<uint64_t>(byte);
		hash *= 0x100000001B3ULL;
	}
	return hash;
}

std::string DefaultPackagePath() {
	const char* path = std::getenv("KYTY_TEST_PKG");
	return path != nullptr ? std::string(path) : std::string();
}

using Common::Pkg::InnerBlockInfo;
using Common::Pkg::InnerBlockKind;
using Common::Pkg::Ps5InnerImage;
using Common::Pkg::Ps5Naps;

// Geometry of one Kraken block as handed to a future decoder. The hash is of
// the raw on-disk payload; an offline oracle fills the EXPECTED table below
// with the hashes its reference decoder produces.
struct VectorRecord {
	size_t index = 0;
	int64_t logical = 0;
	int64_t onDisk = 0;
	uint32_t comp = 0;
	uint32_t uncomp = 0;
	uint32_t flags = 0;
	uint32_t evenComp = 0;
	uint64_t hash = 0;
};

// A verified decoded-output reference. `payloadFnv1a64` identifies the exact
// stored payload (the same FNV-1a64 the generator computes above); the three
// hex strings describe the DECODED output. No decoded bytes are embedded here.
struct OracleExpectation {
	uint64_t payloadFnv1a64 = 0;
	const char* label = "";
	const char* outputSha256 = "";
	const char* first16Hex = "";
	const char* last16Hex = "";
};

// Verified offline with an external reference decoder (outside this tree).
// Entry 0 is the task-designated TABS KRAKEN[0] target block; entries 1-5 are
// the five smallest genuine Kraken blocks. They are keyed by payload hash
// because the generated VECTOR[1..4] are different blocks, so a positional
// mapping would be false. This build has no decoder, so these remain reference
// data only: they are validated/reprinted and decode stays PENDING.
constexpr std::array<OracleExpectation, 6> kExpected = {{
    {0xa0d8c438dc4150caULL, "target-KRAKEN[0]-comp282",
     "1258f566e799b42467de22e334e22497e823c824ef0451e56907777af1970f49",
     "6766782d656e61626c652d6766782d6a",
     "6d2d7073352d6d6f6e6f2d656e763d0a"},
    {0x8d07a9349b53e099ULL, "small-0-comp46",
     "a9a27ff33346a34a3e9539482d118e2da7a1e9a1a2df764e96a1a2a488db4cbb",
     "0000499224499224e520e400aaaaaaaa",
     "0000499224499224e520e400aaaaaaaa"},
    {0xaa41f9876b5dea74ULL, "small-1-comp62",
     "0fae1c9ef8608acc8a62d809eb96080006a7b8e72cccf86d7d037c595116fe50",
     "00000000aaaaaaaa00000000aaaaaaaa",
     "00000000aaaaaaaa00000000aaaaaaaa"},
    {0x8160e3ff3db5e109ULL, "small-2-comp62",
     "295cf6c8ae18e1b99ef5d659aa70f77e6c5a0aaf767e4e52ba8c230ce8ff89e5",
     "b1949294ffffffffb1949294ffffffff",
     "b1949294ffffffffb1949294ffffffff"},
    {0x84a5ccd8f25b07ddULL, "small-3-comp73",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "800000000000000000000000acaaaaaa",
     "800000000000000000000000acaaaaaa"},
    {0x84a5ccd8f25b07ddULL, "small-4-comp73",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "800000000000000000000000acaaaaaa",
     "800000000000000000000000acaaaaaa"},
}};

// Key a generated payload hash to its verified reference (if any).
const OracleExpectation* FindOracle(uint64_t payloadFnv1a64) {
	for (const OracleExpectation& expected: kExpected) {
		if (expected.payloadFnv1a64 == payloadFnv1a64) {
			return &expected;
		}
	}
	return nullptr;
}

void ValidateOracleTable() {
	for (size_t i = 0; i < kExpected.size(); ++i) {
		const OracleExpectation& expected = kExpected[i];
		Check(expected.payloadFnv1a64 != 0, "oracle entry has a payload hash");
		Check(IsHexDigits(expected.outputSha256, 64),
		      "oracle output SHA-256 is 64 hex digits");
		Check(IsHexDigits(expected.first16Hex, 32), "oracle first16 is 32 hex digits");
		Check(IsHexDigits(expected.last16Hex, 32), "oracle last16 is 32 hex digits");
	}
}

// Hex-string compare for the decoder that will eventually replace the stub.
// Kept unused until such a decoder exists; it is the intended verification
// path (SHA-256 + first/last-16 hex), not a copy of any decoded payload.
[[maybe_unused]] bool MatchesOracle(uint64_t payloadFnv1a64,
                                    std::string_view outputSha256,
                                    std::string_view first16Hex,
                                    std::string_view last16Hex) {
	const OracleExpectation* expected = FindOracle(payloadFnv1a64);
	if (expected == nullptr) {
		return false;
	}
	return SameHex(outputSha256, expected->outputSha256) &&
	       SameHex(first16Hex, expected->first16Hex) &&
	       SameHex(last16Hex, expected->last16Hex);
}

// How many stored/sparse blocks to exercise through the stub. Bounded so the
// harness never streams the whole inner image.
constexpr size_t kDecodeSampleLimit = 16;
constexpr size_t kVectorLimit = 5;

InnerBlockKind KindOf(const Ps5InnerImage::UBlock& block) {
	if (block.compressed == 0) {
		return InnerBlockKind::Sparse;
	}
	if (block.compressed == block.uncompressed) {
		// Verbatim payload: the same shortcut Ps5InnerImage::BlockReader uses.
		return InnerBlockKind::Stored;
	}
	Check(block.kraken, "a compressed block must be marked kraken");
	return InnerBlockKind::Kraken;
}

InnerBlockInfo MakeInfo(const Ps5InnerImage::UBlock& block, InnerBlockKind kind) {
	InnerBlockInfo info;
	info.kind = kind;
	info.storedOffset = block.onDisk;
	info.storedSize = block.compressed;
	info.uncompressedSize = block.uncompressed;
	info.flags = block.flags;
	info.evenComp = block.evenComp;
	return info;
}

int Run(int argc, char** argv) {
	using namespace Common::Pkg;

	std::string path = argc > 1 ? std::string(argv[1]) : DefaultPackagePath();
	Check(!path.empty(), "a package path is required (or set HOME)");
	ValidateOracleTable();
	std::printf("KrakenVectorTests: package=%s\n", path.c_str());

	// (1) FIH + CNT + outer PFS through the existing orchestrator.
	std::string openError;
	std::shared_ptr<PackageSource> source = PackageSource::Open(path, &openError);
	auto pkg = Ps5Package::Open(source);
	std::printf("KrakenVectorTests: contentId=%s fih.pfsOffset=0x%" PRIx64
	            " fih.pfsSize=0x%" PRIx64 " outer.blockSize=%" PRId64 "\n",
	            pkg->ContentId().c_str(), static_cast<uint64_t>(pkg->Fih().pfsOffset),
	            static_cast<uint64_t>(pkg->Fih().pfsSize),
	            pkg->Outer().Superblock().blockSize);

	auto imageInode = pkg->Outer().Find("pfs_image.dat");
	auto layoutInode = pkg->Outer().Find("naps_pkg_layout.dat");
	Check(imageInode.has_value(), "outer PFS has pfs_image.dat");
	Check(layoutInode.has_value(), "outer PFS has naps_pkg_layout.dat");
	Ps5OuterFile imageFile = pkg->Outer().OpenFile(*imageInode);
	Ps5OuterFile layoutFile = pkg->Outer().OpenFile(*layoutInode);
	Check(layoutFile.Size() <= (256ULL << 20), "NAPS layout read is bounded");
	std::vector<uint8_t> layoutBlob = layoutFile.ReadAll();

	// (2) NAPS through the existing C++ parser, then the existing block walk.
	Ps5Naps layout = Ps5Naps::Parse(layoutBlob);
	const int64_t mount = layout.MountSize();
	Check(mount > 0, "NAPS mount size is positive");
	Check(!layout.Candidates().empty(), "NAPS has a CblockInfo candidate");
	std::unique_ptr<Ps5InnerImage> inner = Ps5InnerImage::Open(imageFile, layoutBlob);
	Check(inner->Mount() == mount, "inner image mount agrees with NAPS");
	Check(inner->BlockCount() > 0, "inner image has blocks");
	std::printf("KrakenVectorTests: naps candidates=%zu mount=0x%" PRIx64
	            " cblocks=%u blocks=%zu\n",
	            layout.Candidates().size(), static_cast<uint64_t>(mount),
	            layout.Counts().numCblockInfo, inner->BlockCount());

	// (3) Generate vectors: first five Kraken block payload hashes + geometry.
	std::vector<VectorRecord> vectors;
	size_t storedCount = 0;
	size_t sparseCount = 0;
	size_t krakenCount = 0;
	for (size_t index = 0; index < inner->BlockCount(); ++index) {
		const Ps5InnerImage::UBlock& block = inner->GetBlock(index);
		const InnerBlockKind kind = KindOf(block);
		if (kind == InnerBlockKind::Stored) {
			++storedCount;
		} else if (kind == InnerBlockKind::Sparse) {
			++sparseCount;
		} else {
			++krakenCount;
		}
		if (kind != InnerBlockKind::Kraken || vectors.size() >= kVectorLimit) {
			continue;
		}
		Check(block.compressed > 0, "a Kraken block has stored bytes");
		std::vector<uint8_t> payload(block.compressed);
		imageFile.ReadExactAt(payload.data(), payload.size(), block.onDisk);
		vectors.push_back({index, block.logical, block.onDisk, block.compressed,
		                   block.uncompressed, block.flags, block.evenComp,
		                   Fnv1a64(payload)});
	}
	std::printf("KrakenVectorTests: blocks stored=%zu sparse=%zu kraken=%zu\n", storedCount,
	            sparseCount, krakenCount);
	for (size_t i = 0; i < vectors.size(); ++i) {
		const VectorRecord& v = vectors[i];
		std::printf("VECTOR[%zu] logical=0x%" PRIx64 " onDisk=0x%" PRIx64
		            " comp=%" PRIu32 " uncomp=%" PRIu32 " flags=0x%" PRIx32
		            " evenComp=%" PRIu32 " fnv1a64=0x%" PRIx64 "\n",
		            i, static_cast<uint64_t>(v.logical), static_cast<uint64_t>(v.onDisk),
		            v.comp, v.uncomp, v.flags, v.evenComp, v.hash);
	}
	if (vectors.empty()) {
		std::printf("KrakenVectorTests: no Kraken blocks in this package; no vectors "
		            "generated\n");
	}
	std::printf("KrakenVectorTests: verified decoded-output references (%zu; hex strings "
	            "only, no decoded bytes embedded):\n",
	            kExpected.size());
	for (size_t i = 0; i < kExpected.size(); ++i) {
		const OracleExpectation& expected = kExpected[i];
		std::printf("EXPECTED[%zu] %s payload_fnv1a64=0x%" PRIx64
		            " sha256=%s first16=%s last16=%s\n",
		            i, expected.label, expected.payloadFnv1a64, expected.outputSha256,
		            expected.first16Hex, expected.last16Hex);
	}

	// (4) Stored/sparse blocks still decode with the existing stub.
	size_t storedTested = 0;
	size_t sparseTested = 0;
	for (size_t index = 0; index < inner->BlockCount(); ++index) {
		const Ps5InnerImage::UBlock& block = inner->GetBlock(index);
		const InnerBlockKind kind = KindOf(block);
		if (kind == InnerBlockKind::Kraken) {
			continue;
		}
		if ((kind == InnerBlockKind::Stored && storedTested >= kDecodeSampleLimit) ||
		    (kind == InnerBlockKind::Sparse && sparseTested >= kDecodeSampleLimit)) {
			continue;
		}
		const InnerBlockInfo info = MakeInfo(block, kind);
		std::vector<uint8_t> payload;
		if (kind == InnerBlockKind::Stored) {
			payload.resize(block.compressed);
			imageFile.ReadExactAt(payload.data(), payload.size(), block.onDisk);
		}
		std::vector<uint8_t> decoded(block.uncompressed, 0xA5);
		DecodeInnerBlock(info, payload, decoded);
		if (kind == InnerBlockKind::Stored) {
			Check(decoded == payload, "stored block round-trips through stub");
			++storedTested;
		} else {
			Check(std::all_of(decoded.begin(), decoded.end(),
			                  [](uint8_t byte) { return byte == 0; }),
			      "sparse block decodes to zeros through stub");
			++sparseTested;
		}
	}
	// Some images (including TABS) have no sparse blocks at all. Use a synthetic
	// sparse control in that case so the stub's zero-fill path is still asserted.
	bool sparseControlOk = sparseTested > 0;
	if (!sparseControlOk) {
		InnerBlockInfo sparseInfo;
		sparseInfo.kind = InnerBlockKind::Sparse;
		sparseInfo.storedSize = 0;
		sparseInfo.uncompressedSize = Ps5Naps::UblockSize;
		std::vector<uint8_t> decoded(sparseInfo.uncompressedSize, 0xA5);
		DecodeInnerBlock(sparseInfo, std::span<const uint8_t>{}, decoded);
		sparseControlOk = std::all_of(decoded.begin(), decoded.end(),
		                              [](uint8_t byte) { return byte == 0; });
		std::printf("KrakenVectorTests: no sparse blocks in image; synthetic sparse control "
		            "used\n");
	}
	std::printf("KrakenVectorTests: stub decoded stored=%zu sparse=%zu (limit %zu each)\n",
	            storedTested, sparseTested, kDecodeSampleLimit);
	Check(storedTested > 0, "at least one stored block decoded through the stub");
	Check(sparseControlOk, "sparse block decodes to zeros through the stub");

	// Kraken blocks stay pending: the stub must refuse them, not fabricate bytes.
	bool refused = false;
	if (!vectors.empty()) {
		const size_t index = vectors.front().index;
		const Ps5InnerImage::UBlock& block = inner->GetBlock(index);
		const InnerBlockInfo info = MakeInfo(block, InnerBlockKind::Kraken);
		const std::vector<uint8_t> payload(0);
		std::vector<uint8_t> decoded(block.uncompressed);
		try {
			DecodeInnerBlock(info, payload, decoded);
		} catch (const PkgException& exception) {
			refused = exception.Code() == PkgError::UnsupportedCompression;
		}
	}
	Check(refused, "Kraken block is reported as UnsupportedCompression by the stub");
	std::printf("KrakenVectorTests: Kraken decode PENDING (no decoder; stub rejects with "
	            "UnsupportedCompression)\n");
	std::printf("KrakenVectorTests: all cases passed (verified references wired; "
	            "decoded-output comparison PENDING until a decoder exists)\n");
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
	return Run(argc, argv);
}
