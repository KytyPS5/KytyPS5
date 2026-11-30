#include "common/pkg/krakenDecoder.h"
#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/ps5InnerImage.h"
#include "common/pkg/ps5Naps.h"
#include "common/pkg/ps5OuterPfs.h"
#include "common/pkg/ps5Package.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <vector>

// Standalone Check-style harness: a STORED-ONLY manifest differential over a
// finalized PS5 package (TABS by default). It opens the package exclusively
// through the existing read-only Ps5* helpers, walks every inner block and
// builds a manifest of the ranges that are fully decodable *today* (stored
// blocks copied verbatim, sparse blocks zero-filled). Kraken blocks are never
// handed to a decoder: they are skipped, counted and reported as PENDING.
//
// Assertions:
//   (1) at least one stored block exists (TABS is known to carry 1349);
//   (2) every stored block round-trips byte-for-byte through DecodeInnerBlock;
//   (3) manifest counts and Kraken PENDING coverage are printed.
//
// No expected hashes are embedded: equality is computed against the source
// bytes read from the package. No boot/run claim is made.
//
// Build (from the repository root; NOT registered in CMake). Same translation
// units as KrakenVectorTests, i.e. the read-only Ps5* readers plus the kraken
// objects that the inline DecodeInnerBlock dispatcher references:
//   g++ -std=c++20 -Isrc -I$BUILD_DIR \
//     tests/PkgStoredManifestTests.cpp \
//     $(ls src/common/pkg/kraken/*.cpp | grep -v 'Test.cpp') \
//     src/common/pkg/{packageSource,ps5Fih,ps5Cnt,ps5OuterPfs,ps5Naps,ps5InnerImage,ps5Package}.cpp \
//     -o build/kyty-pkg-stored-manifest
//
// Syntax check:
//   g++ -std=c++20 -fsyntax-only -Isrc -I$BUILD_DIR \
//       tests/PkgStoredManifestTests.cpp
//
// Run:
//   build/kyty-pkg-stored-manifest [package.pkg]
//   (default: the TABS fake-signed package under a local FPKG supplied via KYTY_TEST_PKG)

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "PkgStoredManifestTests: failed: %s\n", text);
		std::abort();
	}
}

using Common::Pkg::InnerBlockInfo;
using Common::Pkg::InnerBlockKind;
using Common::Pkg::PackageSource;
using Common::Pkg::PkgError;
using Common::Pkg::PkgException;
using Common::Pkg::Ps5InnerImage;
using Common::Pkg::Ps5Naps;
using Common::Pkg::Ps5Package;
using Common::Pkg::Ps5OuterFile;

std::string DefaultPackagePath() {
	const char* path = std::getenv("KYTY_TEST_PKG");
	return path != nullptr ? std::string(path) : std::string();
}

// Geometry-based classification, identical to the shortcut used by
// Ps5InnerImage::BlockReader. Kraken blocks are classified but never decoded.
InnerBlockKind KindOf(const Ps5InnerImage::UBlock& block) {
	if (block.compressed == 0) {
		return InnerBlockKind::Sparse;
	}
	if (block.compressed == block.uncompressed) {
		return InnerBlockKind::Stored;
	}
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

// One decodable logical range collected into the manifest.
struct ManifestRange {
	size_t index = 0;
	InnerBlockKind kind = InnerBlockKind::Sparse;
	int64_t logical = 0;
	int64_t onDisk = 0;
	uint32_t compressed = 0;
	uint32_t uncompressed = 0;
};

int Run(int argc, char** argv) {
	const std::string path = argc > 1 ? std::string(argv[1]) : DefaultPackagePath();
	Check(!path.empty(), "a package path is required (or set HOME)");
	std::printf("PkgStoredManifestTests: package=%s\n", path.c_str());

	// Read-only package + outer PFS + NAPS + inner image, via the same helpers
	// KrakenVectorTests uses. No file in the package is written.
	std::string openError;
	std::shared_ptr<PackageSource> source = PackageSource::Open(path, &openError);
	Check(source != nullptr, openError.empty() ? "package source opens" : openError.c_str());
	auto pkg = Ps5Package::Open(source);
	std::printf("PkgStoredManifestTests: contentId=%s fih.pfsOffset=0x%" PRIx64 "\n",
	            pkg->ContentId().c_str(), static_cast<uint64_t>(pkg->Fih().pfsOffset));

	auto imageInode = pkg->Outer().Find("pfs_image.dat");
	auto layoutInode = pkg->Outer().Find("naps_pkg_layout.dat");
	Check(imageInode.has_value(), "outer PFS has pfs_image.dat");
	Check(layoutInode.has_value(), "outer PFS has naps_pkg_layout.dat");
	Ps5OuterFile imageFile = pkg->Outer().OpenFile(*imageInode);
	Ps5OuterFile layoutFile = pkg->Outer().OpenFile(*layoutInode);
	Check(layoutFile.Size() <= (int64_t{256} << 20), "NAPS layout read is bounded");
	const std::vector<uint8_t> layoutBlob = layoutFile.ReadAll();

	Ps5Naps layout = Ps5Naps::Parse(layoutBlob);
	std::unique_ptr<Ps5InnerImage> inner = Ps5InnerImage::Open(imageFile, layoutBlob);
	Check(inner->BlockCount() > 0, "inner image has blocks");
	Check(inner->Mount() == layout.MountSize(), "inner mount agrees with NAPS");
	std::printf("PkgStoredManifestTests: mount=0x%" PRIx64 " blocks=%zu\n",
	            static_cast<uint64_t>(inner->Mount()), inner->BlockCount());

	// Walk every inner block. Stored/sparse ranges become manifest entries and
	// are exercised through DecodeInnerBlock; Kraken blocks are skipped and
	// counted as PENDING. Nothing here invokes a Kraken decoder.
	std::vector<ManifestRange> manifest;
	size_t storedCount = 0;
	size_t sparseCount = 0;
	size_t krakenCount = 0;
	size_t storedVerified = 0;
	size_t sparseVerified = 0;
	uint64_t verifiedBytes = 0;
	uint64_t decodableBytes = 0;
	bool haveKrakenSample = false;
	ManifestRange krakenSample;

	for (size_t index = 0; index < inner->BlockCount(); ++index) {
		const Ps5InnerImage::UBlock& block = inner->GetBlock(index);
		const InnerBlockKind kind = KindOf(block);

		if (kind == InnerBlockKind::Kraken) {
			++krakenCount;
			if (!haveKrakenSample) {
				krakenSample = {index, kind, block.logical, block.onDisk,
				                block.compressed, block.uncompressed};
				haveKrakenSample = true;
			}
			continue; // PENDING: no decode, no fabricated bytes.
		}

		manifest.push_back({index, kind, block.logical, block.onDisk,
		                    block.compressed, block.uncompressed});
		decodableBytes += block.uncompressed;
		const InnerBlockInfo info = MakeInfo(block, kind);
		std::vector<uint8_t> decoded(block.uncompressed, 0xA5);

		if (kind == InnerBlockKind::Stored) {
			++storedCount;
			std::vector<uint8_t> payload(block.compressed);
			imageFile.ReadExactAt(payload.data(), payload.size(), block.onDisk);
			DecodeInnerBlock(info, payload, decoded);
			Check(decoded == payload, "stored block round-trips byte-for-byte through "
			                          "DecodeInnerBlock");
			++storedVerified;
			verifiedBytes += payload.size();
		} else {
			++sparseCount;
			DecodeInnerBlock(info, std::span<const uint8_t>{}, decoded);
			Check(std::all_of(decoded.begin(), decoded.end(),
			                  [](uint8_t byte) { return byte == 0; }),
			      "sparse block decodes to zeros through DecodeInnerBlock");
			++sparseVerified;
		}
	}

	// (1) At least one stored block must exist. TABS is known to carry 1349;
	// the exact count is printed rather than pinned so other packages work too.
	Check(storedCount > 0, "the image contains at least one stored block");
	// (2) Every stored block collected into the manifest round-tripped.
	Check(storedVerified == storedCount, "every stored block round-tripped");
	Check(manifest.size() == storedCount + sparseCount,
	      "manifest holds exactly the stored and sparse ranges");

	// (3) Manifest counts and explicit PENDING coverage for Kraken blocks.
	std::printf("MANIFEST blocks=%zu stored=%zu sparse=%zu kraken=%zu "
	            "decodable_ranges=%zu decodable_bytes=%" PRIu64 "\n",
	            inner->BlockCount(), storedCount, sparseCount, krakenCount,
	            manifest.size(), decodableBytes);
	std::printf("MANIFEST stored_verified=%zu stored_bytes=%" PRIu64
	            " sparse_verified=%zu\n",
	            storedVerified, verifiedBytes, sparseVerified);
	if (haveKrakenSample) {
		std::printf("PENDING kraken_sample: index=%zu logical=0x%" PRIx64
		            " comp=%" PRIu32 " uncomp=%" PRIu32 "\n",
		            krakenSample.index, static_cast<uint64_t>(krakenSample.logical),
		            krakenSample.compressed, krakenSample.uncompressed);
	}
	std::printf("PENDING kraken_blocks=%zu: Kraken decode is intentionally skipped; "
	            "no Kraken block was decoded and no boot claim is made\n",
	            krakenCount);
	std::printf("PkgStoredManifestTests: all checks passed (stored/sparse round-trip "
	            "verified; Kraken decode PENDING)\n");
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
	return Run(argc, argv);
}
