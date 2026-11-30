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
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// Six-vector production differential harness (standalone; NOT in CMake).
//
// This test NEVER reimplements decoding. Every decoded byte is produced by the
// production entry point Common::Pkg::DecodeInnerBlock (the Kraken dispatcher
// in krakenDecoder.h -> KrakenDispatch::DecodeKrakenBlock -> the verified
// single-chunk general path). No decoder source is edited, nothing is wired and
// no boot/runtime claim is made: these are byte-level findings only.
//
// For each of the six oracle vectors (TABS target + five smallest genuine
// Kraken blocks):
//   * the stored payload is read at runtime, either from the real PKG through
//     the existing Ps5*/PackageSource readers, or from the read-only /tmp
//     fixtures produced by the offline extraction helpers;
//   * the payload SHA-256 is checked against the digest published in
//     the offline oracle notes so the correct block is being exercised;
//   * the expected DECODED OUTPUT is known only by its SHA-256 digest (also
//     published in that document). No decoded byte is embedded in this file;
//     the only full reference byte array used is build/kyty-oracle-output.bin,
//     read from disk at runtime for the target block.
//
// Verdicts:
//   MATCH       - decode succeeded, output SHA-256 equals the oracle digest
//                 (and, when a full reference file exists, byte-equal too).
//   MISMATCH    - decode succeeded but output SHA-256 differs; the first
//                 divergent offset is reported when full reference bytes are
//                 available, otherwise reported as n/a (digest-only oracle).
//   UNSUPPORTED - the production decoder refused the variant; the PkgError
//                 code, stage and bit position from the exception are reported.
//
// Exit status is ALWAYS 0: this is a findings reporter, not a pass/fail gate.
//
// Build (from the repository root; no CMake registration):
//   g++ -std=c++20 -Isrc -I$BUILD_DIR \
//       tests/KrakenProductionVectorsTests.cpp \
//       src/common/pkg/kraken/{bitReader,chunkFrame,codeLengthsOldForm,
//         entropyArray,fullBlockGeneral,huffman,huffmanTables,
//         storedArraysDecode}.cpp \
//       src/common/pkg/{packageSource,ps5Fih,ps5Cnt,ps5OuterPfs,ps5Naps,
//         ps5InnerImage,ps5Package}.cpp \
//       -o build/kyty-production-vectors-tests
//
// Run:
//   build/kyty-production-vectors-tests [package.pkg]
//   (default: the TABS fake-signed package under a local FPKG supplied via KYTY_TEST_PKG; if it is
//    unavailable the /tmp fixtures are used as the payload source.)

namespace {

using Common::Pkg::InnerBlockInfo;
using Common::Pkg::InnerBlockKind;
using Common::Pkg::PkgError;
using Common::Pkg::PkgException;
using Common::Pkg::Ps5InnerImage;
using Common::Pkg::Ps5Naps;

// ---------------------------------------------------------------------------
// Dependency-free SHA-256 (test scaffolding only; never decoder logic).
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
		words[i] = (static_cast<uint32_t>(block[4 * i]) << 24u) |
		           (static_cast<uint32_t>(block[4 * i + 1]) << 16u) |
		           (static_cast<uint32_t>(block[4 * i + 2]) << 8u) |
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

// ---------------------------------------------------------------------------
// Oracle expectations: digests ONLY (published in the offline oracle notes).
// No decoded byte is stored here. The payload digest identifies the exact
// stored block; the output digest is what the production decoder must produce.
// ---------------------------------------------------------------------------

struct Vector {
	const char* label;
	int64_t logical;
	int64_t onDisk;
	uint32_t comp;
	uint32_t uncomp;
	uint32_t flags;
	uint32_t evenComp;
	const char* payloadSha256;
	const char* outputSha256;
	const char* fixturePath;
	const char* referenceOutputPath; // full decoded reference bytes, if any
};

constexpr std::array<Vector, 6> kVectors = {{
    {"target-KRAKEN[0]-comp282", 0x01e78dab, 0x01ea0000, 282, 478, 0x2, 282,
     "f9c3048376d35d24ff14daee72943b54e2df839f800dfc8b589df84d0784211f",
     "1258f566e799b42467de22e334e22497e823c824ef0451e56907777af1970f49",
     "build/kyty-target-comp282.bin", "build/kyty-oracle-output.bin"},
    {"small-0-comp46", 0x09badb8ed, 0x2fbf1afc, 46, 57344, 0x2, 46,
     "4f28663c3f1fb5de5315825848e9c871d34747da326f06e3ef61856d97f6257e",
     "a9a27ff33346a34a3e9539482d118e2da7a1e9a1a2df764e96a1a2a488db4cbb",
     "build/kyty-vector-0.bin", nullptr},
    {"small-1-comp62", 0x7523873c, 0x2009d8f0, 62, 262144, 0x22, 35,
     "7e09c89793e0750ca495c383bd28966ac5b9ce5ec515264a68a4ac40bc956424",
     "0fae1c9ef8608acc8a62d809eb96080006a7b8e72cccf86d7d037c595116fe50",
     "build/kyty-vector-1.bin", nullptr},
    {"small-2-comp62", 0x909d1195, 0x25ca1d9d, 62, 262144, 0x22, 35,
     "b5c16747690a5322b189e345e3348a00909b404669e1b36f4dbad390c004c939",
     "295cf6c8ae18e1b99ef5d659aa70f77e6c5a0aaf767e4e52ba8c230ce8ff89e5",
     "build/kyty-vector-2.bin", nullptr},
    {"small-3-comp73", 0xa6c2fbce, 0x326eb3e5, 73, 262144, 0x22, 44,
     "311b7c3f9813bd18fc55fb0c1e3761a62f8f05a08378c688ba84078dc52400c3",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "build/kyty-vector-3.bin", nullptr},
    {"small-4-comp73", 0xa6c6fbce, 0x326eb3e5, 73, 262144, 0x22, 44,
     "311b7c3f9813bd18fc55fb0c1e3761a62f8f05a08378c688ba84078dc52400c3",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "build/kyty-vector-4.bin", nullptr},
}};

// ---------------------------------------------------------------------------
// Runtime payload sources (read-only).
// ---------------------------------------------------------------------------

std::string DefaultPackagePath() {
	const char* path = std::getenv("KYTY_TEST_PKG");
	return path != nullptr ? std::string(path) : std::string();
}

bool ReadFile(const std::string& path, std::vector<uint8_t>& out) {
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		return false;
	}
	file.seekg(0, std::ios::end);
	const std::streamoff size = file.tellg();
	if (size < 0) {
		return false;
	}
	file.seekg(0, std::ios::beg);
	out.resize(static_cast<size_t>(size));
	if (!out.empty()) {
		file.read(reinterpret_cast<char*>(out.data()), size);
	}
	return static_cast<bool>(file) || out.empty();
}

// Thin RAII holder for the existing read-only package readers.
struct PackageImage {
	std::shared_ptr<Common::Pkg::PackageSource> source;
	std::unique_ptr<Common::Pkg::Ps5Package> pkg;
	std::optional<Common::Pkg::Ps5OuterFile> imageFile;
	std::vector<uint8_t> layoutBlob;
	std::unique_ptr<Ps5InnerImage> inner;
	bool opened = false;
};

std::optional<PackageImage> OpenPackage(const std::string& path) {
	PackageImage image;
	std::string error;
	try {
		image.source = Common::Pkg::PackageSource::Open(path, &error);
		if (!image.source) {
			return std::nullopt;
		}
		image.pkg = Common::Pkg::Ps5Package::Open(image.source);
		if (!image.pkg) {
			return std::nullopt;
		}
		auto imageInode = image.pkg->Outer().Find("pfs_image.dat");
		auto layoutInode = image.pkg->Outer().Find("naps_pkg_layout.dat");
		if (!imageInode.has_value() || !layoutInode.has_value()) {
			return std::nullopt;
		}
		image.imageFile.emplace(image.pkg->Outer().OpenFile(*imageInode));
		auto layoutFile = image.pkg->Outer().OpenFile(*layoutInode);
		if (layoutFile.Size() > (256ULL << 20)) {
			return std::nullopt;
		}
		image.layoutBlob = layoutFile.ReadAll();
		image.inner = Ps5InnerImage::Open(*image.imageFile, image.layoutBlob);
		if (!image.inner) {
			return std::nullopt;
		}
		image.opened = true;
		return image;
	} catch (const std::exception&) {
		return std::nullopt;
	}
}

// Locate the published block by its on-disk offset and cross-check its NAPS
// geometry against the digest-labeled vector before reading the stored bytes.
bool ReadPayloadFromImage(PackageImage& image, const Vector& v, std::vector<uint8_t>& out) {
	try {
		for (size_t index = 0; index < image.inner->BlockCount(); ++index) {
			const Ps5InnerImage::UBlock& block = image.inner->GetBlock(index);
			if (block.onDisk != v.onDisk || block.compressed != v.comp ||
			    block.uncompressed != v.uncomp || block.flags != v.flags ||
			    block.evenComp != v.evenComp) {
				continue;
			}
			out.resize(v.comp);
			image.imageFile->ReadExactAt(out.data(), out.size(), block.onDisk);
			return Hex(Sha256(out)) == v.payloadSha256;
		}
	} catch (const std::exception&) {
		return false;
	}
	return false;
}

std::string Field(const std::string& message, const char* key, const char* terminators) {
	const size_t at = message.find(key);
	if (at == std::string::npos) {
		return "";
	}
	const size_t begin = at + std::strlen(key);
	const size_t end = message.find_first_of(terminators, begin);
	return message.substr(begin, end == std::string::npos ? message.size() - begin : end - begin);
}

const char* ErrorName(PkgError code) {
	switch (code) {
	case PkgError::UnsupportedCompression: return "UnsupportedCompression";
	case PkgError::Corrupt:                return "Corrupt";
	case PkgError::Io:                     return "Io";
	case PkgError::BadType:                return "BadType";
	case PkgError::NotFound:               return "NotFound";
	default:                               return "other";
	}
}

struct Verdict {
	const char* kind = "UNSUPPORTED";
	std::string detail;
};

Verdict RunVector(const Vector& v, PackageImage* image) {
	std::vector<uint8_t> payload;
	std::string source;

	// Prefer the real ROM through the existing readers; fall back to the
	// read-only /tmp fixture produced by the extraction helpers.
	if (image != nullptr && image->opened && ReadPayloadFromImage(*image, v, payload)) {
		source = "ROM";
	} else if (ReadFile(v.fixturePath, payload) && Hex(Sha256(payload)) == v.payloadSha256) {
		source = "fixture";
	} else {
		return {"UNSUPPORTED", "payload unavailable or digest mismatch (no decoded bytes fabricated)"};
	}

	InnerBlockInfo info;
	info.kind = InnerBlockKind::Kraken;
	info.storedOffset = static_cast<uint64_t>(v.onDisk);
	info.storedSize = v.comp;
	info.uncompressedSize = v.uncomp;
	info.flags = v.flags;
	info.evenComp = v.evenComp;

	std::vector<uint8_t> decoded(v.uncomp, 0xA5);
	try {
		// THE production entry point. No reimplementation, no oracle bytes fed
		// into the decoder; the oracle is comparison-only.
		Common::Pkg::DecodeInnerBlock(info, payload, decoded);
	} catch (const PkgException& exception) {
		const std::string message = exception.what();
		std::string detail = std::string("code=") + ErrorName(exception.Code());
		const std::string stage = Field(message, "stage=", ",");
		const std::string bit = Field(message, "bit=", ":)");
		detail += " stage=" + (stage.empty() ? "n/a" : stage);
		detail += " bit=" + (bit.empty() ? "n/a" : bit);
		detail += " detail=" + message;
		return {"UNSUPPORTED", detail};
	} catch (const std::exception& exception) {
		return {"UNSUPPORTED", std::string("unexpected exception: ") + exception.what()};
	}

	const std::string outputSha = Hex(Sha256(decoded));
	if (outputSha != v.outputSha256) {
		std::string detail = "output_sha=" + outputSha + " expected=" + v.outputSha256;
		// A full reference byte array exists only for the target. Where it is
		// available, locate the first divergent byte; otherwise be honest that
		// the oracle supplies a digest only.
		std::vector<uint8_t> reference;
		if (v.referenceOutputPath != nullptr && ReadFile(v.referenceOutputPath, reference)) {
			const size_t limit = std::min(decoded.size(), reference.size());
			size_t offset = 0;
			while (offset < limit && decoded[offset] == reference[offset]) {
				++offset;
			}
			detail += " first_divergent_offset=" + std::to_string(offset) +
			          " (reference_bytes=" + std::to_string(reference.size()) + ")";
		} else {
			detail += " first_divergent_offset=n/a (digest-only oracle; no full reference bytes)";
		}
		return {"MISMATCH", detail};
	}

	// Digest verified. If full reference bytes exist, also assert byte equality.
	if (v.referenceOutputPath != nullptr) {
		std::vector<uint8_t> reference;
		if (ReadFile(v.referenceOutputPath, reference)) {
			if (reference.size() != decoded.size() || reference != decoded) {
				const size_t limit = std::min(decoded.size(), reference.size());
				size_t offset = 0;
				while (offset < limit && decoded[offset] == reference[offset]) {
					++offset;
				}
				return {"MISMATCH", "sha matched but bytes diverged at offset " +
				                        std::to_string(offset)};
			}
			return {"MATCH", "output_sha=" + outputSha + " byte_equal=yes (full reference verified)"};
		}
		return {"MATCH", "output_sha=" + outputSha +
		                     " byte_equal=n/a (reference file unavailable; digest verified)"};
	}
	return {"MATCH", "output_sha=" + outputSha + " byte_equal=digest-verified (no full reference)"};
}

} // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);

	const std::string path = argc > 1 ? std::string(argv[1]) : DefaultPackagePath();
	std::optional<PackageImage> image = OpenPackage(path);
	if (image.has_value()) {
		std::printf("KrakenProductionVectorsTests: package=%s contentId=%s "
		            "naps_candidates=%zu blocks=%zu (payload source: ROM, /tmp fallback)\n",
		            path.c_str(), image->pkg->ContentId().c_str(),
		            Ps5Naps::Parse(image->layoutBlob).Candidates().size(),
		            image->inner->BlockCount());
	} else {
		std::printf("KrakenProductionVectorsTests: package unavailable (%s); "
		            "payload source: /tmp fixtures only\n",
		            path.empty() ? "no path" : path.c_str());
	}

	size_t matches = 0;
	size_t mismatches = 0;
	size_t unsupported = 0;
	for (const Vector& v: kVectors) {
		const Verdict verdict = RunVector(v, image.has_value() ? &*image : nullptr);
		if (std::strcmp(verdict.kind, "MATCH") == 0) {
			++matches;
		} else if (std::strcmp(verdict.kind, "MISMATCH") == 0) {
			++mismatches;
		} else {
			++unsupported;
		}
		std::printf("VECTOR %s comp=%u uncomp=%u flags=0x%" PRIx32 " evenComp=%u "
		            "VERDICT=%s %s\n",
		            v.label, v.comp, v.uncomp, v.flags, v.evenComp, verdict.kind,
		            verdict.detail.c_str());
	}

	std::printf("KrakenProductionVectorsTests: summary MATCH=%zu MISMATCH=%zu UNSUPPORTED=%zu\n",
	            matches, mismatches, unsupported);
	std::printf("KrakenProductionVectorsTests: findings only; no wiring, no boot/runtime claim; "
	            "exit 0\n");
	return 0;
}
