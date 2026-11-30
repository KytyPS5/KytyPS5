#include "common/pkg/kraken/fullBlockDecode.h"
#include "common/pkg/packageSource.h"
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

// Standalone, read-only check of the claimed K3 full-block decoder against the
// five genuine small Kraken vectors in the offline oracle notes (§3 / §5).
//
// NOT registered in CMake. It links the existing read-only Ps5* translation
// units (same pattern as KrakenVectorTests.cpp / KrakenFullBlockTests.cpp) to
// extract stored payloads, calls the existing fullBlockDecode entry point, and
// compares the produced output SHA-256 against the oracle hash. No existing
// file is modified and no decoded bytes are embedded here.
//
// Build (from the repository root):
//   g++ -std=c++20 -Isrc -I$BUILD_DIR \
//     tests/KrakenK3VectorsCheck.cpp \
//     src/common/pkg/kraken/fullBlockDecode.cpp \
//     src/common/pkg/{packageSource,ps5Fih,ps5Cnt,ps5OuterPfs,ps5Naps,ps5InnerImage,ps5Package}.cpp \
//     -o build/kyty-kraken-k3-vectors-check
//
// Run:
//   build/kyty-kraken-k3-vectors-check [package.pkg]
//   (default: the TABS fake-signed package under a local FPKG supplied via KYTY_TEST_PKG)
//
// Syntax check:
//   g++ -std=c++20 -fsyntax-only -Isrc -I$BUILD_DIR \
//       tests/KrakenK3VectorsCheck.cpp
//
// Exit status is 0 regardless of MATCH / PENDING / FAIL: those are findings.
// Only harness errors (bad path, wrong extracted payload, bad SHA self-test,
// malformed oracle table) abort.

namespace {

void HarnessFail(const char* text) {
	std::fprintf(stderr, "KrakenK3VectorsCheck: HARNESS ERROR: %s\n", text);
	std::abort();
}

void Check(bool value, const char* text) {
	if (!value) {
		HarnessFail(text);
	}
}

// ---------------------------------------------------------------------------
// Dependency-free SHA-256 (test scaffolding, not decoder logic). Self-tested
// with "abc" before any payload is hashed.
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

uint8_t HexNibble(char c) {
	if (c >= '0' && c <= '9') {
		return static_cast<uint8_t>(c - '0');
	}
	if (c >= 'a' && c <= 'f') {
		return static_cast<uint8_t>(c - 'a' + 10);
	}
	if (c >= 'A' && c <= 'F') {
		return static_cast<uint8_t>(c - 'A' + 10);
	}
	HarnessFail("non-hex digit in oracle reference");
	return 0;
}

std::vector<uint8_t> ParseHex(std::string_view text) {
	Check(text.size() % 2 == 0, "oracle hex slice has even length");
	std::vector<uint8_t> bytes;
	bytes.reserve(text.size() / 2);
	for (size_t i = 0; i < text.size(); i += 2) {
		bytes.push_back(static_cast<uint8_t>((HexNibble(text[i]) << 4) | HexNibble(text[i + 1])));
	}
	return bytes;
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

void SelfTestSha256() {
	const uint8_t bytes[3] = {'a', 'b', 'c'};
	Check(Hex(Sha256(std::span<const uint8_t>(bytes, 3))) ==
	          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
	      "SHA-256 self-test (abc) passed");
}

// ---------------------------------------------------------------------------
// Oracle data (read-only). Geometry from §3 (and §4 for the control); payload
// SHA-256 verifies extraction. Output SHA / first16 / last16 are reference
// slices from §5 (§4.2 for the control). No decoded payload is embedded.
// ---------------------------------------------------------------------------

struct OracleVector {
	const char* label = "";
	int64_t onDisk = 0;
	uint32_t comp = 0;
	uint32_t uncomp = 0;
	uint32_t flags = 0;
	uint32_t evenComp = 0;
	const char* payloadSha256 = "";
	const char* outputSha256 = "";
	const char* first16Hex = "";
	const char* last16Hex = "";
	const char* chunks = "";
};

// The five small genuine-Kraken blocks, in oracle order.
constexpr std::array<OracleVector, 5> kSmallVectors = {{
    {"small-0-comp46", 0x2fbf1afc, 46, 57344, 0x2, 46,
     "4f28663c3f1fb5de5315825848e9c871d34747da326f06e3ef61856d97f6257e",
     "a9a27ff33346a34a3e9539482d118e2da7a1e9a1a2df764e96a1a2a488db4cbb",
     "0000499224499224e520e400aaaaaaaa", "0000499224499224e520e400aaaaaaaa", "one"},
    {"small-1-comp62", 0x2009d8f0, 62, 262144, 0x22, 35,
     "7e09c89793e0750ca495c383bd28966ac5b9ce5ec515264a68a4ac40bc956424",
     "0fae1c9ef8608acc8a62d809eb96080006a7b8e72cccf86d7d037c595116fe50",
     "00000000aaaaaaaa00000000aaaaaaaa", "00000000aaaaaaaa00000000aaaaaaaa", "two"},
    {"small-2-comp62", 0x25ca1d9d, 62, 262144, 0x22, 35,
     "b5c16747690a5322b189e345e3348a00909b404669e1b36f4dbad390c004c939",
     "295cf6c8ae18e1b99ef5d659aa70f77e6c5a0aaf767e4e52ba8c230ce8ff89e5",
     "b1949294ffffffffb1949294ffffffff", "b1949294ffffffffb1949294ffffffff", "two"},
    {"small-3-comp73", 0x326eb3e5, 73, 262144, 0x22, 44,
     "311b7c3f9813bd18fc55fb0c1e3761a62f8f05a08378c688ba84078dc52400c3",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "800000000000000000000000acaaaaaa", "800000000000000000000000acaaaaaa", "two"},
    {"small-4-comp73", 0x326eb3e5, 73, 262144, 0x22, 44,
     "311b7c3f9813bd18fc55fb0c1e3761a62f8f05a08378c688ba84078dc52400c3",
     "8117c876f6b66a72d8015909f644350f112ac84e7620aa96545228f2ff996b21",
     "800000000000000000000000acaaaaaa", "800000000000000000000000acaaaaaa", "two"},
}};

// In-scope control: the 282-byte target the implementation was recovered from.
// A MATCH here shows the harness/decoder path works, so results on the five
// additional vectors are meaningful rather than a harness artefact.
constexpr OracleVector kControl = {
    "CONTROL-target-comp282", 0x1ea0000, 282, 478, 0x2, 282,
    "f9c3048376d35d24ff14daee72943b54e2df839f800dfc8b589df84d0784211f",
    "1258f566e799b42467de22e334e22497e823c824ef0451e56907777af1970f49",
    "6766782d656e61626c652d6766782d6a", "6d2d7073352d6d6f6e6f2d656e763d0a", "one"};

void ValidateOracle() {
	for (const OracleVector* v: {&kControl}) {
		Check(IsHexDigits(v->payloadSha256, 64), "payload SHA is 64 hex digits");
		Check(IsHexDigits(v->outputSha256, 64), "output SHA is 64 hex digits");
		Check(IsHexDigits(v->first16Hex, 32), "first16 is 32 hex digits");
		Check(IsHexDigits(v->last16Hex, 32), "last16 is 32 hex digits");
	}
	for (const OracleVector& v: kSmallVectors) {
		Check(IsHexDigits(v.payloadSha256, 64), "payload SHA is 64 hex digits");
		Check(IsHexDigits(v.outputSha256, 64), "output SHA is 64 hex digits");
		Check(IsHexDigits(v.first16Hex, 32), "first16 is 32 hex digits");
		Check(IsHexDigits(v.last16Hex, 32), "last16 is 32 hex digits");
	}
}

std::string DefaultPackagePath() {
	const char* path = std::getenv("KYTY_TEST_PKG");
	return path != nullptr ? std::string(path) : std::string();
}

// Result of one vector check. MATCH / PENDING / FAIL are findings, not errors.
enum class Verdict { Match, Pending, Fail };

// Locate the earliest byte where produced output differs from the oracle. Only
// the first/last 16 decoded bytes are published, so an interior-only mismatch
// is reported as not localisable by those slices.
std::string Divergence(const std::vector<uint8_t>& out,
                       const OracleVector& oracle) {
	const std::vector<uint8_t> first = ParseHex(oracle.first16Hex);
	const std::vector<uint8_t> last = ParseHex(oracle.last16Hex);
	const size_t n = out.size();
	for (size_t i = 0; i < first.size() && i < n; ++i) {
		if (out[i] != first[i]) {
			char buffer[64];
			std::snprintf(buffer, sizeof(buffer), "first16[%zu] (byte offset %zu): got 0x%02x, expected 0x%02x",
			              i, i, out[i], first[i]);
			return buffer;
		}
	}
	if (n >= last.size()) {
		for (size_t i = 0; i < last.size(); ++i) {
			const size_t at = n - last.size() + i;
			if (out[at] != last[i]) {
				char buffer[80];
				std::snprintf(buffer, sizeof(buffer),
				              "last16[%zu] (byte offset %zu): got 0x%02x, expected 0x%02x",
				              i, at, out[at], last[i]);
				return buffer;
			}
		}
	}
	return "not in published first16/last16 slices (interior only; full expected bytes not published)";
}

Verdict CheckVector(Common::Pkg::Ps5OuterFile& imageFile,
                    const OracleVector& oracle) {
	std::printf("VECTOR %s onDisk=0x%" PRIx64 " comp=%" PRIu32 " uncomp=%" PRIu32
	            " flags=0x%" PRIx32 " evenComp=%" PRIu32 " chunks=%s\n",
	            oracle.label, static_cast<uint64_t>(oracle.onDisk), oracle.comp,
	            oracle.uncomp, oracle.flags, oracle.evenComp, oracle.chunks);

	// Extract the stored payload through the existing read-only outer-PFS reader.
	std::vector<uint8_t> payload(oracle.comp);
	imageFile.ReadExactAt(payload.data(), payload.size(), oracle.onDisk);
	const std::string payloadSha = Hex(Sha256(payload));
	if (!SameHex(payloadSha, oracle.payloadSha256)) {
		std::fprintf(stderr,
		             "KrakenK3VectorsCheck: HARNESS ERROR: %s payload SHA-256 %s != oracle %s "
		             "(wrong extraction)\n",
		             oracle.label, payloadSha.c_str(), oracle.payloadSha256);
		std::abort();
	}
	std::printf("  payload_sha256=%s (verified against oracle)\n", payloadSha.c_str());

	// The fullBlockDecode entry point is raw-payload-only: it takes the stored
	// bytes + uncompressed size, and needs no caller-supplied offsets or
	// expected bytes. No workaround or hardcoding is applied here.
	Common::Pkg::Kraken::FullBlockDecodeResult result;
	std::vector<uint8_t> out;
	const bool ok = Common::Pkg::Kraken::DecodeFullSingleChunk(payload, oracle.uncomp, out, result);

	const char* status = result.status == Common::Pkg::Kraken::FullBlockDecodeResult::Status::Ok
	                         ? "Ok"
	                         : (result.status == Common::Pkg::Kraken::FullBlockDecodeResult::Status::Corrupt
	                                ? "Corrupt" : "Unsupported");
	if (!ok) {
		std::printf("  PENDING: no output (status=%s stage=%s bitPos=%zu detail=%s)\n",
		            status, result.stage.c_str(), result.bitPos, result.detail.c_str());
		if (result.stage == "framing" && oracle.uncomp > 0x20000u) {
			std::printf("  note: block is two-chunk (uncomp=%" PRIu32 " > 0x20000); this entry "
			            "point implements only the single-chunk path\n", oracle.uncomp);
		}
		return Verdict::Pending;
	}

	const std::string outSha = Hex(Sha256(out));
	// Render the produced boundary slices as hex for the report.
	auto sliceHex = [&](size_t begin, size_t count) {
		static constexpr char kDigits[] = "0123456789abcdef";
		std::string text;
		for (size_t i = 0; i < count && begin + i < out.size(); ++i) {
			const uint8_t byte = out[begin + i];
			text.push_back(kDigits[byte >> 4]);
			text.push_back(kDigits[byte & 0x0Fu]);
		}
		return text;
	};
	const std::string gotFirst16 = sliceHex(0, 16);
	const std::string gotLast16 =
	    out.size() >= 16 ? sliceHex(out.size() - 16, 16) : std::string();
	std::printf("  output: size=%zu sha256=%s first16=%s last16=%s\n", out.size(),
	            outSha.c_str(), gotFirst16.c_str(), gotLast16.c_str());

	if (SameHex(outSha, oracle.outputSha256) &&
	    SameHex(gotFirst16, oracle.first16Hex) && SameHex(gotLast16, oracle.last16Hex)) {
		std::printf("  MATCH: output SHA-256 and boundary slices agree with oracle\n");
		return Verdict::Match;
	}

	std::printf("  FAIL: output SHA-256 %s != oracle %s\n", outSha.c_str(), oracle.outputSha256);
	std::printf("  first divergence: %s\n", Divergence(out, oracle).c_str());
	return Verdict::Fail;
}

int Run(int argc, char** argv) {
	using Common::Pkg::PackageSource;
	using Common::Pkg::Ps5Package;

	SelfTestSha256();
	ValidateOracle();
	std::printf("KrakenK3VectorsCheck: SHA-256 self-test (abc) passed; oracle table valid\n");

	const std::string path = argc > 1 ? std::string(argv[1]) : DefaultPackagePath();
	Check(!path.empty(), "a package path is required (or set HOME)");
	std::printf("KrakenK3VectorsCheck: package=%s\n", path.c_str());

	// Read-only package/outer-PFS access only; no NAPS/inner-image rewriting.
	std::string openError;
	std::shared_ptr<PackageSource> source = PackageSource::Open(path, &openError);
	Check(source != nullptr, openError.empty() ? "package source opens"
	                                           : openError.c_str());
	auto pkg = Ps5Package::Open(source);
	auto imageInode = pkg->Outer().Find("pfs_image.dat");
	Check(imageInode.has_value(), "outer PFS has pfs_image.dat");
	Common::Pkg::Ps5OuterFile imageFile = pkg->Outer().OpenFile(*imageInode);
	std::printf("KrakenK3VectorsCheck: contentId=%s imageFile=%s\n",
	            pkg->ContentId().c_str(), "pfs_image.dat");

	std::printf("---- in-scope control -----------------------------------------------\n");
	const Verdict control = CheckVector(imageFile, kControl);
	std::printf("---- five additional genuine-Kraken vectors -------------------------\n");
	size_t matches = 0, pendings = 0, fails = 0;
	if (control == Verdict::Match) {
		++matches;
	} else if (control == Verdict::Pending) {
		++pendings;
	} else {
		++fails;
	}
	for (const OracleVector& v: kSmallVectors) {
		const Verdict verdict = CheckVector(imageFile, v);
		if (verdict == Verdict::Match) {
			++matches;
		} else if (verdict == Verdict::Pending) {
			++pendings;
		} else {
			++fails;
		}
	}
	std::printf("---- summary ---------------------------------------------------------\n");
	std::printf("KrakenK3VectorsCheck: MATCH=%zu PENDING=%zu FAIL=%zu (of 6, including control)\n",
	            matches, pendings, fails);
	std::printf("KrakenK3VectorsCheck: entry point DecodeFullSingleChunk is raw-payload-only "
	            "(no caller-supplied offsets or expected bytes), so no NOT-GENERAL stop was "
	            "triggered; findings above are decode results only.\n");
	std::printf("KrakenK3VectorsCheck: scope note: this entry point implements one chunk "
	            "(uncomp<=0x20000) and uses a Lit code-length table recovered from the "
	            "282-byte target; PENDING on two-chunk vectors and FAIL on other payloads "
	            "are generalization findings, not harness failures.\n");
	std::printf("KrakenK3VectorsCheck: done (exit 0; PENDING/FAIL are findings)\n");
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
	return Run(argc, argv);
}
