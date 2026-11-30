#include "common/pkg/packageError.h"
#include "common/pkg/pkgArchiveReader.h"
#include "common/pkg/pkgDetect.h"
#include "common/pkg/pkgNodeTree.h"
#include "common/pkg/ps5Cnt.h"
#include "common/pkg/ps5Fih.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "PkgFormatTests: failed: %s\n", text);
		std::abort();
	}
}

std::filesystem::path TempFile(const char* name) {
	auto path = std::filesystem::temp_directory_path() / name;
	std::error_code error;
	std::filesystem::remove(path, error);
	return path;
}

void WriteFile(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	out.write(reinterpret_cast<const char*>(bytes.data()),
	          static_cast<std::streamsize>(bytes.size()));
	out.close();
}

std::vector<uint8_t> MakeFihHeader(bool retail, int64_t pfsOffset, int64_t pfsSize,
                                   int64_t sbOffset, int64_t cntOffset) {
	std::vector<uint8_t> header(Common::Pkg::Ps5Fih::HeaderSize, 0);
	header[0] = 0x7F;
	header[1] = 0x46;
	header[2] = 0x49;
	header[3] = 0x48;
	header[5] = retail ? 0x80 : 0x00;
	auto put64 = [&](int at, int64_t value) {
		uint64_t v = static_cast<uint64_t>(value);
		for (int i = 0; i < 8; ++i) {
			header[static_cast<size_t>(at) + static_cast<size_t>(i)] =
			    static_cast<uint8_t>((v >> (8 * i)) & 0xFF);
		}
	};
	header[6] = 0x01;
	header[7] = 0x00;
	put64(0x10, pfsOffset);
	put64(0x18, pfsSize);
	put64(0x20, sbOffset);
	put64(0x58, cntOffset);
	return header;
}

int Run() {
	using namespace Common::Pkg;
	// Detection: unknown file is not a PS5 package.
	{
		auto path = TempFile("kyty_pkg_detect.bin");
		WriteFile(path, {0x00, 0x01, 0x02, 0x03});
		Check(!IsPs5PkgPath(path), "random file is not a PS5 package");
		Check(ProbePkgKind(path) == PkgKind::Unknown, "random magic unknown");
		std::error_code error;
		std::filesystem::remove(path, error);
	}
	// FIH: truncated header.
	{
		auto path = TempFile("kyty_pkg_fih_trunc.pkg");
		WriteFile(path, {0x7F, 0x46, 0x49});
		bool threw = false;
		try {
			auto source = PackageSource::Open(path, nullptr);
			Ps5Fih::Read(*source);
		} catch (const PkgException&) {
			threw = true;
		}
		Check(threw, "truncated FIH throws");
		std::error_code error;
		std::filesystem::remove(path, error);
	}
	// FIH: retail refused.
	{
		auto path = TempFile("kyty_pkg_fih_retail.pkg");
		auto header = MakeFihHeader(true, 0x100, 0x1000, 0x100, 0x2000);
		// Pad so offsets are in-range for the retail check to trigger first.
		header.resize(0x3000, 0);
		WriteFile(path, header);
		bool retail = false;
		try {
			auto source = PackageSource::Open(path, nullptr);
			Ps5Fih::Read(*source);
		} catch (const PkgException& e) {
			retail = (e.Code() == PkgError::Retail);
		}
		Check(retail, "retail FIH refused with Retail code");
		std::error_code error;
		std::filesystem::remove(path, error);
	}
	// FIH: bad PFS range refused.
	{
		auto path = TempFile("kyty_pkg_fih_range.pkg");
		auto header = MakeFihHeader(false, 200, 100, 100, 200);
		header.resize(256, 0);
		WriteFile(path, header);
		bool threw = false;
		try {
			auto source = PackageSource::Open(path, nullptr);
			Ps5Fih::Read(*source);
		} catch (const PkgException&) {
			threw = true;
		}
		Check(threw, "bad FIH range throws");
		std::error_code error;
		std::filesystem::remove(path, error);
	}
	// ResolveSafe + node tree + stored/sparse reads.
	{
		Check(!ResolveSafe(std::string_view {}, nullptr), "empty component rejected");
		std::string diag;
		Check(!ResolveSafe("..", &diag), "dotdot rejected");
		Check(!ResolveSafe("a/b", &diag), "separator rejected");
		Check(ResolveSafe("eboot.bin", &diag), "plain name accepted");

		PkgFileEntry cntEntry;
		cntEntry.components = {"sce_sys", "param.json"};
		cntEntry.kind = NodeKind::CntFile;
		cntEntry.size = 4;
		cntEntry.bytes = {'{', '}', '\n', '\0'};
		PkgFileEntry gameEntry;
		gameEntry.components = {"eboot.bin"};
		gameEntry.kind = NodeKind::PfsFile;
		gameEntry.size = 6;
		gameEntry.logical = 0;
		std::vector<PkgFileEntry> files = {cntEntry, gameEntry};
		PkgNodeTree tree = PkgNodeTree::Build(files);
		Check(tree.LookUp("eboot.bin") != PkgNodeTree::InvalidNode, "eboot found");
		Check(tree.LookUp("SCE_SYS/PARAM.JSON") != PkgNodeTree::InvalidNode,
		      "case-insensitive sce_sys lookup");
		Check(tree.LookUp("nope.bin") == PkgNodeTree::InvalidNode, "missing invalid");

		// Stored extent reader over a synthetic package file.
		auto path = TempFile("kyty_pkg_stored.pkg");
		std::vector<uint8_t> payload = {'H', 'e', 'l', 'l', 'o', '!'};
		WriteFile(path, payload);
		auto source = PackageSource::Open(path, nullptr);
		PfsExtent extent;
		extent.logical = 0;
		extent.size = payload.size();
		extent.source = 0;
		extent.stored = payload.size();
		extent.needs_decode = false;
		PkgArchiveReader reader(std::move(tree), std::move(source), {extent});
		auto entry = reader.Find("eboot.bin");
		Check(entry.has_value(), "reader finds eboot");
		std::vector<uint8_t> out(6, 0);
		uint64_t got = reader.Read(entry->id, 0, 6, out.data());
		Check(got == 6, "stored read full count");
		Check(out == payload, "stored read bytes match");
		Check(!reader.HasError(), "stored read sets no error");
		// EOF returns 0 without error.
		Check(reader.Read(entry->id, 6, 6, out.data()) == 0, "EOF returns 0");
		Check(!reader.HasError(), "EOF sets no error");
		// Sparse extent reads zeros.
		PkgFileEntry sparseEntry;
		sparseEntry.components = {"sparse.bin"};
		sparseEntry.kind = NodeKind::PfsFile;
		sparseEntry.size = 4;
		sparseEntry.logical = 100;
		PkgNodeTree sparseTree =
		    PkgNodeTree::Build(std::vector<PkgFileEntry> {sparseEntry});
		PfsExtent sparseExtent;
		sparseExtent.logical = 100;
		sparseExtent.size = 4;
		sparseExtent.source = 0;
		sparseExtent.stored = 0;
		auto sparsePath = TempFile("kyty_pkg_sparse.pkg");
		WriteFile(sparsePath, {0x00});
		auto sparseSource = PackageSource::Open(sparsePath, nullptr);
		PkgArchiveReader sparseReader(std::move(sparseTree), std::move(sparseSource),
		                              {sparseExtent});
		auto sparseId = sparseReader.Find("sparse.bin");
		Check(sparseId.has_value(), "sparse found");
		std::vector<uint8_t> sout(4, 0xFF);
		Check(sparseReader.Read(sparseId->id, 0, 4, sout.data()) == 4, "sparse count");
		Check((sout == std::vector<uint8_t> {0, 0, 0, 0}), "sparse zeros");
		Check(!sparseReader.HasError(), "sparse sets no error");
		// Kraken extent sets error, returns 0.
		PfsExtent krakenExtent;
		krakenExtent.logical = 100;
		krakenExtent.size = 4;
		krakenExtent.source = 0;
		krakenExtent.stored = 2;
		krakenExtent.needs_decode = true;
		PkgArchiveReader krakenReader(PkgNodeTree::Build(std::vector<PkgFileEntry> {sparseEntry}),
		                              PackageSource::Open(sparsePath, nullptr),
		                              {krakenExtent});
		auto kid = krakenReader.Find("sparse.bin");
		Check(kid.has_value(), "kraken node found");
		std::vector<uint8_t> kout(4, 0xFF);
		Check(krakenReader.Read(kid->id, 0, 4, kout.data()) == 0, "kraken returns 0");
		Check(krakenReader.HasError(), "kraken sets error");
		std::error_code error;
		std::filesystem::remove(path, error);
		std::filesystem::remove(sparsePath, error);
	}
	std::printf("PkgFormatTests: all cases passed\n");
	return 0;
}

} // namespace

int main() {
	return Run();
}
