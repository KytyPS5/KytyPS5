#include "common/pkg/overlayArchiveReader.h"
#include "common/pkg/overlayIdentity.h"
#include "common/pkg/pkgArchiveReader.h"
#include "common/pkg/pkgNodeTree.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// Test doubles so the synthetic test links without the full common/archive
// and file backends (which need zarchive and host FS). Production code paths
// are unchanged; these satisfy the linker for helpers the test never
// exercises through OpenArchive.
namespace Common {
std::optional<File::Info> File::GetInfo(const std::filesystem::path&) {
	return std::nullopt;
}
std::optional<File::Times> File::GetTimes(const std::filesystem::path&) {
	return std::nullopt;
}
std::filesystem::path MakeArchivePath(const std::filesystem::path& archive,
                                      const std::filesystem::path& member) {
	auto root = archive;
	root += "!";
	return member.empty() ? root : root / member.relative_path();
}
std::shared_ptr<ArchiveReader> OpenArchive(const std::filesystem::path&) {
	return nullptr;
}
} // namespace Common

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "PkgOverlaySyntheticTests: failed: %s\n", text);
		std::abort();
	}
}

std::filesystem::path TempFile(const char* name, const std::string& bytes) {
	auto path = std::filesystem::temp_directory_path() / name;
	{
		std::ofstream out(path, std::ios::binary | std::ios::trunc);
		out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
	}
	return path;
}

Common::Pkg::PfsExtent Stored(uint64_t logical, uint64_t source, uint64_t size) {
	Common::Pkg::PfsExtent e;
	e.logical = logical;
	e.size = size;
	e.source = source;
	e.stored = size;
	e.needs_decode = false;
	return e;
}

std::shared_ptr<Common::ArchiveReader> MakeReader(
    const std::vector<Common::Pkg::PfsExtent>& extents,
    const std::vector<Common::Pkg::PkgFileEntry>& files,
    std::shared_ptr<Common::Pkg::PackageSource> source) {
	auto tree = Common::Pkg::PkgNodeTree::Build(files);
	return std::make_shared<Common::Pkg::PkgArchiveReader>(std::move(tree), std::move(source),
	                                                       extents);
}

Common::Pkg::PkgFileEntry Pfs(const char* name, uint64_t logical, uint64_t size) {
	Common::Pkg::PkgFileEntry e;
	e.components = {name};
	e.kind = Common::Pkg::NodeKind::PfsFile;
	e.size = size;
	e.logical = logical;
	return e;
}

std::string ReadAll(Common::ArchiveReader& reader, const std::string& member) {
	auto entry = reader.Find(member);
	Check(entry.has_value(), ("find " + member).c_str());
	std::vector<uint8_t> out(entry->size, 0);
	uint64_t got = reader.Read(entry->id, 0, static_cast<uint32_t>(entry->size), out.data());
	Check(got == entry->size, ("read " + member).c_str());
	return std::string(out.begin(), out.end());
}

int Run() {
	using namespace Common::Pkg;
	// Base layer: a.txt="base-a", shared.txt="base-shared".
	auto basePath = TempFile("kyty_ov_base.bin", "base-a|base-shared");
	auto baseSource = PackageSource::Open(basePath, nullptr);
	std::shared_ptr<PackageSource> baseShared(std::move(baseSource));
	auto baseReader = MakeReader({Stored(0, 0, 6), Stored(6, 6, 11)},
	                             {Pfs("a.txt", 0, 6), Pfs("shared.txt", 6, 11)}, baseShared);
	// Update layer: shared.txt="update-shr!", extra.txt="extra".
	auto updPath = TempFile("kyty_ov_upd.bin", "update-shr!extra");
	auto updSource = PackageSource::Open(updPath, nullptr);
	std::shared_ptr<PackageSource> updShared(std::move(updSource));
	auto updReader = MakeReader({Stored(0, 0, 11), Stored(11, 11, 5)},
	                            {Pfs("shared.txt", 0, 11), Pfs("extra.txt", 11, 5)}, updShared);

	OverlayIdentity identity = OverlayIdentity::Make("build/kyty_ov_base", "build/kyty_ov_upd");
	auto overlay = OverlayArchiveReader::FromReaders(
	    std::move(identity), {updReader, baseReader});
	Check(!!overlay, "overlay opens");

	// Precedence: update wins on conflict, base-only and update-only visible.
	Check(ReadAll(*overlay, "shared.txt") == "update-shr!", "update wins");
	Check(ReadAll(*overlay, "a.txt") == "base-a", "base-only visible");
	Check(ReadAll(*overlay, "extra.txt") == "extra", "update-only visible");
	Check(!overlay->Find("missing.bin").has_value(), "missing invalid");

	// Merged listing without duplicates.
	{
		auto entries = overlay->List("");
		size_t files = 0;
		bool a = false, shared = false, extra = false;
		for (const auto& entry : entries) {
			if (entry.is_file) {
				++files;
				a |= entry.name == "a.txt";
				shared |= entry.name == "shared.txt";
				extra |= entry.name == "extra.txt";
			}
		}
		Check(files == 3 && a && shared && extra, "merged list deduped");
	}

	// No base fallback: a Kraken-marked update file errors instead of exposing base bytes.
	{
		PfsExtent kraken;
		kraken.logical = 0;
		kraken.size = 11;
		kraken.source = 0;
		kraken.stored = 5;
		kraken.needs_decode = true;
		auto krakenReader = MakeReader(
		    {kraken}, {Pfs("shared.txt", 0, 11)}, PackageSource::Open(updPath, nullptr));
		auto badOverlay = OverlayArchiveReader::FromReaders(OverlayIdentity::Make("/b", "/u"),
		                                                    {std::move(krakenReader), baseReader});
		auto entry = badOverlay->Find("shared.txt");
		Check(entry.has_value(), "kraken node found");
		std::vector<uint8_t> out(11, 0xFF);
		uint64_t got = badOverlay->Read(entry->id, 0, 11, out.data());
		Check(got == 0 && badOverlay->HasError(), "kraken update errors, no base fallback");
	}

	// Block keys are namespaced per layer (update index 0 vs base index 0 differ).
	{
		auto ue = overlay->Find("shared.txt");
		auto be = overlay->Find("a.txt");
		Check(ue.has_value() && be.has_value(), "entries for key test");
		Check(!(overlay->BlockKey(ue->id) == overlay->BlockKey(be->id)), "block keys differ");
	}

	std::error_code error;
	std::filesystem::remove(basePath, error);
	std::filesystem::remove(updPath, error);
	std::printf("PkgOverlaySyntheticTests: all cases passed\n");
	return 0;
}

} // namespace

int main() {
	return Run();
}
