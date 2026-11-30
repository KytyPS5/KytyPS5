#include "common/pkg/overlayArchiveReader.h"
#include "common/pkg/overlayIdentity.h"
#include "common/pkg/pkgArchiveReader.h"
#include "common/pkg/pkgNodeTree.h"

#include "common/stringUtils.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

// Link-only test doubles, copied from PkgOverlaySyntheticTests.cpp. The mount
// path under test calls neither OpenArchive nor the host-file stat helpers:
// readers are adopted with FromReaders, and the overlay is resolved through
// the process-local registry using the fingerprint carried by its virtual path.
// Production code is unchanged.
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
		std::fprintf(stderr, "PkgSyntheticBootTests: failed: %s\n", text);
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

Common::Pkg::PkgFileEntry Pfs(const char* name, uint64_t logical, uint64_t size) {
	Common::Pkg::PkgFileEntry e;
	e.components = {name};
	e.kind = Common::Pkg::NodeKind::PfsFile;
	e.size = size;
	e.logical = logical;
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

	// Two stored-only layers backed by real temp files. No Kraken, no archive
	// index: PkgArchiveReader reads the bytes straight out of the extents.
	// base: eboot.bin="base-eboot", a.txt="base-a", shared.txt="base-shared".
	auto basePath = TempFile("kyty_boot_base.bin", "base-ebootbase-abase-shared");
	std::shared_ptr<PackageSource> baseSource(PackageSource::Open(basePath, nullptr));
	auto baseReader = MakeReader({Stored(0, 0, 10), Stored(10, 10, 6), Stored(16, 16, 11)},
	                             {Pfs("eboot.bin", 0, 10), Pfs("a.txt", 10, 6),
	                              Pfs("shared.txt", 16, 11)},
	                             baseSource);
	// update: eboot.bin="upd-eboot!", extra.txt="extra", shared.txt="update-shr!".
	auto updatePath = TempFile("kyty_boot_update.bin", "upd-eboot!extraupdate-shr!");
	std::shared_ptr<PackageSource> updateSource(PackageSource::Open(updatePath, nullptr));
	auto updateReader = MakeReader({Stored(0, 0, 10), Stored(10, 10, 5), Stored(15, 15, 11)},
	                               {Pfs("eboot.bin", 0, 10), Pfs("extra.txt", 10, 5),
	                                Pfs("shared.txt", 15, 11)},
	                               updateSource);

	// Exactly the emulator.cpp mount path: identity from real paths, readers
	// adopted update-first, registered under the identity fingerprint.
	auto identity = OverlayIdentity::Make(basePath, updatePath);
	auto overlay = OverlayArchiveReader::FromReaders(identity, {updateReader, baseReader});
	Check(!!overlay, "overlay constructed from real paths");
	const auto fingerprint = overlay->Identity().Fingerprint();
	OverlayIdentity::RegisterOverlay(fingerprint, overlay);

	// Virtual mount path: "overlay::<16 hex>!" and full fingerprint round-trip.
	const auto mountPath = overlay->Identity().ToOverlayPath();
	const auto mountText = Common::PathToGenericString(mountPath);
	Check(mountText.starts_with("overlay::"), "overlay path prefix");
	const auto bang = mountText.find('!');
	Check(bang != std::string::npos && bang == mountText.size() - 1, "overlay path trailing bang");
	const auto hex = mountText.substr(std::string("overlay::").size(),
	                                  bang - std::string("overlay::").size());
	Check(hex.size() == 16 && hex == overlay->Identity().ArchiveId(), "overlay hex is ArchiveId");
	Check(OverlayIdentity::IsOverlayPath(mountPath), "mount path recognized");
	Check(!OverlayIdentity::IsOverlayPath(basePath), "host path not an overlay");
	Check(!OverlayIdentity::IsOverlayPath(std::filesystem::path("overlay::nonsense")),
	      "overlay path without marker rejected");
	Check(OverlayIdentity::OverlayFingerprint(mountPath) == fingerprint,
	      "fingerprint round-trips through path");
	// A member path below the virtual root still routes to the same overlay.
	const auto memberPath = mountPath / "eboot.bin";
	Check(OverlayIdentity::IsOverlayPath(memberPath), "overlay member path recognized");
	Check(OverlayIdentity::OverlayFingerprint(memberPath) == fingerprint,
	      "member path keeps fingerprint");

	// Resolve the way archive.cpp::OpenArchive does, then use plain
	// Find/List/Read on the recovered reader (no OpenArchive stub involved).
	auto mounted = OverlayIdentity::LookupOverlay(OverlayIdentity::OverlayFingerprint(memberPath));
	Check(mounted == overlay, "registered overlay resolved by virtual path");
	Check(ReadAll(*mounted, "shared.txt") == "update-shr!", "update wins on conflict");
	Check(ReadAll(*mounted, "eboot.bin") == "upd-eboot!", "update boot file wins");
	Check(ReadAll(*mounted, "a.txt") == "base-a", "base-only file visible");
	Check(ReadAll(*mounted, "extra.txt") == "extra", "update-only file visible");
	Check(!mounted->Find("missing.bin").has_value(), "missing file invalid");

	// Deduplicated union listing across both layers.
	{
		auto entries = mounted->List("");
		size_t files = 0;
		bool eboot = false, a = false, shared = false, extra = false;
		for (const auto& entry: entries) {
			if (entry.is_file) {
				++files;
				eboot |= entry.name == "eboot.bin";
				a |= entry.name == "a.txt";
				shared |= entry.name == "shared.txt";
				extra |= entry.name == "extra.txt";
			}
		}
		Check(files == 4 && eboot && a && shared && extra, "merged list deduped");
	}

	// A Kraken-marked update errors on Read and never falls back to base bytes.
	{
		PfsExtent kraken;
		kraken.logical = 0;
		kraken.size = 11;
		kraken.source = 0;
		kraken.stored = 5;
		kraken.needs_decode = true;
		std::shared_ptr<PackageSource> krakenSource(PackageSource::Open(updatePath, nullptr));
		auto krakenReader =
		    MakeReader({kraken}, {Pfs("shared.txt", 0, 11)}, std::move(krakenSource));
		auto badOverlay = OverlayArchiveReader::FromReaders(
		    OverlayIdentity::Make(basePath, updatePath), {std::move(krakenReader), baseReader});
		auto entry = badOverlay->Find("shared.txt");
		Check(entry.has_value(), "kraken-marked update node found");
		std::vector<uint8_t> out(11, 0xFF);
		uint64_t got = badOverlay->Read(entry->id, 0, 11, out.data());
		Check(got == 0 && badOverlay->HasError(), "kraken update errors without fallback");
		for (uint8_t byte: out) {
			Check(byte == 0xFF, "no base bytes leaked through kraken update");
		}
	}

	// Release the registry entry created by this test.
	OverlayIdentity::RegisterOverlay(fingerprint, {});

	std::error_code error;
	std::filesystem::remove(basePath, error);
	std::filesystem::remove(updatePath, error);
	std::printf("PkgSyntheticBootTests: all cases passed\n");
	return 0;
}

} // namespace

int main() {
	return Run();
}
