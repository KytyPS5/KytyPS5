#ifndef KYTY_COMMON_PKG_PS5_PACKAGE_H_
#define KYTY_COMMON_PKG_PS5_PACKAGE_H_

// Orchestrates one opened PS5 package: FIH + CNT + outer PFS + inner image.
// Adapted from SharpEmu Ps5Package::Open/LoadTree (GPL-2.0-only).
// Attribution preserved; C++ is original to KytyPS5.

#include "common/pkg/ps5Cnt.h"
#include "common/pkg/ps5Fih.h"
#include "common/pkg/ps5InnerImage.h"
#include "common/pkg/ps5Naps.h"
#include "common/pkg/ps5OuterPfs.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace Common::Pkg {

class PackageSource;

struct Ps5TreeFile {
	std::vector<std::string> components;
	int64_t logical = 0;
	int64_t size = 0;
};

class Ps5Package {
public:
	static std::unique_ptr<Ps5Package> Open(std::shared_ptr<PackageSource> source);

	[[nodiscard]] const std::string& ContentId() const noexcept { return m_cnt.contentId; }
	[[nodiscard]] const Ps5Cnt& Cnt() const noexcept { return m_cnt; }
	[[nodiscard]] const Ps5Fih& Fih() const noexcept { return m_fih; }
	[[nodiscard]] Ps5OuterPfs& Outer() noexcept { return *m_outer; }
	[[nodiscard]] const Ps5OuterPfs& Outer() const noexcept { return *m_outer; }
	[[nodiscard]] PackageSource& Source() noexcept { return *m_source; }
	[[nodiscard]] const PackageSource& Source() const noexcept { return *m_source; }

	// Opens the inner image and lists files under uroot. May throw
	// PkgError::UnsupportedCompression when the metadata tail needs Kraken
	// (documented blocker: compressed metadata cannot be listed yet).
	struct Tree {
		Ps5InnerImage* image = nullptr;
		std::vector<Ps5InnerFile> files;
		int64_t filesSize = 0;
	};
	Tree LoadTree();

	// Base-game gate for direct mount (SharpEmu IsGameApplication semantics:
	// PS5 CNT carries no reliable patch/DLC marker, so any successfully opened
	// PS5 package counts as a mountable base candidate here; update
	// compatibility is validated separately by the overlay using contentId +
	// titleId when available).
	[[nodiscard]] bool IsMountableBase() const noexcept { return true; }

	// param.json titleId when present, else the title id embedded in the
	// content id (UP9000-PPSA01234_00-... -> PPSA01234). Empty when neither
	// yields a plausible id. Never throws.
	[[nodiscard]] std::string GetTitleId() const noexcept;

	// v1 update gate for complete-file replacement packages. Rejects mismatched
	// titles and anything that is not a supported fake/debug package pair.
	// Never throws; returns false with `error` set on mismatch. Does not
	// require Kraken and does not touch inner bytes.
	static bool IsCompatibleUpdate(const Ps5Package& base, const Ps5Package& update,
	                               std::string* error = nullptr);
	static bool TitleIdsMatch(const std::string& baseTitle, const std::string& updateTitle) noexcept;

	// Non-throwing metadata read for callers built without exceptions (the
	// emulator entry point): returns false when the package cannot be opened.
	static bool TryReadTitleId(const std::filesystem::path& path,
	                           std::string& titleId) noexcept;

private:
	Ps5Package(std::shared_ptr<PackageSource> source, Ps5Fih fih, Ps5Cnt cnt,
	           std::unique_ptr<Ps5OuterPfs> outer);

	std::shared_ptr<PackageSource> m_source;
	Ps5Fih m_fih;
	Ps5Cnt m_cnt;
	std::unique_ptr<Ps5OuterPfs> m_outer;
	std::unique_ptr<Ps5InnerImage> m_inner;
	std::vector<Ps5InnerFile> m_files;
	int64_t m_filesSize = 0;
	bool m_treeLoaded = false;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PS5_PACKAGE_H_ */
