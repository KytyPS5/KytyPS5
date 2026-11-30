#include "common/pkg/packageSource.h"
#include "common/pkg/ps5Cnt.h"
#include "common/pkg/ps5Fih.h"
#include "common/pkg/ps5OuterPfs.h"
#include "common/pkg/ps5Package.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace {

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "PkgOverlayTests: failed: %s\n", text);
		std::abort();
	}
}

std::unique_ptr<Common::Pkg::Ps5Package> OpenPkg(const std::string& path) {
	auto source = Common::Pkg::PackageSource::Open(
	    std::filesystem::path(path), nullptr);
	return Common::Pkg::Ps5Package::Open(std::move(source));
}

int Run(int argc, char** argv) {
	if (argc < 3) {
		std::printf("usage: pkg_overlay_tests <base.pkg> <other.pkg>\n");
		return 2;
	}
	auto base = OpenPkg(argv[1]);
	auto other = OpenPkg(argv[2]);
	std::string baseTitle = base->GetTitleId();
	std::string otherTitle = other->GetTitleId();
	std::printf("base contentId=%s titleId=%s\n", base->ContentId().c_str(), baseTitle.c_str());
	std::printf("other contentId=%s titleId=%s\n", other->ContentId().c_str(), otherTitle.c_str());
	Check(!baseTitle.empty(), "base title non-empty");
	Check(!otherTitle.empty(), "other title non-empty");
	// The two bundled ROMs are different games: compatibility must fail.
	std::string error;
	bool compatible = Common::Pkg::Ps5Package::IsCompatibleUpdate(*base, *other, &error);
	Check(!compatible, "different games rejected");
	Check(!error.empty(), "mismatch diagnostic present");
	std::printf("mismatch diagnostic: %s\n", error.c_str());
	// Self-compatibility (same package as its own update) must pass title check.
	// This validates the matching path without claiming delta support.
	Check(Common::Pkg::Ps5Package::TitleIdsMatch(baseTitle, baseTitle), "self title matches");
	Check(!Common::Pkg::Ps5Package::TitleIdsMatch(baseTitle, "PPSA00000"), "different title rejected");
	Check(!Common::Pkg::Ps5Package::TitleIdsMatch("", baseTitle), "empty title rejected");
	std::printf("PkgOverlayTests: all cases passed\n");
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	return Run(argc, argv);
}
