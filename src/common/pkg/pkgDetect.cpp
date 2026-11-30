#include "common/common.h"
#include "common/pkg/pkgDetect.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>

namespace Common::Pkg {

bool HasPkgExtension(const std::filesystem::path& path) {
	std::string ext = path.extension().string();
	std::transform(ext.begin(), ext.end(), ext.begin(),
	               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return ext == ".pkg";
}

PkgKind ProbePkgKind(const std::filesystem::path& path) {
	std::array<unsigned char, 4> magic {};
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	FILE* f = nullptr;
	_wfopen_s(&f, path.c_str(), L"rb");
#else
	FILE* f = std::fopen(path.c_str(), "rb");
#endif
	if (f == nullptr) {
		return PkgKind::Unknown;
	}
	size_t got = std::fread(magic.data(), 1, magic.size(), f);
	std::fclose(f);
	if (got != magic.size()) {
		return PkgKind::Unknown;
	}
	if (magic[0] == 0x7F && magic[1] == 0x43 && magic[2] == 0x4E && magic[3] == 0x54) {
		return PkgKind::Ps4;
	}
	if (magic[0] == 0x7F && magic[1] == 0x46 && magic[2] == 0x49 && magic[3] == 0x48) {
		return PkgKind::Ps5;
	}
	return PkgKind::Unknown;
}

bool IsPs5PkgPath(const std::filesystem::path& path) {
	if (!HasPkgExtension(path)) {
		return false;
	}
	std::error_code error;
	if (!std::filesystem::is_regular_file(path, error) || error) {
		return false;
	}
	return ProbePkgKind(path) == PkgKind::Ps5;
}

} // namespace Common::Pkg
