#include "common/pkg/ps5Package.h"

#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"

namespace Common::Pkg {

namespace {

constexpr int64_t MaxLayoutSize = 256LL << 20;
constexpr const char* ImageFileName = "pfs_image.dat";
constexpr const char* LayoutFileName = "naps_pkg_layout.dat";

} // namespace

Ps5Package::Ps5Package(std::shared_ptr<PackageSource> source, Ps5Fih fih, Ps5Cnt cnt,
                       std::unique_ptr<Ps5OuterPfs> outer)
    : m_source(std::move(source)),
      m_fih(fih),
      m_cnt(std::move(cnt)),
      m_outer(std::move(outer)) {}

std::unique_ptr<Ps5Package> Ps5Package::Open(std::shared_ptr<PackageSource> source) {
	Ps5Fih fih = Ps5Fih::Read(*source);
	Ps5Cnt cnt = Ps5Cnt::Read(*source, fih.cntOffset);
	auto outer = Ps5OuterPfs::Open(source, fih.pfsOffset, fih.pfsSize, fih.superblockOffset);
	return std::unique_ptr<Ps5Package>(new Ps5Package(std::move(source), fih, std::move(cnt),
	                                                  std::move(outer)));
}

Ps5Package::Tree Ps5Package::LoadTree() {
	if (m_treeLoaded && m_inner) {
		return Tree {m_inner.get(), m_files, m_filesSize};
	}
	auto imageInode = m_outer->Find(ImageFileName);
	if (!imageInode) {
		PkgFail(PkgError::Corrupt, "The PS5 package's outer PFS has no pfs_image.dat.");
	}
	auto layoutInode = m_outer->Find(LayoutFileName);
	if (!layoutInode) {
		PkgFail(PkgError::Corrupt,
		         "The PS5 package's outer PFS has no naps_pkg_layout.dat; images without a "
		         "NAPS layout are not supported.");
	}
	Ps5OuterFile layoutFile = m_outer->OpenFile(*layoutInode);
	if (layoutFile.Size() > MaxLayoutSize) {
		PkgFail(PkgError::Corrupt, "naps_pkg_layout.dat is far larger than any layout.");
	}
	Ps5OuterFile imageFile = m_outer->OpenFile(*imageInode);
	std::vector<uint8_t> layout = layoutFile.ReadAll();
	// Ps5InnerImage::Open takes (image, blob); image is a value type holding a
	// shared_ptr<PackageSource>, so copying is cheap and safe.
	m_inner = Ps5InnerImage::Open(imageFile, layout);
	m_files = m_inner->ListFiles();
	m_filesSize = 0;
	for (const auto& file: m_files) {
		m_filesSize += file.size;
	}
	m_treeLoaded = true;
	return Tree {m_inner.get(), m_files, m_filesSize};
}

namespace {

std::string ExtractJsonString(const std::vector<uint8_t>& json, const char* key) {
	// Minimal, dependency-free scan for "key" : "value". param.json is small
	// (tens of KB); a full JSON parser is unnecessary for one field and avoids
	// new dependencies in the pkg reader.
	std::string text(json.begin(), json.end());
	std::string quoted = std::string("\"") + key + "\"";
	size_t pos = text.find(quoted);
	if (pos == std::string::npos) {
		return {};
	}
	pos = text.find(':', pos + quoted.size());
	if (pos == std::string::npos) {
		return {};
	}
	++pos;
	while (pos < text.size() &&
	       (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
		++pos;
	}
	if (pos >= text.size() || text[pos] != '"') {
		return {};
	}
	++pos;
	std::string value;
	while (pos < text.size() && text[pos] != '"') {
		if (text[pos] == '\\' && pos + 1 < text.size()) {
			++pos;
			value.push_back(text[pos++]);
		} else {
			value.push_back(text[pos++]);
		}
		if (value.size() > 64) {
			return {};
		}
	}
	return value;
}

bool LooksLikeTitleId(const std::string& id) {
	// PPSA01234 / CUSA01234 / etc: 4 letters + 5 digits (9 chars).
	if (id.size() != 9) {
		return false;
	}
	for (int i = 0; i < 4; ++i) {
		char c = id[static_cast<size_t>(i)];
		if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) {
			return false;
		}
	}
	for (int i = 4; i < 9; ++i) {
		char c = id[static_cast<size_t>(i)];
		if (!(c >= '0' && c <= '9')) {
			return false;
		}
	}
	return true;
}

} // namespace

std::string Ps5Package::GetTitleId() const noexcept {
	for (const auto& file: m_cnt.files) {
		if (file.name == "param.json") {
			std::string title = ExtractJsonString(file.bytes, "titleId");
			if (LooksLikeTitleId(title)) {
				return title;
			}
			break;
		}
	}
	// Fallback: UP9000-PPSA01234_00-... -> PPSA01234 (offset 7, length 9).
	const std::string& content = m_cnt.contentId;
	if (content.size() >= 16 && content[6] == '-' && content[16] == '_') {
		std::string fallback = content.substr(7, 9);
		if (LooksLikeTitleId(fallback)) {
			return fallback;
		}
	}
	return {};
}

bool Ps5Package::TitleIdsMatch(const std::string& baseTitle,
                               const std::string& updateTitle) noexcept {
	if (baseTitle.empty() || updateTitle.empty()) {
		return false;
	}
	if (baseTitle.size() != updateTitle.size()) {
		return false;
	}
	for (size_t i = 0; i < baseTitle.size(); ++i) {
		char a = baseTitle[i];
		char b = updateTitle[i];
		if (a >= 'a' && a <= 'z') {
			a = static_cast<char>(a - 'a' + 'A');
		}
		if (b >= 'a' && b <= 'z') {
			b = static_cast<char>(b - 'a' + 'A');
		}
		if (a != b) {
			return false;
		}
	}
	return true;
}

bool Ps5Package::TryReadTitleId(const std::filesystem::path& path,
                                std::string& titleId) noexcept {
	try {
		auto source = PackageSource::Open(path, nullptr);
		std::shared_ptr<PackageSource> shared(std::move(source));
		auto package = Ps5Package::Open(shared);
		titleId = package->GetTitleId();
		return true;
	} catch (...) {
		titleId.clear();
		return false;
	}
}

bool Ps5Package::IsCompatibleUpdate(const Ps5Package& base, const Ps5Package& update,
                                    std::string* error) {
	const std::string baseTitle = base.GetTitleId();
	const std::string updateTitle = update.GetTitleId();
	if (!TitleIdsMatch(baseTitle, updateTitle)) {
		if (error != nullptr) {
			*error = "Update title '" + updateTitle + "' does not match base title '" +
			         baseTitle + "'.";
		}
		return false;
	}
	// v1 scope: complete-file replacement only. Delta/cross-package formats are
	// rejected by the overlay when encountered; classification here stays on
	// title association so future delta detection can hook in without changing
	// callers.
	return true;
}

} // namespace Common::Pkg
