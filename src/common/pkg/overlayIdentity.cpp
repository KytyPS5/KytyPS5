#include "common/pkg/overlayIdentity.h"

#include "common/stringUtils.h"

#include <array>
#include <cstddef>
#include <mutex>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace Common::Pkg {

namespace {

constexpr uint64_t FNV_OFFSET = 14695981039346656037ull;
constexpr uint64_t FNV_PRIME  = 1099511628211ull;

void HashBytes(uint64_t& hash, const void* data, size_t size) {
	const auto* bytes = static_cast<const unsigned char*>(data);
	for (size_t i = 0; i < size; ++i) {
		hash ^= bytes[i];
		hash *= FNV_PRIME;
	}
}

template <typename T>
void HashValue(uint64_t& hash, T value) {
	// Explicit little-endian so the fingerprint is identical on every host.
	const auto bits = static_cast<uint64_t>(value);
	std::array<unsigned char, sizeof(uint64_t)> bytes {};
	for (size_t i = 0; i < bytes.size(); ++i) {
		bytes[i] = static_cast<unsigned char>((bits >> (i * 8u)) & 0xffu);
	}
	HashBytes(hash, bytes.data(), sizeof(uint64_t));
}

std::filesystem::path Absolute(const std::filesystem::path& path) {
	std::error_code error;
	auto            result = std::filesystem::absolute(path, error);
	return error ? path : result;
}

OverlayLayerIdentity ProbeLayer(const std::filesystem::path& path) {
	OverlayLayerIdentity layer;
	layer.path = Absolute(path);
	if (const auto info = File::GetInfo(layer.path)) {
		layer.length = info->size;
	}
	if (const auto times = File::GetTimes(layer.path)) {
		layer.mtime_ns = times->write_ns;
	}
	layer.fingerprint = OverlayIdentity::HashLayer(layer.path, layer.length, layer.mtime_ns);
	return layer;
}

} // namespace

uint64_t OverlayIdentity::HashLayer(const std::filesystem::path& path, uint64_t length,
                                    int64_t mtime_ns) {
	uint64_t hash = FNV_OFFSET;
	constexpr std::string_view tag = "kyty-overlay-layer";
	HashBytes(hash, tag.data(), tag.size());
	const auto generic = PathToGenericString(path);
	HashBytes(hash, generic.data(), generic.size());
	HashValue(hash, length);
	HashValue(hash, mtime_ns);
	return hash;
}

OverlayIdentity OverlayIdentity::Make(const std::filesystem::path& base,
                                      const std::filesystem::path& update) {
	OverlayIdentity identity;
	identity.m_base = ProbeLayer(base);
	if (!update.empty()) {
		identity.m_update = ProbeLayer(update);
	}

	uint64_t hash = FNV_OFFSET;
	constexpr std::string_view tag = "kyty-overlay-identity";
	HashBytes(hash, tag.data(), tag.size());
	HashValue(hash, identity.m_base.fingerprint);
	HashValue(hash, identity.m_update ? identity.m_update->fingerprint : 0);
	identity.m_fingerprint = hash;
	return identity;
}

std::string OverlayIdentity::ArchiveId() const {
	constexpr char digits[] = "0123456789abcdef";
	std::string result(16, '0');
	for (size_t i = 0; i < result.size(); ++i) {
		const auto shift = static_cast<unsigned>((result.size() - 1u - i) * 4u);
		result[i] = digits[(m_fingerprint >> shift) & 0xfull];
	}
	return result;
}

std::vector<std::filesystem::path> OverlayIdentity::LayerPaths() const {
	std::vector<std::filesystem::path> paths;
	paths.reserve(LayerCount());
	if (m_update) {
		paths.push_back(m_update->path);
	}
	paths.push_back(m_base.path);
	return paths;
}

std::optional<OverlayLayerIdentity> OverlayIdentity::Layer(size_t index) const {
	if (index >= LayerCount()) {
		return {};
	}
	return m_update && index == 0 ? m_update : m_base;
}

std::filesystem::path OverlayIdentity::MakeMemberPath(size_t           layer_index,
                                                      std::string_view member) const {
	const auto layer = Layer(layer_index);
	if (!layer) {
		return {};
	}
	return Common::MakeArchivePath(layer->path, std::filesystem::path(std::string(member)));
}

std::string OverlayIdentity::CacheKey(std::string_view member) const {
	return ArchiveId() + "!/" + std::string(member);
}

OverlayBlockKey OverlayIdentity::BlockKey(uint64_t index) const noexcept {
	return {m_fingerprint, index};
}

std::filesystem::path OverlayIdentity::ToOverlayPath() const {
	return std::filesystem::path("overlay::" + ArchiveId() + "!");
}

bool OverlayIdentity::IsOverlayPath(const std::filesystem::path& path) {
	const std::string generic = PathToGenericString(path);
	constexpr std::string_view prefix = "overlay::";
	if (generic.size() < prefix.size() || generic.compare(0, prefix.size(), prefix) != 0) {
		return false;
	}
	// Accept "overlay::<hex>" (the mount root) and "overlay::<hex>!/member".
	const size_t hex_begin = prefix.size();
	const size_t hex_end = generic.find('!', hex_begin);
	const std::string_view hex = std::string_view(generic).substr(
	    hex_begin, hex_end == std::string::npos ? std::string::npos : hex_end - hex_begin);
	if (hex.empty() || hex.size() > 16) {
		return false;
	}
	for (char c : hex) {
		const bool digit = c >= '0' && c <= '9';
		const bool lower = c >= 'a' && c <= 'f';
		const bool upper = c >= 'A' && c <= 'F';
		if (!digit && !lower && !upper) {
			return false;
		}
	}
	return true;
}

uint64_t OverlayIdentity::OverlayFingerprint(const std::filesystem::path& path) {
	const std::string generic = PathToGenericString(path);
	constexpr std::string_view prefix = "overlay::";
	size_t start = prefix.size();
	size_t bang = generic.find('!', start);
	std::string hex = generic.substr(start, bang == std::string::npos ? std::string::npos : bang - start);
	uint64_t value = 0;
	for (char c: hex) {
		value <<= 4;
		if (c >= '0' && c <= '9') {
			value |= static_cast<uint64_t>(c - '0');
		} else if (c >= 'a' && c <= 'f') {
			value |= static_cast<uint64_t>(c - 'a' + 10);
		} else if (c >= 'A' && c <= 'F') {
			value |= static_cast<uint64_t>(c - 'A' + 10);
		} else {
			return 0;
		}
	}
	return value;
}

namespace {

std::mutex& OverlayRegistryMutex() {
	static std::mutex mutex;
	return mutex;
}

std::unordered_map<uint64_t, std::weak_ptr<Common::ArchiveReader>>& OverlayRegistry() {
	static std::unordered_map<uint64_t, std::weak_ptr<Common::ArchiveReader>> registry;
	return registry;
}

} // namespace

void OverlayIdentity::RegisterOverlay(uint64_t fingerprint,
                                      std::weak_ptr<Common::ArchiveReader> reader) {
	std::lock_guard lock(OverlayRegistryMutex());
	auto& registry = OverlayRegistry();
	if (reader.expired()) {
		registry.erase(fingerprint);
	} else {
		registry[fingerprint] = std::move(reader);
	}
}

std::shared_ptr<Common::ArchiveReader> OverlayIdentity::LookupOverlay(uint64_t fingerprint) {
	std::lock_guard lock(OverlayRegistryMutex());
	auto& registry = OverlayRegistry();
	auto it = registry.find(fingerprint);
	if (it == registry.end()) {
		return nullptr;
	}
	auto reader = it->second.lock();
	if (!reader) {
		registry.erase(it);
	}
	return reader;
}

} // namespace Common::Pkg
