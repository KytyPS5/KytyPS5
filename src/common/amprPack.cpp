#include "common/amprPack.h"

#include "common/logging/log.h"
#include "common/stringUtils.h"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace Common {

namespace {

constexpr uint64_t CHUNK_SIZE        = 256 * 1024;
constexpr uint64_t CHUNK_MASK        = CHUNK_SIZE - 1;
constexpr size_t   INDEX_HEADER_SIZE = 128;
constexpr uint64_t MAX_INDEX_SIZE    = 512ull * 1024 * 1024;
constexpr uint32_t MAX_VOLUMES       = 4096;
constexpr uint64_t INVALID_CHUNK     = UINT64_MAX;

uint16_t Rd16(const uint8_t* p) {
	return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

uint32_t Rd32(const uint8_t* p) {
	return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
	       (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t Rd64(const uint8_t* p) {
	uint64_t v = 0;
	for (size_t i = 0; i < 8; i++) {
		v |= static_cast<uint64_t>(p[i]) << (i * 8);
	}
	return v;
}

const std::array<uint32_t, 256>& Crc32Table() {
	static const auto table = [] {
		std::array<uint32_t, 256> t {};
		for (uint32_t i = 0; i < 256; i++) {
			uint32_t c = i;
			for (int k = 0; k < 8; k++) {
				c = (c & 1) != 0 ? (c >> 1) ^ 0xEDB88320u : c >> 1;
			}
			t[i] = c;
		}
		return t;
	}();
	return table;
}

uint32_t Crc32(const uint8_t* data, size_t size) {
	const auto& t   = Crc32Table();
	uint32_t    crc = 0xFFFFFFFFu;
	for (size_t i = 0; i < size; i++) {
		crc = t[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
	}
	return crc ^ 0xFFFFFFFFu;
}

uint64_t Fnv1a64(std::string_view text) {
	uint64_t h = 14695981039346656037ull;
	for (const char c: text) {
		h ^= static_cast<uint8_t>(c);
		h *= 1099511628211ull;
	}
	return h;
}

constexpr char AsciiToLower(char c) noexcept {
	return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

uint64_t Fnv1a64Icase(std::string_view text) noexcept {
	uint64_t h = 14695981039346656037ull;
	for (const char c: text) {
		h ^= static_cast<uint8_t>(AsciiToLower(c));
		h *= 1099511628211ull;
	}
	return h;
}

// Lexicographic byte comparison of a pack path and a member path.
int ComparePath(std::string_view pack_path, std::string_view member) {
	const size_t n = std::min(pack_path.size(), member.size());
	if (const int cmp = std::memcmp(pack_path.data(), member.data(), n); cmp != 0) {
		return cmp;
	}
	if (pack_path.size() != member.size()) {
		return pack_path.size() < member.size() ? -1 : 1;
	}
	return 0;
}

int ComparePathIcase(std::string_view pack_path, std::string_view member) noexcept {
	const size_t n = std::min(pack_path.size(), member.size());
	for (size_t i = 0; i < n; i++) {
		const unsigned char a = static_cast<unsigned char>(AsciiToLower(pack_path[i]));
		const unsigned char b = static_cast<unsigned char>(AsciiToLower(member[i]));
		if (a != b) {
			return a < b ? -1 : 1;
		}
	}
	if (pack_path.size() != member.size()) {
		return pack_path.size() < member.size() ? -1 : 1;
	}
	return 0;
}

class ZstdDCtxHolder {
public:
	ZstdDCtxHolder() = default;
	~ZstdDCtxHolder() {
		if (m_ctx != nullptr) {
			ZSTD_freeDCtx(m_ctx);
		}
	}

	ZstdDCtxHolder(const ZstdDCtxHolder&)            = delete;
	ZstdDCtxHolder& operator=(const ZstdDCtxHolder&) = delete;

	ZSTD_DCtx* Get() {
		if (m_ctx == nullptr) {
			m_ctx = ZSTD_createDCtx();
		}
		return m_ctx;
	}

private:
	ZSTD_DCtx* m_ctx = nullptr;
};

bool ReadExact(File* file, uint64_t offset, uint32_t size, void* out) {
	if (file == nullptr || !file->Seek(offset)) {
		return false;
	}
	uint32_t total = 0;
	auto*    dst   = static_cast<uint8_t*>(out);
	while (total < size) {
		uint32_t got = 0;
		file->Read(dst + total, size - total, &got);
		if (got == 0) {
			return false;
		}
		total += got;
	}
	return true;
}

std::mutex                                                      g_packs_mutex;
std::unordered_map<std::filesystem::path, std::weak_ptr<AmprPack>> g_packs;

} // namespace

std::shared_ptr<AmprPack> AmprPack::Open(const std::filesystem::path& index) {
	std::error_code       ec;
	std::filesystem::path key = std::filesystem::absolute(index, ec);
	if (!ec) {
		std::lock_guard lock(g_packs_mutex);
		if (auto it = g_packs.find(key); it != g_packs.end()) {
			if (auto existing = it->second.lock()) {
				return existing;
			}
		}
	}

	File file(index, File::Mode::Read);
	if (file.IsInvalid()) {
		return nullptr;
	}
	const auto size = file.Size();
	if (size < INDEX_HEADER_SIZE || size > MAX_INDEX_SIZE) {
		return nullptr;
	}

	auto pack     = std::shared_ptr<AmprPack>(new AmprPack);
	pack->m_index = index;
	pack->m_dir   = index.parent_path();
	pack->m_data.resize(static_cast<size_t>(size));
	uint32_t got = 0;
	file.Read(pack->m_data.data(), static_cast<uint32_t>(size), &got);
	if (got != size) {
		return nullptr;
	}

	const auto* d = pack->m_data.data();
	if (std::memcmp(d, "AMPRZPK1", 8) != 0 || Rd32(d + 8) != 1 ||
	    Rd32(d + 12) != INDEX_HEADER_SIZE || d[16] != 18) {
		LOGF("\tAMPR pack: bad header in %s\n", PathToString(index).c_str());
		return nullptr;
	}

	const uint32_t volume_count = Rd32(d + 20);
	const uint64_t file_count   = Rd64(d + 40);
	const uint64_t chunk_count  = Rd64(d + 48);
	const uint64_t files_off    = Rd64(d + 56);
	const uint64_t chunks_off   = Rd64(d + 64);
	const uint64_t volumes_off  = Rd64(d + 72);
	const uint64_t strings_off  = Rd64(d + 80);
	const uint64_t strings_len  = Rd64(d + 88);

	const uint64_t max_files  = (size - INDEX_HEADER_SIZE) / 32;
	const uint64_t max_chunks = (size - INDEX_HEADER_SIZE) / 8;
	if (volume_count == 0 || volume_count > MAX_VOLUMES || file_count == 0 ||
	    file_count > max_files || chunk_count > 0xFFFFFFFFull || chunk_count > max_chunks ||
	    files_off != INDEX_HEADER_SIZE || files_off + file_count * 32 != chunks_off ||
	    chunks_off + chunk_count * 8 != volumes_off ||
	    volumes_off + static_cast<uint64_t>(volume_count) * 8 != strings_off ||
	    strings_off > size || strings_len != size - strings_off) {
		LOGF("\tAMPR pack: inconsistent tables in %s\n", PathToString(index).c_str());
		return nullptr;
	}

	// Header CRC covers the first 128 bytes with bytes [112, 120) zeroed.
	std::array<uint8_t, INDEX_HEADER_SIZE> header {};
	std::memcpy(header.data(), d, INDEX_HEADER_SIZE);
	std::memset(header.data() + 112, 0, 8);
	if (Crc32(header.data(), INDEX_HEADER_SIZE) != Rd32(d + 116) ||
	    Crc32(d + INDEX_HEADER_SIZE, static_cast<size_t>(size) - INDEX_HEADER_SIZE) !=
	        Rd32(d + 112)) {
		LOGF("\tAMPR pack: CRC mismatch in %s\n", PathToString(index).c_str());
		return nullptr;
	}

	pack->m_files.resize(static_cast<size_t>(file_count));
	for (uint64_t i = 0; i < file_count; i++) {
		const auto* r = d + files_off + i * 32;
		FileRec     rec {};
		rec.path_hash   = Rd64(r);
		rec.size        = Rd64(r + 8);
		rec.first_chunk = Rd32(r + 16);
		rec.path_off    = Rd32(r + 20);
		rec.path_len    = Rd16(r + 24);
		rec.flags       = Rd16(r + 26);
		const uint64_t file_chunks = rec.size == 0 ? 0 : ((rec.size - 1) / CHUNK_SIZE) + 1;
		if (static_cast<uint64_t>(rec.path_off) + rec.path_len > strings_len ||
		    static_cast<uint64_t>(rec.first_chunk) + file_chunks > chunk_count) {
			LOGF("\tAMPR pack: bad file record %" PRIu64 " in %s\n", i,
			     PathToString(index).c_str());
			return nullptr;
		}
		pack->m_files[static_cast<size_t>(i)] = rec;
	}

	pack->m_chunks.resize(static_cast<size_t>(chunk_count));
	for (uint64_t i = 0; i < chunk_count; i++) {
		pack->m_chunks[static_cast<size_t>(i)] = Rd64(d + chunks_off + i * 8);
	}

	pack->m_volumes.resize(static_cast<size_t>(volume_count));
	for (uint32_t i = 0; i < volume_count; i++) {
		pack->m_volumes[i] = Rd64(d + volumes_off + i * 8);
	}
	pack->m_volume_files.resize(volume_count);
	pack->m_volume_mutexes.reserve(volume_count);
	for (uint32_t i = 0; i < volume_count; i++) {
		pack->m_volume_mutexes.push_back(std::make_unique<std::mutex>());
	}
	pack->m_cache_slots = std::vector<CacheSlot>(CHUNK_CACHE_SLOTS);
	pack->m_strings_off = strings_off;

	if (!ec) {
		std::lock_guard lock(g_packs_mutex);
		std::erase_if(g_packs, [](const auto& entry) { return entry.second.expired(); });
		auto& cached = g_packs[key];
		if (auto existing = cached.lock()) {
			return existing;
		}
		cached = pack;
	}

	LOGF("\tAMPR pack: %s, %" PRIu64 " files, %" PRIu64 " chunks, %" PRIu32 " volumes\n",
	     PathToString(index).c_str(), file_count, chunk_count, volume_count);
	return pack;
}

std::shared_ptr<AmprPack> OpenAmprPack(const std::filesystem::path& path) {
	return AmprPack::Open(path);
}

std::string_view AmprPack::FilePath(const FileRec& rec) const {
	return {reinterpret_cast<const char*>(m_data.data() + m_strings_off + rec.path_off),
	        rec.path_len};
}

size_t AmprPack::IcaseHash::operator()(std::string_view sv) const noexcept {
	return static_cast<size_t>(Fnv1a64Icase(sv));
}

bool AmprPack::IcaseEqual::operator()(std::string_view a, std::string_view b) const noexcept {
	return a.size() == b.size() && ComparePathIcase(a, b) == 0;
}

void AmprPack::EnsureIcaseFiles() const {
	std::call_once(m_icase_once, [this] {
		m_icase_files.reserve(m_files.size());
		for (size_t i = 0; i < m_files.size(); i++) {
			m_icase_files.emplace_back(Fnv1a64Icase(FilePath(m_files[i])), i);
		}
		std::sort(m_icase_files.begin(), m_icase_files.end(),
		          [this](const auto& a, const auto& b) {
			          if (a.first != b.first) {
				          return a.first < b.first;
			          }
			          return ComparePathIcase(FilePath(m_files[a.second]),
			                                  FilePath(m_files[b.second])) < 0;
		          });
	});
}

std::optional<AmprPack::Entry> AmprPack::FindExact(std::string_view member) const {
	if (member.empty() || member.size() > 0xFFFF) {
		return std::nullopt;
	}
	const uint64_t hash = Fnv1a64(member);
	size_t         lo   = 0;
	size_t         hi   = m_files.size();
	while (lo < hi) {
		const size_t mid = lo + (hi - lo) / 2;
		const auto&  rec = m_files[mid];
		if (rec.path_hash < hash ||
		    (rec.path_hash == hash && ComparePath(FilePath(rec), member) < 0)) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	if (lo < m_files.size()) {
		const auto& rec = m_files[lo];
		if (rec.path_hash == hash && ComparePath(FilePath(rec), member) == 0) {
			return Entry {lo, rec.size, true};
		}
	}
	return std::nullopt;
}

std::optional<AmprPack::Entry> AmprPack::FindIcase(std::string_view member) const {
	if (member.empty() || member.size() > 0xFFFF) {
		return std::nullopt;
	}
	EnsureIcaseFiles();
	const uint64_t icase_hash = Fnv1a64Icase(member);
	size_t         lo         = 0;
	size_t         hi         = m_icase_files.size();
	while (lo < hi) {
		const size_t mid      = lo + (hi - lo) / 2;
		const auto&  [h, idx] = m_icase_files[mid];
		if (h < icase_hash ||
		    (h == icase_hash && ComparePathIcase(FilePath(m_files[idx]), member) < 0)) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	if (lo < m_icase_files.size()) {
		const auto& [h, idx] = m_icase_files[lo];
		if (h == icase_hash && ComparePathIcase(FilePath(m_files[idx]), member) == 0) {
			return Entry {idx, m_files[idx].size, true};
		}
	}
	return std::nullopt;
}

std::optional<AmprPack::Entry> AmprPack::Find(std::string_view member) const {
	if (auto exact = FindExact(member); exact.has_value()) {
		return exact;
	}
	return FindIcase(member);
}

std::optional<AmprPack::Entry> AmprPack::Resolve(std::string_view member) const {
	if (auto exact_file = FindExact(member); exact_file.has_value()) {
		return exact_file;
	}
	if (member.empty() ? !m_files.empty() : FindDirExact(member) != nullptr) {
		return Entry {0, 0, false};
	}
	if (auto icase_file = FindIcase(member); icase_file.has_value()) {
		return icase_file;
	}
	if (FindDir(member) != nullptr) {
		return Entry {0, 0, false};
	}
	return std::nullopt;
}

void AmprPack::BuildDirMap() const {
	// All string_views point into m_data, which is immutable for the lifetime of AmprPack.
	std::unordered_map<std::string_view, std::unordered_map<std::string_view, bool>> dirs;
	for (const auto& rec: m_files) {
		const std::string_view path = FilePath(rec);
		size_t                 pos  = 0;
		while ((pos = path.find('/', pos)) != std::string_view::npos) {
			const std::string_view dir     = path.substr(0, pos);
			const auto             ds      = dir.rfind('/');
			const std::string_view dparent = ds == std::string_view::npos ? std::string_view() : dir.substr(0, ds);
			const std::string_view dname =
			    ds == std::string_view::npos ? dir : dir.substr(ds + 1);
			dirs[dparent].try_emplace(dname, false);
			pos++;
		}
		const auto             slash  = path.rfind('/');
		const std::string_view parent = slash == std::string_view::npos ? std::string_view() : path.substr(0, slash);
		const std::string_view name   = slash == std::string_view::npos ? path : path.substr(slash + 1);
		dirs[parent][name]            = true;
	}
	m_dir_map.reserve(dirs.size());
	m_icase_dir_map.reserve(dirs.size());
	for (auto& [dir, entries]: dirs) {
		auto& out = m_dir_map[dir];
		out.reserve(entries.size());
		for (const auto& [name, is_file]: entries) {
			out.push_back({std::string(name), is_file});
		}
		std::sort(out.begin(), out.end(),
		          [](const File::DirEntry& a, const File::DirEntry& b) { return a.name < b.name; });
		m_icase_dir_map.try_emplace(dir, &out);
	}
}

void AmprPack::EnsureDirMap() const {
	std::call_once(m_dir_once, [this] { BuildDirMap(); });
}

const std::vector<File::DirEntry>* AmprPack::FindDirExact(std::string_view member) const {
	EnsureDirMap();
	const auto it = m_dir_map.find(member);
	return it == m_dir_map.end() ? nullptr : &it->second;
}

const std::vector<File::DirEntry>* AmprPack::FindDir(std::string_view member) const {
	if (const auto* exact = FindDirExact(member); exact != nullptr) {
		return exact;
	}
	const auto it = m_icase_dir_map.find(member);
	return it == m_icase_dir_map.end() ? nullptr : it->second;
}

bool AmprPack::IsDir(std::string_view member) const {
	if (member.empty()) {
		return !m_files.empty();
	}
	return FindDir(member) != nullptr;
}

std::vector<File::DirEntry> AmprPack::List(std::string_view member) const {
	if (const auto* entries = FindDir(member); entries != nullptr) {
		return *entries;
	}
	return {};
}

File* AmprPack::Volume(uint32_t volume_id) {
	if (volume_id >= m_volume_files.size()) {
		return nullptr;
	}
	auto& slot = m_volume_files[volume_id];
	if (slot == nullptr) {
		char name[64];
		std::snprintf(name, sizeof(name), "ampr_zstd-%03u.pak", volume_id);
		slot = std::make_unique<File>(m_dir / name, File::Mode::Read);
	}
	return slot->IsInvalid() ? nullptr : slot.get();
}

bool AmprPack::DecodeChunk(uint64_t chunk_index, uint64_t logical_size, void* out) {
	if (chunk_index >= m_chunks.size() || logical_size == 0 || logical_size > CHUNK_SIZE ||
	    out == nullptr) {
		return false;
	}
	const uint64_t c      = m_chunks[static_cast<size_t>(chunk_index)];
	const uint32_t volume = static_cast<uint32_t>((c >> 32) & 0xFFF);
	const uint32_t offset = static_cast<uint32_t>(c & 0xFFFFFFFFu);
	const uint32_t stored = static_cast<uint32_t>(((c >> 44) & 0x3FFFFu) + 1);
	const uint32_t codec  = static_cast<uint32_t>(c >> 62);
	if (codec > 1 || volume >= m_volumes.size() || offset > m_volumes[volume] ||
	    stored > m_volumes[volume] - offset) {
		return false;
	}

	if (codec == 0) {
		if (stored != logical_size) {
			return false;
		}
		std::lock_guard lock(*m_volume_mutexes[volume]);
		return ReadExact(Volume(volume), offset, stored, out);
	}

	thread_local std::vector<uint8_t> packed;
	if (packed.size() < stored) {
		packed.resize(stored);
	}
	{
		std::lock_guard lock(*m_volume_mutexes[volume]);
		if (!ReadExact(Volume(volume), offset, stored, packed.data())) {
			return false;
		}
	}

	thread_local ZstdDCtxHolder dctx_holder;
	ZSTD_DCtx* const            dctx = dctx_holder.Get();
	if (dctx == nullptr) {
		return false;
	}
	const size_t decoded =
	    ZSTD_decompressDCtx(dctx, out, static_cast<size_t>(logical_size), packed.data(), stored);
	return !ZSTD_isError(decoded) && decoded == logical_size;
}

bool AmprPack::ReadChunkSlice(uint64_t chunk_index, uint64_t logical_size, uint64_t chunk_off,
                              uint64_t take, void* out) {
	if (chunk_off >= logical_size || take > logical_size - chunk_off) {
		return false;
	}

	for (;;) {
		std::unique_lock lock(m_cache_mutex);
		if (const auto it = m_cache_map.find(chunk_index); it != m_cache_map.end()) {
			const size_t slot_idx = it->second;
			auto&        slot     = m_cache_slots[slot_idx];
			if (slot.state == CacheSlot::State::Loading) {
				slot.cv.wait(lock, [&] { return slot.state != CacheSlot::State::Loading; });
				continue;
			}
			if (slot.state == CacheSlot::State::Ready && slot.chunk_index == chunk_index) {
				m_cache_lru.splice(m_cache_lru.begin(), m_cache_lru, slot.lru_it);
				slot.pin_count++;
				lock.unlock();

				std::memcpy(out, slot.data.data() + chunk_off, static_cast<size_t>(take));

				lock.lock();
				slot.pin_count--;
				if (slot.pin_count == 0) {
					m_evict_cv.notify_one();
				}
				return true;
			}
			continue;
		}

		// Cache miss: acquire an unused slot or evict the least-recently-used unpinned slot.
		size_t slot_idx = CHUNK_CACHE_SLOTS;
		if (m_cache_slots_used < CHUNK_CACHE_SLOTS) {
			slot_idx = m_cache_slots_used++;
			m_cache_lru.push_front(slot_idx);
			m_cache_slots[slot_idx].lru_it = m_cache_lru.begin();
		} else {
			for (auto rit = m_cache_lru.rbegin(); rit != m_cache_lru.rend(); ++rit) {
				const auto& candidate = m_cache_slots[*rit];
				if (candidate.state != CacheSlot::State::Loading && candidate.pin_count == 0) {
					slot_idx = *rit;
					break;
				}
			}
			if (slot_idx == CHUNK_CACHE_SLOTS) {
				m_evict_cv.wait(lock);
				continue;
			}
		}

		auto& slot = m_cache_slots[slot_idx];
		if (slot.state == CacheSlot::State::Ready) {
			m_cache_map.erase(slot.chunk_index);
		}
		slot.chunk_index  = chunk_index;
		slot.logical_size = 0;
		slot.state        = CacheSlot::State::Loading;
		slot.pin_count    = 1;
		m_cache_lru.splice(m_cache_lru.begin(), m_cache_lru, slot.lru_it);
		m_cache_map[chunk_index] = slot_idx;
		lock.unlock();

		if (slot.data.size() < CHUNK_SIZE) {
			slot.data.resize(CHUNK_SIZE);
		}
		const bool ok = DecodeChunk(chunk_index, logical_size, slot.data.data());

		lock.lock();
		if (ok) {
			slot.logical_size = logical_size;
			slot.state        = CacheSlot::State::Ready;
			slot.cv.notify_all();
			lock.unlock();

			std::memcpy(out, slot.data.data() + chunk_off, static_cast<size_t>(take));

			lock.lock();
			slot.pin_count--;
			if (slot.pin_count == 0) {
				m_evict_cv.notify_one();
			}
			return true;
		}

		m_cache_map.erase(chunk_index);
		slot.chunk_index = INVALID_CHUNK;
		slot.state       = CacheSlot::State::Empty;
		slot.pin_count--;
		slot.cv.notify_all();
		m_evict_cv.notify_one();
		return false;
	}
}

uint64_t AmprPack::Read(uint64_t id, uint64_t offset, uint32_t size, void* data) {
	if (id >= m_files.size() || data == nullptr || size == 0 || offset >= m_files[id].size) {
		return 0;
	}
	const auto& rec      = m_files[static_cast<size_t>(id)];
	const auto  want     = std::min<uint64_t>(size, rec.size - offset);
	uint64_t    produced = 0;
	uint64_t    pos      = offset;
	while (produced < want) {
		const uint64_t chunk_in_file = pos / CHUNK_SIZE;
		const uint64_t chunk_off     = pos & CHUNK_MASK;
		const uint64_t logical =
		    std::min<uint64_t>(CHUNK_SIZE, rec.size - (chunk_in_file * CHUNK_SIZE));
		const uint64_t take = std::min<uint64_t>(want - produced, logical - chunk_off);
		if (!ReadChunkSlice(rec.first_chunk + chunk_in_file, logical, chunk_off, take,
		                    static_cast<uint8_t*>(data) + produced)) {
			break;
		}
		produced += take;
		pos += take;
	}
	return produced;
}

} // namespace Common
