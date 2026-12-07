#ifndef KYTY_COMMON_AMPR_PACK_H_
#define KYTY_COMMON_AMPR_PACK_H_

#include "common/file.h"

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Common {

// Read-only access to AMPR zstd asset packs ("ampr_zstd.index" + "ampr_zstd-NNN.pak"
// volumes, AMPRZPK1/AMPRZDT1). Member paths are relative to the game root with '/'
// separators and no leading slash, matching the index strings.
class AmprPack {
public:
	struct Entry {
		uint64_t id;
		uint64_t size;
		bool     is_file;
	};

	// Returns nullptr when the file is not a valid AMPRZPK1 index.
	[[nodiscard]] static std::shared_ptr<AmprPack> Open(const std::filesystem::path& index);

	[[nodiscard]] std::optional<Entry>         Find(std::string_view member) const;
	[[nodiscard]] bool                         IsDir(std::string_view member) const;
	// Resolves `member` with exact-case priority: exact file -> exact dir -> icase file -> icase dir.
	[[nodiscard]] std::optional<Entry>         Resolve(std::string_view member) const;
	[[nodiscard]] std::vector<File::DirEntry>  List(std::string_view member) const;
	[[nodiscard]] const std::filesystem::path& IndexPath() const { return m_index; }

	// Reads up to `size` bytes at `offset` of file `id`; returns the bytes produced.
	uint64_t Read(uint64_t id, uint64_t offset, uint32_t size, void* data);

	KYTY_CLASS_NO_COPY(AmprPack);

private:
	struct FileRec {
		uint64_t path_hash;
		uint64_t size;
		uint32_t first_chunk;
		uint32_t path_off;
		uint16_t path_len;
		uint16_t flags;
	};

	struct CacheSlot {
		enum class State { Empty, Loading, Ready };

		uint64_t                chunk_index  = UINT64_MAX;
		uint64_t                logical_size = 0;
		State                   state        = State::Empty;
		uint32_t                pin_count    = 0;
		std::condition_variable cv {};
		std::vector<uint8_t>    data;
		std::list<size_t>::iterator lru_it {};
	};

	static constexpr size_t CHUNK_CACHE_SLOTS = 128; // 128 * 256 KiB = 32 MiB max

	explicit AmprPack() = default;

	struct IcaseHash {
		size_t operator()(std::string_view sv) const noexcept;
	};
	struct IcaseEqual {
		bool operator()(std::string_view a, std::string_view b) const noexcept;
	};

	void                                             EnsureDirMap() const;
	void                                             BuildDirMap() const;
	void                                             EnsureIcaseFiles() const;
	[[nodiscard]] std::string_view                   FilePath(const FileRec& rec) const;
	[[nodiscard]] std::optional<Entry>               FindExact(std::string_view member) const;
	[[nodiscard]] std::optional<Entry>               FindIcase(std::string_view member) const;
	[[nodiscard]] const std::vector<File::DirEntry>* FindDirExact(std::string_view member) const;
	[[nodiscard]] const std::vector<File::DirEntry>* FindDir(std::string_view member) const;
	// Decodes chunk `chunk_index` (index into the flat chunk table) into `out`,
	// which must hold at least `logical_size` bytes. Returns false on error.
	bool  DecodeChunk(uint64_t chunk_index, uint64_t logical_size, void* out);
	// Reads `[chunk_off, chunk_off + take)` of `chunk_index` via the LRU chunk cache.
	bool  ReadChunkSlice(uint64_t chunk_index, uint64_t logical_size, uint64_t chunk_off,
	                     uint64_t take, void* out);
	File* Volume(uint32_t volume_id);

	std::filesystem::path                            m_index;
	std::filesystem::path                            m_dir;
	std::vector<uint8_t>                             m_data;
	std::vector<FileRec>                             m_files;
	std::vector<uint64_t>                            m_chunks;
	std::vector<uint64_t>                            m_volumes;
	uint64_t                                         m_strings_off = 0;
	mutable std::once_flag                           m_dir_once;
	mutable std::unordered_map<std::string_view, std::vector<File::DirEntry>> m_dir_map;
	mutable std::unordered_map<std::string_view, const std::vector<File::DirEntry>*,
	                           IcaseHash, IcaseEqual>                         m_icase_dir_map;
	mutable std::once_flag                                                    m_icase_once;
	mutable std::vector<std::pair<uint64_t, size_t>>                          m_icase_files;
	std::vector<std::unique_ptr<std::mutex>>         m_volume_mutexes;
	std::vector<std::unique_ptr<File>>               m_volume_files;

	std::mutex                              m_cache_mutex;
	std::condition_variable                 m_evict_cv;
	std::vector<CacheSlot>                  m_cache_slots;
	size_t                                  m_cache_slots_used = 0;
	std::list<size_t>                       m_cache_lru;
	std::unordered_map<uint64_t, size_t>    m_cache_map;
};

// Opens `path` when it is an AMPRZPK1 index; returns nullptr otherwise.
[[nodiscard]] std::shared_ptr<AmprPack> OpenAmprPack(const std::filesystem::path& path);

} // namespace Common

#endif /* KYTY_COMMON_AMPR_PACK_H_ */
