#include "common/pkg/pkgImageReader.h"

#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/pkgDetect.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace Common::Pkg {

namespace {

// Per-reader package identity for cache keys. Instance-scoped rather than
// content-derived, so two readers of the same package index the same blocks
// only when they deliberately share one PkgImageReader; base and update
// readers always have different ids.
std::atomic<uint64_t> g_nextPackageId {1};

uint64_t NextPackageId() {
	return g_nextPackageId.fetch_add(1, std::memory_order_relaxed);
}

bool StatsEnabled() {
	const char* value = std::getenv("KYTY_PKG_STATS");
	return value != nullptr && value[0] != '\0' && value[0] != '0';
}

} // namespace

PkgImageReader::PkgImageReader(std::unique_ptr<Ps5Package> package, PkgNodeTree tree,
                               Ps5Package::Tree loaded,
                               std::shared_ptr<PkgBlockCache> blockCache, uint64_t packageId)
    : m_package(std::move(package)), m_tree(std::move(tree)), m_image(loaded.image),
      m_blockCache(std::move(blockCache)), m_packageId(packageId) {
	if (!m_blockCache) {
		m_blockCache = PkgBlockCache::Shared();
	}
	m_evictionsAtOpen = m_blockCache->Snapshot().evictions;
}

PkgImageReader::~PkgImageReader() {
	if (StatsEnabled()) {
		PrintStats();
	}
}

void PkgImageReader::PrintStats() const {
	const auto cache = m_blockCache ? m_blockCache->Snapshot() : PkgBlockCache::Stats {};
	const uint64_t evictions = cache.evictions >= m_evictionsAtOpen
	                               ? cache.evictions - m_evictionsAtOpen
	                               : cache.evictions;
	std::fprintf(stdout,
	             "KYTY_PKG_STATS pkg_id=%llu hits=%llu misses=%llu decodes=%llu "
	             "coalesced_waits=%llu evictions=%llu bytes_decoded=%llu "
	             "readahead_blocks=%llu cache_hits=%llu cache_misses=%llu "
	             "cache_decodes=%llu cache_bytes=%zu cache_budget=%zu\n",
	             static_cast<unsigned long long>(m_packageId),
	             static_cast<unsigned long long>(m_stats.hits.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.misses.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.decodes.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.coalesced.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(evictions),
	             static_cast<unsigned long long>(
	                 m_stats.bytesDecoded.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.readAhead.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(cache.hits),
	             static_cast<unsigned long long>(cache.misses),
	             static_cast<unsigned long long>(cache.decodes),
	             m_blockCache ? m_blockCache->UsedBytes() : size_t {0},
	             m_blockCache ? m_blockCache->BudgetBytes() : size_t {0});
	std::fflush(stdout);
}

std::shared_ptr<const std::vector<uint8_t>> PkgImageReader::GetBlock(size_t index, bool readAhead) {
	// The decoder runs only when the shared cache misses; a fresh BlockReader is
	// created per decode so concurrent decodes of different blocks never share
	// scratch state. The cache bounds how many of these run at once.
	const PkgBlockKey key {m_packageId, static_cast<uint64_t>(index)};
	auto lookup = m_blockCache->GetOrDecode(key, [this, index]() -> PkgBlockCache::Block {
		auto data = std::make_shared<std::vector<uint8_t>>(m_image->GetBlock(index).uncompressed);
		if (!data->empty()) {
			auto reader = m_image->CreateReader();
			reader.DecodeBlock(index, *data);
		}
		return data;
	});

	if (lookup.hit) {
		m_stats.hits.fetch_add(1, std::memory_order_relaxed);
	} else {
		m_stats.misses.fetch_add(1, std::memory_order_relaxed);
	}
	if (lookup.coalesced) {
		m_stats.coalesced.fetch_add(1, std::memory_order_relaxed);
	}
	if (lookup.decoded) {
		m_stats.decodes.fetch_add(1, std::memory_order_relaxed);
		if (lookup.data) {
			m_stats.bytesDecoded.fetch_add(lookup.data->size(), std::memory_order_relaxed);
		}
	}
	if (readAhead) {
		m_stats.readAhead.fetch_add(1, std::memory_order_relaxed);
	}
	return std::move(lookup.data);
}

void PkgImageReader::Prefetch(size_t index) {
	(void)GetBlock(index, true);
}

std::shared_ptr<PkgImageReader> PkgImageReader::Open(std::unique_ptr<Ps5Package> package,
                                                     std::string* error,
                                                     std::shared_ptr<PkgBlockCache> blockCache) {
	if (!package) {
		if (error) {
			*error = "No PS5 package to mount.";
		}
		return nullptr;
	}
	Ps5Package::Tree loaded;
	try {
		loaded = package->LoadTree();
	} catch (const PkgException& e) {
		if (error) {
			*error = e.what();
		}
		return nullptr;
	}
	// Build tree: CNT sce_sys first, then inner files win on clash.
	std::vector<PkgFileEntry> entries;
	entries.reserve(package->Cnt().files.size() + loaded.files.size());
	for (const auto& meta: package->Cnt().files) {
		PkgFileEntry entry;
		entry.components.push_back("sce_sys");
		// Split CNT name on '/' (names are relative, no leading slash).
		size_t start = 0;
		for (size_t i = 0; i <= meta.name.size(); ++i) {
			if (i == meta.name.size() || meta.name[i] == '/') {
				if (i > start) {
					entry.components.push_back(meta.name.substr(start, i - start));
				}
				start = i + 1;
			}
		}
		entry.kind = NodeKind::CntFile;
		entry.size = meta.bytes.size();
		entry.bytes = meta.bytes;
		entries.push_back(std::move(entry));
	}
	for (const auto& file: loaded.files) {
		PkgFileEntry entry;
		entry.components = file.components;
		entry.kind = NodeKind::PfsFile;
		entry.size = static_cast<uint64_t>(file.size);
		entry.logical = static_cast<uint64_t>(file.logical);
		entries.push_back(std::move(entry));
	}
	PkgNodeTree tree;
	try {
		tree = PkgNodeTree::Build(entries);
	} catch (const PkgException& e) {
		if (error) {
			*error = e.what();
		}
		return nullptr;
	}
	auto cache = blockCache ? std::move(blockCache) : PkgBlockCache::Shared();
	return std::shared_ptr<PkgImageReader>(new PkgImageReader(std::move(package), std::move(tree),
	                                                          loaded, std::move(cache),
	                                                          NextPackageId()));
}

const std::string& PkgImageReader::ContentId() const {
	return m_package->ContentId();
}

std::shared_ptr<ArchiveReader> PkgImageReader::OpenArchivePath(
    const std::filesystem::path& path) {
	if (ProbePkgKind(path) != PkgKind::Ps5) {
		// PS4 packages and non-packages are not mountable directly.
		// Return nullptr so callers report a clear diagnostic.
		return nullptr;
	}
	std::shared_ptr<PackageSource> source;
	try {
		source = PackageSource::Open(path, nullptr);
	} catch (const PkgException&) {
		return nullptr;
	}
	std::unique_ptr<Ps5Package> package;
	try {
		package = Ps5Package::Open(std::move(source));
	} catch (const PkgException&) {
		return nullptr;
	}
	std::string error;
	auto reader = PkgImageReader::Open(std::move(package), &error);
	// A package whose metadata tail needs Kraken cannot be listed yet;
	// Open returns nullptr and the caller reports unsupported compression.
	return reader;
}

std::optional<ArchiveReader::Entry> PkgImageReader::Find(std::string_view member) {
	const uint64_t node = m_tree.LookUp(member);
	if (node == PkgNodeTree::InvalidNode) {
		return {};
	}
	return Entry {node, m_tree.Size(node), m_tree.IsFile(node)};
}

std::vector<File::DirEntry> PkgImageReader::List(std::string_view member) {
	const uint64_t node = m_tree.LookUp(member);
	if (!m_tree.IsDirectory(node)) {
		return {};
	}
	std::vector<File::DirEntry> result;
	for (const auto& entry: m_tree.List(node)) {
		result.push_back({entry.name, entry.kind != NodeKind::Directory});
	}
	return result;
}

uint64_t PkgImageReader::Read(uint64_t id, uint64_t offset, uint32_t size, void* data) {
	ClearError();
	if (data == nullptr || size == 0 || !m_tree.IsFile(id)) {
		return 0;
	}
	const uint64_t fileSize = m_tree.Size(id);
	if (offset >= fileSize) {
		return 0;
	}
	const uint64_t count = std::min<uint64_t>(size, fileSize - offset);
	auto* out = static_cast<uint8_t*>(data);
	if (m_tree.Kind(id) == NodeKind::CntFile) {
		const auto& bytes = m_tree.Bytes(id);
		uint64_t available =
		    offset < bytes.size() ? bytes.size() - static_cast<size_t>(offset) : 0;
		uint64_t copied = std::min(count, available);
		if (copied != 0) {
			std::memcpy(out, bytes.data() + static_cast<size_t>(offset),
			            static_cast<size_t>(copied));
		}
		if (copied < count) {
			SetError("PKG CNT file size mismatch.");
		}
		return count;
	}
	// PFS file: serve decoded blocks from the shared cache and read ahead when
	// the caller is streaming forward through the file.
	const int64_t begin = static_cast<int64_t>(m_tree.Logical(id) + offset);
	const int64_t fileEnd = static_cast<int64_t>(m_tree.Logical(id) + fileSize);
	const int64_t end = begin + static_cast<int64_t>(count);
	uint64_t done = 0;
	int64_t position = begin;
	try {
		while (position < end) {
			const size_t index = m_image->FindBlock(position);
			const auto& block = m_image->GetBlock(index);
			const int64_t within = position - block.logical;
			const uint64_t length = std::min<uint64_t>(
			    static_cast<uint64_t>(block.uncompressed - within),
			    static_cast<uint64_t>(end - position));
			auto decoded = GetBlock(index);
			std::memcpy(out + done, decoded->data() + within,
			            static_cast<size_t>(length));
			done += length;
			position += static_cast<int64_t>(length);
		}

		bool sequential = false;
		{
			std::lock_guard lock(m_readAheadMutex);
			auto it = m_cursors.find(id);
			sequential = it != m_cursors.end() &&
			             it->second == static_cast<uint64_t>(begin);
			m_cursors[id] = static_cast<uint64_t>(end);
		}
		if (sequential && position < fileEnd) {
			// Two blocks past the current position are enough to hide the decode
			// latency of the next read without speculating far into the file.
			constexpr int kReadAheadBlocks = 2;
			int scheduled = 0;
			int64_t ahead = position;
			while (scheduled < kReadAheadBlocks && ahead < fileEnd) {
				const size_t index = m_image->FindBlock(ahead);
				Prefetch(index);
				ahead = m_image->GetBlock(index).logical +
				        m_image->GetBlock(index).uncompressed;
				++scheduled;
			}
		}
	} catch (const PkgException& e) {
		SetError(e.what());
		return done;
	} catch (const std::exception& e) {
		SetError(e.what());
		return done;
	}
	if (done != count) {
		SetError("PKG inner image returned fewer bytes than asked for.");
	}
	return done;
}

} // namespace Common::Pkg
