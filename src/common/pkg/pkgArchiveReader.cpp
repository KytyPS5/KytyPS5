#include "common/pkg/pkgArchiveReader.h"

#include "common/pkg/packageError.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace Common::Pkg {

PkgArchiveReader::PkgArchiveReader(PkgNodeTree tree, std::shared_ptr<PackageSource> source,
                                   std::vector<PfsExtent> extents)
    : m_tree(std::move(tree)),
      m_source(std::move(source)),
      m_extents(std::move(extents)) {
	// Normalize once at construction so Read only ever walks an immutable,
	// sorted, non-overlapping table.
	std::erase_if(m_extents, [](const PfsExtent& extent) { return extent.size == 0; });
	std::sort(m_extents.begin(), m_extents.end(),
	          [](const PfsExtent& a, const PfsExtent& b) { return a.logical < b.logical; });

	constexpr uint64_t Limit = std::numeric_limits<uint64_t>::max();
	uint64_t           previous_end = 0;
	bool               have_previous = false;
	for (const auto& extent: m_extents) {
		if (extent.logical > Limit - extent.size || extent.source > Limit - extent.stored) {
			PkgFail(PkgError::Corrupt, "A PFS extent range overflows.");
		}
		if (have_previous && extent.logical < previous_end) {
			PkgFail(PkgError::Corrupt, "PFS extents overlap.");
		}
		previous_end = extent.logical + extent.size;
		have_previous = true;
	}
}

std::optional<ArchiveReader::Entry> PkgArchiveReader::Find(std::string_view member) {
	const uint64_t node = m_tree.LookUp(member);
	if (node == PkgNodeTree::InvalidNode) {
		return {};
	}
	return Entry {node, m_tree.Size(node), m_tree.IsFile(node)};
}

std::vector<File::DirEntry> PkgArchiveReader::List(std::string_view member) {
	const uint64_t node = m_tree.LookUp(member);
	if (!m_tree.IsDirectory(node)) {
		return {};
	}
	const auto listed = m_tree.List(node);
	std::vector<File::DirEntry> result;
	result.reserve(listed.size());
	for (const auto& entry: listed) {
		result.push_back({entry.name, entry.kind != NodeKind::Directory});
	}
	return result;
}

size_t PkgArchiveReader::FirstExtentAfter(uint64_t logical) const {
	size_t low = 0;
	size_t high = m_extents.size();
	while (low < high) {
		const size_t mid = low + (high - low) / 2;
		if (m_extents[mid].logical <= logical) {
			low = mid + 1;
		} else {
			high = mid;
		}
	}
	return low;
}

uint64_t PkgArchiveReader::Read(uint64_t id, uint64_t offset, uint32_t size, void* data) {
	ClearError();
	if (data == nullptr || size == 0 || !m_tree.IsFile(id)) {
		return 0;
	}
	const uint64_t file_size = m_tree.Size(id);
	if (offset >= file_size) {
		return 0;
	}
	const uint64_t count = std::min<uint64_t>(size, file_size - offset);
	auto*          out = static_cast<uint8_t*>(data);

	if (m_tree.Kind(id) == NodeKind::CntFile) {
		const auto& bytes = m_tree.Bytes(id);
		const uint64_t available =
		    offset < bytes.size() ? bytes.size() - static_cast<size_t>(offset) : 0;
		const uint64_t copied = std::min(count, available);
		if (copied != 0) {
			std::memcpy(out, bytes.data() + static_cast<size_t>(offset),
			            static_cast<size_t>(copied));
		}
		if (copied < count) {
			// CNT size mismatch means a corrupt tree, not EOF: tree sizes are
			// authoritative, so pad only to preserve the count contract and flag it.
			std::memset(out + static_cast<size_t>(copied), 0,
			            static_cast<size_t>(count - copied));
			SetError("PKG CNT file size mismatch.");
		}
		return count;
	}

	// A PFS file is a logical window into the inner image. Walk the extents
	// once, zero-filling sparse blocks and any gaps between extents.
	const uint64_t begin = m_tree.Logical(id) + offset;
	const uint64_t end = begin + count;
	uint64_t       done = 0;
	uint64_t       cursor = begin;
	size_t         index = FirstExtentAfter(begin);
	if (index != 0) {
		--index; // an extent starting before begin may still cover it
	}
	for (; index < m_extents.size(); ++index) {
		const auto& extent = m_extents[index];
		if (extent.logical >= end) {
			break;
		}
		const uint64_t extent_end = extent.logical + extent.size;
		if (extent_end <= cursor) {
			continue;
		}
		const uint64_t chunk_begin = std::max(extent.logical, cursor);
		const uint64_t chunk_end = std::min(extent_end, end);
		if (chunk_end <= chunk_begin) {
			continue;
		}

		const uint64_t gap = chunk_begin - cursor;
		if (gap != 0) {
			std::memset(out + static_cast<size_t>(done), 0, static_cast<size_t>(gap));
			done += gap;
			cursor = chunk_begin;
		}

		const uint64_t length = chunk_end - chunk_begin;
		if (extent.stored == 0) {
			// Sparse block: no stored payload, every logical byte is zero.
			std::memset(out + static_cast<size_t>(done), 0, static_cast<size_t>(length));
		} else if (extent.needs_decode || extent.stored != extent.size) {
			SetError("Kraken-compressed PFS block needs decompression (unsupported).");
			return done;
		} else {
			if (m_source == nullptr) {
				SetError("PFS extent has no package source.");
				return done;
			}
			const uint64_t at = extent.source + (chunk_begin - extent.logical);
			uint64_t       got = 0;
			try {
				got = m_source->ReadAt(out + static_cast<size_t>(done), length,
				                       static_cast<int64_t>(at));
			} catch (const PkgException& exception) {
				SetError(exception.what());
				return done;
			}
			if (got < length) {
				SetError("PKG short read inside a stored extent.");
				std::memset(out + static_cast<size_t>(done + got), 0,
				            static_cast<size_t>(length - got));
			}
		}
		done += length;
		cursor = chunk_end;
	}

	if (cursor < end) {
		std::memset(out + static_cast<size_t>(done), 0, static_cast<size_t>(end - cursor));
		done += end - cursor;
	}
	return done;
}

} // namespace Common::Pkg
