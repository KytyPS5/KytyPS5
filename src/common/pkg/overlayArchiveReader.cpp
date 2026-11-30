#include "common/pkg/overlayArchiveReader.h"

#include "common/archive.h"

#include <string>
#include <unordered_set>
#include <utility>

namespace Common::Pkg {

std::shared_ptr<OverlayArchiveReader> OverlayArchiveReader::Open(const OverlayIdentity& identity,
                                                                 std::string*           error) {
	auto overlay = std::shared_ptr<OverlayArchiveReader>(new OverlayArchiveReader(identity));
	const auto paths = identity.LayerPaths();
	for (size_t index = 0; index < paths.size(); ++index) {
		auto reader = Common::OpenArchive(paths[index]);
		if (!reader) {
			if (error != nullptr) {
				*error = "cannot open overlay layer: " + paths[index].string();
			}
			return {};
		}
		const auto layer = identity.Layer(index);
		overlay->m_layers.push_back({std::move(reader), layer ? layer->fingerprint : 0});
	}
	return overlay;
}

std::shared_ptr<OverlayArchiveReader> OverlayArchiveReader::FromReaders(
    OverlayIdentity identity, std::vector<std::shared_ptr<Common::ArchiveReader>> layers) {
	auto overlay = std::shared_ptr<OverlayArchiveReader>(new OverlayArchiveReader(std::move(identity)));
	for (size_t index = 0; index < layers.size(); ++index) {
		if (!layers[index]) {
			return {};
		}
		const auto layer = overlay->m_identity.Layer(index);
		overlay->m_layers.push_back({std::move(layers[index]), layer ? layer->fingerprint : 0});
	}
	return overlay;
}

std::optional<OverlayArchiveReader::Entry> OverlayArchiveReader::Find(std::string_view member) {
	for (size_t layer_index = 0; layer_index < m_layers.size(); ++layer_index) {
		const auto found = m_layers[layer_index].reader->Find(member);
		if (!found) {
			continue;
		}
		const auto& owner = m_layers[layer_index];
		if (owner.reader->HasError()) {
			SetError(owner.reader->LastError());
		} else {
			ClearError();
		}
		ResolvedEntry resolved {layer_index, found->id, found->size, found->is_file};
		std::lock_guard lock(m_mutex);
		const auto      id = static_cast<uint64_t>(m_resolved.size());
		m_resolved.push_back(resolved);
		return Entry {id, found->size, found->is_file};
	}
	return {};
}

std::vector<File::DirEntry> OverlayArchiveReader::List(std::string_view member) {
	std::vector<File::DirEntry> result;
	std::unordered_set<std::string> seen;
	for (const auto& layer: m_layers) {
		for (auto& entry: layer.reader->List(member)) {
			// First occurrence wins: layers are ordered by priority.
			if (seen.insert(entry.name).second) {
				result.push_back(std::move(entry));
			}
		}
	}
	return result;
}

uint64_t OverlayArchiveReader::Read(uint64_t id, uint64_t offset, uint32_t size, void* data) {
	const auto resolved = Resolve(id);
	if (!resolved) {
		ClearError();
		return 0;
	}
	const auto& layer = m_layers[resolved->layer];
	// Winning layer only: no base fallback, even when this read is short.
	const auto result = layer.reader->Read(resolved->node, offset, size, data);
	if (layer.reader->HasError()) {
		SetError(layer.reader->LastError());
	} else {
		ClearError();
	}
	return result;
}

OverlayBlockKey OverlayArchiveReader::BlockKey(uint64_t id) const {
	const auto resolved = Resolve(id);
	if (!resolved) {
		return {};
	}
	return {m_layers[resolved->layer].archive_id, resolved->node};
}

std::optional<OverlayArchiveReader::ResolvedEntry> OverlayArchiveReader::Resolve(uint64_t id) const {
	std::lock_guard lock(m_mutex);
	if (id >= m_resolved.size()) {
		return {};
	}
	return m_resolved[static_cast<size_t>(id)];
}

} // namespace Common::Pkg
