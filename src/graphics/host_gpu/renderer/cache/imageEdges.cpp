#include "graphics/host_gpu/renderer/cache/imageEdges.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

namespace Libs::Graphics {

namespace {

using PageBytes = std::array<uint8_t, TRACKER_PAGE_SIZE>;

void ReadGuest(uint64_t address, uint8_t* bytes, uint64_t size) {
	if (!LibKernel::Memory::TryReadBacking(address, bytes, size)) {
		EXIT("ImageEdges: failed to read guest backing\n");
	}
}

} // namespace

GuestRange ImageEdges::Head(const GuestRange& image) {
	const auto end = Common::AlignDown(image.address + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	return {image.address, std::min(end, image.End()) - image.address};
}

GuestRange ImageEdges::Tail(const GuestRange& image) {
	const auto begin =
	    std::max(Head(image).End(), Common::AlignDown(image.End(), TRACKER_PAGE_SIZE));
	return {begin, image.End() - begin};
}

ImageEdges::EdgeMap::iterator ImageEdges::Find(const Image& image, const GuestRange& edge) {
	const auto [first, last] = m_edges.equal_range(edge.address);
	const auto found         = std::find_if(first, last, [&image](const auto& entry) {
		return entry.second.image_serial == image.serial;
	});
	return found == last ? m_edges.end() : found;
}

void ImageEdges::Untrack(const Image& image, const GuestRange& edge) {
	std::scoped_lock lock {m_mutex};
	if (edge.size == 0 || Find(image, edge) != m_edges.end()) {
		return;
	}
	std::vector<uint8_t> expected(edge.size);
	ReadGuest(edge.address, expected.data(), edge.size);
	m_edges.emplace(edge.address, Edge {image.serial, image.IsGpuModified(), std::move(expected)});
}

void ImageEdges::Untrack(const Image& image) {
	Untrack(image, Head(image.info.data));
	Untrack(image, Tail(image.info.data));
}

void ImageEdges::Track(const Image& image) {
	std::scoped_lock lock {m_mutex};
	for (const auto& edge: {Head(image.info.data), Tail(image.info.data)}) {
		if (const auto found = Find(image, edge); found != m_edges.end()) {
			m_edges.erase(found);
		}
	}
}

bool ImageEdges::IsGuestModified(const Image& image) {
	std::scoped_lock lock {m_mutex};
	for (const auto& edge: {Head(image.info.data), Tail(image.info.data)}) {
		const auto found = Find(image, edge);
		if (found == m_edges.end()) {
			continue;
		}
		PageBytes guest;
		ReadGuest(edge.address, guest.data(), edge.size);
		if (std::memcmp(guest.data(), found->second.expected.data(), edge.size) != 0) {
			return true;
		}
	}
	return false;
}

void ImageEdges::BeginReadBack(const GuestRange& range, uint64_t tick) {
	std::scoped_lock lock {m_mutex};
	m_read_backs.push_back({range, tick});
}

void ImageEdges::LandReadBack(uint8_t* bytes) {
	std::scoped_lock lock {m_mutex};
	const auto       range = m_read_backs.front().range;
	m_read_backs.pop_front();
	struct Overlap {
		uint8_t*       expected = nullptr;
		const uint8_t* guest    = nullptr;
		uint8_t*       written  = nullptr;
		uint64_t       size     = 0;
	};
	std::vector<Overlap>          overlaps;
	std::map<uint64_t, PageBytes> pages;

	const auto last = m_edges.lower_bound(range.End());
	for (auto entry = m_edges.lower_bound(Common::AlignDown(range.address, TRACKER_PAGE_SIZE));
	     entry != last; ++entry) {
		auto&      edge  = entry->second;
		const auto begin = std::max(entry->first, range.address);
		const auto end   = std::min(entry->first + edge.expected.size(), range.End());
		if (!edge.gpu_modified || begin >= end) {
			continue;
		}
		const auto address       = Common::AlignDown(begin, TRACKER_PAGE_SIZE);
		const auto [page, added] = pages.try_emplace(address);
		if (added) {
			ReadGuest(address, page->second.data(), page->second.size());
		}
		overlaps.push_back({edge.expected.data() + (begin - entry->first),
		                    page->second.data() + (begin - address),
		                    bytes + (begin - range.address), end - begin});
	}
	for (const auto& overlap: overlaps) {
		for (uint64_t i = 0; i < overlap.size; i++) {
			if (overlap.guest[i] != overlap.expected[i]) {
				overlap.written[i] = overlap.guest[i];
			}
		}
	}
	for (const auto& overlap: overlaps) {
		for (uint64_t i = 0; i < overlap.size; i++) {
			if (overlap.guest[i] == overlap.expected[i]) {
				overlap.expected[i] = overlap.written[i];
			}
		}
	}
	LibKernel::Memory::WriteBacking(range.address, bytes, range.size);
}

uint64_t ImageEdges::ReadBackTick(const GuestRange& range) {
	std::scoped_lock lock {m_mutex};
	uint64_t         tick = 0;
	for (const auto& read_back: m_read_backs) {
		if (read_back.range.address < range.End() && range.address < read_back.range.End()) {
			tick = read_back.tick;
		}
	}
	return tick;
}

} // namespace Libs::Graphics
