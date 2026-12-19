#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGEEDGES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGEEDGES_H_

#include "graphics/host_gpu/regionDefinitions.h"

#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <vector>

namespace Libs::Graphics {

class Image;

class ImageEdges {
public:
	[[nodiscard]] static GuestRange Head(const GuestRange& image);
	[[nodiscard]] static GuestRange Tail(const GuestRange& image);

	void               Untrack(const Image& image, const GuestRange& edge);
	void               Untrack(const Image& image);
	void               Track(const Image& image);
	[[nodiscard]] bool IsGuestModified(const Image& image);

	void                   BeginReadBack(const GuestRange& range, uint64_t tick);
	void                   LandReadBack(uint8_t* bytes);
	[[nodiscard]] uint64_t ReadBackTick(const GuestRange& range);

private:
	struct Edge {
		uint64_t             image_serial = 0;
		bool                 gpu_modified = false;
		std::vector<uint8_t> expected;
	};
	struct ReadBack {
		GuestRange range;
		uint64_t   tick = 0;
	};
	using EdgeMap = std::multimap<uint64_t, Edge>;

	[[nodiscard]] EdgeMap::iterator Find(const Image& image, const GuestRange& edge);

	std::mutex           m_mutex;
	EdgeMap              m_edges;
	std::deque<ReadBack> m_read_backs;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGEEDGES_H_
