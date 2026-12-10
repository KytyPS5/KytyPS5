#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>

namespace Libs::Graphics {

// Queries no dump has read yet; past them a draw counts one sample.
constexpr uint32_t QUERY_COUNT = 16384;
// A query the GPU never ran (draw faulted or dropped between begin and end) stays unavailable
// forever. After this many publishes its samples read as zero and the range is freed.
constexpr uint64_t STALL_LIMIT = 256;

OcclusionQueries::OcclusionQueries(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_scheduler(scheduler) {
	if (!graphics.occlusion_queries_enabled) {
		return;
	}
	m_device = graphics.device;
	const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eOcclusion,
	                                    .queryCount = QUERY_COUNT};
	RequireVulkanSuccess(m_device.createQueryPool(&info, nullptr, &m_pool), "vkCreateQueryPool");
	m_device.resetQueryPool(m_pool, 0, QUERY_COUNT);
	m_results.resize(QUERY_COUNT);
	if (graphics.occlusion_query_precise_enabled) {
		m_control = vk::QueryControlFlagBits::ePrecise;
	}
}

OcclusionQueries::~OcclusionQueries() {
	if (m_pool) {
		m_device.destroyQueryPool(m_pool, nullptr);
	}
}

int32_t OcclusionQueries::BeginQuery(vk::CommandBuffer command) {
	if (m_begun - m_read == QUERY_COUNT) {
		m_uncounted++;
		return -1;
	}
	const auto query = static_cast<uint32_t>(m_begun++ % QUERY_COUNT);
	command.beginQuery(m_pool, query, m_control);
	return static_cast<int32_t>(query);
}

void OcclusionQueries::Dump(uint64_t address) {
	// Begins dump to the results, ends 8 bytes into them.
	if ((address & 8u) == 0) {
		m_open++;
	} else if (m_open != 0) {
		m_open--;
	}
	m_dumps.push_back({address, m_scheduler.CurrentTick(), m_begun, m_uncounted});
}

bool OcclusionQueries::PublishDumps(bool allow_retry) {
	if (m_dumps.empty()) {
		return true;
	}
	// Begins and ends of the same dump pair up, so the last dump carries the newest query range.
	const auto last = m_dumps.back().queries;
	if (last != m_read) {
		m_scheduler.Wait(m_dumps.back().tick);
		// Read every chunk before resetting any. A reset makes its slots unavailable until the
		// draws that use them again, so resetting the first chunk of a wrapped range before the
		// rest arrived would turn a stall into zeroes for samples already read.
		for (uint64_t read = m_read; read < last;) {
			const auto first = static_cast<uint32_t>(read % QUERY_COUNT);
			const auto count =
			    static_cast<uint32_t>(std::min<uint64_t>(last - read, QUERY_COUNT - first));
			const auto result = m_device.getQueryPoolResults(
			    m_pool, first, count, count * sizeof(uint64_t), m_results.data() + first,
			    sizeof(uint64_t), vk::QueryResultFlagBits::e64);
			if (result == vk::Result::eNotReady) {
				// Not a failure: the results are not in yet. Keep the dumps and try on the next
				// publish, so a slow frame does not lose the guest's counters.
				if (allow_retry) {
					if (++m_stalls < STALL_LIMIT) {
						return false;
					}
					LOGF("\tocclusion queries: %u samples still unavailable after %" PRIu64
					     " publishes, counted as zero\n",
					     count, m_stalls);
				} else {
					// The caller releases a label: the GPU ran this dump's tick, so a query still
					// unavailable was never written and counts as zero.
					LOGF("\tocclusion queries: %u samples unavailable at a label, counted as "
					     "zero\n",
					     count);
				}
				std::fill_n(m_results.begin() + first, count, 0);
			}
			RequireVulkanSuccess(result == vk::Result::eNotReady ? vk::Result::eSuccess : result,
			                     "vkGetQueryPoolResults");
			m_stalls = 0;
			read += count;
		}
		for (uint64_t read = m_read; read < last;) {
			const auto first = static_cast<uint32_t>(read % QUERY_COUNT);
			const auto count =
			    static_cast<uint32_t>(std::min<uint64_t>(last - read, QUERY_COUNT - first));
			m_device.resetQueryPool(m_pool, first, count);
			read += count;
		}
	}
	for (const auto& dump: m_dumps) {
		for (; m_read < dump.queries; m_read++) {
			m_samples += m_results[m_read % QUERY_COUNT];
		}
		WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(dump.address),
		                   m_samples + dump.uncounted, (dump.address & 8u) == 0);
	}
	m_dumps.clear();
	return true;
}

} // namespace Libs::Graphics
