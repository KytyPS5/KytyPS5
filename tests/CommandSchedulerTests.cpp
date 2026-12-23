#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler)
    : m_context(scheduler.Context()), m_graphics(scheduler.Graphics()) {}
void CommandBuffer::Begin() {}
void CommandBuffer::End() const {}

} // namespace Libs::Graphics

namespace {
using namespace Libs::Graphics;

constexpr int  Rounds     = 20000;
constexpr int  DelaySteps = 400;
constexpr auto Deadline   = std::chrono::seconds(5);

template <typename Handle>
Handle FakeHandle() {
	static int object;
	return reinterpret_cast<Handle>(&object);
}

void Spin(int steps) {
	for (volatile int step = 0; step < steps; step = step + 1) {
	}
}

void WaitFor(const std::atomic<int>& value, int expected, const char* text) {
	const auto until = std::chrono::steady_clock::now() + Deadline;
	while (value.load() < expected) {
		if (std::chrono::steady_clock::now() > until) {
			std::fprintf(stderr, "failed: %s, round %d\n", text, expected);
			std::fflush(stderr);
			std::_Exit(EXIT_FAILURE);
		}
		std::this_thread::yield();
	}
}

void InstallFakeDevice() {
	auto& vulkan             = VULKAN_HPP_DEFAULT_DISPATCHER;
	vulkan.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*,
	                              const VkAllocationCallbacks*, VkSemaphore* semaphore) {
		*semaphore = FakeHandle<VkSemaphore>();
		return VK_SUCCESS;
	};
	vulkan.vkDestroySemaphore = [](VkDevice, VkSemaphore, const VkAllocationCallbacks*) {};
	vulkan.vkGetSemaphoreCounterValue = [](VkDevice, VkSemaphore, uint64_t* value) {
		*value = std::numeric_limits<uint64_t>::max();
		return VK_SUCCESS;
	};
	vulkan.vkCreateCommandPool = [](VkDevice, const VkCommandPoolCreateInfo*,
	                                const VkAllocationCallbacks*, VkCommandPool* pool) {
		*pool = FakeHandle<VkCommandPool>();
		return VK_SUCCESS;
	};
	vulkan.vkDestroyCommandPool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {};
	vulkan.vkAllocateCommandBuffers = [](VkDevice, const VkCommandBufferAllocateInfo* info,
	                                     VkCommandBuffer* buffers) {
		std::fill_n(buffers, info->commandBufferCount, FakeHandle<VkCommandBuffer>());
		return VK_SUCCESS;
	};
	vulkan.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) {
		return VK_SUCCESS;
	};
}

struct Device {
	alignas(std::max_align_t) std::byte context[sizeof(std::max_align_t)] {};
	GraphicContext graphics;
	HW::Context    registers;
	HW::UserConfig user_config;
	HW::Shader     shaders;

	Device() {
		graphics.queue_family = 0;
		graphics.queue        = FakeHandle<VkQueue>();
	}
	RenderContext& Context() { return reinterpret_cast<RenderContext&>(context); }
};

void CheckShutdownWakesPriorityThread(Device& device) {
	std::atomic<int> finished {0};
	std::jthread     owner([&] {
        for (int round = 1; round <= Rounds; round++) {
            CommandScheduler scheduler(device.Context(), device.graphics);
            scheduler.Begin(device.registers, device.user_config, device.shaders);
            std::atomic_bool ran {false};
            scheduler.DeferPriorityOperation([&ran] {
                ran = true;
                Spin(DelaySteps);
            });
            while (!ran) {
            }
            Spin(DelaySteps / 2 + round % (DelaySteps * 2));
            scheduler.Shutdown();
            finished = round;
        }
    });
	for (int round = 1; round <= Rounds; round++) {
		WaitFor(finished, round, "a shutdown returns");
	}
}

void CheckPriorityOperationReachesItsThread(Device& device) {
	CommandScheduler scheduler(device.Context(), device.graphics);
	scheduler.Begin(device.registers, device.user_config, device.shaders);
	std::atomic<int> queued {0};
	std::atomic<int> ran {0};
	std::atomic<int> returned {0};
	std::jthread     waiter([&] {
        for (int round = 1; round <= Rounds; round++) {
            while (queued.load() != round) {
            }
            Spin(round % DelaySteps);
            scheduler.WaitPriorityOperations(scheduler.CurrentTick());
            returned = round;
        }
    });
	for (int round = 1; round <= Rounds; round++) {
		Spin(DelaySteps);
		queued = round;
		Spin(DelaySteps / 2);
		scheduler.DeferPriorityOperation([&ran, round] { ran = round; });
		WaitFor(ran, round, "a priority operation runs");
		WaitFor(returned, round, "a waiter of a priority operation returns");
	}
}
} // namespace

int main() {
	InstallFakeDevice();
	Device device;
	CheckShutdownWakesPriorityThread(device);
	CheckPriorityOperationReachesItsThread(device);
	std::puts("Command scheduler tests passed");
}
