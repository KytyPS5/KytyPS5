#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "common/timer.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

namespace LibKernel = Libs::LibKernel;

void* KYTY_SYSV_ABI ReturnNull(void*) {
	return nullptr;
}

TEST(KernelThread, SleepEndsAtItsDeadline) {
	const auto start = Common::SteadyNs();
	EXPECT_EQ(LibKernel::KernelUsleep(1000000), 0);
	const auto elapsed = Common::SteadyNs() - start;
	EXPECT_GE(elapsed, 1000000000u);
	EXPECT_LT(elapsed, 1004000000u);
}

TEST(KernelThread, PosixSoloschedAttributeRoundTrips) {
	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), 0);
	int solosched = 0;
	EXPECT_EQ(Libs::Posix::pthread_attr_setsolosched_np(&attr, 1), 0);
	EXPECT_EQ(LibKernel::PthreadAttrGetsolosched(&attr, &solosched), 0);
	EXPECT_EQ(solosched, 1);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), 0);
}

TEST(KernelThread, ThreadsWithoutACpuSetTakeTheCreatorsCpus) {
	LibKernel::KernelCpumask mask = 0;
	EXPECT_EQ(LibKernel::PthreadGetaffinity(LibKernel::PthreadSelf(), &mask), 0);
	EXPECT_EQ(mask, 0x1fffu);

	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), 0);
	EXPECT_EQ(LibKernel::PthreadAttrGetaffinity(&attr, &mask), 0);
	EXPECT_EQ(mask, ~LibKernel::KernelCpumask {0});

	ASSERT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x24), 0);
	const auto child_affinity = [&mask](const LibKernel::PthreadAttr* child_attr) {
		LibKernel::Pthread thread = nullptr;
		EXPECT_EQ(LibKernel::PthreadCreate(&thread, child_attr, ReturnNull, nullptr, "Affinity"), 0);
		EXPECT_EQ(LibKernel::PthreadGetaffinity(thread, &mask), 0);
		EXPECT_EQ(LibKernel::PthreadJoin(thread, nullptr), 0);
		return mask;
	};
	EXPECT_EQ(child_affinity(&attr), 0x24u);
	EXPECT_EQ(child_affinity(nullptr), 0x24u);
	ASSERT_EQ(LibKernel::PthreadAttrSetaffinity(&attr, 0x3), 0);
	EXPECT_EQ(child_affinity(&attr), 0x3u);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), 0);
	EXPECT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x1fff), 0);
}

struct Broadcast {
	LibKernel::PthreadMutex mutex   = nullptr;
	LibKernel::PthreadCond  cond    = nullptr;
	int                     waiting = 0;
	std::atomic_int         woken   = 0;
};

void* KYTY_SYSV_ABI WaitForBroadcast(void* arg) {
	auto* broadcast = static_cast<Broadcast*>(arg);
	LibKernel::PthreadMutexLock(&broadcast->mutex);
	broadcast->waiting++;
	LibKernel::PthreadCondWait(&broadcast->cond, &broadcast->mutex);
	LibKernel::PthreadMutexUnlock(&broadcast->mutex);
	broadcast->woken++;
	return nullptr;
}

std::vector<std::unique_ptr<uint8_t[]>> OverwriteFreedMemory() {
	std::vector<std::unique_ptr<uint8_t[]>> blocks;
	for (size_t size = 320; size <= 448; size += 16) {
		for (int i = 0; i < 128; i++) {
			blocks.push_back(std::make_unique<uint8_t[]>(size));
			std::memset(blocks.back().get(), 0xff, size);
		}
	}
	return blocks;
}

TEST(KernelThread, AConditionCanBeDestroyedRightAfterABroadcast) {
	constexpr int THREADS   = 32;
	auto*         broadcast = new Broadcast;
	ASSERT_EQ(LibKernel::PthreadMutexInit(&broadcast->mutex, nullptr, nullptr), 0);
	ASSERT_EQ(LibKernel::PthreadCondInit(&broadcast->cond, nullptr, nullptr), 0);

	std::array<LibKernel::Pthread, THREADS> threads {};
	for (auto& thread: threads) {
		ASSERT_EQ(LibKernel::PthreadCreate(&thread, nullptr, WaitForBroadcast, broadcast, "Waiter"), 0);
	}
	LibKernel::PthreadMutexLock(&broadcast->mutex);
	while (broadcast->waiting != THREADS) {
		LibKernel::PthreadMutexUnlock(&broadcast->mutex);
		std::this_thread::yield();
		LibKernel::PthreadMutexLock(&broadcast->mutex);
	}
	EXPECT_EQ(LibKernel::PthreadCondBroadcast(&broadcast->cond), 0);
	EXPECT_EQ(LibKernel::PthreadCondDestroy(&broadcast->cond), 0);
	const auto blocks = OverwriteFreedMemory();
	LibKernel::PthreadMutexUnlock(&broadcast->mutex);

	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
	while (broadcast->woken != THREADS && std::chrono::steady_clock::now() < deadline) {
		std::this_thread::yield();
	}
	ASSERT_EQ(broadcast->woken, THREADS);

	for (auto* thread: threads) {
		EXPECT_EQ(LibKernel::PthreadJoin(thread, nullptr), 0);
	}
	EXPECT_EQ(LibKernel::PthreadMutexDestroy(&broadcast->mutex), 0);
	delete broadcast;
}

} // namespace

int main(int argc, char** argv) {
	Common::InitializeThreads();
	Common::Subsystems subsystems;
	subsystems.Initialize<Config::Lifecycle>();
	subsystems.Initialize<Log::Lifecycle>();
	// Guest threads allocate their TLS in guest memory.
	subsystems.Initialize<LibKernel::Memory::Lifecycle>();
	LibKernel::Initialize();
	LibKernel::PthreadInitSelfForMainThread();
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
