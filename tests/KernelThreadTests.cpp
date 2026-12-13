#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "common/timer.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <gtest/gtest.h>

#include <atomic>
#include <thread>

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

template <class T>
uintptr_t HandleValue(T handle) {
	return reinterpret_cast<uintptr_t>(handle);
}

TEST(KernelThread, DestroyedMutexesStayDestroyed) {
	using namespace Libs::LibKernel;
	for (const uintptr_t initializer: {0, 1}) {
		auto mutex = reinterpret_cast<PthreadMutex>(initializer);
		EXPECT_EQ(PthreadMutexDestroy(&mutex), OK);
		EXPECT_EQ(HandleValue(mutex), initializer);
		EXPECT_EQ(PthreadMutexLock(&mutex), OK);
		EXPECT_EQ(PthreadMutexDestroy(&mutex), KERNEL_ERROR_EBUSY);
		EXPECT_EQ(PthreadMutexUnlock(&mutex), OK);
		EXPECT_EQ(PthreadMutexDestroy(&mutex), OK);
		EXPECT_EQ(HandleValue(mutex), 2u);
		EXPECT_EQ(PthreadMutexLock(&mutex), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadMutexTrylock(&mutex), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadMutexUnlock(&mutex), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadMutexDestroy(&mutex), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadMutexInit(&mutex, nullptr, nullptr), OK);
		EXPECT_EQ(PthreadMutexTrylock(&mutex), OK);
		EXPECT_EQ(PthreadMutexUnlock(&mutex), OK);
		EXPECT_EQ(PthreadMutexDestroy(&mutex), OK);
	}
}

TEST(KernelThread, DestroyedConditionVariablesStayDestroyed) {
	using namespace Libs::LibKernel;
	PthreadMutex mutex = nullptr;
	PthreadCond  cond  = nullptr;
	ASSERT_EQ(PthreadMutexLock(&mutex), OK);
	EXPECT_EQ(PthreadCondDestroy(&cond), OK);
	EXPECT_EQ(HandleValue(cond), 0u);
	EXPECT_EQ(PthreadCondSignal(&cond), OK);
	EXPECT_EQ(PthreadCondDestroy(&cond), OK);
	EXPECT_EQ(HandleValue(cond), 1u);
	EXPECT_EQ(PthreadCondSignal(&cond), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadCondBroadcast(&cond), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadCondTimedwait(&cond, &mutex, 1), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadCondDestroy(&cond), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(Libs::Posix::pthread_cond_destroy(&cond), Libs::Posix::POSIX_EINVAL);
	EXPECT_EQ(PthreadCondInit(&cond, nullptr, nullptr), OK);
	EXPECT_EQ(PthreadCondTimedwait(&cond, &mutex, 1), KERNEL_ERROR_ETIMEDOUT);
	EXPECT_EQ(PthreadMutexUnlock(&mutex), OK);
	EXPECT_EQ(PthreadMutexDestroy(&mutex), OK);
	EXPECT_EQ(PthreadCondTimedwait(&cond, &mutex, 1), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadCondDestroy(&cond), OK);
}

TEST(KernelThread, DestroyedRwlocksStayDestroyed) {
	using namespace Libs::LibKernel;
	for (const auto lock: {PthreadRwlockTrywrlock, PthreadRwlockRdlock}) {
		PthreadRwlock rwlock = nullptr;
		EXPECT_EQ(lock(&rwlock), OK);
		EXPECT_EQ(PthreadRwlockDestroy(&rwlock), OK);
		EXPECT_EQ(HandleValue(rwlock), 1u);
		EXPECT_EQ(PthreadRwlockRdlock(&rwlock), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadRwlockWrlock(&rwlock), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadRwlockTryrdlock(&rwlock), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadRwlockTrywrlock(&rwlock), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadRwlockUnlock(&rwlock), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(Libs::Posix::pthread_rwlock_tryrdlock(&rwlock), Libs::Posix::POSIX_EINVAL);
		EXPECT_EQ(Libs::Posix::pthread_rwlock_trywrlock(&rwlock), Libs::Posix::POSIX_EINVAL);
		EXPECT_EQ(PthreadRwlockDestroy(&rwlock), KERNEL_ERROR_EINVAL);
		EXPECT_EQ(PthreadRwlockInit(&rwlock, nullptr, nullptr), OK);
		EXPECT_EQ(PthreadRwlockTrywrlock(&rwlock), OK);
		EXPECT_EQ(PthreadRwlockUnlock(&rwlock), OK);
		EXPECT_EQ(PthreadRwlockDestroy(&rwlock), OK);
	}
}

struct HeldRwlock {
	static constexpr int ROUNDS = 20000;

	void Meet() {
		const int both = (arrived.fetch_add(1) / 2 + 1) * 2;
		while (arrived.load() < both) {
			std::this_thread::yield();
		}
	}

	LibKernel::PthreadRwlock rwlock = nullptr;
	std::atomic<int>         arrived {0};
};

void* KYTY_SYSV_ABI UnlockWhileDestroyed(void* arg) {
	using namespace Libs::LibKernel;
	auto* test = static_cast<HeldRwlock*>(arg);
	for (int round = 0; round < HeldRwlock::ROUNDS; round++) {
		EXPECT_EQ(PthreadRwlockInit(&test->rwlock, nullptr, nullptr), OK);
		EXPECT_EQ(PthreadRwlockRdlock(&test->rwlock), OK);
		test->Meet();
		const int ret = PthreadRwlockUnlock(&test->rwlock);
		EXPECT_TRUE(ret == OK || ret == KERNEL_ERROR_EINVAL) << ret;
		test->Meet();
	}
	return nullptr;
}

TEST(KernelThread, AHeldRwlockCanBeDestroyedDuringItsUnlock) {
	using namespace Libs::LibKernel;
	HeldRwlock test;
	Pthread    thread = nullptr;
	ASSERT_EQ(PthreadCreate(&thread, nullptr, UnlockWhileDestroyed, &test, "holder"), OK);
	for (int round = 0; round < HeldRwlock::ROUNDS; round++) {
		test.Meet();
		EXPECT_EQ(PthreadRwlockDestroy(&test.rwlock), OK);
		test.Meet();
	}
	EXPECT_EQ(PthreadJoin(thread, nullptr), OK);
}

TEST(KernelThread, EmptyLockAttributesAreRejectedOrUseTheDefaults) {
	using namespace Libs::LibKernel;
	PthreadMutexattr  mutex_attr  = nullptr;
	PthreadCondattr   cond_attr   = nullptr;
	PthreadRwlockattr rwlock_attr = nullptr;
	EXPECT_EQ(PthreadMutexattrSettype(&mutex_attr, 1), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadMutexattrSetprotocol(&mutex_attr, 0), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadMutexattrDestroy(&mutex_attr), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadCondattrDestroy(&cond_attr), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadRwlockattrSettype(&rwlock_attr, 1), KERNEL_ERROR_EINVAL);
	int type = 0;
	EXPECT_EQ(PthreadRwlockattrGettype(&rwlock_attr, &type), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadRwlockattrDestroy(&rwlock_attr), KERNEL_ERROR_EINVAL);

	PthreadMutex mutex = nullptr;
	PthreadCond  cond  = nullptr;
	EXPECT_EQ(PthreadMutexInit(&mutex, &mutex_attr, nullptr), OK);
	EXPECT_EQ(PthreadCondInit(&cond, &cond_attr, nullptr), OK);
	EXPECT_EQ(PthreadMutexLock(&mutex), OK);
	EXPECT_EQ(PthreadMutexLock(&mutex), KERNEL_ERROR_EDEADLK);
	EXPECT_EQ(PthreadMutexUnlock(&mutex), OK);
	EXPECT_EQ(PthreadMutexDestroy(&mutex), OK);
	EXPECT_EQ(PthreadCondDestroy(&cond), OK);

	ASSERT_EQ(PthreadMutexattrInit(&mutex_attr), OK);
	EXPECT_EQ(PthreadMutexattrSetprotocol(&mutex_attr, 2), OK);
	EXPECT_EQ(PthreadMutexattrSetprotocol(&mutex_attr, 3), KERNEL_ERROR_EINVAL);
	EXPECT_EQ(PthreadMutexattrDestroy(&mutex_attr), OK);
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
