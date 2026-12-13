#include "kernel/semaphore.h"
#include "libs/errno.h"

#include <gtest/gtest.h>

#include <chrono>
#include <latch>
#include <limits>
#include <thread>

namespace {

using namespace Libs::LibKernel;
using namespace Libs::LibKernel::Semaphore;

constexpr auto QUEUE_TIME = std::chrono::milliseconds(50);

KernelSema Create(uint32_t attr, int count, int max) {
	KernelSema sema = nullptr;
	EXPECT_EQ(KernelCreateSema(&sema, "test", attr, count, max, nullptr), OK);
	return sema;
}

struct Waiter {
	Waiter(KernelSema sema, int need, KernelUseconds micros)
	    : timeout(micros), thread([this, sema, need] {
		      running.count_down();
		      ret = KernelWaitSema(sema, need, &timeout);
	      }) {
		running.wait();
		std::this_thread::sleep_for(QUEUE_TIME);
	}

	int Join() {
		thread.join();
		return ret;
	}

	int            ret = KERNEL_ERROR_EAGAIN;
	KernelUseconds timeout;
	std::latch     running {1};
	std::thread    thread;
};

TEST(KernelSemaphore, SignalStopsAtAWaiterThatNeedsMore) {
	for (uint32_t attr: {0u, 1u, 2u}) {
		auto*  sema = Create(attr, 0, 10);
		Waiter first(sema, 3, 2000000);
		Waiter second(sema, 1, 2000000);
		EXPECT_EQ(KernelSignalSema(sema, 1), OK);
		EXPECT_EQ(KernelPollSema(sema, 1), OK);
		EXPECT_EQ(KernelSignalSema(sema, 2), OK);
		EXPECT_EQ(KernelSignalSema(sema, 3), OK);
		EXPECT_EQ(first.Join(), OK);
		EXPECT_EQ(second.Join(), OK);
		EXPECT_EQ(KernelPollSema(sema, 2), KERNEL_ERROR_EBUSY);
		EXPECT_EQ(KernelPollSema(sema, 1), OK);
		EXPECT_EQ(KernelDeleteSema(sema), OK);
	}
}

TEST(KernelSemaphore, ATimedOutWaiterLeavesTheNextOneAsleep) {
	auto*  sema = Create(1, 0, 10);
	Waiter first(sema, 3, 500000);
	Waiter second(sema, 1, 1000000);
	EXPECT_EQ(KernelSignalSema(sema, 1), OK);
	EXPECT_EQ(first.Join(), KERNEL_ERROR_ETIMEDOUT);
	EXPECT_EQ(second.Join(), KERNEL_ERROR_ETIMEDOUT);
	EXPECT_EQ(KernelPollSema(sema, 1), OK);
	EXPECT_EQ(KernelDeleteSema(sema), OK);
}

TEST(KernelSemaphore, SignalRejectsCountsOutsideItsRange) {
	auto* sema = Create(0, 2, 3);
	for (int count: {0, -1, 2, std::numeric_limits<int>::max()}) {
		EXPECT_EQ(KernelSignalSema(sema, count), KERNEL_ERROR_EINVAL) << count;
	}
	EXPECT_EQ(KernelPollSema(sema, 3), KERNEL_ERROR_EBUSY);
	EXPECT_EQ(KernelPollSema(sema, 2), OK);
	EXPECT_EQ(KernelDeleteSema(sema), OK);
}

} // namespace
