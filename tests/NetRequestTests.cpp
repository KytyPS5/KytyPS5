#include "common/abi.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "kernel/eventQueue.h"
#include "loader/symbolDatabase.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <latch>
#include <thread>
#include <vector>

namespace Libs::LibHttp2 {
void InitNet_1_Http2(Loader::SymbolDatabase* symbols);
}

namespace Libs::LibNpWebApi2 {
void InitNet_1_NpWebApi2(Loader::SymbolDatabase* symbols);
}

namespace Libs::LibKernel::EventQueue {
int KYTY_SYSV_ABI KernelTriggerUserEvent(KernelEqueue, int, void*) {
	return 0;
}
}

namespace {

constexpr int THREADS = 4;
constexpr int ROUNDS  = 50000;

constexpr int HTTP2_ERROR_INVALID_ID         = static_cast<int>(0x817B1100);
constexpr int HTTP2_ERROR_BEFORE_SEND        = static_cast<int>(0x817B1065);
constexpr int NP_WEBAPI2_ERROR_NOT_SIGNED_IN = static_cast<int>(0x80553407);

template <typename T>
T Find(void (*init)(Loader::SymbolDatabase*), const char* nid) {
	Loader::SymbolDatabase symbols;
	init(&symbols);
	return reinterpret_cast<T>(symbols.FindByNid(nid, Loader::SymbolType::Func)->vaddr);
}

template <typename T>
T FindHttp2(const char* nid) {
	return Find<T>(Libs::LibHttp2::InitNet_1_Http2, nid);
}

template <typename T>
T FindWebApi2(const char* nid) {
	return Find<T>(Libs::LibNpWebApi2::InitNet_1_NpWebApi2, nid);
}

struct Http2Api {
	int(KYTY_SYSV_ABI* init)(int, int, size_t, int) =
	    FindHttp2<int(KYTY_SYSV_ABI*)(int, int, size_t, int)>("3JCe3lCbQ8A");
	int(KYTY_SYSV_ABI* term)(int) = FindHttp2<int(KYTY_SYSV_ABI*)(int)>("YiBUtz-pGkc");
	int(KYTY_SYSV_ABI* create_template)(int, const char*, int, int) =
	    FindHttp2<int(KYTY_SYSV_ABI*)(int, const char*, int, int)>("+wCt7fCijgk");
	int(KYTY_SYSV_ABI* delete_template)(int) =
	    FindHttp2<int(KYTY_SYSV_ABI*)(int)>("pDom5-078DA");
	int(KYTY_SYSV_ABI* create_request)(int, const char*, const char*, uint64_t) =
	    FindHttp2<int(KYTY_SYSV_ABI*)(int, const char*, const char*, uint64_t)>("mmyOCxQMVYQ");
	int(KYTY_SYSV_ABI* delete_request)(int) =
	    FindHttp2<int(KYTY_SYSV_ABI*)(int)>("c8D9qIjo8EY");
	int(KYTY_SYSV_ABI* add_header)(int, const char*, const char*, uint32_t) =
	    FindHttp2<int(KYTY_SYSV_ABI*)(int, const char*, const char*, uint32_t)>("nrPfOE8TQu0");
	int(KYTY_SYSV_ABI* get_status)(int, int*) =
	    FindHttp2<int(KYTY_SYSV_ABI*)(int, int*)>("9XYJwCf3lEA");
};

struct WebApi2Api {
	int(KYTY_SYSV_ABI* create_request)(int, const char*, const char*, const char*, const void*,
	                                   int64_t*) =
	    FindWebApi2<int(KYTY_SYSV_ABI*)(int, const char*, const char*, const char*, const void*,
	                                    int64_t*)>("3EI-OSJ65Xc");
	int(KYTY_SYSV_ABI* send_request)(int64_t, const void*, size_t, void*) =
	    FindWebApi2<int(KYTY_SYSV_ABI*)(int64_t, const void*, size_t, void*)>("lQOCF84lvzw");
	int(KYTY_SYSV_ABI* delete_request)(int64_t) =
	    FindWebApi2<int(KYTY_SYSV_ABI*)(int64_t)>("vvzWO-DvG1s");
};

template <typename F>
int CountFailures(F round) {
	std::atomic_int          failures = 0;
	std::latch               start(THREADS);
	std::vector<std::thread> threads;
	for (int i = 0; i < THREADS; i++) {
		threads.emplace_back([&] {
			start.arrive_and_wait();
			for (int n = 0; n < ROUNDS; n++) {
				failures += round() ? 0 : 1;
			}
		});
	}
	for (auto& thread: threads) {
		thread.join();
	}
	return failures;
}

TEST(NetRequests, Http2RequestsOfSeveralThreads) {
	const Http2Api http2;
	const int context = http2.init(1, 1, 0x10000, 16);
	const int tmpl    = http2.create_template(context, "agent", 3, 0);

	EXPECT_EQ(CountFailures([&] {
		          const int request = http2.create_request(tmpl, "GET", "https://localhost", 0);
		          int       status  = 0;
		          const int added   = http2.add_header(request, "name", "value", 0);
		          const int result  = http2.get_status(request, &status);
		          const int deleted = http2.delete_request(request);
		          return added == 0 && result == HTTP2_ERROR_BEFORE_SEND && deleted == 0;
	          }),
	          0);

	EXPECT_EQ(http2.term(context), 0);
}

TEST(NetRequests, Http2RequestUsedWhileItsTemplateIsDeleted) {
	const Http2Api                 http2;
	const int                      context = http2.init(1, 1, 0x10000, 16);
	std::array<std::atomic_int, 4> requests {};
	std::atomic_bool               stop     = false;
	std::atomic_int                failures = 0;

	std::thread owner([&] {
		for (int n = 0; n < ROUNDS; n++) {
			const int tmpl = http2.create_template(context, "agent", 3, 0);
			for (auto& request: requests) {
				request = http2.create_request(tmpl, "GET", "https://localhost", 0);
			}
			failures += http2.delete_template(tmpl) == 0 ? 0 : 1;
		}
		stop = true;
	});
	std::vector<std::thread> users;
	for (int i = 1; i < THREADS; i++) {
		users.emplace_back([&] {
			while (!stop) {
				for (auto& request: requests) {
					int       status = 0;
					const int added  = http2.add_header(request, "name", "value", 0);
					const int result = http2.get_status(request, &status);
					if ((added != 0 && added != HTTP2_ERROR_INVALID_ID) ||
					    (result != HTTP2_ERROR_BEFORE_SEND && result != HTTP2_ERROR_INVALID_ID)) {
						failures++;
					}
				}
			}
		});
	}
	owner.join();
	for (auto& user: users) {
		user.join();
	}

	EXPECT_EQ(failures, 0);
	EXPECT_EQ(http2.term(context), 0);
}

TEST(NetRequests, WebApi2RequestsOfSeveralThreads) {
	const WebApi2Api webapi2;
	EXPECT_EQ(CountFailures([&] {
		          int64_t request = 0;
		          webapi2.create_request(1, "group", "/v1/path", "GET", nullptr, &request);
		          const int result = webapi2.send_request(request, nullptr, 0, nullptr);
		          webapi2.delete_request(request);
		          return result == NP_WEBAPI2_ERROR_NOT_SIGNED_IN;
	          }),
	          0);
}

}

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	Config::Initialize();
	Log::Initialize();
	return RUN_ALL_TESTS();
}
