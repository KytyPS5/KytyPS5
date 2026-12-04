#include "common/abi.h"
#include "libs/errno.h"
#include "libs/network.h"
#include "loader/symbolDatabase.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace Libs::LibNet {
void InitNet_1_Net(Loader::SymbolDatabase *symbols);
}

namespace Libs::LibSsl {
void InitNet_1_Ssl(Loader::SymbolDatabase *symbols);
}

namespace {

namespace Network = Libs::Network;
using Network::Net::NetResolverInfo;

using StartNtoa = int(KYTY_SYSV_ABI *)(int, const char *, uint32_t *, int, int,
                                       int);
using StartNtoaMultipleRecords = int(KYTY_SYSV_ABI *)(int, const char *,
                                                      NetResolverInfo *, int,
                                                      int, int);
using SslGetMemoryPoolStats =
    int(KYTY_SYSV_ABI *)(int, Network::Net::NetMemoryPoolStats *);
using NetErrnoLoc = int *(KYTY_SYSV_ABI *)();
using NetSocketAbort = int(KYTY_SYSV_ABI *)(int, int);
using NetConnect = int(KYTY_SYSV_ABI *)(int, const void *, uint32_t);
using NetAccept = int(KYTY_SYSV_ABI *)(int, void *, uint32_t *);
using NetSend = int(KYTY_SYSV_ABI *)(int, const void *, size_t, int);
using NetRecv = int(KYTY_SYSV_ABI *)(int, void *, size_t, int);
using NetRecvfrom = int(KYTY_SYSV_ABI *)(int, void *, size_t, int, void *,
                                         uint32_t *);
using NetEpollWait = int(KYTY_SYSV_ABI *)(int, Network::Net::NetEpollEvent *,
                                          int, int);

int AbortOnceBlocked(NetSocketAbort socket_abort, int s, int flags,
                     const std::atomic<bool> &entered) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!entered.load(std::memory_order_acquire) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  int result = Network::NET_ERROR_ENOTBLK;
  while (std::chrono::steady_clock::now() < deadline) {
    result = socket_abort(s, flags);
    if (result != Network::NET_ERROR_ENOTBLK) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return result;
}

std::array<int, 2> CreateLoopbackTcpPair() {
  namespace Net = Network::Net;
  std::array<uint8_t, 16> address{16, 2, 0, 0, 127, 0, 0, 1};
  const int listener = Net::Socket(2, 1, 0);
  EXPECT_GE(listener, 0);
  EXPECT_EQ(Net::Bind(listener, address.data(), address.size()), 0);
  EXPECT_EQ(Net::Listen(listener, 1), 0);
  uint32_t address_size = static_cast<uint32_t>(address.size());
  EXPECT_EQ(Net::Getsockname(listener, address.data(), &address_size), 0);
  const int client = Net::Socket(2, 1, 0);
  EXPECT_GE(client, 0);
  EXPECT_EQ(Net::Connect(client, address.data(), address_size), 0);
  const int server = Net::Accept(listener, nullptr, nullptr);
  EXPECT_GE(server, 0);
  EXPECT_EQ(Net::SocketClose(listener), 0);
  return {server, client};
}

class NetResolverTest : public testing::Test {
protected:
  void SetUp() override {
    Libs::LibNet::InitNet_1_Net(&symbols);
    ntoa = Function<StartNtoa>("Nd91WaWmG2w");
    multiple = Function<StartNtoaMultipleRecords>("RCCY01Xd+58");
    ASSERT_NE(ntoa, nullptr);
    ASSERT_NE(multiple, nullptr);
    Network::Initialize();
    rid = Network::Net::NetResolverCreate(
        "resolver", Network::Net::NetPoolCreate("net", 0x10000, 0), 0);
    ASSERT_GE(rid, 0);
  }

  void TearDown() override { Network::Shutdown(); }

  template <typename T> T Function(const char *nid) const {
    const auto *record = symbols.FindByNid(nid, Loader::SymbolType::Func);
    return record != nullptr ? reinterpret_cast<T>(record->vaddr) : nullptr;
  }

  Loader::SymbolDatabase symbols;
  StartNtoa ntoa = nullptr;
  StartNtoaMultipleRecords multiple = nullptr;
  int rid = -1;
};

TEST_F(NetResolverTest, MultipleRecordsStoresAddressLiteral) {
  NetResolverInfo info;
  std::memset(&info, 0xff, sizeof(info));
  ASSERT_EQ(multiple(rid, "10.1.2.3", &info, 0, 0, 0), 0);

  NetResolverInfo expected{};
  expected.addrs[0].addr = 0x0302010au;
  expected.addrs[0].af = 2;
  expected.records = 1;
  expected.dns4records = 1;
  EXPECT_EQ(std::memcmp(&info, &expected, sizeof(info)), 0);
}

TEST_F(NetResolverTest, MultipleRecordsResolvesHostName) {
  NetResolverInfo info{};
  ASSERT_EQ(multiple(rid, "localhost", &info, 0, 0, 0), 0);
  ASSERT_GE(info.records, 1);
  EXPECT_LE(info.records, 10);
  EXPECT_GE(info.dns4records, info.records);
  EXPECT_EQ(info.addrs[0].addr, 0x0100007fu);
  for (int i = 0; i < info.records; i++) {
    EXPECT_EQ(info.addrs[i].af, 2);
  }
}

TEST_F(NetResolverTest, MultipleRecordsRejectsBadArguments) {
  NetResolverInfo info{};
  EXPECT_EQ(multiple(rid, "10.1.2.3", nullptr, 0, 0, 0),
            Network::NET_ERROR_EINVAL);
  EXPECT_EQ(multiple(rid, nullptr, &info, 0, 0, 0), Network::NET_ERROR_EINVAL);
  EXPECT_EQ(multiple(rid + 1, "10.1.2.3", &info, 0, 0, 0),
            Network::NET_ERROR_EBADF);
}

TEST_F(NetResolverTest, NtoaStoresFirstAddress) {
  uint32_t addr = 0;
  ASSERT_EQ(ntoa(rid, "10.1.2.3", &addr, 0, 0, 0), 0);
  EXPECT_EQ(addr, 0x0302010au);
  ASSERT_EQ(ntoa(rid, "localhost", &addr, 0, 0, 0), 0);
  EXPECT_EQ(addr, 0x0100007fu);
}

TEST_F(NetResolverTest, BooleanSocketOptions) {
  const auto check = [](int family, int level, int option) {
    const int s = Network::Net::Socket(family, 1, 6);
    ASSERT_GE(s, 0);
    for (const int enabled : {1, 0}) {
      EXPECT_EQ(Network::Net::Setsockopt(s, level, option, &enabled, sizeof(enabled)), 0);
      int value = -1;
      uint32_t length = sizeof(value);
      EXPECT_EQ(Network::Net::Getsockopt(s, level, option, &value, &length), 0);
      EXPECT_EQ(value != 0, enabled != 0);
    }
    EXPECT_EQ(Network::Net::SocketClose(s), 0);
  };
  check(2, 0xffff, 0x4); // SO_REUSEADDR
  check(28, 41, 27);     // IPV6_V6ONLY
}

TEST_F(NetResolverTest, SslMemoryPoolStatsReportInitPoolSize) {
  Libs::LibSsl::InitNet_1_Ssl(&symbols);
  const auto get_stats = Function<SslGetMemoryPoolStats>("-PoIzr3PEk0");
  ASSERT_NE(get_stats, nullptr);
  const int ssl = Network::Ssl::SslInit(0x24000);
  Network::Net::NetMemoryPoolStats stats;
  std::memset(&stats, 0xff, sizeof(stats));
  ASSERT_EQ(get_stats(ssl, &stats), 0);
  EXPECT_EQ(stats.pool_size, 0x24000u);
  EXPECT_EQ(stats.max_inuse_size, 0u);
  EXPECT_EQ(stats.current_inuse_size, 0u);
  EXPECT_EQ(stats.reserved, 0);
  ASSERT_EQ(Network::Ssl::SslTerm(ssl), 0);
  EXPECT_EQ(get_stats(ssl, nullptr), Network::SSL_ERROR_INVALID_VALUE);
  EXPECT_EQ(get_stats(ssl, &stats), Network::SSL_ERROR_INVALID_ID);
  EXPECT_EQ(stats.pool_size, 0u);
}

TEST_F(NetResolverTest, SocketAbortRejectsInvalidSocketAndFlags) {
  const auto socket_abort = Function<NetSocketAbort>("zJGf8xjFnQE");
  const auto net_errno = Function<NetErrnoLoc>("HQOwnfMGipQ");
  ASSERT_NE(socket_abort, nullptr);
  ASSERT_NE(net_errno, nullptr);

  EXPECT_EQ(socket_abort(-1, 0), Network::NET_ERROR_EBADF);
  EXPECT_EQ(*net_errno(), Libs::Posix::POSIX_EBADF);

  const int s = Network::Net::Socket(2, 2, 0);
  ASSERT_GE(s, 0);
  EXPECT_EQ(socket_abort(s, 0x8), Network::NET_ERROR_EINVAL);
  EXPECT_EQ(*net_errno(), Libs::Posix::POSIX_EINVAL);
  EXPECT_EQ(socket_abort(s, 0), Network::NET_ERROR_ENOTBLK);
  EXPECT_EQ(*net_errno(), Libs::Posix::POSIX_ENOTBLK);
  ASSERT_EQ(Network::Net::SocketClose(s), 0);

  EXPECT_EQ(socket_abort(s, 0), Network::NET_ERROR_EBADF);
  EXPECT_EQ(*net_errno(), Libs::Posix::POSIX_EBADF);
}

TEST_F(NetResolverTest, SocketAbortPreservationDoesNotDropQueuedData) {
  const auto socket_abort = Function<NetSocketAbort>("zJGf8xjFnQE");
  const auto net_errno = Function<NetErrnoLoc>("HQOwnfMGipQ");
  const auto net_recv = Function<NetRecv>("9wO9XrMsNhc");
  const auto net_send = Function<NetSend>("beRjXBn-z+o");
  ASSERT_NE(socket_abort, nullptr);
  ASSERT_NE(net_errno, nullptr);
  ASSERT_NE(net_recv, nullptr);
  ASSERT_NE(net_send, nullptr);

  const auto [reader, writer] = CreateLoopbackTcpPair();
  ASSERT_EQ(net_send(writer, "abc", 3, 0), 3);

  // RCV_PRESERVATION interrupts the next receive without dropping queued bytes.
  EXPECT_EQ(socket_abort(reader, 0x1), OK);
  char buf[4]{};
  EXPECT_EQ(net_recv(reader, buf, 3, 0), Network::NET_ERROR_EINTR);
  EXPECT_EQ(*net_errno(), Libs::Posix::POSIX_EINTR);
  EXPECT_EQ(net_recv(reader, buf, 3, 0x40 /* MSG_WAITALL */), 3);
  EXPECT_EQ(std::memcmp(buf, "abc", 3), 0);

  // SND_PRESERVATION interrupts the next send once, then sending works again.
  EXPECT_EQ(socket_abort(writer, 0x2), OK);
  EXPECT_EQ(net_send(writer, "x", 1, 0), Network::NET_ERROR_EINTR);
  EXPECT_EQ(*net_errno(), Libs::Posix::POSIX_EINTR);
  EXPECT_EQ(net_send(writer, "x", 1, 0), 1);
  char ch = 0;
  EXPECT_EQ(net_recv(reader, &ch, 1, 0), 1);
  EXPECT_EQ(ch, 'x');

  EXPECT_EQ(Network::Net::SocketClose(reader), OK);
  EXPECT_EQ(Network::Net::SocketClose(writer), OK);
}

TEST_F(NetResolverTest, SocketAbortWakesBlockedTcpAndUdpReceives) {
  const auto socket_abort = Function<NetSocketAbort>("zJGf8xjFnQE");
  const auto net_recv = Function<NetRecv>("9wO9XrMsNhc");
  const auto net_recvfrom = Function<NetRecvfrom>("304ooNZxWDY");
  const auto net_send = Function<NetSend>("beRjXBn-z+o");
  ASSERT_NE(socket_abort, nullptr);
  ASSERT_NE(net_recv, nullptr);
  ASSERT_NE(net_recvfrom, nullptr);
  ASSERT_NE(net_send, nullptr);

  // Blocked TCP recv wakes with EINTR and leaves the socket usable.
  const auto [reader, writer] = CreateLoopbackTcpPair();
  std::atomic<bool> entered{false};
  std::atomic<int> abort_result{1};
  std::thread aborter([&] {
    abort_result.store(AbortOnceBlocked(socket_abort, reader, 0, entered));
  });
  const auto tcp_start = std::chrono::steady_clock::now();
  char buf[4]{};
  entered.store(true, std::memory_order_release);
  EXPECT_EQ(net_recv(reader, buf, sizeof(buf), 0), Network::NET_ERROR_EINTR);
  EXPECT_LT(std::chrono::steady_clock::now() - tcp_start,
            std::chrono::seconds(2));
  aborter.join();
  EXPECT_EQ(abort_result.load(), OK);

  ASSERT_EQ(net_send(writer, "ok", 2, 0), 2);
  EXPECT_EQ(net_recv(reader, buf, 2, 0x40), 2);
  EXPECT_EQ(std::memcmp(buf, "ok", 2), 0);
  EXPECT_EQ(Network::Net::SocketClose(reader), OK);
  EXPECT_EQ(Network::Net::SocketClose(writer), OK);

  // Blocked UDP recvfrom wakes with EINTR.
  const int udp = Network::Net::Socket(2, 2, 0);
  ASSERT_GE(udp, 0);
  std::array<uint8_t, 16> addr{16, 2, 0, 0, 127, 0, 0, 1};
  ASSERT_EQ(Network::Net::Bind(udp, addr.data(), addr.size()), 0);
  entered.store(false, std::memory_order_release);
  abort_result.store(1);
  std::thread udp_aborter([&] {
    abort_result.store(AbortOnceBlocked(socket_abort, udp, 0, entered));
  });
  const auto udp_start = std::chrono::steady_clock::now();
  std::array<uint8_t, 16> peer{};
  uint32_t peer_len = static_cast<uint32_t>(peer.size());
  entered.store(true, std::memory_order_release);
  EXPECT_EQ(net_recvfrom(udp, buf, sizeof(buf), 0, peer.data(), &peer_len),
            Network::NET_ERROR_EINTR);
  EXPECT_LT(std::chrono::steady_clock::now() - udp_start,
            std::chrono::seconds(2));
  udp_aborter.join();
  EXPECT_EQ(abort_result.load(), OK);
  EXPECT_EQ(Network::Net::SocketClose(udp), OK);
}

TEST_F(NetResolverTest, SocketAbortWakesBlockedAcceptAndPreservesConnect) {
  const auto socket_abort = Function<NetSocketAbort>("zJGf8xjFnQE");
  const auto net_accept = Function<NetAccept>("PIWqhn9oSxc");
  const auto net_connect = Function<NetConnect>("OXXX4mUk3uk");
  ASSERT_NE(socket_abort, nullptr);
  ASSERT_NE(net_accept, nullptr);
  ASSERT_NE(net_connect, nullptr);

  std::array<uint8_t, 16> address{16, 2, 0, 0, 127, 0, 0, 1};
  const int listener = Network::Net::Socket(2, 1, 0);
  ASSERT_GE(listener, 0);
  ASSERT_EQ(Network::Net::Bind(listener, address.data(), address.size()), 0);
  ASSERT_EQ(Network::Net::Listen(listener, 1), 0);
  uint32_t address_size = static_cast<uint32_t>(address.size());
  ASSERT_EQ(Network::Net::Getsockname(listener, address.data(), &address_size),
            0);

  std::atomic<bool> entered{false};
  std::atomic<int> abort_result{1};
  std::thread aborter([&] {
    abort_result.store(AbortOnceBlocked(socket_abort, listener, 0, entered));
  });
  const auto start = std::chrono::steady_clock::now();
  entered.store(true, std::memory_order_release);
  EXPECT_EQ(net_accept(listener, nullptr, nullptr), Network::NET_ERROR_EINTR);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
  aborter.join();
  EXPECT_EQ(abort_result.load(), OK);

  // SND_PRESERVATION interrupts the next connect once, then connecting works.
  const int client = Network::Net::Socket(2, 1, 0);
  ASSERT_GE(client, 0);
  EXPECT_EQ(socket_abort(client, 0x2), OK);
  EXPECT_EQ(net_connect(client, address.data(), address_size),
            Network::NET_ERROR_EINTR);
  ASSERT_EQ(net_connect(client, address.data(), address_size), 0);
  const int accepted = net_accept(listener, nullptr, nullptr);
  EXPECT_GE(accepted, 0);
  EXPECT_EQ(Network::Net::SocketClose(accepted), OK);
  EXPECT_EQ(Network::Net::SocketClose(client), OK);
  EXPECT_EQ(Network::Net::SocketClose(listener), OK);
}

TEST_F(NetResolverTest, SocketAbortWakesBlockedSendWithPreservationAgain) {
  const auto socket_abort = Function<NetSocketAbort>("zJGf8xjFnQE");
  const auto net_send = Function<NetSend>("beRjXBn-z+o");
  const auto net_recv = Function<NetRecv>("9wO9XrMsNhc");
  ASSERT_NE(socket_abort, nullptr);
  ASSERT_NE(net_send, nullptr);
  ASSERT_NE(net_recv, nullptr);

  const auto [server, client] = CreateLoopbackTcpPair();
  const int small_buf = 16 * 1024;
  (void)Network::Net::Setsockopt(client, 0xffff, 0x1001, &small_buf,
                                 sizeof(small_buf));
  (void)Network::Net::Setsockopt(server, 0xffff, 0x1002, &small_buf,
                                 sizeof(small_buf));

  std::vector<uint8_t> payload(32 * 1024 * 1024, 0x5a);
  std::atomic<int> sent{0};
  std::thread sender([&] {
    sent.store(net_send(client, payload.data(), payload.size(), 0));
  });
  // Wait until at least one byte arrives at the peer so the send has started,
  // then give the loop a brief window to fill the kernel buffers and block.
  const auto wait_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  char probe = 0;
  while (net_recv(server, &probe, 1, 0x82 /* PEEK | DONTWAIT */) != 1 &&
         std::chrono::steady_clock::now() < wait_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(socket_abort(client, 0x4 /* SND_PRESERVATION_AGAIN */), OK);
  sender.join();

  EXPECT_GT(sent.load(), 0);
  EXPECT_LT(sent.load(), static_cast<int>(payload.size()));
  EXPECT_EQ(net_send(client, "x", 1, 0x80 /* MSG_DONTWAIT */),
            Network::NET_ERROR_EINTR);
  EXPECT_NE(net_send(client, "x", 1, 0x80 /* MSG_DONTWAIT */),
            Network::NET_ERROR_EINTR);

  EXPECT_EQ(Network::Net::SocketClose(server), OK);
  EXPECT_EQ(Network::Net::SocketClose(client), OK);
}

TEST_F(NetResolverTest, SocketAbortWakesEpollWaitWithHup) {
  const auto socket_abort = Function<NetSocketAbort>("zJGf8xjFnQE");
  const auto net_epoll_wait = Function<NetEpollWait>("drjIbDbA7UQ");
  ASSERT_NE(socket_abort, nullptr);
  ASSERT_NE(net_epoll_wait, nullptr);

  const int udp = Network::Net::Socket(2, 2, 0);
  ASSERT_GE(udp, 0);
  std::array<uint8_t, 16> self{16, 2, 0, 0, 127, 0, 0, 1};
  ASSERT_EQ(Network::Net::Bind(udp, self.data(), self.size()), 0);
  uint32_t self_len = static_cast<uint32_t>(self.size());
  ASSERT_EQ(Network::Net::Getsockname(udp, self.data(), &self_len), 0);

  const int ep = Network::Net::EpollCreate("abort_ep", 0);
  ASSERT_GE(ep, 0);
  Network::Net::NetEpollEvent reg{};
  reg.events = 0x1; // EPOLLIN
  reg.data.u64 = 7;
  ASSERT_EQ(Network::Net::EpollControl(ep, 1, udp, &reg), 0);

  // No thread is inside EpollWait yet.
  EXPECT_EQ(socket_abort(udp, 0), Network::NET_ERROR_ENOTBLK);

  std::atomic<bool> entered{false};
  std::atomic<int> abort_result{1};
  std::thread aborter([&] {
    abort_result.store(AbortOnceBlocked(socket_abort, udp, 0, entered));
  });
  Network::Net::NetEpollEvent out[2]{};
  const auto start = std::chrono::steady_clock::now();
  entered.store(true, std::memory_order_release);
  ASSERT_EQ(net_epoll_wait(ep, out, 2, 5'000'000), 1);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
  aborter.join();

  EXPECT_EQ(abort_result.load(), OK);
  EXPECT_EQ(out[0].events, 0x10u); // EPOLLHUP
  EXPECT_EQ(out[0].ident, static_cast<uint64_t>(udp));
  EXPECT_EQ(out[0].data.u64, 7u);

  // HUP is delivered once and the registration remains active.
  EXPECT_EQ(net_epoll_wait(ep, out, 2, 10'000), 0);
  const int sender = Network::Net::Socket(2, 2, 0);
  ASSERT_GE(sender, 0);
  ASSERT_EQ(
      Network::Net::Sendto(sender, "hi", 2, 0, self.data(), self_len), 2);
  ASSERT_EQ(net_epoll_wait(ep, out, 2, 1'000'000), 1);
  EXPECT_EQ(out[0].events, 0x1u);
  EXPECT_EQ(out[0].ident, static_cast<uint64_t>(udp));
  EXPECT_EQ(out[0].data.u64, 7u);

  EXPECT_EQ(Network::Net::SocketClose(sender), OK);
  EXPECT_EQ(Network::Net::EpollDestroy(ep), 0);
  EXPECT_EQ(Network::Net::SocketClose(udp), OK);
}

TEST_F(NetResolverTest, StreamPeekWaitAllTimeoutAndCloseRegression) {
  const auto [reader, writer] = CreateLoopbackTcpPair();
#if defined(_WIN32)
  const int timeout_ms = 200;
  ASSERT_EQ(Network::Net::Setsockopt(reader, 0xffff, 0x1006, &timeout_ms,
                                     sizeof(timeout_ms)),
            0);
#endif

  // Fragmented TCP payload with PEEK | WAITALL preserves bytes until consumed.
  ASSERT_EQ(Network::Net::Send(writer, "ab", 2, 0), 2);
  std::thread second_fragment([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(Network::Net::Send(writer, "cdef", 4, 0), 4);
  });
  std::array<char, 8> received{};
  EXPECT_EQ(Network::Net::Recv(reader, received.data(), 6, 0x42), 6);
  EXPECT_EQ(std::memcmp(received.data(), "abcdef", 6), 0);
  second_fragment.join();

  received.fill(0);
  EXPECT_EQ(Network::Net::Recv(reader, received.data(), 6, 0x40), 6);
  EXPECT_EQ(std::memcmp(received.data(), "abcdef", 6), 0);

#if defined(_WIN32)
  // Blocked receive with SO_RCVTIMEO times out promptly.
  char byte = 0;
  const auto before_timeout = std::chrono::steady_clock::now();
  EXPECT_EQ(Network::Net::Recv(reader, &byte, 1, 0), -1);
  EXPECT_LT(std::chrono::steady_clock::now() - before_timeout,
            std::chrono::seconds(2));

  const int long_timeout_ms = 3000;
  ASSERT_EQ(Network::Net::Setsockopt(reader, 0xffff, 0x1006, &long_timeout_ms,
                                     sizeof(long_timeout_ms)),
            0);
#endif

  // SocketClose wakes a blocked receive well before its timeout.
  std::atomic<bool> entered{false};
  std::atomic<int64_t> recv_result{1};
  std::thread receiver([&] {
    char ch = 0;
    entered.store(true, std::memory_order_release);
    recv_result.store(Network::Net::Recv(reader, &ch, 1, 0x42));
  });
  while (!entered.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  const auto before_close = std::chrono::steady_clock::now();
  EXPECT_EQ(Network::Net::SocketClose(reader), OK);
  receiver.join();
  EXPECT_LT(std::chrono::steady_clock::now() - before_close,
            std::chrono::seconds(1));
  EXPECT_LE(recv_result.load(), 0);
  EXPECT_EQ(Network::Net::SocketClose(writer), OK);
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
