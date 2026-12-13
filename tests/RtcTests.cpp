#include "common/abi.h"
#include "loader/symbolDatabase.h"

#include <cstdint>
#include <ctime>
#include <gtest/gtest.h>
#include <string>
#include <utility>

namespace Libs::LibRtc {
void InitRtc_1(Loader::SymbolDatabase* symbols);
} // namespace Libs::LibRtc

namespace {

struct RtcDateTime {
	uint16_t year;
	uint16_t month;
	uint16_t day;
	uint16_t hour;
	uint16_t minute;
	uint16_t second;
	uint32_t microsecond;
};

constexpr int RTC_ERROR_INVALID_POINTER = -2135621630;
constexpr int RTC_ERROR_INVALID_VALUE   = -2135621629;
constexpr int RTC_ERROR_INVALID_DAY     = -2135621622;

constexpr uint64_t UNIX_EPOCH_TICKS = 0xdcbffeff2bc000;
constexpr uint64_t TICKS_PER_SECOND = 1000000;

class Rtc: public testing::Test {
protected:
	void SetUp() override { Libs::LibRtc::InitRtc_1(&m_symbols); }

	template <typename F>
	F Find(const char* nid) {
		const auto* symbol = m_symbols.FindByNid(nid, Loader::SymbolType::Func);
		EXPECT_NE(symbol, nullptr);
		return reinterpret_cast<F>(symbol->vaddr);
	}

private:
	Loader::SymbolDatabase m_symbols;
};

TEST_F(Rtc, CalendarQueriesFollowTheGregorianCalendar) {
	const auto check_valid  = Find<int(KYTY_SYSV_ABI*)(const RtcDateTime*)>("lPEBYdVX0XQ");
	const auto day_of_week  = Find<int(KYTY_SYSV_ABI*)(int, int, int)>("CyIK-i4XdgQ");
	const auto is_leap_year = Find<int(KYTY_SYSV_ABI*)(int)>("Ug8pCwQvh0c");
	const auto days_in      = Find<int(KYTY_SYSV_ABI*)(int, int)>("3O7Ln8AqJ1o");

	EXPECT_EQ(is_leap_year(2024), 1);
	EXPECT_EQ(is_leap_year(1900), 0);
	EXPECT_EQ(is_leap_year(2000), 1);
	EXPECT_EQ(days_in(2024, 2), 29);
	EXPECT_EQ(days_in(2023, 2), 28);
	EXPECT_EQ(days_in(2023, 4), 30);
	EXPECT_EQ(days_in(2023, 12), 31);
	// Sunday is 0.
	EXPECT_EQ(day_of_week(2024, 3, 10), 0);
	EXPECT_EQ(day_of_week(1, 1, 1), 1);

	RtcDateTime time {2024, 2, 29, 23, 59, 59, 999999};
	EXPECT_EQ(check_valid(&time), 0);
	time.year = 2023;
	EXPECT_EQ(check_valid(&time), RTC_ERROR_INVALID_DAY);
	time = {2023, 4, 31, 0, 0, 0, 0};
	EXPECT_EQ(check_valid(&time), RTC_ERROR_INVALID_DAY);
	time.day = 0;
	EXPECT_EQ(check_valid(&time), RTC_ERROR_INVALID_DAY);
	time.day = 257;
	EXPECT_EQ(check_valid(&time), RTC_ERROR_INVALID_DAY);
}

TEST_F(Rtc, CurrentTimeQueriesRejectNullOutputs) {
	const auto current_tick  = Find<int(KYTY_SYSV_ABI*)(void*)>("18B2NS1y9UU");
	const auto network_tick  = Find<int(KYTY_SYSV_ABI*)(void*)>("zO9UL3qIINQ");
	const auto current_clock = Find<int(KYTY_SYSV_ABI*)(RtcDateTime*, int)>("8lfvnRMqwEM");
	const auto local_clock   = Find<int(KYTY_SYSV_ABI*)(RtcDateTime*)>("ZPD1YOKI+Kw");

	EXPECT_EQ(current_tick(nullptr), RTC_ERROR_INVALID_POINTER);
	EXPECT_EQ(network_tick(nullptr), RTC_ERROR_INVALID_POINTER);
	EXPECT_EQ(current_clock(nullptr, 0), RTC_ERROR_INVALID_POINTER);
	EXPECT_EQ(local_clock(nullptr), RTC_ERROR_INVALID_POINTER);
}

std::tm LocalTime(std::time_t seconds) {
	std::tm local {};
#ifdef _WIN32
	_localtime64_s(&local, &seconds);
#else
	localtime_r(&seconds, &local);
#endif
	return local;
}

bool SameMinute(const RtcDateTime& time, const std::tm& local) {
	return time.year == local.tm_year + 1900 && time.month == local.tm_mon + 1 &&
	       time.day == local.tm_mday && time.hour == local.tm_hour && time.minute == local.tm_min;
}

TEST_F(Rtc, CurrentLocalClockMatchesTheHostLocalTime) {
	const auto local_clock = Find<int(KYTY_SYSV_ABI*)(RtcDateTime*)>("ZPD1YOKI+Kw");

	RtcDateTime time {};
	const auto  before = std::time(nullptr);
	ASSERT_EQ(local_clock(&time), 0);
	const auto after = std::time(nullptr);
	EXPECT_TRUE(SameMinute(time, LocalTime(before)) || SameMinute(time, LocalTime(after)));
}

using Format      = int(KYTY_SYSV_ABI*)(char*, const uint64_t*, int);
using LocalFormat = int(KYTY_SYSV_ABI*)(char*, const uint64_t*);

uint64_t TickOf(std::time_t seconds) {
	return UNIX_EPOCH_TICKS + static_cast<uint64_t>(seconds) * TICKS_PER_SECOND;
}

std::string Formatted(Format format, uint64_t tick, int minutes) {
	char text[32] {};
	EXPECT_EQ(format(text, &tick, minutes), 0);
	return text;
}

TEST_F(Rtc, Rfc2822CarriesTheWeekdayAndTheZone) {
	const auto format = Find<Format>("eiuobaF-hK4");

	const auto tick = TickOf(1791409385);
	EXPECT_EQ(Formatted(format, tick, 0), "Wed, 07 Oct 2026 21:43:05 +0000");
	EXPECT_EQ(Formatted(format, tick, -240), "Wed, 07 Oct 2026 17:43:05 -0400");
	EXPECT_EQ(Formatted(format, tick, 330), "Thu, 08 Oct 2026 03:13:05 +0530");
	EXPECT_EQ(Formatted(format, tick, -1), "Wed, 07 Oct 2026 21:42:05 -0001");
	EXPECT_EQ(Formatted(format, 0, 0), "Mon, 01 Jan 0001 00:00:00 +0000");

	char text[32] {};
	EXPECT_EQ(format(text, nullptr, 0), 0);
	EXPECT_EQ(std::string(text).size(), 31u);
}

TEST_F(Rtc, DateFormattersRejectWhatTheConsoleRejects) {
	for (const char* nid: {"eiuobaF-hK4", "WJ3rqFwymew"}) {
		const auto     format   = Find<Format>(nid);
		const uint64_t tick     = TickOf(1791409385);
		const uint64_t first    = 0;
		const uint64_t last     = UINT64_MAX;
		char           text[32] = "kept";
		EXPECT_EQ(format(nullptr, &tick, 0), RTC_ERROR_INVALID_POINTER);
		EXPECT_EQ(format(text, &tick, 1440), RTC_ERROR_INVALID_VALUE);
		EXPECT_EQ(format(text, &tick, -1440), RTC_ERROR_INVALID_VALUE);
		EXPECT_EQ(format(text, &first, -1), RTC_ERROR_INVALID_VALUE);
		EXPECT_EQ(format(text, &last, 1), RTC_ERROR_INVALID_VALUE);
		EXPECT_STREQ(text, "kept");
		EXPECT_EQ(format(text, &tick, 1439), 0);
	}
}

TEST_F(Rtc, LocalDateFormattersUseTheHostZoneOfTheGivenTime) {
	for (const auto& [local_nid, nid]:
	     {std::pair {"AxHBk3eat04", "eiuobaF-hK4"}, std::pair {"DwuHIlLGW8I", "WJ3rqFwymew"}}) {
		const auto local_format = Find<LocalFormat>(local_nid);
		const auto format       = Find<Format>(nid);
		for (const std::time_t seconds: {1768435200, 1784073600}) {
			auto local = LocalTime(seconds);
#ifdef _WIN32
			const auto offset = static_cast<int>((_mkgmtime64(&local) - seconds) / 60);
#else
			const auto offset = static_cast<int>((timegm(&local) - seconds) / 60);
#endif
			const auto tick = TickOf(seconds);
			char       text[32] {};
			EXPECT_EQ(local_format(text, &tick), 0);
			EXPECT_EQ(std::string(text), Formatted(format, tick, offset));
		}
		char text[32] {};
		EXPECT_EQ(local_format(text, nullptr), 0);
		EXPECT_EQ(local_format(nullptr, nullptr), RTC_ERROR_INVALID_POINTER);
	}
}

std::string Zone(LocalFormat format, uint64_t tick) {
	char text[32] {};
	EXPECT_EQ(format(text, &tick), 0);
	const std::string value = text;
	return value.substr(value.find_last_of("+-Z"));
}

TEST_F(Rtc, LocalDateFormattersUseTheHostZoneBefore1970) {
	for (const char* nid: {"AxHBk3eat04", "DwuHIlLGW8I"}) {
		const auto format = Find<LocalFormat>(nid);
#ifdef _WIN32
		constexpr std::time_t july_1969 = -14688000;
		constexpr std::time_t july_2026 = 1784073600;
		EXPECT_EQ(Zone(format, TickOf(july_1969)), Zone(format, TickOf(july_2026)));
#endif
		constexpr std::time_t hour = 60 * 60;
		for (std::time_t seconds = -365 * 24 * hour; seconds < 0; seconds += hour) {
			EXPECT_EQ(Zone(format, TickOf(seconds) - 1), Zone(format, TickOf(seconds - 1)));
		}
	}
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
