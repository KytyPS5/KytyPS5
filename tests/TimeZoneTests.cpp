#include "kernel/pthread.h"
#include "libs/errno.h"
#include "loader/symbolDatabase.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <ctime>
#include <filesystem>

namespace Libs {
void InitSystemService_1(Loader::SymbolDatabase* symbols);
} // namespace Libs

namespace {

using namespace Libs::LibKernel;

constexpr int64_t EPOCH  = 0;
constexpr int64_t JULY_2014 = 1404172800;
constexpr int64_t JULY_2016 = 1467331200;
constexpr int64_t WINTER = 1767225600;
constexpr int64_t SPRING = 1773532800;
constexpr int64_t SUMMER = 1782864000;
constexpr int64_t HOUR   = 3600;

bool SetTimeZone(const char* name) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const int ret = _putenv_s("TZ", name);
	_tzset();
#else
	const int ret = setenv("TZ", name, 1);
	tzset();
#endif
	return ret == 0;
}

const bool EASTERN_SET = SetTimeZone("EST5EDT");

int GetParam(int id) {
	static Loader::SymbolDatabase symbols;
	static const auto             get_int = [] {
		Libs::InitSystemService_1(&symbols);
		return reinterpret_cast<int(KYTY_SYSV_ABI*)(int, int*)>(
		    symbols.FindByNid("fZo48un7LK4", Loader::SymbolType::Func)->vaddr);
	}();
	int value = -1;
	EXPECT_EQ(get_int(id, &value), OK);
	return value;
}

void CheckConversion(int64_t utc, int64_t standard, int64_t daylight, int64_t zone_daylight) {
	int64_t       local = 0;
	int64_t       back  = 0;
	KernelTimesec st {};
	uint64_t      daylight_out = 99;
	int32_t       daylight_back = 99;
	EXPECT_EQ(KernelConvertUtcToLocaltime(utc, &local, &st, &daylight_out), OK);
	EXPECT_EQ(local, utc + standard + daylight);
	EXPECT_EQ(st.west_sec, static_cast<uint32_t>(standard));
	EXPECT_EQ(st.dst_sec, static_cast<uint32_t>(daylight));
	EXPECT_EQ(daylight_out, static_cast<uint64_t>(zone_daylight));
	st = {};
	EXPECT_EQ(KernelConvertLocaltimeToUtc(local, 0, &back, &st, &daylight_back), OK);
	EXPECT_EQ(back, utc);
	EXPECT_EQ(st.west_sec, static_cast<uint32_t>(standard));
	EXPECT_EQ(st.dst_sec, static_cast<uint32_t>(daylight));
	EXPECT_EQ(daylight_back, zone_daylight);
}

TEST(TimeZone, ConversionsUseTheSummerTimeOfTheGivenTime) {
	ASSERT_TRUE(EASTERN_SET);
	for (const int64_t time: {EPOCH, WINTER}) {
		CheckConversion(time, -5 * HOUR, 0, HOUR);
	}
	for (const int64_t time: {SPRING, SUMMER}) {
		CheckConversion(time, -5 * HOUR, HOUR, HOUR);
	}
	EXPECT_EQ(KernelConvertLocaltimeToUtc(WINTER, 0, nullptr, nullptr, nullptr), OK);
}

TEST(TimeZone, TheZoneIsInMinutesEastOfUtc) {
	const auto     now = GetHostTimeZone(std::time(nullptr));
	KernelTimezone zone {};
	EXPECT_EQ(KernelGettimezone(&zone), OK);
	EXPECT_EQ(zone.tz_minuteswest, -300);
	EXPECT_EQ(zone.tz_dsttime, now.daylight_sec / 60);
	EXPECT_EQ(GetParam(4), -300);
	EXPECT_EQ(GetParam(5), now.daylight_sec / HOUR);

	ASSERT_TRUE(SetTimeZone("MSK-3"));
	EXPECT_EQ(KernelGettimezone(&zone), OK);
	EXPECT_EQ(zone.tz_minuteswest, 180);
	EXPECT_EQ(zone.tz_dsttime, 0);
	EXPECT_EQ(GetParam(4), 180);
	EXPECT_EQ(GetParam(5), 0);
	CheckConversion(WINTER, 3 * HOUR, 0, 0);
	CheckConversion(SUMMER, 3 * HOUR, 0, 0);
	ASSERT_TRUE(SetTimeZone("EST5EDT"));
}

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
TEST(TimeZone, SummerTimeCanBeHalfAnHour) {
	ASSERT_TRUE(SetTimeZone("LHST-10:30LHDT-11,M10.1.0,M4.1.0"));
	CheckConversion(WINTER, 21 * HOUR / 2, HOUR / 2, HOUR / 2);
	CheckConversion(SUMMER, 21 * HOUR / 2, 0, HOUR / 2);
	ASSERT_TRUE(SetTimeZone("EST5EDT"));
}

TEST(TimeZone, APermanentChangeIsNotSummerTime) {
	if (!std::filesystem::exists("/usr/share/zoneinfo/Europe/Moscow")) {
		GTEST_SKIP();
	}
	ASSERT_TRUE(SetTimeZone("Europe/Moscow"));
	CheckConversion(JULY_2014, 4 * HOUR, 0, 0);
	CheckConversion(WINTER, 3 * HOUR, 0, 0);
	ASSERT_TRUE(SetTimeZone("Europe/Istanbul"));
	CheckConversion(JULY_2016, 2 * HOUR, HOUR, HOUR);
	CheckConversion(SUMMER, 3 * HOUR, 0, 0);
	ASSERT_TRUE(SetTimeZone("EST5EDT"));
}
#endif

} // namespace
