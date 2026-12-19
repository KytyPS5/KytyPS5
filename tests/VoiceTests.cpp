#include "common/abi.h"
#include "loader/symbolDatabase.h"

#include <cstdint>
#include <gtest/gtest.h>

namespace Libs::LibVoice {
void InitVoice_1(Loader::SymbolDatabase* symbols);
} // namespace Libs::LibVoice

namespace {

struct VoicePortParam {
	int32_t  port_type;
	uint16_t threshold;
	uint16_t mute;
	float    volume;
	int32_t  bitrate;
};

struct VoiceInitParam {
	int32_t app_type;
	uint8_t reserved[36];
};

struct VoiceStartParam {
	void*    container;
	uint32_t mem_size;
};

constexpr int VOICE_ERROR_LIBVOICE_NOT_INIT    = -2142369791;
constexpr int VOICE_ERROR_LIBVOICE_INITIALIZED = -2142369790;
constexpr int VOICE_ERROR_PORT_INVALID         = -2142369788;
constexpr int VOICE_ERROR_ARGUMENT_INVALID     = -2142369787;
constexpr int VOICE_ERROR_TOPOLOGY             = -2142369785;

TEST(Voice, InitStartAndPortCallsAreValidated) {
	Loader::SymbolDatabase symbols;
	Libs::LibVoice::InitVoice_1(&symbols);
	const auto find = [&](const char* nid) {
		return symbols.FindByNid(nid, Loader::SymbolType::Func)->vaddr;
	};
	const auto init =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const void*, int32_t)>(find("9TrhuGzberQ"));
	const auto end = reinterpret_cast<int(KYTY_SYSV_ABI*)()>(find("Oo0S5PH7FIQ"));
	const auto create_port =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(uint32_t*, const VoicePortParam*)>(
	        find("nXpje5yNpaE"));
	const auto delete_port = reinterpret_cast<int(KYTY_SYSV_ABI*)(uint32_t)>(find("b7kJI+nx2hg"));
	const auto start =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const VoiceStartParam*)>(find("54phPH2LZls"));
	const auto get_bit_rate =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(uint32_t, uint32_t*)>(find("cJLufzou6bc"));

	// An IN_VOICE port that keeps its requested bit rate.
	const VoicePortParam param {2, 0, 0, 1.0f, 16000};
	const VoiceInitParam init_param {1 << 29};
	uint32_t             bitrate = 0;
	uint32_t             port    = 0xff;
	EXPECT_EQ(init(nullptr, 100), VOICE_ERROR_ARGUMENT_INVALID);
	EXPECT_EQ(end(), VOICE_ERROR_LIBVOICE_NOT_INIT);
	EXPECT_EQ(create_port(&port, &param), VOICE_ERROR_LIBVOICE_NOT_INIT);
	EXPECT_EQ(delete_port(0xff), VOICE_ERROR_LIBVOICE_NOT_INIT);
	EXPECT_EQ(start(nullptr), VOICE_ERROR_LIBVOICE_NOT_INIT);
	EXPECT_EQ(get_bit_rate(0xff, &bitrate), VOICE_ERROR_LIBVOICE_NOT_INIT);

	ASSERT_EQ(init(&init_param, 100), 0);
	EXPECT_EQ(create_port(&port, nullptr), VOICE_ERROR_ARGUMENT_INVALID);
	EXPECT_EQ(delete_port(128), VOICE_ERROR_PORT_INVALID);
	EXPECT_EQ(get_bit_rate(0xff, nullptr), VOICE_ERROR_PORT_INVALID);
	EXPECT_EQ(get_bit_rate(5, nullptr), VOICE_ERROR_ARGUMENT_INVALID);
	EXPECT_EQ(get_bit_rate(5, &bitrate), VOICE_ERROR_TOPOLOGY);
	EXPECT_EQ(bitrate, 0u);

	int                   container = 0;
	const VoiceStartParam no_container {};
	const VoiceStartParam with_container {&container, 0x40000};
	EXPECT_EQ(start(nullptr), VOICE_ERROR_ARGUMENT_INVALID);
	EXPECT_EQ(start(&no_container), VOICE_ERROR_ARGUMENT_INVALID);
	EXPECT_EQ(start(&with_container), 0);

	// Port ids start at 0.
	ASSERT_EQ(create_port(&port, &param), 0);
	EXPECT_EQ(port, 0u);
	EXPECT_EQ(init(nullptr, 100), VOICE_ERROR_LIBVOICE_INITIALIZED);
	EXPECT_EQ(get_bit_rate(port, &bitrate), 0);
	EXPECT_EQ(bitrate, 16000u);
	EXPECT_EQ(delete_port(port), 0);
	EXPECT_EQ(delete_port(port), VOICE_ERROR_TOPOLOGY);

	ASSERT_EQ(create_port(&port, &param), 0);
	ASSERT_EQ(end(), 0);

	const auto init_hq =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const void*, int32_t)>(find("IPHvnM5+g04"));
	const VoiceInitParam init_hq_param {1 << 19};
	ASSERT_EQ(init_hq(&init_hq_param, 100), 0);
	EXPECT_EQ(delete_port(port), VOICE_ERROR_TOPOLOGY);
	ASSERT_EQ(create_port(&port, &param), 0);
	EXPECT_EQ(port, 0u);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
