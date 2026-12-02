#include "common/abi.h"
#include "common/emulatorConfig.h"
#include "graphics/presentation/vrDevice.h"
#include "graphics/guest_gpu/tile.h"
#include "loader/symbolDatabase.h"

#include <gtest/gtest.h>

namespace Libs {
void InitHmd2_1(Loader::SymbolDatabase* symbols);
} // namespace Libs

// No kernel clock, tile math or headset runtime is linked here; the tests script the backend.
namespace Libs::Vr {
namespace {
class FakeBackend final : public VrBackend {
public:
	bool   active      = true;
	bool   gaze_valid  = false;
	VrPose gaze        {};
	VrPose head        {};

	bool        IsActive() const override { return active; }
	VrHeadState GetHead() override {
		VrHeadState out {};
		out.pose       = head;
		out.gaze       = gaze;
		out.gaze_valid = gaze_valid;
		return out;
	}
	VrPose      GetOriginInStage() override { return {}; }
	VrSenseState GetController(int) override { return {}; }
};
FakeBackend g_fake_backend;
} // namespace
VrBackend& ActiveBackend() {
	return g_fake_backend;
}
VrDeviceInfo ConfigVrDeviceInfo() {
	return {};
}
VrDeviceInfo ActiveDeviceInfo() {
	return {};
}
} // namespace Libs::Vr

namespace Libs::LibKernel {
uint64_t KYTY_SYSV_ABI KernelGetProcessTime() {
	return 0;
}
} // namespace Libs::LibKernel

namespace Libs::Graphics {
void TileGetTextureTotalSize(Prospero::BufferFormat, uint32_t, uint32_t, uint32_t, uint32_t,
                             Prospero::TileMode, bool, TileSizeAlign&) {}
} // namespace Libs::Graphics

namespace {

constexpr int32_t HMD_HANDLE = 0x0f000001;

struct InitializeParam {
	void*   reserved0;
	uint8_t reserved[8];
};
static_assert(sizeof(InitializeParam) == 16);

struct DeviceInformation {
	uint32_t status;
	uint32_t reserve0;
	struct {
		struct {
			uint32_t width;
			uint32_t height;
		} panelResolution;
		struct {
			uint16_t refreshRate90Hz;
			uint16_t refreshRate120Hz;
		} flipToDisplayLatency;
	} deviceInfo;
	uint8_t hmuMount;
	uint8_t lensSeparationDistance;
	uint8_t reserve1[2];
	float   virtualImageDistance;
};
static_assert(sizeof(DeviceInformation) == 28);

struct GazeParam {
	uint32_t sizeOfThis;
	int32_t  handle;
	int64_t  flipArg;
};
static_assert(sizeof(GazeParam) == 16);

struct GazeEyeResult {
	int32_t isPupilDiameterValid;
	float   pupilDiameter;
	int32_t isBlink;
};

struct GazeResult {
	uint32_t        sizeOfThis;
	int32_t         status;
	uint64_t        timestamp;
	int32_t         isGazeValid;
	float           gazeDirection[3];
	GazeEyeResult   left;
	GazeEyeResult   right;
};
static_assert(sizeof(GazeResult) == 56);

struct FunctionTable {
	int(KYTY_SYSV_ABI* initialize)(const void*);
	int(KYTY_SYSV_ABI* terminate)();
	int(KYTY_SYSV_ABI* open)(int32_t, int32_t, int32_t, const void*);
	int(KYTY_SYSV_ABI* close)(int32_t);
	int(KYTY_SYSV_ABI* device_info)(void*);
	int(KYTY_SYSV_ABI* gaze_result)(const void*, void*);
};

FunctionTable LoadHmd2() {
	static Loader::SymbolDatabase symbols;
	static bool                  loaded = false;
	if (!loaded) {
		Libs::InitHmd2_1(&symbols);
		loaded = true;
	}
	const auto find = [&](const char* nid) {
		return symbols.FindByNid(nid, Loader::SymbolType::Func)->vaddr;
	};
	return {
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const void*)>(find("c812oYs7Vsc")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)()>(find("QU2M1pPNbaY")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(int32_t, int32_t, int32_t, const void*)>(
	        find("f3kPeoTZnIE")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(int32_t)>(find("oPhtjySuHa8")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*)>(find("bIi4YUfSRys")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const void*, void*)>(find("lAoFUedcfqA"))};
}

void UseConfig(Config::ConfigOptions& options) {
	Config::Load(options);
}

void ResetHmd2(const FunctionTable& fns) {
	InitializeParam param {};
	fns.terminate();
	fns.close(HMD_HANDLE);
	fns.initialize(&param);
	fns.open(Config::GetUserId(), 0, 0, nullptr);
}

TEST(Hmd2, DeviceIsAbsentWithoutTheVrFlag) {
	Config::ConfigOptions options {};
	options.vr_enabled = false;
	UseConfig(options);
	const auto fns = LoadHmd2();
	InitializeParam param {};
	ASSERT_EQ(fns.initialize(&param), 0);
	DeviceInformation info {};
	ASSERT_EQ(fns.device_info(&info), 0);
	EXPECT_EQ(info.status, 2u); // SCE_HMD2_DEVICE_STATUS_NOT_DETECTED
}

TEST(Hmd2, DeviceInformationFollowsTheVirtualHeadsetConfiguration) {
	Config::ConfigOptions options {};
	options.vr_enabled        = true;
	options.vr_focal_distance = 1.5f;
	UseConfig(options);
	const auto fns = LoadHmd2();
	ResetHmd2(fns);
	InitializeParam param {};
	// Hmd2Initialize is sticky across tests in this process; an already-initialized
	// answer is fine.
	const int init = fns.initialize(&param);
	ASSERT_TRUE(init == 0 || init == -1972240383);
	DeviceInformation info {};
	ASSERT_EQ(fns.device_info(&info), 0);
	EXPECT_EQ(info.status, 0u);
	EXPECT_EQ(info.deviceInfo.panelResolution.width, 4000u);
	EXPECT_EQ(info.deviceInfo.panelResolution.height, 2040u);
	EXPECT_FLOAT_EQ(info.virtualImageDistance, 1.5f);
}

TEST(Hmd2, GazeReportsTheScreenCenterWithoutEyeTracking) {
	Config::ConfigOptions options {};
	options.vr_enabled        = true;
	options.vr_eye_tracking   = false;
	UseConfig(options);
	Libs::Vr::g_fake_backend.active     = true;
	Libs::Vr::g_fake_backend.gaze_valid = true;
	const auto fns = LoadHmd2();
	ResetHmd2(fns);
	GazeParam     param {sizeof(param), HMD_HANDLE, 0};
	GazeResult    result {sizeof(result)};
	ASSERT_EQ(fns.gaze_result(&param, &result), 0);
	EXPECT_EQ(result.status, -1); // GAZE_TRACKING_STATUS_DISABLE
	EXPECT_EQ(result.isGazeValid, 0);
	EXPECT_FLOAT_EQ(result.gazeDirection[0], 0.0f);
	EXPECT_FLOAT_EQ(result.gazeDirection[1], 0.0f);
	EXPECT_FLOAT_EQ(result.gazeDirection[2], -1.0f);
}

TEST(Hmd2, GazeFollowsTheBackendWhenEyeTrackingIsEnabled) {
	Config::ConfigOptions options {};
	options.vr_enabled      = true;
	options.vr_eye_tracking = true;
	UseConfig(options);
	auto& backend           = Libs::Vr::g_fake_backend;
	backend.active          = true;
	backend.gaze_valid      = true;
	// A 180 degree yaw turns the gaze forward vector around.
	backend.gaze.orientation[0] = 0.0f;
	backend.gaze.orientation[1] = 1.0f;
	backend.gaze.orientation[2] = 0.0f;
	backend.gaze.orientation[3] = 0.0f;
	const auto fns = LoadHmd2();
	ResetHmd2(fns);
	GazeParam     param {sizeof(param), HMD_HANDLE, 0};
	GazeResult    result {sizeof(result)};
	ASSERT_EQ(fns.gaze_result(&param, &result), 0);
	EXPECT_EQ(result.status, 0); // GAZE_TRACKING_STATUS_ENABLE
	EXPECT_EQ(result.isGazeValid, 1);
	EXPECT_NEAR(result.gazeDirection[0], 0.0f, 1e-5f);
	EXPECT_NEAR(result.gazeDirection[1], 0.0f, 1e-5f);
	EXPECT_NEAR(result.gazeDirection[2], 1.0f, 1e-5f);
}

TEST(Hmd2, GazeStaysDisabledWhileTheBackendIsInactive) {
	Config::ConfigOptions options {};
	options.vr_enabled      = true;
	options.vr_eye_tracking = true;
	UseConfig(options);
	auto& backend           = Libs::Vr::g_fake_backend;
	backend.active          = false;
	backend.gaze_valid      = true;
	const auto fns = LoadHmd2();
	ResetHmd2(fns);
	GazeParam     param {sizeof(param), HMD_HANDLE, 0};
	GazeResult    result {sizeof(result)};
	ASSERT_EQ(fns.gaze_result(&param, &result), 0);
	EXPECT_EQ(result.status, -1);
	EXPECT_EQ(result.isGazeValid, 0);
	backend.active = true;
}

TEST(Hmd2, InvalidGazeCallsAreRejected) {
	const auto fns = LoadHmd2();
	ResetHmd2(fns);
	GazeParam     bad_handle {sizeof(GazeParam), 1, 0};
	GazeResult    result {sizeof(result)};
	EXPECT_EQ(fns.gaze_result(&bad_handle, &result), -1972240381); // ERROR_HANDLE_INVALID
	GazeParam null_param {0, HMD_HANDLE, 0};
	EXPECT_EQ(fns.gaze_result(&null_param, &result), -1972240375); // ERROR_PARAMETER_INVALID
	EXPECT_EQ(fns.gaze_result(nullptr, &result), -1972240376);     // ERROR_PARAMETER_NULL
}

} // namespace

int main(int argc, char** argv) {
	Config::Initialize();
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
