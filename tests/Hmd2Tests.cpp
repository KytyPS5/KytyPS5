#include "common/abi.h"
#include "common/emulatorConfig.h"
#include "graphics/presentation/vrDevice.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/shader/shaderBindings.h"
#include "libs/hmd2.h"
#include "loader/symbolDatabase.h"

#include <gtest/gtest.h>

#include <cstring>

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

using InitializeParam     = Libs::Hmd2::SceHmd2InitializeParam;
using DeviceInformation   = Libs::Hmd2::SceHmd2DeviceInformation;
using GazeParam           = Libs::Hmd2::SceHmd2GazeGetResultParam;
using GazeResult          = Libs::Hmd2::SceHmd2GazeResult;

struct FunctionTable {
	int(KYTY_SYSV_ABI* initialize)(const InitializeParam*);
	int(KYTY_SYSV_ABI* terminate)();
	int(KYTY_SYSV_ABI* open)(int32_t, int32_t, int32_t, const void*);
	int(KYTY_SYSV_ABI* close)(int32_t);
	int(KYTY_SYSV_ABI* device_info)(DeviceInformation*);
	int(KYTY_SYSV_ABI* gaze_result)(const GazeParam*, GazeResult*);
};

FunctionTable LoadHmd2() {
	static Loader::SymbolDatabase symbols;
	static bool                  loaded = false;
	if (!loaded) {
		Libs::InitHmd2_1(&symbols);
		loaded = true;
	}
	const auto find = [&](const char* nid) {
		const auto* symbol = symbols.FindByNid(nid, Loader::SymbolType::Func);
		if (symbol == nullptr) {
			ADD_FAILURE() << "Hmd2 export missing: NID " << nid;
			return uint64_t {0};
		}
		return symbol->vaddr;
	};
	return {
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const InitializeParam*)>(find("c812oYs7Vsc")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)()>(find("QU2M1pPNbaY")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(int32_t, int32_t, int32_t, const void*)>(
	        find("f3kPeoTZnIE")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(int32_t)>(find("oPhtjySuHa8")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(DeviceInformation*)>(find("bIi4YUfSRys")),
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const GazeParam*, GazeResult*)>(
	        find("lAoFUedcfqA"))};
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

class Hmd2Test : public ::testing::Test {
protected:
	void SetUp() override {
		// A failed assertion in one test must not leak backend state (active flag,
		// gaze fields) into the next.
		auto& backend       = Libs::Vr::g_fake_backend;
		backend.active      = true;
		backend.gaze_valid  = false;
		backend.gaze        = {};
		backend.head        = {};
	}
	void TearDown() override {
		// Hmd2Initialize is sticky across tests in this process; leave no
		// initialized state or open handle behind for the next test.
		const auto fns = LoadHmd2();
		fns.close(HMD_HANDLE);
		fns.terminate();
	}
};

TEST_F(Hmd2Test, DeviceIsAbsentWithoutTheVrFlag) {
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

TEST_F(Hmd2Test, DeviceInformationFollowsTheVirtualHeadsetConfiguration) {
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

TEST_F(Hmd2Test, GazeReportsTheScreenCenterWithoutEyeTracking) {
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
	EXPECT_FLOAT_EQ(result.gazeDirection.x, 0.0f);
	EXPECT_FLOAT_EQ(result.gazeDirection.y, 0.0f);
	EXPECT_FLOAT_EQ(result.gazeDirection.z, -1.0f);
}

TEST_F(Hmd2Test, GazeFollowsTheBackendWhenEyeTrackingIsEnabled) {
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
	EXPECT_NEAR(result.gazeDirection.x, 0.0f, 1e-5f);
	EXPECT_NEAR(result.gazeDirection.y, 0.0f, 1e-5f);
	EXPECT_NEAR(result.gazeDirection.z, 1.0f, 1e-5f);
}

TEST_F(Hmd2Test, GazeStaysDisabledWhileTheBackendIsInactive) {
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

TEST_F(Hmd2Test, InvalidGazeCallsAreRejected) {
	const auto fns = LoadHmd2();
	ResetHmd2(fns);
	GazeParam     bad_handle {sizeof(GazeParam), 1, 0};
	GazeResult    result {sizeof(result)};
	EXPECT_EQ(fns.gaze_result(&bad_handle, &result), -1972240381); // ERROR_HANDLE_INVALID
	GazeParam null_param {0, HMD_HANDLE, 0};
	EXPECT_EQ(fns.gaze_result(&null_param, &result), -1972240375); // ERROR_PARAMETER_INVALID
	EXPECT_EQ(fns.gaze_result(nullptr, &result), -1972240376);     // ERROR_PARAMETER_NULL
}

// GetReprojectionSurface tests build the production ABI objects declared in hmd2.h.
using TestReprojectionSource = Libs::Hmd2::SceHmd2ReprojectionSource;
using TestReprojectionBuffer = Libs::Hmd2::SceHmd2ReprojectionBuffer;

constexpr uint32_t TEST_LAYER_VR3D = 0x10;
constexpr uint32_t TEST_LAYER_VR2D = 0x12;
constexpr size_t   kEyeDescriptorDwords =
    sizeof(Libs::Graphics::ShaderTextureResource) / sizeof(uint32_t);

uint32_t* EyeDescriptor(TestReprojectionSource& src, uint32_t eye) {
	return src.data + eye * kEyeDescriptorDwords;
}

// An RGBA8 render-target texture descriptor (ShaderTextureResource, 8 dwords).
void WriteEyeDescriptor(uint32_t* fields, uint64_t base, uint32_t width, uint32_t height,
                        uint32_t base_array, uint32_t depth) {
	std::memset(fields, 0, kEyeDescriptorDwords * sizeof(uint32_t));
	const uint64_t shifted = base >> 8;
	fields[0] = static_cast<uint32_t>(shifted);
	fields[1] = static_cast<uint32_t>((shifted >> 32) & 0xffu) | (130u << 20) |
	            (((width - 1) & 3u) << 30); // k8_8_8_8Srgb, width high bits
	fields[2] = (((width - 1) >> 2) & 0xfffu) | ((height - 1) << 14);
	fields[3] = (0x1bu << 20) | (9u << 28); // kRenderTarget tile mode, kColor2D
	fields[4] = (depth & 0x1fffu) | ((base_array & 0x1fffu) << 16);
}

TEST(Hmd2Surface, SeparateEyeTextures) {
	TestReprojectionSource src {};
	src.layerType = TEST_LAYER_VR3D;
	WriteEyeDescriptor(EyeDescriptor(src, 0), 0x100000, 512, 512, 0, 0);
	WriteEyeDescriptor(EyeDescriptor(src, 1), 0x200000, 512, 512, 0, 0);
	TestReprojectionBuffer buffer {&src, 1};
	Libs::Hmd2::ReprojectionSurface surface {};
	ASSERT_TRUE(Libs::Hmd2::GetReprojectionSurface(&buffer, surface));
	EXPECT_EQ(surface.address, 0x100000u);
	EXPECT_EQ(surface.width, 512u);
	EXPECT_EQ(surface.height, 512u);
	EXPECT_EQ(surface.pixel_format, 0x8000000022000000ull);
	EXPECT_TRUE(surface.has_right);
	EXPECT_EQ(surface.right_address, 0x200000u);
	EXPECT_EQ(surface.left_layer, 0u);
	EXPECT_EQ(surface.right_layer, 0u);
	EXPECT_EQ(surface.image_layers, 1u);
	EXPECT_EQ(surface.image_layers2, 1u);
}

TEST(Hmd2Surface, ArraySliceEyeTextures) {
	TestReprojectionSource src {};
	src.layerType = TEST_LAYER_VR3D;
	// Both eyes are slices of one two-layer array image.
	WriteEyeDescriptor(EyeDescriptor(src, 0), 0x100000, 512, 512, 0, 1);
	WriteEyeDescriptor(EyeDescriptor(src, 1), 0x100000, 512, 512, 1, 1);
	TestReprojectionBuffer buffer {&src, 1};
	Libs::Hmd2::ReprojectionSurface surface {};
	ASSERT_TRUE(Libs::Hmd2::GetReprojectionSurface(&buffer, surface));
	EXPECT_TRUE(surface.has_right);
	EXPECT_EQ(surface.right_address, surface.address);
	EXPECT_EQ(surface.left_layer, 0u);
	EXPECT_EQ(surface.right_layer, 1u);
	EXPECT_EQ(surface.image_layers, 2u);
	EXPECT_EQ(surface.image_layers2, 2u);
}

TEST(Hmd2Surface, IdenticalEyeDescriptorsStayMono) {
	TestReprojectionSource src {};
	src.layerType = TEST_LAYER_VR3D;
	WriteEyeDescriptor(EyeDescriptor(src, 0), 0x100000, 512, 512, 0, 0);
	WriteEyeDescriptor(EyeDescriptor(src, 1), 0x100000, 512, 512, 0, 0);
	TestReprojectionBuffer buffer {&src, 1};
	Libs::Hmd2::ReprojectionSurface surface {};
	ASSERT_TRUE(Libs::Hmd2::GetReprojectionSurface(&buffer, surface));
	EXPECT_FALSE(surface.has_right);
	EXPECT_EQ(surface.address, 0x100000u);
}

TEST(Hmd2Surface, SingleTextureLayerStaysMono) {
	TestReprojectionSource src {};
	src.layerType = TEST_LAYER_VR2D;
	WriteEyeDescriptor(EyeDescriptor(src, 0), 0x100000, 512, 512, 0, 0);
	TestReprojectionBuffer buffer {&src, 1};
	Libs::Hmd2::ReprojectionSurface surface {};
	ASSERT_TRUE(Libs::Hmd2::GetReprojectionSurface(&buffer, surface));
	EXPECT_FALSE(surface.has_right);
}

TEST(Hmd2Surface, InvalidLayersAreRejected) {
	TestReprojectionSource src {};
	src.layerType = 0x11;
	TestReprojectionBuffer buffer {&src, 1};
	Libs::Hmd2::ReprojectionSurface surface {};
	EXPECT_FALSE(Libs::Hmd2::GetReprojectionSurface(&buffer, surface));
	EXPECT_FALSE(Libs::Hmd2::GetReprojectionSurface(nullptr, surface));
}

TEST(Hmd2Surface, BaseArrayPastDepthIsRejected) {
	TestReprojectionSource src {};
	src.layerType = TEST_LAYER_VR3D;
	// The container declares a single slice (depth 0) but the base array selects slice 1.
	WriteEyeDescriptor(EyeDescriptor(src, 0), 0x100000, 512, 512, 1, 0);
	WriteEyeDescriptor(EyeDescriptor(src, 1), 0x200000, 512, 512, 0, 0);
	TestReprojectionBuffer buffer {&src, 1};
	Libs::Hmd2::ReprojectionSurface surface {};
	EXPECT_FALSE(Libs::Hmd2::GetReprojectionSurface(&buffer, surface));
}

} // namespace

int main(int argc, char** argv) {
	Config::Initialize();
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
