#include "common/abi.h"
#include "common/logging/log.h"
#include "graphics/presentation/vrDevice.h"
#include "kernel/pthread.h"
#include "libs/errno.h"
#include "libs/hmd2.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace Libs {

LIB_NAME("VrTracker2", "VrTracker2");

namespace VrTracker2 {

constexpr int32_t ERROR_NOT_INIT            = -1972109311; // 0x8a740001
constexpr int32_t ERROR_ALREADY_INITIALIZED = -1972109310; // 0x8a740002
constexpr int32_t ERROR_ARGUMENT_INVALID    = -1972109306; // 0x8a740006
constexpr int32_t ERROR_NOT_AVAILABLE_IN_CURRENT_PLAY_AREA_MODE = -1972109279; // 0x8a740021

constexpr uint32_t MEMORY_SIZE      = 32u << 20u;
constexpr uint32_t MEMORY_ALIGNMENT = 0x10000;
// Device types: the headset, then the right and the left controller.
constexpr int32_t  DEVICE_TYPE_HMD                = 0;
constexpr int32_t  DEVICE_TYPE_VR_CONTROLLER_LEFT = 2;
constexpr uint32_t STATUS_TRACKING                = 1;
constexpr uint32_t QUALITY_FULL                   = 9;
constexpr uint8_t  MOTION_SENSOR_DATA_VALID       = 3; // Velocity and acceleration.
constexpr uint32_t COORDINATE_SYSTEM_LOCAL_FLOOR  = 0;
constexpr uint32_t COORDINATE_SYSTEM_LOCAL        = 1;
constexpr uint32_t COORDINATE_SYSTEM_STAGE        = 2;

struct SceFQuaternion {
	float x;
	float y;
	float z;
	float w;
};

struct SceVrTracker2QueryMemoryResult {
	uint32_t sizeOfThis;
	uint32_t memorySize;
	uint32_t memoryAlignment;
	uint32_t reserved[5];
};

struct SceVrTracker2InitializeParam {
	uint32_t sizeOfThis;
	uint32_t profile;
	int32_t  highThreadPriority;
	int32_t  lowThreadPriority;
	uint64_t highThreadAffinity;
	uint64_t lowThreadAffinity;
	void*    memoryPointer;
	uint8_t  options[32]; // Memory size and tracking options; nothing here depends on them.
};

struct SceVrTracker2GetResultParam {
	uint32_t sizeOfThis;
	int32_t  handle;
	uint32_t reserved00;
	uint64_t predictionTime;
	uint32_t reserved01;
	int64_t  flipArg;
	uint32_t reserved02[2];
};

struct SceVrTracker2PoseData {
	Hmd2::SceFVector3 position;
	uint32_t          reserved00;
	SceFQuaternion    orientation;
	uint32_t          reserved01[8];
};

struct SceVrTracker2ResultData {
	int32_t           handle;
	uint32_t          connected;
	uint32_t          playAreaUpdateCounter;
	uint32_t          playAreaMode;
	uint64_t          timestamp;
	uint32_t          status;
	uint32_t          positionQuality;
	uint32_t          orientationQuality;
	Hmd2::SceFVector3 velocity;
	Hmd2::SceFVector3 acceleration;
	Hmd2::SceFVector3 angularVelocity;
	uint32_t          reserved01[3];
	uint8_t           motionSensorDataValidFlags;
	uint8_t           reserved010[3];
	int64_t           flipArg;
	union {
		struct {
			SceVrTracker2PoseData devicePose;
			SceVrTracker2PoseData leftEyePose;
			SceVrTracker2PoseData rightEyePose;
			SceVrTracker2PoseData headPose;
			SceVrTracker2PoseData gazeOriginPose;
		} hmdInfo;
		struct {
			SceVrTracker2PoseData devicePose;
			uint64_t              lastValidVisionTimestamp;
			uint64_t              lastValidSensorTimestamp;
			uint32_t              reserved[60];
		} vrControllerInfo;
	};
	uint32_t reserved02;
};

struct SceVrTracker2PlayAreaBoundaryGeometryData {
	uint32_t          sizeOfThis;
	uint32_t          numPoints;
	Hmd2::SceFVector3 point[256];
};

static_assert(sizeof(SceVrTracker2QueryMemoryResult) == 0x20);
static_assert(sizeof(SceVrTracker2InitializeParam) == 0x48);
static_assert(offsetof(SceVrTracker2InitializeParam, memoryPointer) == 0x20);
static_assert(sizeof(SceVrTracker2GetResultParam) == 0x30);
static_assert(offsetof(SceVrTracker2GetResultParam, flipArg) == 0x20);
static_assert(sizeof(SceVrTracker2PoseData) == 0x40);
static_assert(sizeof(SceVrTracker2ResultData) == 0x1a8);
static_assert(offsetof(SceVrTracker2ResultData, status) == 0x18);
static_assert(offsetof(SceVrTracker2ResultData, motionSensorDataValidFlags) == 0x54);
static_assert(offsetof(SceVrTracker2ResultData, flipArg) == 0x58);
static_assert(offsetof(SceVrTracker2ResultData, hmdInfo.devicePose) == 0x60);
static_assert(offsetof(SceVrTracker2ResultData, hmdInfo.gazeOriginPose) == 0x160);
static_assert(offsetof(SceVrTracker2ResultData, vrControllerInfo.lastValidVisionTimestamp) == 0xa0);
static_assert(sizeof(SceVrTracker2PlayAreaBoundaryGeometryData) == 0xc08);

static std::atomic<bool> g_initialized = false;
// Handle registered for each device type.
static std::atomic<int32_t>  g_devices[DEVICE_TYPE_VR_CONTROLLER_LEFT + 1] = {-1, -1, -1};
static std::atomic<uint32_t> g_coordinate_system = COORDINATE_SYSTEM_LOCAL_FLOOR;

// The tracking origin in the coordinate system: the local floor has its origin on the stage floor
// below it, and without a stage every system is the local one.
static Vr::VrPose OriginInCoordinateSystem() {
	const auto system = g_coordinate_system.load();
	const auto stage  = Vr::GetOriginInStage();
	if (!stage.valid || system == COORDINATE_SYSTEM_LOCAL) {
		return {true};
	}
	if (system == COORDINATE_SYSTEM_LOCAL_FLOOR) {
		return {true, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, stage.position[1], 0.0f}};
	}
	return stage;
}

// Writes a pose moved along its own x axis by shift metres. w stays non-negative so that a
// rotation always has one representation, whatever sign the runtime reports.
static void SetPose(SceVrTracker2PoseData& out, const Vr::VrPose& pose, float shift = 0.0f) {
	const auto moved = Vr::Compose(pose, {true, {0.0f, 0.0f, 0.0f, 1.0f}, {shift, 0.0f, 0.0f}});
	const auto [x, y, z, w] = moved.orientation;
	const float s           = w < 0.0f ? -1.0f : 1.0f;
	out.position            = {moved.position[0], moved.position[1], moved.position[2]};
	out.orientation         = {s * x, s * y, s * z, s * w};
}

static int32_t KYTY_SYSV_ABI QueryMemory(const void*                     param,
                                         SceVrTracker2QueryMemoryResult* result) {
	PRINT_NAME();
	if (param == nullptr || result == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	result->memorySize      = MEMORY_SIZE;
	result->memoryAlignment = MEMORY_ALIGNMENT;
	return OK;
}

static int32_t KYTY_SYSV_ABI Initialize(const SceVrTracker2InitializeParam* param) {
	PRINT_NAME();
	if (param == nullptr || param->memoryPointer == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	return g_initialized.exchange(true) ? ERROR_ALREADY_INITIALIZED : OK;
}

static int32_t KYTY_SYSV_ABI RegisterDevice(int32_t device_type, int32_t handle) {
	PRINT_NAME();
	LOGF("\t device_type = %d\n"
	     "\t handle      = %d\n",
	     device_type, handle);
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	if (device_type < DEVICE_TYPE_HMD || device_type > DEVICE_TYPE_VR_CONTROLLER_LEFT ||
	    handle < 0) {
		return ERROR_ARGUMENT_INVALID;
	}
	g_devices[device_type].store(handle);
	return OK;
}

// Without a headset runtime every device reports the identity pose at the tracking origin.
static int32_t KYTY_SYSV_ABI GetResult(const SceVrTracker2GetResultParam* param,
                                       SceVrTracker2ResultData*           result) {
	PRINT_NAME();
	if (param == nullptr || result == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	std::memset(result, 0, sizeof(*result));
	result->handle  = param->handle;
	result->flipArg = param->flipArg;
	result->timestamp =
	    param->predictionTime != 0 ? param->predictionTime : LibKernel::KernelGetProcessTime();
	int32_t type = DEVICE_TYPE_HMD;
	while (type <= DEVICE_TYPE_VR_CONTROLLER_LEFT && g_devices[type].load() != param->handle) {
		type++;
	}
	if (param->handle < 0 || type > DEVICE_TYPE_VR_CONTROLLER_LEFT) {
		return OK; // Not registered: not connected, tracking not started.
	}
	result->connected = Vr::ActiveBackend().IsActive() ? 1 : 0;
	if (!result->connected) {
		return OK; // Registered, but no headset backend is running.
	}
	result->status                     = STATUS_TRACKING;
	result->positionQuality            = QUALITY_FULL;
	result->orientationQuality         = QUALITY_FULL;
	result->motionSensorDataValidFlags = MOTION_SENSOR_DATA_VALID;
	const auto origin                  = OriginInCoordinateSystem();
	// Each eye sits half the reported IPD to the side of the head.
	const float eye_offset             = Vr::ActiveDeviceInfo().ipd_m * 0.5f;
	if (type == DEVICE_TYPE_HMD) {
		const auto pose = Vr::Compose(origin, Vr::GetHead().pose);
		auto&      hmd  = result->hmdInfo;
		SetPose(hmd.devicePose, pose);
		SetPose(hmd.leftEyePose, pose, -eye_offset);
		SetPose(hmd.rightEyePose, pose, eye_offset);
		hmd.headPose       = hmd.devicePose;
		hmd.gazeOriginPose = hmd.devicePose;
		return OK;
	}
	auto&      controller = result->vrControllerInfo;
	const auto input      = Vr::GetController(type == DEVICE_TYPE_VR_CONTROLLER_LEFT ? 0 : 1);
	SetPose(controller.devicePose, Vr::Compose(origin, input.pose));
	controller.lastValidVisionTimestamp = result->timestamp;
	controller.lastValidSensorTimestamp = result->timestamp;
	return OK;
}

static int32_t KYTY_SYSV_ABI SetCoordinateSystem(int32_t type) {
	PRINT_NAME();
	LOGF("\t type = %d\n", type);
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	if (static_cast<uint32_t>(type) > COORDINATE_SYSTEM_STAGE) {
		return ERROR_ARGUMENT_INVALID;
	}
	g_coordinate_system.store(type);
	return OK;
}

// The boundary comes from the active backend: the runtime stage bounds on
// OpenXR, or the configured fallback area otherwise.
static int32_t KYTY_SYSV_ABI
GetPlayAreaBoundaryGeometry(SceVrTracker2PlayAreaBoundaryGeometryData* geometry) {
	PRINT_NAME();
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	if (geometry == nullptr || geometry->sizeOfThis != sizeof(*geometry)) {
		return ERROR_ARGUMENT_INVALID;
	}
	*geometry = {sizeof(*geometry)};
	float points[256][3];
	const int count = Vr::PlayAreaBoundary(points, 256);
	if (count <= 0) {
		return ERROR_NOT_AVAILABLE_IN_CURRENT_PLAY_AREA_MODE;
	}
	geometry->numPoints = static_cast<uint32_t>(count);
	// Boundary points are positions in the tracking space; move them into the
	// requested coordinate system like the tracked poses.
	const auto origin = OriginInCoordinateSystem();
	for (int i = 0; i < count; i++) {
		const auto point = Vr::Compose(
		    origin, {true, {0.0f, 0.0f, 0.0f, 1.0f}, {points[i][0], points[i][1], points[i][2]}});
		geometry->point[i] = {point.position[0], point.position[1], point.position[2]};
	}
	return OK;
}

static int32_t KYTY_SYSV_ABI NotInitialized() {
	return ERROR_NOT_INIT;
}

static int32_t KYTY_SYSV_ABI Finalize() {
	if (!g_initialized.exchange(false)) {
		return ERROR_NOT_INIT;
	}
	for (auto& device : g_devices) {
		device.store(-1);
	}
	g_coordinate_system.store(COORDINATE_SYSTEM_LOCAL_FLOOR);
	return OK;
}

static int32_t KYTY_SYSV_ABI GetCoordinateSystem(uint32_t* coordinate_system) {
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	if (coordinate_system == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	*coordinate_system = g_coordinate_system.load();
	return OK;
}

static int32_t KYTY_SYSV_ABI GetCoordinateSystemEx(uint32_t* coordinate_system) {
	return GetCoordinateSystem(coordinate_system);
}

static int32_t KYTY_SYSV_ABI SetCoordinateSystemEx(int32_t type) {
	return SetCoordinateSystem(type);
}

static int32_t KYTY_SYSV_ABI UnregisterDevice(int32_t handle) {
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	if (handle < 0) {
		return ERROR_ARGUMENT_INVALID;
	}
	for (auto& device : g_devices) {
		int32_t expected = handle;
		device.compare_exchange_strong(expected, -1);
	}
	return OK;
}

// The tracking origin never moves, so a local-coordinate reset has nothing to undo.
static int32_t KYTY_SYSV_ABI ResetLocalCoordinate(int32_t handle) {
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	return handle < 0 ? ERROR_ARGUMENT_INVALID : OK;
}

static int32_t KYTY_SYSV_ABI ResetLocalCoordinateEx(int32_t handle) {
	return ResetLocalCoordinate(handle);
}

static int32_t KYTY_SYSV_ABI ResetLocalCoordinateWithPose(const void* param) {
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	return param == nullptr ? ERROR_ARGUMENT_INVALID : OK;
}

struct SceVrTracker2VectorResult {
	uint32_t sizeOfThis;
	float    value[3];
};

static_assert(sizeof(SceVrTracker2VectorResult) == 0x10);

static int32_t KYTY_SYSV_ABI GetHeadPosFromEye(int32_t handle, SceVrTracker2VectorResult* result) {
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	if (result == nullptr || result->sizeOfThis != sizeof(*result)) {
		return ERROR_ARGUMENT_INVALID;
	}
	if (handle != 0) {
		return ERROR_ARGUMENT_INVALID;
	}
	const auto head = Vr::Compose(OriginInCoordinateSystem(), Vr::GetHead().pose);
	std::memcpy(result->value, head.position, sizeof(result->value));
	return OK;
}

static int32_t KYTY_SYSV_ABI GetTrackingFlags(bool* active, uint8_t* flags) {
	if (!g_initialized.load()) {
		return ERROR_NOT_INIT;
	}
	if (active == nullptr || flags == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	*active = true;
	*flags  = 0;
	return OK;
}

static int32_t KYTY_SYSV_ABI Accept() {
	return OK;
}

static int32_t KYTY_SYSV_ABI ClearWord(void* output) {
	if (output == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	*static_cast<uint32_t*>(output) = 0;
	return OK;
}

static int32_t KYTY_SYSV_ABI ClearWideResult(void* output) {
	if (output == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	std::memset(output, 0, 24);
	return ERROR_NOT_INIT;
}

static int32_t KYTY_SYSV_ABI GetRelocalizerResult(void* output) {
	if (output == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	std::memset(output, 0, 16);
	return ERROR_NOT_INIT;
}

static int32_t KYTY_SYSV_ABI GetMapQuality(const void* first, const void* second) {
	if (second == nullptr) {
		return ERROR_ARGUMENT_INVALID;
	}
	return ERROR_NOT_INIT;
}

} // namespace VrTracker2

LIB_DEFINE(InitVrTracker2_1) {
	LIB_FUNC("SgunslIO-C0", VrTracker2::NotInitialized);
	LIB_FUNC("y79S3-zrJKg", VrTracker2::NotInitialized);
	LIB_FUNC("UfUYgiT7VK0", VrTracker2::NotInitialized);
	LIB_FUNC("H2Mnx7gz4ac", VrTracker2::NotInitialized);
	LIB_FUNC("qnCmEbUGqWY", VrTracker2::NotInitialized);
	LIB_FUNC("80IxOn8swIA", VrTracker2::NotInitialized);
	LIB_FUNC("73zcxAFawYk", VrTracker2::NotInitialized);
	LIB_FUNC("vegrWFNiQwc", VrTracker2::NotInitialized);
	LIB_FUNC("6r01IawmypA", VrTracker2::NotInitialized);
	LIB_FUNC("zeof7sF2fqE", VrTracker2::NotInitialized);
	LIB_FUNC("Z0rfHOHQV1w", VrTracker2::NotInitialized);
	LIB_FUNC("4l7x+uy3dWw", VrTracker2::NotInitialized);
	LIB_FUNC("ZXlt-Xb3da4", VrTracker2::NotInitialized);
	LIB_FUNC("BSwAdB3GM3o", VrTracker2::NotInitialized);
	LIB_FUNC("9ATuhVfn9Dw", VrTracker2::NotInitialized);
	LIB_FUNC("wjmVbmf58rE", VrTracker2::NotInitialized);
	LIB_FUNC("4+B+TcHEHks", VrTracker2::NotInitialized);
	LIB_FUNC("cjDz4kYJKTw", VrTracker2::NotInitialized);
	LIB_FUNC("BjVg0fKV9VA", VrTracker2::NotInitialized);
	LIB_FUNC("oDV5j-2Luic", VrTracker2::NotInitialized);
	LIB_FUNC("t+86o9sCZ-Y", VrTracker2::NotInitialized);
	LIB_FUNC("TIpYP35JzUs", VrTracker2::NotInitialized);
	LIB_FUNC("LrSc+KuxIkg", VrTracker2::NotInitialized);
	LIB_FUNC("Ur+M5wy+QBY", VrTracker2::NotInitialized);
	LIB_FUNC("OvKC351Udqo", VrTracker2::NotInitialized);
	LIB_FUNC("LQV4nz6wteY", VrTracker2::NotInitialized);
	LIB_FUNC("x0pGthEwf88", VrTracker2::NotInitialized);
	LIB_FUNC("ZwnIsDe1eNE", VrTracker2::NotInitialized);
	LIB_FUNC("B2vw+s-0Dfo", VrTracker2::NotInitialized);
	LIB_FUNC("a1kWSTYGBxg", VrTracker2::NotInitialized);
	LIB_FUNC("zUwxBEKr3fc", VrTracker2::NotInitialized);
	LIB_FUNC("wwbt4s8cbMQ", VrTracker2::GetTrackingFlags);
	LIB_FUNC("eGxBJ0IolOA", VrTracker2::NotInitialized);
	LIB_FUNC("9BaFhspHF+E", VrTracker2::NotInitialized);
	LIB_FUNC("lb9q5nJ4vzk", VrTracker2::NotInitialized);
	LIB_FUNC("ZsD1-thjXS4", VrTracker2::NotInitialized);
	LIB_FUNC("QdHQnM0XICI", VrTracker2::NotInitialized);
	LIB_FUNC("Ek4WMOvwv6g", VrTracker2::NotInitialized);
	LIB_FUNC("W1YAO6G+hNc", VrTracker2::NotInitialized);
	LIB_FUNC("HAJB7irjl+0", VrTracker2::NotInitialized);
	LIB_FUNC("x2mN50nKScs", VrTracker2::NotInitialized);
	LIB_FUNC("cCKExge5d3A", VrTracker2::NotInitialized);
	LIB_FUNC("gn6e5I4g9bw", VrTracker2::NotInitialized);
	LIB_FUNC("OYTKt9diFOY", VrTracker2::NotInitialized);
	LIB_FUNC("loU5lT92Zrw", VrTracker2::NotInitialized);
	LIB_FUNC("oOLE62H66z0", VrTracker2::NotInitialized);
	LIB_FUNC("MHekhnRBKAw", VrTracker2::NotInitialized);
	LIB_FUNC("JnSmj+5E8WY", VrTracker2::NotInitialized);
	LIB_FUNC("DsOfryhbm4U", VrTracker2::NotInitialized);
	LIB_FUNC("XknY0IDcOwU", VrTracker2::ClearWideResult);
	LIB_FUNC("QyZvFyf-QEk", VrTracker2::Accept);
	LIB_FUNC("fTYZOZepkqE", VrTracker2::Accept);
	LIB_FUNC("IB0qcDVu8vU", VrTracker2::ClearWord);
	LIB_FUNC("jRmuXjsknsI", VrTracker2::NotInitialized);
	LIB_FUNC("9R6W33Au4B4", VrTracker2::NotInitialized);
	LIB_FUNC("O8ZkTFtvUL4", VrTracker2::NotInitialized);
	LIB_FUNC("940WPg+WwIk", VrTracker2::NotInitialized);
	LIB_FUNC("oZDm1bynCaA", VrTracker2::NotInitialized);
	LIB_FUNC("U1VYczwqukY", VrTracker2::NotInitialized);
	LIB_FUNC("IQ3UD6SZbXo", VrTracker2::Finalize);
	LIB_FUNC("Y-3JCiU9bbU", VrTracker2::GetCoordinateSystem);
	LIB_FUNC("SCph4ZbkqzU", VrTracker2::GetPlayAreaBoundaryGeometry);
	LIB_FUNC("snYs7Nf-RKk", VrTracker2::NotInitialized);
	LIB_FUNC("J4Vh3VVX0iU", VrTracker2::GetResult);
	LIB_FUNC("f7G97dWnEis", VrTracker2::NotInitialized);
	LIB_FUNC("Dog+g25QYjw", VrTracker2::RegisterDevice);
	LIB_FUNC("IdI2f+xHIeA", VrTracker2::ResetLocalCoordinate);
	LIB_FUNC("UVCMLmS-Eas", VrTracker2::SetCoordinateSystem);
	LIB_FUNC("kFt4MB3SUEk", VrTracker2::UnregisterDevice);
	LIB_FUNC("TwqZnaIjWv4", VrTracker2::QueryMemory);
	LIB_FUNC("6Jy73SRfG-o", VrTracker2::Initialize);
	LIB_FUNC("1m6DD9BBmSE", VrTracker2::NotInitialized);
	LIB_FUNC("KMIToVnHrhc", VrTracker2::NotInitialized);
	LIB_FUNC("XfEBVemeJyE", VrTracker2::NotInitialized);
	LIB_FUNC("b777Kpfe2J8", VrTracker2::NotInitialized);
	LIB_FUNC("MB7B6396K6U", VrTracker2::NotInitialized);
	LIB_FUNC("SgNHzN6XaEc", VrTracker2::NotInitialized);
	LIB_FUNC("sYBNLrMxjAM", VrTracker2::NotInitialized);
	LIB_FUNC("3gQncidodmw", VrTracker2::NotInitialized);
	LIB_FUNC("oGNn7JIdMHw", VrTracker2::NotInitialized);
	LIB_FUNC("914+9oJxNts", VrTracker2::NotInitialized);
	LIB_FUNC("c6SZtdEjH0E", VrTracker2::NotInitialized);
	LIB_FUNC("74IXIMe+Lto", VrTracker2::NotInitialized);
	LIB_FUNC("hmahOYMiYNY", VrTracker2::NotInitialized);
	LIB_FUNC("pNXc6ZlLq-8", VrTracker2::NotInitialized);
	LIB_FUNC("omJ7b8FqAN0", VrTracker2::NotInitialized);
	LIB_FUNC("G2PWj1HLqn8", VrTracker2::NotInitialized);
	LIB_FUNC("d5Fjs0rHkBg", VrTracker2::SetCoordinateSystemEx);
	LIB_FUNC("Yed3ZONcuMk", VrTracker2::GetCoordinateSystemEx);
	LIB_FUNC("fkptW6uRdWc", VrTracker2::ResetLocalCoordinateEx);
	LIB_FUNC("HDlD-xE1Xuk", VrTracker2::ResetLocalCoordinateWithPose);
	LIB_FUNC("IGdE6nsMTAY", VrTracker2::NotInitialized);
	LIB_FUNC("DSTergmOvvE", VrTracker2::NotInitialized);
	LIB_FUNC("B7hPwvvg79E", VrTracker2::NotInitialized);
	LIB_FUNC("4LNTLivfRuA", VrTracker2::NotInitialized);
	LIB_FUNC("edajhZhz9Uo", VrTracker2::NotInitialized);
	LIB_FUNC("QS+7oqiszuc", VrTracker2::NotInitialized);
	LIB_FUNC("-dDyvzd2jf0", VrTracker2::NotInitialized);
	LIB_FUNC("k8JDLkCrOgs", VrTracker2::NotInitialized);
	LIB_FUNC("-HFx+dnDSOI", VrTracker2::NotInitialized);
	LIB_FUNC("wgDeDXirl0g", VrTracker2::NotInitialized);
	LIB_FUNC("TC7VTVzj0xc", VrTracker2::GetHeadPosFromEye);
	LIB_FUNC("1DwROxtuANs", VrTracker2::NotInitialized);
	LIB_FUNC("ojTGClQ52r4", VrTracker2::NotInitialized);
	LIB_FUNC("N1P+melAgb8", VrTracker2::NotInitialized);
	LIB_FUNC("NTbJNAZA4ro", VrTracker2::NotInitialized);
	LIB_FUNC("o6fsgA3R2Yc", VrTracker2::NotInitialized);
	LIB_FUNC("AeBtEIE0idk", VrTracker2::NotInitialized);
	LIB_FUNC("DBa3wov7dKQ", VrTracker2::NotInitialized);
	LIB_FUNC("ark13GkiskA", VrTracker2::GetRelocalizerResult);
	LIB_FUNC("-YvjOUph8B0", VrTracker2::GetMapQuality);
	LIB_FUNC("NBhWy+Gl0tY", VrTracker2::NotInitialized);
}

} // namespace Libs
