#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "graphics/presentation/vrDevice.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/pthread.h"
#include "libs/agc.h"
#include "libs/errno.h"
#include "libs/hmd2.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <type_traits>

namespace Libs {

LIB_NAME("Hmd2", "Hmd2");

namespace Hmd2 {

constexpr int32_t ERROR_ALREADY_INITIALIZED = -1972240383; // 0x8a720001
constexpr int32_t ERROR_NOT_INITIALIZED     = -1972240382; // 0x8a720002
constexpr int32_t ERROR_HANDLE_INVALID      = -1972240381; // 0x8a720003
constexpr int32_t ERROR_0004                = -1972240380; // 0x8a720004
constexpr int32_t ERROR_ALREADY_OPENED      = -1972240378; // 0x8a720006
constexpr int32_t ERROR_PARAMETER_NULL      = -1972240376; // 0x8a720008
constexpr int32_t ERROR_PARAMETER_INVALID   = -1972240375; // 0x8a720009
constexpr int32_t ERROR_REPROJECTION_ALREADY_INITIALIZED = -1972240372; // 0x8a72000c
constexpr int32_t ERROR_REPROJECTION_IN_VR_MODE = -1972240356; // 0x8a72001c
constexpr int32_t ERROR_002C                 = -1972240340; // 0x8a72002c
constexpr int32_t ERROR_1002                 = -1972236286; // 0x8a721002
constexpr int32_t ERROR_1003                 = -1972236285; // 0x8a721003
constexpr int32_t ERROR_100F                 = -1972236273; // 0x8a72100f
constexpr int32_t ERROR_1010                 = -1972236272; // 0x8a721010
constexpr int32_t ERROR_800D0203             = -2146631165; // 0x800d0203

// Any non-negative value is a valid headset handle.
constexpr int32_t  HMD_HANDLE                    = 0x0f000001;
constexpr uint32_t REPROJECTION_LAYER_TYPE_VR3D  = 0x10;
constexpr uint32_t REPROJECTION_LAYER_TYPE_VR2D  = 0x12;
constexpr uint32_t REPROJECTION_MAX_SOURCE_COUNT = 5;
constexpr int32_t  GAZE_TRACKING_STATUS_DISABLE  = -1;
constexpr int32_t  GAZE_TRACKING_STATUS_ENABLE   = 0;
constexpr uint32_t VIBRATION_FREQ_MAX            = 25;

struct SceHmd2FieldOfView {
	float tanOut;
	float tanIn;
	float tanTop;
	float tanBottom;
};

struct SceHmd2ReprojectionInitializeParam {
	void*    pReprojectionBuff;
	void*    pDisplayBuff;
	int32_t  threadPriority;
	int32_t  cpuAffinityMask;
	uint32_t pipeId;
	uint32_t queueId;
	uint32_t type;
	void*    pSeeThroughBuff;
	int32_t  reprojectionTiming;
	uint32_t reserved[5];
};

struct SceHmd2ReprojectionRenderConfig {
	uint32_t syncMode;
	uint32_t phase;
	uint32_t reserved[2];
};

struct SceHmd2ReprojectionParam {
	const void* settings;
	int32_t     settingCount;
	const void* option;
};

struct SceHmd2ReprojectionStatus {
	int64_t  flipArg;
	uint64_t ptcBeginFrame;
	uint64_t ptcSetParam;
	uint64_t ptcRequestFlipToReprojection;
	uint64_t ptcAcceptFlipToReprojection;
	uint64_t ptcReprojectionStart;
	uint64_t ptcReprojectionEnd;
	uint64_t ptcDisplayPredicted;
	uint64_t ptcLastVblank;
	uint64_t ptcLastFlip;
	uint32_t reprojectionCount;
	uint32_t reserved[5];
};

struct SceHmd2GazeResultForFoveatedRendering {
	uint32_t    sizeOfThis;
	int32_t     status;
	SceFVector3 gazeDirection;
	uint32_t    reserved;
};

static_assert(sizeof(SceHmd2FieldOfView) == 16);
static_assert(alignof(SceHmd2FieldOfView) == 4);
static_assert(sizeof(SceHmd2ReprojectionInitializeParam) == 72);
static_assert(alignof(SceHmd2ReprojectionInitializeParam) == 8);
static_assert(offsetof(SceHmd2ReprojectionInitializeParam, threadPriority) == 16);
static_assert(offsetof(SceHmd2ReprojectionInitializeParam, type) == 32);
static_assert(offsetof(SceHmd2ReprojectionInitializeParam, pSeeThroughBuff) == 40);
static_assert(offsetof(SceHmd2ReprojectionInitializeParam, reprojectionTiming) == 48);
static_assert(offsetof(SceHmd2ReprojectionInitializeParam, reserved) == 52);
static_assert(sizeof(SceHmd2ReprojectionRenderConfig) == 16);
static_assert(sizeof(SceHmd2ReprojectionParam) == 24);
static_assert(offsetof(SceHmd2ReprojectionParam, option) == 16);
static_assert(sizeof(SceHmd2GazeResultForFoveatedRendering) == 24);
static_assert(offsetof(SceHmd2GazeResultForFoveatedRendering, gazeDirection) == 8);
static_assert(sizeof(SceHmd2ReprojectionStatus) == 104);

static std::atomic<bool>     g_initialized = false;
static std::atomic<int32_t>  g_open_handle {0};
static std::mutex            g_lifecycle_mutex;
static std::mutex            g_reprojection_mutex;
static std::atomic<ReprojectionState*> g_reprojection_state {nullptr};
static std::atomic<uint8_t>  g_allow_positional_reprojection {0};

ReprojectionState* GetReprojectionState() {
	return g_reprojection_state.load(std::memory_order_acquire);
}

static Graphics::SizeAlign ReprojectionDisplaySize() {
	// The host display target is one uncompressed tiled 10-bit panel surface.
	Graphics::TileSizeAlign size {};
	Graphics::TileGetTextureTotalSize(Graphics::Prospero::BufferFormat::k10_10_10_2UNorm,
	                                  PANEL_WIDTH, PANEL_HEIGHT, 1, 1,
	                                  Graphics::Prospero::TileMode::kRenderTarget, false, size);
	EXIT_IF(size.size == 0 || size.align == 0);
	return {size.size, size.align};
}

static int32_t KYTY_SYSV_ABI Hmd2Initialize(const SceHmd2InitializeParam* param) {
	PRINT_NAME();
	if (param == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	if (g_initialized.exchange(true)) {
		return ERROR_ALREADY_INITIALIZED;
	}
	LOGF("Hmd2: initialized, virtual headset=%s\n", Config::VrEnabled() ? "enabled" : "disabled");
	return OK;
}

static int32_t KYTY_SYSV_ABI Hmd2GetDeviceInformation(SceHmd2DeviceInformation* info) {
	PRINT_NAME();
	if (info == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	*info = {};
	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	if (Config::VrEnabled() && Vr::ActiveBackend().IsActive()) {
		// Virtual headset defaults: READY, MOUNT from head proximity, lens separation
		// from the active backend (runtime-measured or the configured stub).
		info->hmuMount = Vr::GetHead().proximity ? 1 : 0;
		info->lensSeparationDistance = static_cast<uint8_t>(
		    std::clamp(Vr::ActiveDeviceInfo().ipd_m * 1000.0f + 0.5f, 0.0f, 255.0f));
		// Headset characteristics: 4000x2040 panel and the configured virtual image
		// distance (2 m when unset).
		info->deviceInfo.panelResolution = {PANEL_WIDTH, PANEL_HEIGHT};
		info->virtualImageDistance       = Config::GetVrFocalDistance() > 0.0f
		                                      ? Config::GetVrFocalDistance()
		                                      : 2.0f;
		// Host presentation has no emulated headset scan-out delay; latency remains zero.
	} else {
		info->status = 2; // SCE_HMD2_DEVICE_STATUS_NOT_DETECTED
	}
	LOGF("Hmd2: device status=%u panel=%ux%u mounted=%u\n", info->status,
	     info->deviceInfo.panelResolution.width, info->deviceInfo.panelResolution.height,
	     info->hmuMount);
	return OK;
}

static bool IsLiveHandle(int32_t handle) {
	std::scoped_lock lock {g_lifecycle_mutex};
	return g_initialized.load() && handle != 0 && handle == g_open_handle.load();
}

static int32_t KYTY_SYSV_ABI Hmd2GetDeviceInformationByHandle(int32_t                   handle,
                                                              SceHmd2DeviceInformation* info) {
	PRINT_NAME();
	return IsLiveHandle(handle) ? Hmd2GetDeviceInformation(info) : ERROR_HANDLE_INVALID;
}

static int32_t KYTY_SYSV_ABI Hmd2GetFieldOfViewWithoutHandle(SceHmd2FieldOfView* fov) {
	PRINT_NAME();
	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	if (fov == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	const auto info = Vr::ActiveDeviceInfo();
	*fov            = {info.fov_tan[0], info.fov_tan[1], info.fov_tan[2], info.fov_tan[3]};
	LOGF("Hmd2: FOV tangents out=%f in=%f top=%f bottom=%f\n", fov->tanOut, fov->tanIn,
	     fov->tanTop, fov->tanBottom);
	return OK;
}

static int32_t KYTY_SYSV_ABI Hmd2GetFieldOfView(int32_t handle, SceHmd2FieldOfView* fov) {
	PRINT_NAME();
	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	if (fov == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	if (handle == 0 || handle != g_open_handle.load()) {
		return ERROR_HANDLE_INVALID;
	}
	const auto info = Vr::ActiveDeviceInfo();
	*fov            = {info.fov_tan[0], info.fov_tan[1], info.fov_tan[2], info.fov_tan[3]};
	return OK;
}

static Graphics::SizeAlign KYTY_SYSV_ABI Hmd2ReprojectionQueryBufferSizeAlign() {
	const Graphics::SizeAlign size {sizeof(ReprojectionState), alignof(ReprojectionState)};
	LOGF("Hmd2: reprojection work size=%" PRIu64 " alignment=%zu\n", size.m_size, size.m_align);
	return size;
}

static Graphics::SizeAlign KYTY_SYSV_ABI Hmd2ReprojectionQueryDisplayBufferSizeAlign() {
	const auto size = ReprojectionDisplaySize();
	LOGF("Hmd2: reprojection display size=%" PRIu64 " alignment=%zu\n", size.m_size,
	     size.m_align);
	return size;
}

static int32_t KYTY_SYSV_ABI
Hmd2ReprojectionInitialize(const SceHmd2ReprojectionInitializeParam* param, void*) {
	std::scoped_lock lock {g_reprojection_mutex};
	if (GetReprojectionState() != nullptr) {
		return ERROR_REPROJECTION_ALREADY_INITIALIZED;
	}
	if (param == nullptr || param->pReprojectionBuff == nullptr || param->pDisplayBuff == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	EXIT_NOT_IMPLEMENTED(param->pSeeThroughBuff != nullptr);
	const auto display_size = ReprojectionDisplaySize();
	auto* state = new (param->pReprojectionBuff) ReprojectionState;
	if (param->reprojectionTiming != 0) {
		state->timing_us.store(static_cast<uint32_t>(param->reprojectionTiming),
		                      std::memory_order_relaxed);
	}
	g_reprojection_state.store(state, std::memory_order_release);
	LOGF("Hmd2: reprojection initialized work=%p display=%p size=%" PRIu64 " timing=%u\n",
	     static_cast<void*>(state), param->pDisplayBuff, display_size.m_size,
	     state->timing_us.load(std::memory_order_relaxed));
	return OK;
}

static int32_t KYTY_SYSV_ABI Hmd2ReprojectionEnableVrMode(uint64_t output_mode) {
	// The mutex keeps the state pointer load ordered against ReprojectionTerminate,
	// which clears it under the same lock.
	std::scoped_lock lock {g_reprojection_mutex};
	auto* state = GetReprojectionState();
	if (state == nullptr) {
		return ERROR_REPROJECTION_NOT_INITIALIZED;
	}
	if (output_mode != OUTPUT_MODE_89_91HZ && output_mode != OUTPUT_MODE_119_88HZ) {
		return VideoOut::VIDEO_OUT_ERROR_INVALID_VALUE;
	}
	if (!Config::VrEnabled()) {
		return VideoOut::VIDEO_OUT_ERROR_NO_DEVICE;
	}
	uint64_t expected = 0;
	if (!state->output_mode.compare_exchange_strong(expected, output_mode)) {
		return ERROR_REPROJECTION_IN_VR_MODE;
	}
	LOGF("Hmd2: VR output mode=0x%" PRIx64 "\n", output_mode);
	return OK;
}

static int32_t KYTY_SYSV_ABI ReprojectionTerminate();

static int32_t KYTY_SYSV_ABI Hmd2Terminate() {
	PRINT_NAME();
	std::scoped_lock lock {g_lifecycle_mutex};
	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	g_initialized.store(false);
	g_open_handle.store(0);
	ReprojectionTerminate();
	return OK;
}

static int32_t KYTY_SYSV_ABI Hmd2Open(int32_t user_id, int32_t type, int32_t index,
                                      const void* param) {
	PRINT_NAME();
	std::scoped_lock lock {g_lifecycle_mutex};
	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	if (user_id != Config::GetUserId() || type != 0 || index != 0 || param != nullptr) {
		return ERROR_PARAMETER_INVALID;
	}
	int32_t expected = 0;
	if (!g_open_handle.compare_exchange_strong(expected, HMD_HANDLE)) {
		return ERROR_ALREADY_OPENED;
	}
	return HMD_HANDLE;
}

static int32_t KYTY_SYSV_ABI Hmd2Close(int32_t handle) {
	PRINT_NAME();
	std::scoped_lock lock {g_lifecycle_mutex};
	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	int32_t expected = handle;
	if (handle == 0 || !g_open_handle.compare_exchange_strong(expected, 0)) {
		return ERROR_HANDLE_INVALID;
	}
	return OK;
}

static int32_t KYTY_SYSV_ABI Hmd2SetVibration(int32_t handle, int32_t frequency) {
	PRINT_NAME();
	if (!IsLiveHandle(handle)) {
		return ERROR_HANDLE_INVALID;
	}
	// A disconnected headset accepts any frequency.
	return Config::VrEnabled() && static_cast<uint32_t>(frequency) > VIBRATION_FREQ_MAX
	           ? ERROR_PARAMETER_INVALID
	           : OK;
}

static int32_t KYTY_SYSV_ABI Hmd2ReprojectionBeginFrame(int64_t flip_arg) {
	PRINT_NAME();
	LOGF("\t flip_arg = %" PRId64 "\n", flip_arg);
	return OK;
}

// Microseconds of process time, the clock VrTracker2 predicts poses for. The headset shows a frame
// one refresh after it begins.
static int32_t KYTY_SYSV_ABI Hmd2ReprojectionGetPredictedDisplayTime(int64_t   flip_arg,
                                                                     uint64_t* timestamp) {
	PRINT_NAME();
	if (timestamp == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	{
		std::scoped_lock lock {g_reprojection_mutex};
		const auto*     state  = GetReprojectionState();
		const bool      fast   = state != nullptr && state->output_mode.load() == OUTPUT_MODE_119_88HZ;
		*timestamp            = LibKernel::KernelGetProcessTime() + (fast ? 8342 : 11122);
	}
	LOGF("\t flip_arg = %" PRId64 ", time = %" PRIu64 "\n", flip_arg, *timestamp);
	return OK;
}

static int32_t KYTY_SYSV_ABI Hmd2ReprojectionSetRenderConfig(SceHmd2ReprojectionRenderConfig config,
                                                             const void* option) {
	PRINT_NAME();
	LOGF("\t sync_mode = %u, phase = %u\n", config.syncMode, config.phase);
	if (GetReprojectionState() == nullptr) {
		return ERROR_REPROJECTION_NOT_INITIALIZED;
	}
	return option != nullptr ? ERROR_PARAMETER_INVALID : OK;
}

static int32_t KYTY_SYSV_ABI Hmd2ReprojectionSetParam(int32_t index, int64_t flip_arg,
                                                      const SceHmd2ReprojectionParam* param,
                                                      const void*                     option) {
	PRINT_NAME();
	if (GetReprojectionState() == nullptr) {
		return ERROR_REPROJECTION_NOT_INITIALIZED;
	}
	if (param == nullptr || param->settings == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	LOGF("\t index = %d, flip_arg = %" PRId64 ", layers = %d\n", index, flip_arg,
	     param->settingCount);
	return option != nullptr ? ERROR_PARAMETER_INVALID : OK;
}

// No reprojection pass runs on the host, so every status field is zero.
static int32_t KYTY_SYSV_ABI Hmd2ReprojectionGetStatus(SceHmd2ReprojectionStatus* status) {
	PRINT_NAME();
	if (GetReprojectionState() == nullptr) {
		return ERROR_REPROJECTION_NOT_INITIALIZED;
	}
	if (status == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	*status = {};
	return OK;
}

// Forward vector (-z in the tracking space) of a VrPose orientation.
static void GazeForward(const float q[4], float out[3]) {
	float v[3] = {0.0f, 0.0f, -1.0f};
	const float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
	const float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
	const float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
	v[0] += q[3] * tx + q[1] * tz - q[2] * ty;
	v[1] += q[3] * ty + q[2] * tx - q[0] * tz;
	v[2] += q[3] * tz + q[0] * ty - q[1] * tx;
	out[0] = v[0];
	out[1] = v[1];
	out[2] = v[2];
}

// Without a headset runtime every device reports the identity pose at the tracking origin.
template <typename Result>
static int32_t GazeResult(const SceHmd2GazeGetResultParam* param, Result* result) {
	if (param == nullptr || result == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	if (param->sizeOfThis != sizeof(*param) || result->sizeOfThis != sizeof(*result)) {
		return ERROR_PARAMETER_INVALID;
	}
	if (!IsLiveHandle(param->handle)) {
		return ERROR_HANDLE_INVALID;
	}
	*result               = {};
	result->sizeOfThis    = sizeof(*result);
	result->status        = GAZE_TRACKING_STATUS_DISABLE;
	result->gazeDirection = {0.0f, 0.0f,
	                         -1.0f}; // The display center; +z points away from the lens.
	if (Vr::ActiveBackend().IsActive()) {
		const auto head = Vr::GetHead();
		// The blink button works even when eye tracking is off: it is the only
		// way to report closed eyes then.
		if (head.eyes_closed) {
			if constexpr (std::is_same_v<Result, SceHmd2GazeResult>) {
				result->left.isBlink  = 1;
				result->right.isBlink = 1;
			}
		}
		if (Config::VrEyeTrackingEnabled() && head.gaze_valid) {
			result->status = GAZE_TRACKING_STATUS_ENABLE;
			float direction[3];
			GazeForward(head.gaze.orientation, direction);
			result->gazeDirection = {direction[0], direction[1], direction[2]};
			if constexpr (std::is_same_v<Result, SceHmd2GazeResult>) {
				result->isGazeValid = 1;
			}
		}
	}
	return OK;
}

static int32_t KYTY_SYSV_ABI Hmd2GazeGetResult(const SceHmd2GazeGetResultParam* param,
                                               SceHmd2GazeResult*               result) {
	PRINT_NAME();
	const auto error = GazeResult(param, result);
	if (error == OK) {
		result->timestamp = LibKernel::KernelGetProcessTime();
	}
	return error;
}

static int32_t KYTY_SYSV_ABI Hmd2GazeGetResultForFoveatedRendering(
    const SceHmd2GazeGetResultParam* param, SceHmd2GazeResultForFoveatedRendering* result) {
	PRINT_NAME();
	return GazeResult(param, result);
}

namespace {

struct EyeTexture {
	uint64_t address      = 0;
	uint32_t width        = 0;
	uint32_t height       = 0;
	uint64_t pixel_format = 0;
	uint32_t base_layer   = 0;
	uint32_t depth        = 0; // Last array slice index inside the container image.
};

// One ShaderTextureResource of a reprojection source names an eye texture. The
// guest range covers the whole array container, so the layer count derives from
// the descriptor's base array and depth fields.
bool ParseEyeTexture(const uint32_t* data, EyeTexture& eye) {
	Graphics::ShaderTextureResource texture;
	std::memcpy(texture.fields, data, sizeof(texture.fields));
	// Eye textures are RGBA ordered render targets; flip them through the matching SDR format.
	const auto& policies = Graphics::VIDEO_OUT_FORMAT_POLICIES;
	const auto  policy   = std::find_if(policies.begin(), policies.end(), [&](const auto& p) {
		return p.info.guest_format == texture.Format() &&
		       (p.pixel_format & 0xff000000u) == 0x22000000u &&
		       !Graphics::IsHdrVideoOutPixelFormat(p.pixel_format);
	});
	if (texture.IsNull() || texture.TileMode() != Graphics::Prospero::TileMode::kRenderTarget ||
	    policy == policies.end()) {
		LOGF("Hmd2: unsupported eye texture format=%u tile=%u\n",
		     static_cast<uint32_t>(texture.Format()), static_cast<uint32_t>(texture.TileMode()));
		return false;
	}
	eye.address      = texture.Base40();
	eye.width        = texture.Width5() + 1u;
	eye.height       = texture.Height5() + 1u;
	eye.pixel_format = policy->pixel_format;
	eye.base_layer   = texture.BaseArray5();
	eye.depth        = texture.Depth();
	// The container spans depth + 1 slices and base_layer selects inside it;
	// a base array past the last slice declares a layer the range does not own.
	if (eye.base_layer > eye.depth) {
		return false;
	}
	return true;
}

void LogEyeTexture(const char* tag, const uint32_t* data, const EyeTexture& eye) {
	Graphics::ShaderTextureResource texture;
	std::memcpy(texture.fields, data, sizeof(texture.fields));
	LOGF("Hmd2: %s descriptor base=0x%016" PRIx64 " w=%u h=%u format=0x%x tile=%u"
	     " base_array=%u depth=%u array_pitch=%u last_level=%u meta=0x%016" PRIx64 "\n",
	     tag, eye.address, eye.width, eye.height,
	     static_cast<uint32_t>(texture.Format()), static_cast<uint32_t>(texture.TileMode()),
	     eye.base_layer, eye.depth, static_cast<uint32_t>(texture.ArrayPitch()),
	     static_cast<uint32_t>(texture.LastLevel()), texture.MetaAddr());
}

} // namespace

bool GetReprojectionSurface(const void* reprojection_buffer, ReprojectionSurface& out) {
	const auto* buffer = static_cast<const SceHmd2ReprojectionBuffer*>(reprojection_buffer);
	if (buffer == nullptr || buffer->src == nullptr || buffer->srcCount == 0 ||
	    buffer->srcCount > REPROJECTION_MAX_SOURCE_COUNT ||
	    (buffer->src->layerType != REPROJECTION_LAYER_TYPE_VR3D &&
	     buffer->src->layerType != REPROJECTION_LAYER_TYPE_VR2D)) {
		return false;
	}
	EyeTexture left {};
	if (!ParseEyeTexture(buffer->src->data, left)) {
		return false;
	}
	constexpr size_t kDescriptorDwords =
	    sizeof(Graphics::ShaderTextureResource) / sizeof(uint32_t);
	EyeTexture right {};
	bool      stereo = false;
	if (buffer->src->layerType == REPROJECTION_LAYER_TYPE_VR3D) {
		// The second ShaderTextureResource follows the first in the source data.
		Graphics::ShaderTextureResource right_probe;
		std::memcpy(right_probe.fields, buffer->src->data + kDescriptorDwords,
		            sizeof(right_probe.fields));
		if (!right_probe.IsNull() &&
		    ParseEyeTexture(buffer->src->data + kDescriptorDwords, right)) {
			stereo = right.address != left.address || right.base_layer != left.base_layer;
			if (stereo && (right.width != left.width || right.height != left.height ||
			               right.pixel_format != left.pixel_format)) {
				static std::atomic_flag warned = ATOMIC_FLAG_INIT;
				if (!warned.test_and_set(std::memory_order_relaxed)) {
					LOGF("Hmd2: eye textures differ in size or format; showing the left one\n");
				}
				stereo = false;
			}
		}
	}
	static std::once_flag dumped;
	std::call_once(dumped, [&] {
		LOGF("Hmd2: reprojection layerType=0x%x srcCount=%u stereo=%d\n",
		     buffer->src->layerType, buffer->srcCount, stereo ? 1 : 0);
		LogEyeTexture("left", buffer->src->data, left);
		if (stereo) {
			LogEyeTexture("right", buffer->src->data + kDescriptorDwords, right);
		}
	});
	out = {};
	out.address      = left.address;
	out.width        = left.width;
	out.height       = left.height;
	out.pixel_format = left.pixel_format;
	out.left_layer   = left.base_layer;
	// Depth is the last array slice index, so the container spans depth + 1 layers;
	// base_layer only selects inside it (ParseEyeTexture rejects base > depth).
	out.image_layers = left.depth + 1u;
	if (stereo) {
		out.has_right     = true;
		out.right_address = right.address;
		out.right_layer   = right.base_layer;
		out.image_layers2 = right.depth + 1u;
		if (right.address == left.address) {
			// Both eyes are slices of one array image; each side must declare the
			// union of slices so the shared container resolves identically.
			const auto span = std::max(out.image_layers, out.image_layers2);
			out.image_layers = out.image_layers2 = span;
		}
	}
	return true;
}

static int32_t KYTY_SYSV_ABI Hmd2ReprojectionSetTiming(int32_t timing) {
	std::scoped_lock lock {g_reprojection_mutex};
	auto* state = GetReprojectionState();
	if (state == nullptr) {
		return ERROR_REPROJECTION_NOT_INITIALIZED;
	}
	EXIT_NOT_IMPLEMENTED(timing < 2000 || timing > 7000);
	const auto rounded = static_cast<uint32_t>((timing + 99) / 100 * 100);
	state->timing_us.store(rounded, std::memory_order_release);
	LOGF("Hmd2: reprojection timing=%u us\n", rounded);
	return OK;
}

// ---- coverage stubs ---------------------------------------------------------
// The exports below complete the libSceHmd2 surface. Entry points that only
// make sense before sceHmd2Initialize keep reporting their documented status;
// hardware-facing internals report the same error an absent feature returns.

static int32_t KYTY_SYSV_ABI Hmd2BeforeInit0() { return OK; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInitNotInit() { return ERROR_NOT_INITIALIZED; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInit0004() { return ERROR_0004; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInit1002() { return ERROR_1002; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInit1003() { return ERROR_1003; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInitReproj() { return ERROR_REPROJECTION_NOT_INITIALIZED; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInitParamNull() { return ERROR_PARAMETER_NULL; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInitParamInvalid() { return ERROR_PARAMETER_INVALID; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInitMinusOne() { return -1; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInit0400() { return 0x400; }
static int32_t KYTY_SYSV_ABI Hmd2BeforeInit20000() { return 0x20000; }

static int32_t KYTY_SYSV_ABI CheckFirstThen0004(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_0004;
}
static int32_t KYTY_SYSV_ABI CheckFirstThen1002(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_1002;
}
static int32_t KYTY_SYSV_ABI CheckFirstThen1010(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_1010;
}
static int32_t KYTY_SYSV_ABI CheckFirstThen1003(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_1003;
}
static int32_t KYTY_SYSV_ABI CheckFirstThen800D0203(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_800D0203;
}
static int32_t KYTY_SYSV_ABI CheckFirstThenMinusOne(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : -1;
}
static int32_t KYTY_SYSV_ABI CheckFirstThenParamInvalid(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_PARAMETER_INVALID;
}
static int32_t KYTY_SYSV_ABI CheckFirstThenZero(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : OK;
}

static int32_t KYTY_SYSV_ABI CheckFirstTwoThenParamInvalid(const void* a, const void* b) {
	return a == nullptr || b == nullptr ? ERROR_PARAMETER_NULL : ERROR_PARAMETER_INVALID;
}
static int32_t KYTY_SYSV_ABI CheckFirstTwoThen1002(const void* a, const void* b) {
	return a == nullptr || b == nullptr ? ERROR_PARAMETER_NULL : ERROR_1002;
}
static int32_t KYTY_SYSV_ABI CheckTwoThen002C(const void*, const void* b) {
	return b == nullptr ? ERROR_PARAMETER_NULL : ERROR_002C;
}
static int32_t KYTY_SYSV_ABI CheckTwoThen1002(const void*, const void* b) {
	return b == nullptr ? ERROR_PARAMETER_NULL : ERROR_1002;
}
static int32_t KYTY_SYSV_ABI CheckTwoThen1003(const void*, const void* b) {
	return b == nullptr ? ERROR_PARAMETER_NULL : ERROR_1003;
}
static int32_t KYTY_SYSV_ABI CheckTwoThenParamInvalid(const void*, const void* b) {
	return b == nullptr ? ERROR_PARAMETER_NULL : ERROR_PARAMETER_INVALID;
}

static int32_t KYTY_SYSV_ABI CheckFirstAndThirdThenZero(const void* a, const void*, const void* c) {
	return a == nullptr || c == nullptr ? ERROR_PARAMETER_NULL : OK;
}
static int32_t KYTY_SYSV_ABI CheckFirstAndThirdThen1003(const void* a, const void*, const void* c) {
	return a == nullptr || c == nullptr ? ERROR_PARAMETER_NULL : ERROR_1003;
}

static int32_t KYTY_SYSV_ABI CheckAllSixThenZero(const void* a, const void* b, const void* c,
                                                 const void* d, const void* e, const void* f) {
	return a == nullptr || b == nullptr || c == nullptr || d == nullptr || e == nullptr ||
	               f == nullptr
	           ? ERROR_PARAMETER_NULL
	           : OK;
}

static int32_t KYTY_SYSV_ABI Slot3Check23ThenZero(uint64_t a, const void* b, const void* c) {
	if (b == nullptr || c == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	return a > 3 ? ERROR_PARAMETER_INVALID : OK;
}
static int32_t KYTY_SYSV_ABI Slot1Then1002(uint64_t a) {
	return a > 1 ? ERROR_PARAMETER_INVALID : ERROR_1002;
}
static int32_t KYTY_SYSV_ABI Slot1Check2Then1002(uint64_t a, const void* b) {
	if (b == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	return a > 1 ? ERROR_PARAMETER_INVALID : ERROR_1002;
}
static int32_t KYTY_SYSV_ABI Slot1ThenMinusOne(uint64_t a) {
	return a > 1 ? ERROR_PARAMETER_INVALID : -1;
}
static int32_t KYTY_SYSV_ABI Slot2ThenMinusOne(uint64_t a) {
	return a > 2 ? ERROR_PARAMETER_INVALID : -1;
}
static int32_t KYTY_SYSV_ABI Slot2Then1002(uint64_t a) {
	return a > 2 ? ERROR_PARAMETER_INVALID : ERROR_1002;
}
static int32_t KYTY_SYSV_ABI Slot2Then1003(uint64_t a) {
	return a > 2 ? ERROR_PARAMETER_INVALID : ERROR_1003;
}
static int32_t KYTY_SYSV_ABI Slot2Check2Then002C(uint64_t a, const void* b) {
	if (b == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	return a > 2 ? ERROR_PARAMETER_INVALID : ERROR_002C;
}
static int32_t KYTY_SYSV_ABI Index0Check2ThenZero(uint64_t a, const void* b) {
	if (b == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	return a != 0 ? ERROR_100F : OK;
}

static int32_t KYTY_SYSV_ABI WriteStateTwo(void* a) {
	if (a == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	static constexpr uint8_t bytes[] = {0x02, 0x00, 0x00, 0x00, 0x00};
	std::memcpy(a, bytes, sizeof(bytes));
	return OK;
}
static int32_t KYTY_SYSV_ABI WriteSize02000Align0100(uint64_t* a, uint64_t* b) {
	if (a == nullptr || b == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	*a = 0x2000;
	*b = 0x100;
	return OK;
}
static int32_t KYTY_SYSV_ABI WriteFourConstants(void* a) {
	if (a == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	static constexpr uint8_t bytes[] = {0xe1, 0xf0, 0x74, 0x3c, 0xd8, 0xf0, 0x74, 0x3c,
	                                    0x1f, 0xf1, 0x74, 0x3c, 0xd8, 0xf0, 0x74, 0x3c};
	std::memcpy(a, bytes, sizeof(bytes));
	return OK;
}
static int32_t KYTY_SYSV_ABI WriteSixHalvesThenInvalidHandle(uint64_t, void* b) {
	if (b == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	static constexpr uint8_t bytes[] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f,
	                                    0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x00,
	                                    0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x3f};
	std::memcpy(b, bytes, sizeof(bytes));
	return ERROR_HANDLE_INVALID;
}
static int32_t KYTY_SYSV_ABI WriteTwelveHalvesThenInvalidHandle(uint64_t, void* b) {
	if (b == nullptr) {
		return ERROR_PARAMETER_NULL;
	}
	static constexpr uint8_t bytes[] = {
	    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x3f,
	    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x3f,
	    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
	std::memcpy(b, bytes, sizeof(bytes));
	return ERROR_HANDLE_INVALID;
}

// Gaze and calibration entry points: the headset has no eye tracker.
static int32_t KYTY_SYSV_ABI GazeCalibrationData(const void*) { return ERROR_PARAMETER_NULL; }
static int32_t KYTY_SYSV_ABI GazeSetUserCalibrationData(const void*) { return ERROR_PARAMETER_NULL; }
static int32_t KYTY_SYSV_ABI GazeObjectSelectionInitialize(const void*) {
	return ERROR_PARAMETER_NULL;
}
static int32_t KYTY_SYSV_ABI GazeObjectSelectionTerminate() { return ERROR_002C; }
static int32_t KYTY_SYSV_ABI GazeObjectSelectionQueryMemory(const void* a, const void* b) {
	return a == nullptr || b == nullptr ? ERROR_PARAMETER_NULL : ERROR_PARAMETER_INVALID;
}
static int32_t KYTY_SYSV_ABI GazeObjectSelectionGetSelectedObject(const void* a, const void* b) {
	return a == nullptr || b == nullptr ? ERROR_PARAMETER_NULL : ERROR_PARAMETER_INVALID;
}
static int32_t KYTY_SYSV_ABI GazeDeviceStatus(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_0004;
}
static int32_t KYTY_SYSV_ABI GazeUserCalibrationStatus(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_0004;
}
static int32_t KYTY_SYSV_ABI GazeCalibrationDataMaxSize(int32_t, const void* b) {
	return b == nullptr ? ERROR_PARAMETER_NULL : ERROR_PARAMETER_INVALID;
}
static int32_t KYTY_SYSV_ABI GazeInsertRawDataWithHandle(int32_t, const void* b) {
	return b == nullptr ? ERROR_PARAMETER_NULL : ERROR_HANDLE_INVALID;
}
static int32_t KYTY_SYSV_ABI GazeGetEnabledEye(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : ERROR_0004;
}
static int32_t KYTY_SYSV_ABI GazeStartOrStopCalibration() { return ERROR_0004; }
static int32_t KYTY_SYSV_ABI GazeSetCalibrationPoint(const void*) { return ERROR_0004; }
static int32_t KYTY_SYSV_ABI GazeSetEnabledEyeValue(int32_t) { return ERROR_0004; }
static int32_t KYTY_SYSV_ABI GazeActivateTracking(int32_t) { return OK; }
static int32_t KYTY_SYSV_ABI GazeSetIpdOffset(uint8_t, float) { return OK; }
static int32_t KYTY_SYSV_ABI GazeSetFieldOfView(const void* a) {
	return a == nullptr ? ERROR_PARAMETER_NULL : OK;
}

// Reprojection entry points with no host counterpart.
static int32_t KYTY_SYSV_ABI ReprojectionNeedsInit() {
	return GetReprojectionState() == nullptr ? ERROR_REPROJECTION_NOT_INITIALIZED : OK;
}
static int32_t KYTY_SYSV_ABI ReprojectionGetCurrentOutput() {
	return ERROR_REPROJECTION_NOT_INITIALIZED;
}
static int32_t KYTY_SYSV_ABI ReprojectionUserEvent() { return ERROR_REPROJECTION_NOT_INITIALIZED; }
static Graphics::SizeAlign KYTY_SYSV_ABI ReprojectionMirroringDisplaySize() {
	return {0x5FA0000, 0x10000};
}
static Graphics::SizeAlign KYTY_SYSV_ABI ReprojectionMirroringWorkSize() {
	return {0x4000, 0x100};
}
static Graphics::SizeAlign KYTY_SYSV_ABI ReprojectionSeeThroughSize() {
	return {0x1106000, 0x100};
}
static int32_t KYTY_SYSV_ABI ReprojectionSetAllowPositional(uint8_t mode) {
	if (mode > 5) {
		return ERROR_PARAMETER_INVALID;
	}
	g_allow_positional_reprojection.store(mode, std::memory_order_relaxed);
	return OK;
}
static int32_t KYTY_SYSV_ABI ReprojectionTerminate() {
	std::scoped_lock lock {g_reprojection_mutex};
	g_reprojection_state.store(nullptr, std::memory_order_release);
	return OK;
}

static int32_t KYTY_SYSV_ABI
Hmd2ReprojectionSetParamWithBuffer(uint32_t, uint64_t, const void* param, uint64_t) {
	PRINT_NAME();
	if (GetReprojectionState() == nullptr) {
		return ERROR_REPROJECTION_NOT_INITIALIZED;
	}
	return param == nullptr ? ERROR_PARAMETER_NULL : VideoOut::VIDEO_OUT_ERROR_INVALID_INDEX;
}

} // namespace Hmd2

LIB_DEFINE(InitHmd2_1) {
	LIB_FUNC("c812oYs7Vsc", Hmd2::Hmd2Initialize);
	LIB_FUNC("bIi4YUfSRys", Hmd2::Hmd2GetDeviceInformation);
	LIB_FUNC("4BlE4IPXP0Q", Hmd2::Hmd2GetDeviceInformationByHandle);
	LIB_FUNC("gF8+lvc7GuQ", Hmd2::Hmd2GetFieldOfViewWithoutHandle);
	LIB_FUNC("U-CnbmeyYaA", Hmd2::Hmd2ReprojectionQueryBufferSizeAlign);
	LIB_FUNC("-C2nkoEYOnU", Hmd2::Hmd2ReprojectionQueryDisplayBufferSizeAlign);
	LIB_FUNC("C0rPwER-yxg", Hmd2::Hmd2ReprojectionInitialize);
	LIB_FUNC("VVvFh51o20s", Hmd2::Hmd2ReprojectionEnableVrMode);
	LIB_FUNC("FkQX7rjFomk", Hmd2::Hmd2ReprojectionSetTiming);
	LIB_FUNC("f3kPeoTZnIE", Hmd2::Hmd2Open);
	LIB_FUNC("Al4qjNREVQQ", Hmd2::Hmd2SetVibration);
	LIB_FUNC("Ocf081WpBpA", Hmd2::Hmd2ReprojectionBeginFrame);
	LIB_FUNC("SVEG+1D7qHA", Hmd2::Hmd2ReprojectionGetPredictedDisplayTime);
	LIB_FUNC("hA9LshbSkzw", Hmd2::Hmd2ReprojectionSetRenderConfig);
	LIB_FUNC("xMo9ENEu2E0", Hmd2::Hmd2ReprojectionSetParam);
	LIB_FUNC("8GkaY2B7opM", Hmd2::Hmd2ReprojectionGetStatus);
	LIB_FUNC("lAoFUedcfqA", Hmd2::Hmd2GazeGetResult);
	LIB_FUNC("retc+-uRMhk", Hmd2::Hmd2GazeGetResultForFoveatedRendering);

	// Device lifetime.
	LIB_FUNC("oPhtjySuHa8", Hmd2::Hmd2Close);
	LIB_FUNC("QU2M1pPNbaY", Hmd2::Hmd2Terminate);
	LIB_FUNC("E+b+c1Idyew", Hmd2::Hmd2GetFieldOfView);
	LIB_FUNC("jp0apqNGgi8", Hmd2::GazeSetIpdOffset);
	LIB_FUNC("JngJzgNbu8U", Hmd2::GazeSetFieldOfView);

	// Reprojection surface not driven by the host.
	LIB_FUNC("asilo8VNGvg", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("wj1kOyNF4vM", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("Qx7SkcgAzok", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("+seEJVlljr0", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("DIwqTkcZiJo", Hmd2::ReprojectionUserEvent);
	LIB_FUNC("64ERZWVFBTE", Hmd2::ReprojectionUserEvent);
	LIB_FUNC("z0+0gXUJWs8", Hmd2::ReprojectionUserEvent);
	LIB_FUNC("rjAd4nCY4DM", Hmd2::ReprojectionUserEvent);
	LIB_FUNC("Acyg4vTdGm0", Hmd2::ReprojectionGetCurrentOutput);
	LIB_FUNC("y5KkDDuMHgs", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("vLAtmPrkhzM", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("d8tj1HuVDWo", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("-FpzB+sfcYg", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("AKFG8NZKmA4", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("HgAFXGoylUo", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("iwgcUhTwJIs", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("5WRTgLI6Ius", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("RJNKUeUrmL4", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("xOcDEr75sWA", Hmd2::ReprojectionNeedsInit);
	LIB_FUNC("uv0Ae+jCeWY", Hmd2::ReprojectionSetAllowPositional);
	LIB_FUNC_IN("Hmd2ReprojectionPositional", "uv0Ae+jCeWY",
	            Hmd2::ReprojectionSetAllowPositional);
	LIB_FUNC("wEO+gMHs9NU", Hmd2::ReprojectionMirroringDisplaySize);
	LIB_FUNC("Pb1d+j-bBSc", Hmd2::ReprojectionMirroringWorkSize);
	LIB_FUNC("JWBl3Uq6q8k", Hmd2::ReprojectionSeeThroughSize);
	LIB_FUNC("QxBJF-G2v5k", Hmd2::Hmd2ReprojectionSetParamWithBuffer);
	LIB_FUNC("4Q11W4M2h5Q", Hmd2::ReprojectionTerminate);

	// Gaze tracking is absent: DISABLE results or the documented error status.
	LIB_FUNC("DIU1sFRRaiE", Hmd2::GazeCalibrationData);
	LIB_FUNC("ZQvU4vDzZGQ", Hmd2::GazeSetUserCalibrationData);
	LIB_FUNC("+rExHeC9lP0", Hmd2::GazeObjectSelectionInitialize);
	LIB_FUNC("V1kLQmP-17U", Hmd2::GazeObjectSelectionTerminate);
	LIB_FUNC("LxPIfjHaY4c", Hmd2::GazeObjectSelectionQueryMemory);
	LIB_FUNC("w8gBTTdg+po", Hmd2::GazeObjectSelectionGetSelectedObject);
	LIB_FUNC("sDP7hZ-P6OI", Hmd2::GazeDeviceStatus);
	LIB_FUNC("J+eVNbN9ndY", Hmd2::GazeUserCalibrationStatus);
	LIB_FUNC("LCQzi5ILGrY", Hmd2::GazeCalibrationDataMaxSize);
	LIB_FUNC("wEHILc7TP04", Hmd2::GazeInsertRawDataWithHandle);
	LIB_FUNC("638Tmg5y6U4", Hmd2::GazeGetEnabledEye);
	LIB_FUNC("-tnG5UJPvAc", Hmd2::GazeStartOrStopCalibration);
	LIB_FUNC("FPhFmG+jXuQ", Hmd2::GazeStartOrStopCalibration);
	LIB_FUNC("yL1CZaciFWE", Hmd2::GazeSetCalibrationPoint);
	LIB_FUNC("ecZVjQdwmBI", Hmd2::GazeSetEnabledEyeValue);
	LIB_FUNC("CVcL2Cu2AEI", Hmd2::GazeActivateTracking);

	// Internal hardware service entry points.
	LIB_FUNC("vDgpdS2N9Rw", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("Ri35gKTZpvE", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("1HZNE6jhBnQ", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("JYXAuQFnPyw", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("VuPKqCu3wzw", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("GSThagVyW5U", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("J4qE5N937MY", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("-kZT7X7OMg0", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("1ewLtng-SVk", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("OXQ1EDf02XU", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("IAxfMTvFm0M", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("qTJtAtaLeno", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("j7Q16UX6l34", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("zdQfyDK9Ods", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("aPRwp9GnljM", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("MjY1gBSaed0", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("evAMjJYHqW4", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("r93FLEZ3BBk", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("IdYURdEdNFo", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("PWAUwOTHbbo", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("WzaEApHnsP8", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("dXzQI8QVY7Y", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("cCvFKGqRh1k", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("uj4-2VEAFPU", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("sIaGStI-iLM", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("B0b8DeIUGes", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("HclLg4Oj5yw", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("VbEvrQXsZyY", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("bB6MKZi5UCQ", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("-tfbonl+WQY", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("2SKT0BRtx3E", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("3QeK+UQhQ6E", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("3pDi+jA6KJk", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("4T2BwvPfjBc", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("59Y3+iDqQ9g", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("6C+RGsvjso8", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("8fD-qW5613w", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("9LAduDPO1l4", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("LhkhUcnvr50", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("M+-H47IrheM", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("To8P2TqB7wQ", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("Y9nTuOhR33M", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("jFRKDYOEfwk", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("mqJ6Uap+rl0", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("nRlyGeWHXkI", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("no4JSSXmtcI", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("r8+qii39+rs", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("vjeYMxRprPc", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("sXaPEPY-fLA", Hmd2::Hmd2BeforeInitNotInit);
	LIB_FUNC("3F5inHhKzXg", Hmd2::Hmd2BeforeInitNotInit);
	LIB_FUNC("kAMsjYHBbNQ", Hmd2::Hmd2BeforeInit0004);
	LIB_FUNC("5m73zmLpsQ0", Hmd2::Hmd2BeforeInit0004);
	LIB_FUNC("EPeH4xuQ2XQ", Hmd2::Hmd2BeforeInit0004);
	LIB_FUNC("TJ8lyRsjFY4", Hmd2::Hmd2BeforeInit0004);
	LIB_FUNC("-XQVcLnyX68", Hmd2::Hmd2BeforeInit0004);
	LIB_FUNC("giQwQoHhYYA", Hmd2::Hmd2BeforeInit0004);
	LIB_FUNC("RRy9WmqZfgU", Hmd2::Hmd2BeforeInitParamNull);
	LIB_FUNC("uobR4m9lgwc", Hmd2::Hmd2BeforeInitParamNull);
	LIB_FUNC("-XPk5KWBYdo", Hmd2::Hmd2BeforeInitParamNull);
	LIB_FUNC("CTM7QPLJF9Q", Hmd2::Hmd2BeforeInitParamNull);
	LIB_FUNC("bBh5bCp9coo", Hmd2::Hmd2BeforeInitParamInvalid);
	LIB_FUNC("G3PNDE2VjfY", Hmd2::Hmd2BeforeInitParamInvalid);
	LIB_FUNC("-fJKh4SnFR0", Hmd2::Hmd2BeforeInitParamInvalid);
	LIB_FUNC("jUA2s-l0npY", Hmd2::Hmd2BeforeInitParamInvalid);
	LIB_FUNC("eBGK-o6E4RQ", Hmd2::Hmd2BeforeInitParamInvalid);
	LIB_FUNC("EAkv8Mqt33E", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("Rv7bkmKvmz0", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("qsmAtGw1Ncc", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("uKhwYoMsIsA", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("WNdaigr94dI", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("P6S5ZVWf-H0", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("sun6NWE1sdg", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("--TFsJYXo04", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("1oPZizn0SNA", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("TwCpE-nNrlo", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("jkqAeQfdtxw", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("+l0RQph81Z8", Hmd2::Hmd2BeforeInitMinusOne);
	LIB_FUNC("9WeZr4kYfzk", Hmd2::CheckFirstThen0004);
	LIB_FUNC("N+5h1hCOFAg", Hmd2::CheckFirstThen0004);
	LIB_FUNC("w2vEs2y5ZmE", Hmd2::CheckFirstThen0004);
	LIB_FUNC("L5gat1pe0y0", Hmd2::CheckFirstThen0004);
	LIB_FUNC("AHk7nGSzef0", Hmd2::CheckFirstThen0004);
	LIB_FUNC("l63QYAUuogc", Hmd2::CheckFirstThen0004);
	LIB_FUNC("mrcBySCdXSo", Hmd2::CheckFirstThen0004);
	LIB_FUNC("ieBra+td8sU", Hmd2::CheckFirstThen0004);
	LIB_FUNC("s+rzBnewgGs", Hmd2::CheckFirstThen0004);
	LIB_FUNC("Nfcm0GBdzZI", Hmd2::CheckFirstThen0004);
	LIB_FUNC("Tc9rasWfrm4", Hmd2::CheckFirstThen0004);
	LIB_FUNC("D7576PUbUjk", Hmd2::CheckFirstThen0004);
	LIB_FUNC("8ETtFtp5zqY", Hmd2::CheckFirstThenZero);
	LIB_FUNC("R62liQQIAaA", Hmd2::CheckFirstThenZero);
	LIB_FUNC("IG4y+drWAWw", Hmd2::CheckFirstThen1002);
	LIB_FUNC("rhYUml9vppE", Hmd2::CheckFirstThen1002);
	LIB_FUNC("6574xHS+jZk", Hmd2::CheckFirstThen1002);
	LIB_FUNC("mXzaY6xVoxg", Hmd2::CheckFirstThen1002);
	LIB_FUNC("6af-HIZQQn4", Hmd2::CheckFirstThen1002);
	LIB_FUNC("A0XKI-WjxK8", Hmd2::CheckFirstThen1002);
	LIB_FUNC("EtslTnqO1xU", Hmd2::CheckFirstThenMinusOne);
	LIB_FUNC("hfrnRTryKQQ", Hmd2::CheckFirstThenMinusOne);
	LIB_FUNC("MMc+bSlqkzk", Hmd2::CheckFirstThenParamInvalid);
	LIB_FUNC("z-serf9vsb0", Hmd2::CheckAllSixThenZero);
	LIB_FUNC("ng6eI8uA0h4", Hmd2::CheckFirstThen1003);
	LIB_FUNC("ZupCJmV5BDI", Hmd2::CheckFirstTwoThen1002);
	LIB_FUNC("mAQZwOX1IHU", Hmd2::CheckTwoThen1003);
	LIB_FUNC("tuqJO6O6cb4", Hmd2::Slot1ThenMinusOne);
	LIB_FUNC("fd4fu1cziaI", Hmd2::Slot1ThenMinusOne);
	LIB_FUNC("K1GELwlaaGc", Hmd2::Slot2ThenMinusOne);

	// Legacy and unknown exports report success without side effects.
	LIB_FUNC("CBkVZi9WhVo", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("Prx62Z9TC9M", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("ZIkYdfc5p1o", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("hvGZSIlA7lk", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("mt1yhLrXOMk", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("qug-eu8URpA", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("rmaZr-K8c+s", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("y0VEHlxFQFs", Hmd2::Hmd2BeforeInit0);

	// Shared argument-check entry points used by several legacy NIDs.
	LIB_FUNC("9Gee0ef8a+U", Hmd2::Hmd2BeforeInit0004);
	LIB_FUNC("JJKY-BtQJLg", Hmd2::Hmd2BeforeInit1002);
	LIB_FUNC("9kj9vw8UShQ", Hmd2::Hmd2BeforeInit1003);
	LIB_FUNC("zROtb46jTj4", Hmd2::Hmd2BeforeInitNotInit);
	LIB_FUNC("MTuFeL9184E", Hmd2::Hmd2BeforeInitParamInvalid);
	LIB_FUNC("m35gtHuanXU", Hmd2::Hmd2BeforeInitParamNull);
	LIB_FUNC("9up+EPhw1No", Hmd2::Hmd2BeforeInitReproj);
	LIB_FUNC("BWqcwjCozzI", Hmd2::Hmd2BeforeInit0400);
	LIB_FUNC("PRz7TdBGUI0", Hmd2::Hmd2BeforeInit20000);
	LIB_FUNC("IsC4R4bZFVU", Hmd2::Hmd2BeforeInit0);
	LIB_FUNC("IRMUFu+uG5s", Hmd2::CheckAllSixThenZero);
	LIB_FUNC("zn7PHGzzEyI", Hmd2::CheckFirstAndThirdThen1003);
	LIB_FUNC("oacDkQkinLo", Hmd2::CheckFirstAndThirdThenZero);
	LIB_FUNC("kozvHBNyxf0", Hmd2::CheckFirstThen0004);
	LIB_FUNC("pUm8t8xWhFg", Hmd2::CheckFirstThen1002);
	LIB_FUNC("mPPGgjyJrCI", Hmd2::CheckFirstThen1010);
	LIB_FUNC("Im0qL0j9Ubg", Hmd2::CheckFirstThen800D0203);
	LIB_FUNC("Ng8zEkGxDNs", Hmd2::CheckFirstThenMinusOne);
	LIB_FUNC("NpZHgvSYgEA", Hmd2::CheckFirstThenParamInvalid);
	LIB_FUNC("BKPR3RZ5aO4", Hmd2::CheckFirstThenZero);
	LIB_FUNC("PPX68fNToFM", Hmd2::CheckFirstTwoThenParamInvalid);
	LIB_FUNC("xQs62qCk1EI", Hmd2::CheckTwoThen002C);
	LIB_FUNC("W-ZIlUXcrNA", Hmd2::CheckTwoThen1002);
	LIB_FUNC("72U64E+0z6U", Hmd2::CheckTwoThenParamInvalid);
	LIB_FUNC("wiv8+7ogrq0", Hmd2::Index0Check2ThenZero);
	LIB_FUNC("Z389vAm47Ys", Hmd2::Slot1Check2Then1002);
	LIB_FUNC("19wrIIiqFgM", Hmd2::Slot1Then1002);
	LIB_FUNC("cDcrvEG8j8k", Hmd2::Slot1ThenMinusOne);
	LIB_FUNC("wQ44gBwBw44", Hmd2::Slot2Check2Then002C);
	LIB_FUNC("RFn39VCHjGY", Hmd2::Slot2Then1002);
	LIB_FUNC("FRoSjceDv10", Hmd2::Slot2Then1003);
	LIB_FUNC("UxMg7iL4nRs", Hmd2::Slot2ThenMinusOne);
	LIB_FUNC("MXhloJ6Iw3w", Hmd2::Slot3Check23ThenZero);
	LIB_FUNC("omimgG5itSs", Hmd2::WriteStateTwo);
	LIB_FUNC("6PeHcAaKYg8", Hmd2::WriteSize02000Align0100);
	LIB_FUNC("yur+xPdWPAg", Hmd2::WriteFourConstants);
	LIB_FUNC("jM3NEJA11yw", Hmd2::WriteSixHalvesThenInvalidHandle);
	LIB_FUNC("b0H-n-tUk0U", Hmd2::WriteTwelveHalvesThenInvalidHandle);
}

} // namespace Libs
