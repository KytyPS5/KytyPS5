#ifndef EMULATOR_SRC_LIBS_HMD2_H_
#define EMULATOR_SRC_LIBS_HMD2_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace Libs::Hmd2 {

inline constexpr uint32_t PANEL_WIDTH  = 4000;
inline constexpr uint32_t PANEL_HEIGHT = 2040;
inline constexpr uint64_t OUTPUT_MODE_89_91HZ  = 0x2000c;
inline constexpr uint64_t OUTPUT_MODE_119_88HZ = 0x2000f;
inline constexpr int32_t ERROR_REPROJECTION_NOT_INITIALIZED = -1972240373; // 0x8a72000b

// Virtual ER15 field of view per eye: 55/42.5/51.2/51.2 degrees. "Out" is the temporal side and
// "in" the nasal side. These tangents describe that geometry, not bit-exact firmware output.
inline constexpr float FOV_TAN_OUT    = 1.4281480312f;
inline constexpr float FOV_TAN_IN     = 0.9163311720f;
inline constexpr float FOV_TAN_TOP    = 1.2437491417f;
inline constexpr float FOV_TAN_BOTTOM = 1.2437491417f;

// Each eye sits half the lens separation to the side of the head.
inline constexpr uint8_t LENS_SEPARATION_MM = 63;
inline constexpr float   EYE_OFFSET_M       = LENS_SEPARATION_MM / 2000.0f;

struct ReprojectionState {
	std::atomic<uint64_t> output_mode {0};
	std::atomic<uint32_t> timing_us {3000};
};

[[nodiscard]] ReprojectionState* GetReprojectionState();

struct SceFVector3 {
	float x;
	float y;
	float z;
};

// Guest ABI layouts shared with the Hmd2 tests; keep the static asserts in
// sync with the SCE documentation.
struct SceHmd2InitializeParam {
	void*   reserved0;
	uint8_t reserved[8];
};

struct SceHmd2DeviceInformation {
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

struct SceHmd2GazeGetResultParam {
	uint32_t sizeOfThis;
	int32_t  handle;
	int64_t  flipArg;
};

struct SceHmd2GazeEyeResult {
	int32_t isPupilDiameterValid;
	float   pupilDiameter;
	int32_t isBlink;
};

struct SceHmd2GazeResult {
	uint32_t             sizeOfThis;
	int32_t              status;
	uint64_t             timestamp;
	int32_t              isGazeValid;
	SceFVector3          gazeDirection;
	SceHmd2GazeEyeResult left;
	SceHmd2GazeEyeResult right;
};

static_assert(sizeof(SceHmd2InitializeParam) == 16);
static_assert(offsetof(SceHmd2InitializeParam, reserved) == 8);
static_assert(sizeof(SceHmd2DeviceInformation) == 28);
static_assert(offsetof(SceHmd2DeviceInformation, deviceInfo) == 8);
static_assert(offsetof(SceHmd2DeviceInformation, hmuMount) == 20);
static_assert(offsetof(SceHmd2DeviceInformation, virtualImageDistance) == 24);
static_assert(sizeof(SceHmd2GazeGetResultParam) == 16);
static_assert(offsetof(SceHmd2GazeGetResultParam, flipArg) == 8);
static_assert(sizeof(SceHmd2GazeResult) == 56);
static_assert(offsetof(SceHmd2GazeResult, gazeDirection) == 20);
static_assert(offsetof(SceHmd2GazeResult, right) == 44);

// Guest ABI layouts shared with the Hmd2 tests; keep the static asserts in
// sync with the SCE documentation.
struct SceHmd2ReprojectionSource {
	uint32_t    layerType;
	uint32_t    data[73]; // VR3D: srcL texture, srcR texture, ...; VR2D: src texture, ...
	const void* option;
};

struct SceHmd2ReprojectionBuffer {
	const SceHmd2ReprojectionSource* src;
	uint32_t                         srcCount;
};

static_assert(sizeof(SceHmd2ReprojectionSource) == 304);
static_assert(offsetof(SceHmd2ReprojectionSource, option) == 296);
static_assert(sizeof(SceHmd2ReprojectionBuffer) == 16);

// The headset video-out port registers SceHmd2ReprojectionBuffer objects. A VR3D
// layer carries a left and a right eye texture; a VR2D layer carries one. Each
// eye is either its own guest image or a slice of a shared array image.
struct ReprojectionSurface {
	uint64_t address;
	uint32_t width;
	uint32_t height;
	uint64_t pixel_format; // SceVideoOutPixelFormat
	// Stereo fields; has_right is false for single-texture sources.
	bool     has_right     = false;
	uint64_t right_address = 0; // Equals address when both eyes share an array image.
	uint32_t left_layer    = 0; // First array slice of each eye inside its image.
	uint32_t right_layer   = 0;
	uint32_t image_layers  = 1; // Array slices the image at address spans.
	uint32_t image_layers2 = 1; // Array slices the image at right_address spans.
};

[[nodiscard]] bool GetReprojectionSurface(const void*          reprojection_buffer,
                                          ReprojectionSurface& out);

} // namespace Libs::Hmd2

#endif // EMULATOR_SRC_LIBS_HMD2_H_
