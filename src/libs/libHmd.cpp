#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdint>

namespace Libs {

LIB_NAME("Hmd", "Hmd");

namespace Hmd {

// libSceHmd (PS VR1) error codes.
constexpr int ALREADY_INITIALIZED = static_cast<int>(0x81110001u);
constexpr int NOT_INITIALIZED     = static_cast<int>(0x81110002u);
constexpr int INVALID_HANDLE      = static_cast<int>(0x81110003u);
constexpr int DEVICE_DISCONNECTED = static_cast<int>(0x81110004u);
constexpr int PARAMETER_NULL      = static_cast<int>(0x81110008u);
constexpr int PARAMETER_INVALID   = static_cast<int>(0x81110009u);
constexpr int UNSUPPORTED_FEATURE = static_cast<int>(0x81110016u);

// SceHmdDeviceStatus.
enum DeviceStatus : uint32_t {
	DEVICE_READY            = 0,
	DEVICE_NOT_READY        = 1,
	DEVICE_NOT_DETECTED     = 2,
	DEVICE_HMU_DISCONNECTED = 3,
};

struct InitializeParam {
	void*       reserved0;
	uint8_t     reserved[8];
};
static_assert(sizeof(InitializeParam) == 16);

struct DeviceInformation {
	uint32_t status; // DeviceStatus
	int32_t  userId;
	uint8_t  reserved0[4];
	uint32_t panelWidth;
	uint32_t panelHeight;
	uint16_t latency90Hz;
	uint16_t latency120Hz;
	uint8_t  hmuMount;
	uint8_t  reserved1[7];
};
static_assert(sizeof(DeviceInformation) == 32);

static std::atomic<bool> g_initialized {false};

static int KYTY_SYSV_ABI Initialize(const InitializeParam* param) {
	PRINT_NAME();

	if (param == nullptr) {
		return PARAMETER_NULL;
	}
	if (param->reserved0 != nullptr) {
		return UNSUPPORTED_FEATURE;
	}
	return g_initialized.exchange(true) ? ALREADY_INITIALIZED : OK;
}

static int KYTY_SYSV_ABI Initialize315(const InitializeParam* param) {
	return Initialize(param);
}

static int KYTY_SYSV_ABI Terminate() {
	return g_initialized.exchange(false) ? OK : NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI Open(int32_t user_id, int32_t type, int32_t index, const void* param) {
	PRINT_NAME();

	if (!g_initialized.load()) {
		return NOT_INITIALIZED;
	}
	if (type != 0 || index != 0 || param != nullptr || user_id == -1 || user_id == 0xff) {
		return PARAMETER_INVALID;
	}
	// There is no PS VR1 headset behind this library.
	return DEVICE_DISCONNECTED;
}

static int KYTY_SYSV_ABI Close(int32_t handle) {
	(void)handle;
	return g_initialized.load() ? INVALID_HANDLE : NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI GetDeviceInformation(DeviceInformation* info) {
	if (info == nullptr) {
		return PARAMETER_NULL;
	}
	if (!g_initialized.load()) {
		return NOT_INITIALIZED;
	}
	*info          = {};
	info->status   = DEVICE_NOT_DETECTED;
	info->userId   = -1;
	return OK;
}

// Before Initialize only handle queries are answered, and they report "not initialized".
static int QueryHandleBeforeInitialize(int32_t handle) {
	if (handle != 0) {
		return INVALID_HANDLE;
	}
	return NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI GetDeviceInformationByHandle(int32_t handle, DeviceInformation* info) {
	if (g_initialized.load()) {
		return INVALID_HANDLE;
	}
	const int result = QueryHandleBeforeInitialize(handle);
	return result == NOT_INITIALIZED && info == nullptr ? PARAMETER_NULL : result;
}

static int KYTY_SYSV_ABI InternalGetDeviceStatus(uint32_t* status) {
	if (status == nullptr) {
		return PARAMETER_NULL;
	}
	*status = DEVICE_NOT_DETECTED;
	return OK;
}

static int KYTY_SYSV_ABI GetFieldOfView(int32_t handle, void* field_of_view) {
	if (field_of_view == nullptr) {
		return PARAMETER_NULL;
	}
	if (g_initialized.load()) {
		return INVALID_HANDLE;
	}
	return QueryHandleBeforeInitialize(handle);
}

static int KYTY_SYSV_ABI Get2DEyeOffset(int32_t handle, void* left, void* right) {
	(void)left;
	(void)right;
	return g_initialized.load() ? INVALID_HANDLE : NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI GetInertialSensorData(int32_t handle, void* data, uint32_t count) {
	(void)handle;
	(void)data;
	(void)count;
	return g_initialized.load() ? INVALID_HANDLE : NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI GetAssyError(void* data) {
	if (data == nullptr) {
		return PARAMETER_NULL;
	}
	return g_initialized.load() ? DEVICE_DISCONNECTED : NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI CommandQueryHandle(int32_t handle) {
	if (handle != 0) {
		return INVALID_HANDLE;
	}
	return NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI DistortionGetCorrectionCommand(int32_t handle, const void* param,
                                                      void* command_buffer) {
	(void)param;
	(void)command_buffer;
	return CommandQueryHandle(handle);
}

static int KYTY_SYSV_ABI GetDistortionCorrectionCommand(int32_t handle, const void* param,
                                                       void* command_buffer) {
	return DistortionGetCorrectionCommand(handle, param, command_buffer);
}

static int KYTY_SYSV_ABI DistortionGetWideNearCorrectionCommand(int32_t handle, const void* param,
                                                              void* command_buffer) {
	(void)param;
	(void)command_buffer;
	return CommandQueryHandle(handle);
}

static int KYTY_SYSV_ABI GetWideNearDistortionCorrectionCommand(int32_t handle, const void* param,
                                                              void* command_buffer) {
	return DistortionGetWideNearCorrectionCommand(handle, param, command_buffer);
}

static int KYTY_SYSV_ABI DistortionGet2dVrCommand(int32_t handle, const void* param,
                                                void* command_buffer) {
	if (param == nullptr || command_buffer == nullptr) {
		return PARAMETER_NULL;
	}
	return CommandQueryHandle(handle);
}

static int KYTY_SYSV_ABI Get2dVrCommand(int32_t handle, const void* param, void* command_buffer) {
	return DistortionGet2dVrCommand(handle, param, command_buffer);
}

static int KYTY_SYSV_ABI InternalRegisterEventCallback(void* callback) {
	(void)callback;
	return OK;
}

static int KYTY_SYSV_ABI InternalMmapIsConnect() {
	return OK;
}

static int KYTY_SYSV_ABI InternalIsVr2d() {
	return 0; // false
}

static int KYTY_SYSV_ABI DistortionGetCompoundEyeCorrectionCommand() {
	return PARAMETER_INVALID;
}

static int KYTY_SYSV_ABI DistortionGetWorkMemoryAlign() {
	return 0x400;
}

static int KYTY_SYSV_ABI DistortionGetWorkMemorySize() {
	return 0x20000;
}

static int KYTY_SYSV_ABI ReprojectionQueryOnionBuffAlign() {
	return 0x100;
}

static int KYTY_SYSV_ABI ReprojectionQueryGarlicBuffAlign() {
	return 0x100;
}

static int KYTY_SYSV_ABI ReprojectionQueryOnionBuffSize() {
	return 0x810;
}

static int KYTY_SYSV_ABI ReprojectionQueryGarlicBuffSize() {
	return 0x100000;
}

static int KYTY_SYSV_ABI NotInitialized() {
	return NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI UnknownOk() {
	return OK;
}

static int KYTY_SYSV_ABI UnknownInvalid() {
	return PARAMETER_INVALID;
}

} // namespace Hmd

LIB_DEFINE(InitHmd_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("-Bk71lPyry4", Hmd::UnknownInvalid);
	LIB_FUNC("-y4OUwFf4jE", Hmd::UnknownInvalid);
	LIB_FUNC("IC0NGmh-zS8", Hmd::UnknownInvalid);
	LIB_FUNC("NY2-gYo9ihI", Hmd::UnknownInvalid);
	LIB_FUNC("XMutp2-o9A4", Hmd::UnknownInvalid);
	LIB_FUNC("Y9QDFn3AjPA", Hmd::UnknownInvalid);
	LIB_FUNC("aTg7K0466r8", Hmd::UnknownInvalid);
	LIB_FUNC("eRVgwy9PbWg", Hmd::UnknownInvalid);
	LIB_FUNC("mVIneDkja6c", Hmd::UnknownInvalid);
	LIB_FUNC("miduc55U7q8", Hmd::UnknownOk);
	LIB_FUNC("nlAZlOKJy+c", Hmd::UnknownOk);
	LIB_FUNC("ox9NqLO9LhI", Hmd::UnknownInvalid);
	LIB_FUNC("oxoDINgOrZk", Hmd::UnknownInvalid);
	LIB_FUNC("qS18I6w2SZM", Hmd::UnknownInvalid);
	LIB_FUNC("rczCXLh2-b4", Hmd::UnknownOk);
	LIB_FUNC("sWZSZB-mnw4", Hmd::UnknownInvalid);
	LIB_FUNC("smQw6nT8PcA", Hmd::UnknownInvalid);
	LIB_FUNC("thTykLZ-tZs", Hmd::UnknownInvalid);
	LIB_FUNC("uab6BzXsfkk", Hmd::UnknownInvalid);
	LIB_FUNC("K4KnH0QkT2c", Hmd::Initialize);
	LIB_FUNC("s-J66ar9g50", Hmd::Initialize315);
	LIB_FUNC("z-RMILqP6tE", Hmd::Terminate);
	LIB_FUNC("d2g5Ij7EUzo", Hmd::Open);
	LIB_FUNC("6biw1XHTSqQ", Hmd::Close);
	LIB_FUNC("thDt9upZlp8", Hmd::GetDeviceInformation);
	LIB_FUNC("1pxQfif1rkE", Hmd::GetDeviceInformationByHandle);
	LIB_FUNC("PPCqsD8B5uM", Hmd::InternalGetDeviceStatus);
	LIB_FUNC("1PNiQR-7L6k", Hmd::InternalMmapIsConnect);
	LIB_FUNC("+PDyXnclP5w", Hmd::NotInitialized);
	LIB_FUNC("+UzzSnc0z9A", Hmd::NotInitialized);
	LIB_FUNC("+zPvzIiB+BU", Hmd::NotInitialized);
	LIB_FUNC("-6FjKlMA+Yc", Hmd::NotInitialized);
	LIB_FUNC("-Z+-9u98m9o", Hmd::NotInitialized);
	LIB_FUNC("-u82z1UhOq4", Hmd::NotInitialized);
	LIB_FUNC("0cQDAbkOt2A", Hmd::NotInitialized);
	LIB_FUNC("0wnZViigP9o", Hmd::NotInitialized);
	LIB_FUNC("0z2qLqedQH0", Hmd::NotInitialized);
	LIB_FUNC("1Xmb76MHXug", Hmd::NotInitialized);
	LIB_FUNC("1cS7W5J-v3k", Hmd::DistortionGetWorkMemoryAlign);
	LIB_FUNC("1gkbLH5+kxU", Hmd::InternalRegisterEventCallback);
	LIB_FUNC("36xDKk+Hw7o", Hmd::DistortionGetWorkMemorySize);
	LIB_FUNC("3JyuejcNhC0", Hmd::NotInitialized);
	LIB_FUNC("3jcyx7XOm7A", Hmd::NotInitialized);
	LIB_FUNC("3w8SkMfCHY0", Hmd::NotInitialized);
	LIB_FUNC("4AP0X9qGhqw", Hmd::NotInitialized);
	LIB_FUNC("4KIjvAf8PCA", Hmd::NotInitialized);
	LIB_FUNC("4hTD8I3CyAk", Hmd::NotInitialized);
	LIB_FUNC("5f-6lp7L5cY", Hmd::NotInitialized);
	LIB_FUNC("6+v7m1vwE+0", Hmd::NotInitialized);
	LIB_FUNC("67q17ERGBuw", Hmd::NotInitialized);
	LIB_FUNC("6CRWGc-evO4", Hmd::NotInitialized);
	LIB_FUNC("6RclvsKxr3I", Hmd::NotInitialized);
	LIB_FUNC("6kHBllapJas", Hmd::NotInitialized);
	LIB_FUNC("7as0CjXW1B8", Hmd::NotInitialized);
	LIB_FUNC("8A4T5ahi790", Hmd::NotInitialized);
	LIB_FUNC("8IS0KLkDNQY", Hmd::NotInitialized);
	LIB_FUNC("8Ick-e6cDVY", Hmd::DistortionGetWorkMemoryAlign);
	LIB_FUNC("8gH1aLgty5I", Hmd::NotInitialized);
	LIB_FUNC("9-jaAXUNG-A", Hmd::NotInitialized);
	LIB_FUNC("94+Ggm38KCg", Hmd::NotInitialized);
	LIB_FUNC("9exeDpk7JU8", Hmd::NotInitialized);
	LIB_FUNC("9z8Lc64NF1c", Hmd::NotInitialized);
	LIB_FUNC("A2jWOLPzHHE", Hmd::NotInitialized);
	LIB_FUNC("Aajiktl6JXU", Hmd::NotInitialized);
	LIB_FUNC("Asczi8gw1NM", Hmd::NotInitialized);
	LIB_FUNC("AxQ6HtktYfQ", Hmd::NotInitialized);
	LIB_FUNC("BTrQnC6fcAk", Hmd::NotInitialized);
	LIB_FUNC("BWY-qKM5hxE", Hmd::Get2DEyeOffset);
	LIB_FUNC("CRyJ7Q-ap3g", Hmd::NotInitialized);
	LIB_FUNC("Csuvq2MMXHU", Hmd::NotInitialized);
	LIB_FUNC("D5JfdpJKvXk", Hmd::DistortionGetWorkMemorySize);
	LIB_FUNC("E+dPfjeQLHI", Hmd::NotInitialized);
	LIB_FUNC("E0BLvy57IiQ", Hmd::NotInitialized);
	LIB_FUNC("E9scVxt0DNg", Hmd::NotInitialized);
	LIB_FUNC("EJwPtSSZykY", Hmd::NotInitialized);
	LIB_FUNC("EKn+IFVsz0M", Hmd::NotInitialized);
	LIB_FUNC("ER2ar8yUmbk", Hmd::DistortionGetCompoundEyeCorrectionCommand);
	LIB_FUNC("EwXvkZpo9Go", Hmd::NotInitialized);
	LIB_FUNC("F7Sndm5teWw", Hmd::NotInitialized);
	LIB_FUNC("GwFVF2KkIT4", Hmd::InternalIsVr2d);
	LIB_FUNC("HAr740Mt9Hs", Hmd::NotInitialized);
	LIB_FUNC("HT8qWOTOGmo", Hmd::DistortionGetCorrectionCommand);
	LIB_FUNC("IWybWbR-xvA", Hmd::ReprojectionQueryOnionBuffAlign);
	LIB_FUNC("L5WZgOTw41Y", Hmd::NotInitialized);
	LIB_FUNC("LMlWs+oKHTg", Hmd::InternalIsVr2d);
	LIB_FUNC("LWQpWHOSUvk", Hmd::InternalIsVr2d);
	LIB_FUNC("LjdLRysHU6Y", Hmd::NotInitialized);
	LIB_FUNC("LkBkse9Pit0", Hmd::NotInitialized);
	LIB_FUNC("MdV0akauNow", Hmd::NotInitialized);
	LIB_FUNC("Mzzz2HPWM+8", Hmd::NotInitialized);
	LIB_FUNC("NPQwYFqi0bs", Hmd::GetFieldOfView);
	LIB_FUNC("NTIbBpSH9ik", Hmd::NotInitialized);
	LIB_FUNC("NbxTfUKO184", Hmd::NotInitialized);
	LIB_FUNC("NnRKjf+hxW4", Hmd::NotInitialized);
	LIB_FUNC("NuEjeN8WCBA", Hmd::NotInitialized);
	LIB_FUNC("OuygGEWkins", Hmd::NotInitialized);
	LIB_FUNC("P04LQJQZ43Y", Hmd::NotInitialized);
	LIB_FUNC("PAa6cUL5bR4", Hmd::NotInitialized);
	LIB_FUNC("QasPTUPWVZE", Hmd::NotInitialized);
	LIB_FUNC("QxhJs6zHUmU", Hmd::NotInitialized);
	LIB_FUNC("RFIi20Wp9j0", Hmd::NotInitialized);
	LIB_FUNC("RrvyU1pjb9A", Hmd::NotInitialized);
	LIB_FUNC("S0ITgPRkfUg", Hmd::NotInitialized);
	LIB_FUNC("SuE90Qscg0s", Hmd::NotInitialized);
	LIB_FUNC("TkcANcGM0s8", Hmd::ReprojectionQueryGarlicBuffAlign);
	LIB_FUNC("U9kPT4g1mFE", Hmd::NotInitialized);
	LIB_FUNC("UTqrWB+1+SU", Hmd::NotInitialized);
	LIB_FUNC("UhFPniZvm8U", Hmd::NotInitialized);
	LIB_FUNC("Vkkhy8RFIuk", Hmd::DistortionGetWideNearCorrectionCommand);
	LIB_FUNC("WR7XsLdjcqQ", Hmd::NotInitialized);
	LIB_FUNC("Wr5KVtyVDG0", Hmd::NotInitialized);
	LIB_FUNC("WxsnAsjPF7Q", Hmd::NotInitialized);
	LIB_FUNC("XZ5QUzb4ae0", Hmd::NotInitialized);
	LIB_FUNC("YiIVBPLxmfE", Hmd::InternalIsVr2d);
	LIB_FUNC("Yx+CuF11D3Q", Hmd::GetAssyError);
	LIB_FUNC("ZrV5YIqD09I", Hmd::NotInitialized);
	LIB_FUNC("a1LMFZtK9b0", Hmd::NotInitialized);
	LIB_FUNC("a1LmvXhZ6TM", Hmd::NotInitialized);
	LIB_FUNC("afhK5KcJOJY", Hmd::NotInitialized);
	LIB_FUNC("ao8NZ+FRYJE", Hmd::NotInitialized);
	LIB_FUNC("bl4MkWNLxKs", Hmd::NotInitialized);
	LIB_FUNC("c4mSi64bXUw", Hmd::NotInitialized);
	LIB_FUNC("cE99PJR6b8w", Hmd::NotInitialized);
	LIB_FUNC("d2TeoKeqM5U", Hmd::NotInitialized);
	LIB_FUNC("dG4XPW4juU4", Hmd::NotInitialized);
	LIB_FUNC("dI3StPLQlMM", Hmd::NotInitialized);
	LIB_FUNC("dX-MVpXIPwQ", Hmd::NotInitialized);
	LIB_FUNC("df+b0FQnnVQ", Hmd::NotInitialized);
	LIB_FUNC("dntZTJ7meIU", Hmd::NotInitialized);
	LIB_FUNC("dp1wu22jSGc", Hmd::NotInitialized);
	LIB_FUNC("dv2RqD7ZBd4", Hmd::NotInitialized);
	LIB_FUNC("e7laRxRGCHc", Hmd::NotInitialized);
	LIB_FUNC("eMI1Hq+NEwY", Hmd::NotInitialized);
	LIB_FUNC("eOOeG9SpEuc", Hmd::NotInitialized);
	LIB_FUNC("ego1YdqNGpI", Hmd::NotInitialized);
	LIB_FUNC("fJVZYeqFttM", Hmd::NotInitialized);
	LIB_FUNC("g3DKNOy1tYw", Hmd::NotInitialized);
	LIB_FUNC("gA4Xnn+NSGk", Hmd::NotInitialized);
	LIB_FUNC("gCjTEtEsOOw", Hmd::NotInitialized);
	LIB_FUNC("gEokC+OGI8g", Hmd::DistortionGet2dVrCommand);
	LIB_FUNC("gjyqnphjGZE", Hmd::NotInitialized);
	LIB_FUNC("goi5ASvH-V8", Hmd::GetWideNearDistortionCorrectionCommand);
	LIB_FUNC("gqAG7JYeE7A", Hmd::NotInitialized);
	LIB_FUNC("grCYks4m8Jw", Hmd::GetDistortionCorrectionCommand);
	LIB_FUNC("hyATMTuQSoQ", Hmd::NotInitialized);
	LIB_FUNC("i6yROd9ygJs", Hmd::NotInitialized);
	LIB_FUNC("iGNNpDDjcwo", Hmd::NotInitialized);
	LIB_FUNC("iINSFzCIaB8", Hmd::NotInitialized);
	LIB_FUNC("jfnS-OoDayM", Hmd::NotInitialized);
	LIB_FUNC("k1W6RPkd0mc", Hmd::NotInitialized);
	LIB_FUNC("kLUAkN6a1e8", Hmd::ReprojectionQueryOnionBuffSize);
	LIB_FUNC("kcldQ7zLYQQ", Hmd::NotInitialized);
	LIB_FUNC("knyIhlkpLgE", Hmd::NotInitialized);
	LIB_FUNC("lqPT-Bf1s4I", Hmd::NotInitialized);
	LIB_FUNC("lu9I7jnUvWQ", Hmd::NotInitialized);
	LIB_FUNC("mKa8scOc4-k", Hmd::NotInitialized);
	LIB_FUNC("mP2ZcYmDg-o", Hmd::NotInitialized);
	LIB_FUNC("mdc++HCXSsQ", Hmd::NotInitialized);
	LIB_FUNC("mdyFbaJj66M", Hmd::NotInitialized);
	LIB_FUNC("mjMsl838XM8", Hmd::NotInitialized);
	LIB_FUNC("mxjolbeBa78", Hmd::NotInitialized);
	LIB_FUNC("nBv4CKUGX0Y", Hmd::NotInitialized);
	LIB_FUNC("nK1g+MwMV10", Hmd::NotInitialized);
	LIB_FUNC("p9lSvZujLuo", Hmd::NotInitialized);
	LIB_FUNC("pN0HjRU86Jo", Hmd::NotInitialized);
	LIB_FUNC("q3e8+nEguyE", Hmd::NotInitialized);
	LIB_FUNC("r7f7M5q3snU", Hmd::NotInitialized);
	LIB_FUNC("rAXmGoO-VmE", Hmd::NotInitialized);
	LIB_FUNC("rU3HK9Q0r8o", Hmd::GetInertialSensorData);
	LIB_FUNC("riPQfAdebHk", Hmd::NotInitialized);
	LIB_FUNC("roHN4ml+tB8", Hmd::NotInitialized);
	LIB_FUNC("s5EqYh5kbwM", Hmd::NotInitialized);
	LIB_FUNC("stQ7AsondmE", Hmd::NotInitialized);
	LIB_FUNC("uGyN1CkvwYU", Hmd::NotInitialized);
	LIB_FUNC("uQc9P8Hrr6U", Hmd::NotInitialized);
	LIB_FUNC("utHD2Ab-Ixo", Hmd::NotInitialized);
	LIB_FUNC("v243mvYg0Y0", Hmd::NotInitialized);
	LIB_FUNC("vzMEkwBQciM", Hmd::NotInitialized);
	LIB_FUNC("w8BEUsIYn8w", Hmd::NotInitialized);
	LIB_FUNC("wHnZU1qtiqw", Hmd::NotInitialized);
	LIB_FUNC("whRxl6Hhrzg", Hmd::NotInitialized);
	LIB_FUNC("xhx5rVZEpnw", Hmd::NotInitialized);
	LIB_FUNC("yNtYRsxZ6-A", Hmd::NotInitialized);
	LIB_FUNC("ymiwVjPB5+k", Hmd::NotInitialized);
	LIB_FUNC("ynKv9QCSbto", Hmd::NotInitialized);
	LIB_FUNC("z0KtN1vqF2E", Hmd::ReprojectionQueryGarlicBuffSize);
	LIB_FUNC("za4xJfzCBcM", Hmd::Get2dVrCommand);
}

} // namespace Libs
