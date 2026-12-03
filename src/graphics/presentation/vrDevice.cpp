#include "graphics/presentation/vrDevice.h"

#include "common/emulatorConfig.h"

#include <atomic>

namespace Libs::Vr {

namespace {

std::atomic<VrBackend*> g_override {nullptr};

} // namespace

// Implemented in virtualHeadset.cpp.
VrBackend& VirtualBackend();
void       VirtualInputKey(int key_code, bool down);
void       VirtualInputPadButton(int sdl_button, bool down);
void       VirtualInputMouseMotion(int which, float delta_x, float delta_y);
void       VirtualInputMouseButton(int which, uint8_t button, bool down);
void       VirtualInputMouseWheel(int which, float delta_x, float delta_y);
void       VirtualInputMouseRemoved(int which);

VrBackend& ActiveBackend() {
	// A registered backend (OpenXR) owns the device even while its session is
	// not running: guests then see "no device" instead of simulated poses.
	// The virtual headset is only the fallback when no backend is registered.
	auto* backend = g_override.load(std::memory_order_acquire);
	return backend != nullptr ? *backend : VirtualBackend();
}

void SetBackend(VrBackend* backend) {
	g_override.store(backend, std::memory_order_release);
}

bool VirtualHeadsetEnabled() {
	return Config::VrEnabled();
}

VrDeviceInfo ConfigVrDeviceInfo() {
	return {Config::GetVrIpdMm() / 1000.0f,
	        {Config::GetVrFovTanOut(), Config::GetVrFovTanIn(), Config::GetVrFovTanTop(),
	         Config::GetVrFovTanBottom()}};
}

VrDeviceInfo ActiveDeviceInfo() {
	return ActiveBackend().GetDeviceInfo();
}

// The configured fallback stage: a rectangle on the floor plane centred on the
// tracking origin, sized by vr_play_area_width/depth.
static int StubPlayAreaBoundary(float points[][3], int max_points) {
	if (max_points < 4) {
		return 0;
	}
	const float half_w = Config::GetVrPlayAreaWidth() * 0.5f;
	const float half_d = Config::GetVrPlayAreaDepth() * 0.5f;
	const float x[4]   = {-half_w, half_w, half_w, -half_w};
	const float z[4]   = {-half_d, -half_d, half_d, half_d};
	for (int i = 0; i < 4; i++) {
		points[i][0] = x[i];
		points[i][1] = 0.0f;
		points[i][2] = z[i];
	}
	return 4;
}

int PlayAreaBoundary(float points[][3], int max_points) {
	const int count = ActiveBackend().GetPlayAreaBoundary(points, max_points);
	return count > 0 ? count : StubPlayAreaBoundary(points, max_points);
}

void InputKey(int key_code, bool down) {
	VirtualInputKey(key_code, down);
}

void InputPadButton(int sdl_button, bool down) {
	VirtualInputPadButton(sdl_button, down);
}

void InputMouseMotion(int which, float delta_x, float delta_y) {
	VirtualInputMouseMotion(which, delta_x, delta_y);
}

void InputMouseButton(int which, uint8_t button, bool down) {
	VirtualInputMouseButton(which, button, down);
}

void InputMouseWheel(int which, float delta_x, float delta_y) {
	VirtualInputMouseWheel(which, delta_x, delta_y);
}

void InputMouseRemoved(int which) {
	VirtualInputMouseRemoved(which);
}

} // namespace Libs::Vr
