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
void       VirtualInputMouseMotion(int which, float delta_x, float delta_y);
void       VirtualInputMouseButton(int which, uint8_t button, bool down);
void       VirtualInputMouseWheel(int which, float delta_x, float delta_y);

VrBackend& ActiveBackend() {
	if (VrBackend* backend = g_override.load(std::memory_order_acquire); backend != nullptr) {
		return *backend;
	}
	return VirtualBackend();
}

void SetBackend(VrBackend* backend) {
	g_override.store(backend, std::memory_order_release);
}

bool VirtualHeadsetEnabled() {
	return Config::VrEnabled();
}

void InputKey(int key_code, bool down) {
	VirtualInputKey(key_code, down);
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

} // namespace Libs::Vr
