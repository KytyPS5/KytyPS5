#include "graphics/presentation/openxrHeadset.h"

#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/presentation/vrDevice.h"
#include "graphics/presentation/vrInput.h"
#include "kernel/pthread.h"

#define XR_USE_GRAPHICS_API_VULKAN
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#include <string>
#include <thread>

namespace Libs::Vr {

namespace {

using namespace Libs::Graphics;

enum Action {
	TRIGGER, SQUEEZE, STICK, STICK_CLICK, PRIMARY, SECONDARY, MENU, GRIP, HAPTIC,
	ACTION_COUNT
};

// Touch controller bindings: the path under /user/hand/<side>/ per hand, or null.
constexpr struct {
	const char*  name;
	XrActionType type;
	const char*  path[2];
} ACTIONS[ACTION_COUNT] = {
    {"trigger", XR_ACTION_TYPE_FLOAT_INPUT, {"input/trigger/value", "input/trigger/value"}},
    {"squeeze", XR_ACTION_TYPE_FLOAT_INPUT, {"input/squeeze/value", "input/squeeze/value"}},
    {"thumbstick", XR_ACTION_TYPE_VECTOR2F_INPUT, {"input/thumbstick", "input/thumbstick"}},
    {"thumbstick_click", XR_ACTION_TYPE_BOOLEAN_INPUT,
     {"input/thumbstick/click", "input/thumbstick/click"}},
    {"primary", XR_ACTION_TYPE_BOOLEAN_INPUT, {"input/x/click", "input/a/click"}},
    {"secondary", XR_ACTION_TYPE_BOOLEAN_INPUT, {"input/y/click", "input/b/click"}},
    {"menu", XR_ACTION_TYPE_BOOLEAN_INPUT, {"input/menu/click", nullptr}},
    {"grip_pose", XR_ACTION_TYPE_POSE_INPUT, {"input/grip/pose", "input/grip/pose"}},
    {"haptic", XR_ACTION_TYPE_VIBRATION_OUTPUT, {"output/haptic", "output/haptic"}},
};

constexpr const char* HANDS[2] = {"left", "right"};

// Eye images move from the render thread to the headset thread through these. One is being written,
// one is the latest recorded frame and one may be held by the headset thread until the GPU is done.
constexpr int STAGING_COUNT = 3;

struct Staging {
	VulkanImage image;
	uint64_t    tick = 0;
	VrPose head; // The head pose the game last read, so the picture can be placed in the world.
};

struct State {
	XrInstance  instance    = XR_NULL_HANDLE;
	XrSystemId  system      = XR_NULL_SYSTEM_ID;
	XrSession   session     = XR_NULL_HANDLE;
	XrSpace     view_space  = XR_NULL_HANDLE;
	XrSpace     local_space = XR_NULL_HANDLE;
	XrSpace     stage_space = XR_NULL_HANDLE; // Null when the runtime has no stage.
	XrSwapchain swapchain   = XR_NULL_HANDLE; // Two array layers, one per eye.
	std::vector<XrSwapchainImageVulkanKHR> swapchain_images;
	vk::Extent2D                           eye {};
	std::vector<std::string>               extensions[2]; // Vulkan instance and device extensions.
	PFN_xrGetVulkanGraphicsDeviceKHR       get_graphics_device = nullptr;

	GraphicContext*  graphics = nullptr;
	std::thread      thread;
	std::atomic_bool running {false};

	// Headset thread only.
	XrSessionState    session_state   = XR_SESSION_STATE_UNKNOWN;
	std::atomic_bool  session_running {false};
	bool              actions_attached = false;
	uint64_t          shown_tick      = 0;
	VrPose            shown_head;
	vk::CommandPool   pool;
	vk::CommandBuffer command;
	vk::Fence         fence;

	std::mutex       mutex;
	Staging          staging[STAGING_COUNT];
	int              latest    = -1;
	int              held      = -1;
	MasterSemaphore* semaphore = nullptr;

	XrActionSet action_set = XR_NULL_HANDLE;
	XrAction    actions[ACTION_COUNT] {};
	XrPath      hand_path[2] {};
	XrSpace     grip_space[2] {};

	// XR_EXT_eye_gaze_interaction: a single pooled gaze pose, no subactions.
	XrAction eye_gaze_action = XR_NULL_HANDLE;
	XrSpace  eye_gaze_space  = XR_NULL_HANDLE;

	// XR_EXT_user_presence events.
	std::atomic_bool user_present {true};

	// Optional features, enabled at instance creation when the runtime has them.
	bool eye_gaze_ext          = false;
	bool user_presence_ext     = false;
	bool eye_gaze_supported    = false;
	bool user_presence_supported = false;

	// Haptic output requested through VrBackend::SetHaptics; applied every frame.
	float haptic_applied[2] = {0.0f, 0.0f};

	std::mutex        input_mutex;
	// Serializes guest device-info queries against OpenXrShutdown so xrLocateViews
	// never runs on a session that teardown already destroyed.
	std::mutex        lifecycle_mutex;
	VrControllerInput input[2];
	VrPose            head;
	VrPose            gaze;
	bool              gaze_valid = false;
	VrPose            last_head_read;
	VrPose            origin_in_stage;

	// Runtime-measured headset characteristics, valid once the views are
	// located; until then the configured stubs are reported.
	float            device_ipd_m      = 0.0f;
	float            device_fov_tan[4] = {};
	std::atomic<bool> device_info_valid {false};
	// The device info frozen at the first guest query; the runtime submission
	// uses the same values so reprojection matches what games rendered with.
	// Written under input_mutex.
	VrDeviceInfo reported_info;
	bool         reported_valid = false;
	// Newest predicted display time seen by the frame loop; lets guest-side
	// device queries populate the measured IPD/FOV before the first submit.
	std::atomic<XrTime> last_display_time {0};
	// Play-area boundary polygon on the stage floor, expressed in the local
	// tracking space like the head poses (its y is the stage floor height
	// there, not necessarily 0).
	float boundary[4][3] = {};
	int   boundary_count = 0;
};

State g;

std::atomic<float> g_haptic_amplitude[2] {0.0f, 0.0f};
std::atomic<float> g_haptic_frequency[2] {1.0f, 1.0f};
std::atomic<int>   g_trigger_resistance[2] {0, 0};

bool Ok(XrResult result, const char* what) {
	if (XR_SUCCEEDED(result)) {
		return true;
	}
	char text[XR_MAX_RESULT_STRING_SIZE] = {};
	xrResultToString(g.instance, result, text);
	Log::WriteToConsoleAndLog(fmt::format("OpenXR: {} failed: {}\n", what, text));
	return false;
}

// Destroying the instance also destroys the session, spaces, swapchain and actions.
void DestroyInstance(const char* reason) {
	if (reason != nullptr) {
		Log::WriteToConsoleAndLog(
		    fmt::format("OpenXR: {}; showing the eye image in the window only\n", reason));
	}
	if (g.instance != XR_NULL_HANDLE) {
		xrDestroyInstance(g.instance);
	}
	g.instance = XR_NULL_HANDLE;
	g.session  = XR_NULL_HANDLE;
	g.action_set       = XR_NULL_HANDLE;
	for (auto& action: g.actions) {
		action = XR_NULL_HANDLE;
	}
	for (auto& space: g.grip_space) {
		space = XR_NULL_HANDLE;
	}
	g.eye_gaze_action = XR_NULL_HANDLE;
	g.eye_gaze_space  = XR_NULL_HANDLE;
}

struct Access {
	vk::PipelineStageFlags2 stage;
	vk::AccessFlags2        access;
};

constexpr Access NO_ACCESS {vk::PipelineStageFlagBits2::eNone, vk::AccessFlagBits2::eNone};
constexpr Access TRANSFER {vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eNone};
constexpr Access TRANSFER_READ {vk::PipelineStageFlagBits2::eTransfer,
                                vk::AccessFlagBits2::eTransferRead};
constexpr Access TRANSFER_WRITE {vk::PipelineStageFlagBits2::eTransfer,
                                 vk::AccessFlagBits2::eTransferWrite};
constexpr Access COLOR_ATTACHMENT {vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                   vk::AccessFlagBits2::eColorAttachmentRead |
                                       vk::AccessFlagBits2::eColorAttachmentWrite};

void Barrier(vk::CommandBuffer command, vk::Image image, vk::ImageLayout from, vk::ImageLayout to,
             uint32_t layers, Access src, Access dst) {
	vk::ImageMemoryBarrier2 barrier {};
	barrier.srcStageMask        = src.stage;
	barrier.srcAccessMask       = src.access;
	barrier.dstStageMask        = dst.stage;
	barrier.dstAccessMask       = dst.access;
	barrier.oldLayout           = from;
	barrier.newLayout           = to;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image               = image;
	barrier.subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, layers};
	vk::DependencyInfo dependency {};
	dependency.imageMemoryBarrierCount = 1;
	dependency.pImageMemoryBarriers    = &barrier;
	command.pipelineBarrier2(dependency);
}

VrPose FromXr(const XrPosef& pose) {
	const auto& [q, p] = pose;
	return {true, {q.x, q.y, q.z, q.w}, {p.x, p.y, p.z}};
}

XrPosef ToXr(const VrPose& pose) {
	const auto [x, y, z, w] = pose.orientation;
	const auto [px, py, pz] = pose.position;
	return {{x, y, z, w}, {px, py, pz}};
}

// Runtime-measured device characteristics once the views are located, the
// configured stubs until then. The caller holds g.input_mutex.
VrDeviceInfo EffectiveDeviceInfoLocked() {
	if (g.device_info_valid) {
		VrDeviceInfo info;
		info.ipd_m = g.device_ipd_m;
		std::memcpy(info.fov_tan, g.device_fov_tan, sizeof(info.fov_tan));
		return info;
	}
	return ConfigVrDeviceInfo();
}

// The FOV/IPD reported to guest libraries, frozen at the first query so the
// values a game renders with cannot change underneath it.
VrDeviceInfo ReportedDeviceInfo() {
	std::lock_guard lock(g.input_mutex);
	if (!g.reported_valid) {
		g.reported_info  = EffectiveDeviceInfoLocked();
		g.reported_valid = true;
	}
	return g.reported_info;
}

// The projection submitted to the runtime: the frozen guest values once a
// game has queried them, the best known values until then.
VrDeviceInfo SubmittedDeviceInfo() {
	std::lock_guard lock(g.input_mutex);
	return g.reported_valid ? g.reported_info : EffectiveDeviceInfoLocked();
}

VrPose Locate(XrSpace space, XrTime time, XrSpace base = g.local_space,
              XrSpaceLocationFlags required = XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) {
	XrSpaceLocation location {XR_TYPE_SPACE_LOCATION};
	if (base != XR_NULL_HANDLE && XR_SUCCEEDED(xrLocateSpace(space, base, time, &location)) &&
	    (location.locationFlags & required) == required) {
		return FromXr(location.pose);
	}
	return {};
}

// The swapchain stores the eyes in a gamma-encoded format, so a raw copy of the display-encoded
// game image comes out right. Staging uses the same layout with UNORM, which a blit writes from the
// raw UNORM or float presentation frame without conversion.
bool CreateSwapchain() {
	// The staging image is twice as wide as one eye; keep both inside the
	// device's 2D image limits.
	const auto max_dim = g.graphics->physical_device_properties.limits.maxImageDimension2D;
	g.eye.width        = std::min<uint32_t>(g.eye.width, max_dim / 2);
	g.eye.height       = std::min<uint32_t>(g.eye.height, max_dim);
	uint32_t count = 0;
	xrEnumerateSwapchainFormats(g.session, 0, &count, nullptr);
	std::vector<int64_t> formats(count);
	xrEnumerateSwapchainFormats(g.session, count, &count, formats.data());
	constexpr std::pair<vk::Format, vk::Format> candidates[] = {
	    {vk::Format::eR8G8B8A8Srgb, vk::Format::eR8G8B8A8Unorm},
	    {vk::Format::eB8G8R8A8Srgb, vk::Format::eB8G8R8A8Unorm},
	    {vk::Format::eR8G8B8A8Unorm, vk::Format::eR8G8B8A8Unorm},
	    {vk::Format::eB8G8R8A8Unorm, vk::Format::eB8G8R8A8Unorm},
	};
	const auto* format =
	    std::find_if(std::begin(candidates), std::end(candidates), [&](const auto& c) {
		    return std::find(formats.begin(), formats.end(), static_cast<int64_t>(c.first)) !=
			       formats.end();
	    });
	if (format == std::end(candidates)) {
		return false;
	}
	XrSwapchainCreateInfo info {XR_TYPE_SWAPCHAIN_CREATE_INFO};
	info.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
	info.format     = static_cast<int64_t>(format->first);
	info.sampleCount = 1;
	info.width       = g.eye.width;
	info.height      = g.eye.height;
	info.faceCount   = 1;
	info.arraySize   = 2;
	info.mipCount    = 1;
	if (!Ok(xrCreateSwapchain(g.session, &info, &g.swapchain), "xrCreateSwapchain")) {
		return false;
	}
	xrEnumerateSwapchainImages(g.swapchain, 0, &count, nullptr);
	g.swapchain_images.assign(count, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN_KHR});
	xrEnumerateSwapchainImages(
	    g.swapchain, count, &count,
	    reinterpret_cast<XrSwapchainImageBaseHeader*>(g.swapchain_images.data()));

	vk::ImageCreateInfo staging {};
	staging.imageType   = vk::ImageType::e2D;
	staging.format      = format->second;
	staging.extent      = vk::Extent3D {g.eye.width * 2, g.eye.height, 1};
	staging.mipLevels   = 1;
	staging.arrayLayers = 1;
	staging.samples     = vk::SampleCountFlagBits::e1;
	staging.tiling      = vk::ImageTiling::eOptimal;
	staging.usage = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
	for (auto& slot: g.staging) {
		if (!g.graphics->CreateImage(staging, slot.image)) {
			return false;
		}
	}
	Log::WriteToConsoleAndLog(fmt::format("OpenXR: eye swapchain {}x{} {}\n", g.eye.width,
	                                      g.eye.height, vk::to_string(format->first)));
	return true;
}

bool CreateInput() {
	g.actions_attached = false;
	XrActionSetCreateInfo set {XR_TYPE_ACTION_SET_CREATE_INFO};
	std::strcpy(set.actionSetName, "gameplay");
	std::strcpy(set.localizedActionSetName, "Gameplay");
	if (!Ok(xrCreateActionSet(g.instance, &set, &g.action_set), "xrCreateActionSet")) {
		return false;
	}
	for (int hand = 0; hand < 2; hand++) {
		xrStringToPath(g.instance, fmt::format("/user/hand/{}", HANDS[hand]).c_str(),
		               &g.hand_path[hand]);
	}
	std::vector<XrActionSuggestedBinding> bindings;
	// Eye gaze is optional and must exist before the action set is attached.
	if (g.eye_gaze_supported) {
		XrActionCreateInfo gaze {XR_TYPE_ACTION_CREATE_INFO};
		std::strcpy(gaze.actionName, "eye_gaze");
		std::strcpy(gaze.localizedActionName, "Eye gaze");
		gaze.actionType          = XR_ACTION_TYPE_POSE_INPUT;
		gaze.countSubactionPaths = 0;
		if (!Ok(xrCreateAction(g.action_set, &gaze, &g.eye_gaze_action), "eye gaze action")) {
			g.eye_gaze_action = XR_NULL_HANDLE;
		}
	}
	for (int i = 0; i < ACTION_COUNT; i++) {
		XrActionCreateInfo info {XR_TYPE_ACTION_CREATE_INFO};
		info.actionType          = ACTIONS[i].type;
		info.countSubactionPaths = 2;
		info.subactionPaths      = g.hand_path;
		std::strcpy(info.actionName, ACTIONS[i].name);
		std::strcpy(info.localizedActionName, ACTIONS[i].name);
		if (!Ok(xrCreateAction(g.action_set, &info, &g.actions[i]), "xrCreateAction")) {
			return false;
		}
		for (int hand = 0; hand < 2; hand++) {
			if (ACTIONS[i].path[hand] != nullptr) {
				XrPath path = XR_NULL_PATH;
				xrStringToPath(
				    g.instance,
				    fmt::format("/user/hand/{}/{}", HANDS[hand], ACTIONS[i].path[hand]).c_str(),
				    &path);
				bindings.push_back({g.actions[i], path});
			}
		}
	}
	XrInteractionProfileSuggestedBinding suggested {XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
	xrStringToPath(g.instance, "/interaction_profiles/oculus/touch_controller",
	               &suggested.interactionProfile);
	suggested.countSuggestedBindings = static_cast<uint32_t>(bindings.size());
	suggested.suggestedBindings      = bindings.data();
	// A rejected Touch suggestion only disables the controllers: the actions stay
	// valid but unbound, so they report inactive and gaze can still attach.
	const bool controllers_bound =
	    Ok(xrSuggestInteractionProfileBindings(g.instance, &suggested), "suggest bindings");
	if (!controllers_bound) {
		Log::WriteToConsoleAndLog(
		    "OpenXR: Touch controller bindings rejected; controllers disabled\n");
	}
	// The eye gaze profile bindings must also be suggested before the attach;
	// a failure only disables gaze, the controllers keep working.
	if (g.eye_gaze_action != XR_NULL_HANDLE) {
		XrPath gaze_path = XR_NULL_PATH, gaze_profile = XR_NULL_PATH;
		xrStringToPath(g.instance, "/user/eyes_ext/input/gaze_ext/pose", &gaze_path);
		xrStringToPath(g.instance, "/interaction_profiles/ext/eye_gaze_interaction",
		               &gaze_profile);
		XrActionSuggestedBinding binding {g.eye_gaze_action, gaze_path};
		XrInteractionProfileSuggestedBinding gaze_suggested {
		    XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
		gaze_suggested.interactionProfile    = gaze_profile;
		gaze_suggested.countSuggestedBindings = 1;
		gaze_suggested.suggestedBindings      = &binding;
		if (!Ok(xrSuggestInteractionProfileBindings(g.instance, &gaze_suggested),
		        "eye gaze bindings")) {
			g.eye_gaze_action = XR_NULL_HANDLE;
		}
	}
	XrSessionActionSetsAttachInfo attach {XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
	attach.countActionSets = 1;
	attach.actionSets      = &g.action_set;
	if (!Ok(xrAttachSessionActionSets(g.session, &attach), "attach action sets")) {
		g.action_set        = XR_NULL_HANDLE;
		g.eye_gaze_action   = XR_NULL_HANDLE;
		for (auto& action : g.actions) action = XR_NULL_HANDLE;
		return false;
	}
	g.actions_attached = true;
	for (int hand = 0; hand < 2; hand++) {
		XrActionSpaceCreateInfo space {XR_TYPE_ACTION_SPACE_CREATE_INFO};
		space.action            = g.actions[GRIP];
		space.subactionPath     = g.hand_path[hand];
		space.poseInActionSpace = {{0, 0, 0, 1}, {0, 0, 0}};
		if (!Ok(xrCreateActionSpace(g.session, &space, &g.grip_space[hand]), "grip space")) {
			return false;
		}
	}
	// The eye gaze action was created before the attach; only its space needs the session.
	if (g.eye_gaze_action != XR_NULL_HANDLE) {
		XrActionSpaceCreateInfo space {XR_TYPE_ACTION_SPACE_CREATE_INFO};
		space.action                   = g.eye_gaze_action;
		space.subactionPath            = XR_NULL_PATH;
		space.poseInActionSpace        = {{0, 0, 0, 1}, {0, 0, 0}};
		if (!Ok(xrCreateActionSpace(g.session, &space, &g.eye_gaze_space),
		        "eye gaze space")) {
			g.eye_gaze_space = XR_NULL_HANDLE;
		}
	}
	return true;
}

// Locate the primary stereo views at a display time; false while the runtime
// has no valid pose yet.
bool LocatePrimaryViews(XrTime time, XrViewState& state, XrView (&located)[2],
                        uint32_t& count) {
	XrViewLocateInfo locate {XR_TYPE_VIEW_LOCATE_INFO};
	locate.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
	locate.displayTime           = time;
	locate.space                 = g.view_space;
	count                        = 0;
	// OpenXR 1.0 forbids reading orientations while ORIENTATION_VALID is unset;
	// both bits and both views are required before the poses may be used.
	constexpr XrViewStateFlags VALID = XR_VIEW_STATE_POSITION_VALID_BIT |
	                                  XR_VIEW_STATE_ORIENTATION_VALID_BIT;
	return XR_SUCCEEDED(xrLocateViews(g.session, &locate, &state, 2, &count, located)) &&
	       count >= 2 && (state.viewStateFlags & VALID) == VALID;
}

// The located eye views carry the real IPD and per-eye FOV; they feed the
// device info the guest libraries report. Ignored until both eyes report a
// sane IPD.
void RecordDeviceInfo(const XrView* located) {
	const float ipd = located[1].pose.position.x - located[0].pose.position.x;
	if (ipd <= 0.03f || ipd >= 0.12f) {
		return;
	}
	std::lock_guard lock(g.input_mutex);
	g.device_ipd_m = ipd;
	for (int eye = 0; eye < 2; eye++) {
		const auto& f = located[eye].fov;
		// The temporal side is the outer edge of each eye.
		const float out = std::tan(std::fabs(eye == 0 ? f.angleLeft : f.angleRight));
		const float in  = std::tan(std::fabs(eye == 0 ? f.angleRight : f.angleLeft));
		if (eye == 0) {
			g.device_fov_tan[0] = out;
			g.device_fov_tan[1] = in;
			g.device_fov_tan[2] = std::tan(std::fabs(f.angleUp));
			g.device_fov_tan[3] = std::tan(std::fabs(f.angleDown));
		} else {
			g.device_fov_tan[0] = (g.device_fov_tan[0] + out) * 0.5f;
			g.device_fov_tan[1] = (g.device_fov_tan[1] + in) * 0.5f;
			g.device_fov_tan[2] =
			    (g.device_fov_tan[2] + std::tan(std::fabs(f.angleUp))) * 0.5f;
			g.device_fov_tan[3] =
			    (g.device_fov_tan[3] + std::tan(std::fabs(f.angleDown))) * 0.5f;
		}
	}
	g.device_info_valid.store(true, std::memory_order_release);
}

// The head is tracked while the frame loop runs; the controllers only while the session has focus.
void PollInput(XrTime time) {
	const auto head = Locate(g.view_space, time);
	// The local floor and stage systems also use the position.
	const auto origin_in_stage =
	    Locate(g.local_space, time, g.stage_space,
	           XR_SPACE_LOCATION_ORIENTATION_VALID_BIT | XR_SPACE_LOCATION_POSITION_VALID_BIT);
	VrControllerInput input[2];
	VrPose            gaze;
	bool              gaze_valid = false;
	// Play-area boundary for this frame; empty when the runtime has no stage.
	float boundary[4][3] = {};
	int   boundary_count = 0;
	XrActiveActionSet active {g.action_set, XR_NULL_PATH};
	XrActionsSyncInfo sync {XR_TYPE_ACTIONS_SYNC_INFO};
	sync.countActiveActionSets = 1;
	sync.activeActionSets      = &active;
	if (g.action_set != XR_NULL_HANDLE && g.session_state == XR_SESSION_STATE_FOCUSED &&
	    XR_SUCCEEDED(xrSyncActions(g.session, &sync))) {
		for (int hand = 0; hand < 2; hand++) {
			const auto get = [&](Action action, auto read, auto state) {
				XrActionStateGetInfo info {XR_TYPE_ACTION_STATE_GET_INFO};
				info.action        = g.actions[action];
				info.subactionPath = g.hand_path[hand];
				read(g.session, &info, &state);
				return state;
			};
			const auto value = [&](Action action) {
				return get(action, xrGetActionStateFloat,
				           XrActionStateFloat {XR_TYPE_ACTION_STATE_FLOAT})
				    .currentState;
			};
			const auto flag = [&](Action action) {
				return get(action, xrGetActionStateBoolean,
				           XrActionStateBoolean {XR_TYPE_ACTION_STATE_BOOLEAN})
				           .currentState == XR_TRUE;
			};
			const auto stick = get(STICK, xrGetActionStateVector2f,
			                       XrActionStateVector2f {XR_TYPE_ACTION_STATE_VECTOR2F});
			auto&      out   = input[hand];
			out.trigger      = value(TRIGGER);
			out.squeeze      = value(SQUEEZE);
			out.stick_x      = stick.currentState.x;
			out.stick_y      = stick.currentState.y;
			out.stick_click  = flag(STICK_CLICK);
			out.primary      = flag(PRIMARY);
			out.secondary    = flag(SECONDARY);
			out.menu         = flag(MENU);
			out.pose         = Locate(g.grip_space[hand], time);
			out.connected =
			    get(GRIP, xrGetActionStatePose, XrActionStatePose {XR_TYPE_ACTION_STATE_POSE})
			        .isActive == XR_TRUE;
		}
		if (g.eye_gaze_space != XR_NULL_HANDLE) {
			XrActionStatePose     state {XR_TYPE_ACTION_STATE_POSE};
			XrActionStateGetInfo  info {XR_TYPE_ACTION_STATE_GET_INFO};
			info.action           = g.eye_gaze_action;
			info.subactionPath    = XR_NULL_PATH;
			if (XR_SUCCEEDED(xrGetActionStatePose(g.session, &info, &state)) &&
			    state.isActive == XR_TRUE) {
				// Located in the local space so the orientation is the gaze
				// direction in the tracking space, like head.pose.
				const auto pose = Locate(g.eye_gaze_space, time, g.local_space,
				                         XR_SPACE_LOCATION_ORIENTATION_VALID_BIT |
				                             XR_SPACE_LOCATION_POSITION_VALID_BIT);
				if (pose.valid) {
					gaze       = pose;
					gaze_valid = true;
				}
			}
		}
	}
	// Report the runtime-measured IPD/FOV as soon as the views locate, so guest
	// queries made before the first submitted frame already see them.
	if (!g.device_info_valid.load(std::memory_order_acquire)) {
		XrViewState state {XR_TYPE_VIEW_STATE};
		XrView      located[2] {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
		uint32_t    count      = 0;
		if (LocatePrimaryViews(time, state, located, count) && count >= 2) {
			RecordDeviceInfo(located);
		}
	}
	// The STAGE bounds rect becomes the boundary polygon; without room-scale
	// tracking the configured fallback area is reported instead.
	if (g.stage_space != XR_NULL_HANDLE) {
		XrExtent2Df bounds {};
		if (XR_SUCCEEDED(xrGetReferenceSpaceBoundsRect(g.session,
		                                             XR_REFERENCE_SPACE_TYPE_STAGE, &bounds)) &&
		    bounds.width > 0.01f && bounds.height > 0.01f) {
			const auto stage_in_local =
			    Locate(g.stage_space, time, g.local_space,
			           XR_SPACE_LOCATION_ORIENTATION_VALID_BIT |
			               XR_SPACE_LOCATION_POSITION_VALID_BIT);
			if (stage_in_local.valid) {
				const float half_w = bounds.width * 0.5f;
				const float half_d = bounds.height * 0.5f;
				const float cx[4]  = {-half_w, half_w, half_w, -half_w};
				const float cz[4]  = {-half_d, -half_d, half_d, half_d};
				for (int i = 0; i < 4; i++) {
					const auto corner = Compose(
					    stage_in_local,
					    {true, {0.0f, 0.0f, 0.0f, 1.0f}, {cx[i], 0.0f, cz[i]}});
					std::memcpy(boundary[i], corner.position, sizeof(boundary[i]));
				}
				boundary_count = 4;
			}
		}
	}
	std::lock_guard lock(g.input_mutex);
	g.head            = head;
	g.gaze            = gaze;
	g.gaze_valid      = gaze_valid;
	g.origin_in_stage = origin_in_stage;
	std::memcpy(g.boundary, boundary, sizeof(g.boundary));
	g.boundary_count = boundary_count;
	g.input[0]        = input[0];
	g.input[1]        = input[1];
}

void HandleEvents() {
	for (XrEventDataBuffer event {XR_TYPE_EVENT_DATA_BUFFER};
	     xrPollEvent(g.instance, &event) == XR_SUCCESS; event = {XR_TYPE_EVENT_DATA_BUFFER}) {
		if (event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
			g.session_running.store(false);
			g.running = false;
			continue;
		}
		if (event.type == XR_TYPE_EVENT_DATA_USER_PRESENCE_CHANGED_EXT) {
			g.user_present.store(
			    reinterpret_cast<const XrEventDataUserPresenceChangedEXT&>(event)
			        .isUserPresent == XR_TRUE);
			continue;
		}
		if (event.type != XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
			continue;
		}
		g.session_state = reinterpret_cast<const XrEventDataSessionStateChanged&>(event).state;
		LOGF("OpenXR: session state %d\n", static_cast<int>(g.session_state));
		switch (g.session_state) {
			case XR_SESSION_STATE_READY: {
				XrSessionBeginInfo begin {XR_TYPE_SESSION_BEGIN_INFO};
				begin.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
				{
					std::lock_guard lock(g.input_mutex);
					g.session_running.store(Ok(xrBeginSession(g.session, &begin), "xrBeginSession"));
				}

				break;
			}
			case XR_SESSION_STATE_STOPPING: {
				xrEndSession(g.session);
				{
					std::lock_guard lock(g.input_mutex);
					g.session_running.store(false);
					g.head       = {};
					g.gaze       = {};
					g.gaze_valid = false;
					g.input[0]   = {};
					g.input[1]   = {};
					g.origin_in_stage = {};
					g.boundary_count  = 0;
				}
				break;
			}
			case XR_SESSION_STATE_EXITING:
			case XR_SESSION_STATE_LOSS_PENDING:
				g.session_running.store(false);
				{
					std::lock_guard lock(g.input_mutex);
					g.origin_in_stage = {};
					g.boundary_count  = 0;
				}
				g.running = false;
				break;
			default: break;
		}
	}
}

bool CopyToSwapchain(const VulkanImage& staging) {
	uint32_t                    image = 0;
	XrSwapchainImageAcquireInfo acquire {XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
	{
		Common::LockGuard queue_lock(g.graphics->queue_mutex);
		if (!Ok(xrAcquireSwapchainImage(g.swapchain, &acquire, &image), "acquire")) {
			return false;
		}
	}
	XrSwapchainImageWaitInfo wait {XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
	wait.timeout = XR_INFINITE_DURATION;
	bool copied  = Ok(xrWaitSwapchainImage(g.swapchain, &wait), "wait swapchain image");
	if (copied) {
		const auto target = g.swapchain_images[image].image;
		(void)g.command.reset();
		vk::CommandBufferBeginInfo begin {};
		begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
		(void)g.command.begin(&begin);
		Barrier(g.command, target, vk::ImageLayout::eUndefined,
		        vk::ImageLayout::eTransferDstOptimal, 2, NO_ACCESS, TRANSFER_WRITE);
		vk::ImageCopy copies[2] {};
		for (uint32_t eye = 0; eye < 2; eye++) {
			copies[eye].srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
			copies[eye].srcOffset = vk::Offset3D {static_cast<int32_t>(eye * g.eye.width), 0, 0};
			copies[eye].dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, eye, 1};
			copies[eye].extent         = vk::Extent3D {g.eye.width, g.eye.height, 1};
		}
		g.command.copyImage(staging.image, vk::ImageLayout::eTransferSrcOptimal, target,
		                    vk::ImageLayout::eTransferDstOptimal, 2, copies);
		Barrier(g.command, target, vk::ImageLayout::eTransferDstOptimal,
		        vk::ImageLayout::eColorAttachmentOptimal, 2, TRANSFER_WRITE, COLOR_ATTACHMENT);
		(void)g.command.end();
		vk::SubmitInfo submit {};
		submit.commandBufferCount = 1;
		submit.pCommandBuffers    = &g.command;
		(void)g.graphics->device.resetFences(1, &g.fence);
		vk::Result result {};
		{
			Common::LockGuard queue_lock(g.graphics->queue_mutex);
			result = g.graphics->queue.submit(1, &submit, g.fence);
		}
		copied = result == vk::Result::eSuccess &&
		         g.graphics->device.waitForFences(1, &g.fence, VK_TRUE, UINT64_MAX) ==
		             vk::Result::eSuccess;
	}
	XrSwapchainImageReleaseInfo release {XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
	Common::LockGuard           queue_lock(g.graphics->queue_mutex);
	return Ok(xrReleaseSwapchainImage(g.swapchain, &release), "release") && copied;
}

// Holds the newest recorded eye image until the GPU has finished it, without waiting, then copies
// it into the swapchain. The swapchain keeps the last copy, so frames in between show it again.
bool UpdateSwapchain() {
	int              index     = -1;
	MasterSemaphore* semaphore = nullptr;
	{
		std::lock_guard lock(g.mutex);
		if (g.held < 0 && g.latest >= 0 && g.staging[g.latest].tick != g.shown_tick) {
			g.held = g.latest;
		}
		index     = g.held;
		semaphore = g.semaphore;
	}
	if (index >= 0) {
		const auto& slot = g.staging[index];
		semaphore->Refresh();
		if (semaphore->IsFree(slot.tick)) {
			if (CopyToSwapchain(slot.image)) {
				g.shown_tick = slot.tick;
				g.shown_head = slot.head;
			}
			std::lock_guard lock(g.mutex);
			g.held = -1;
		}
	}
	return g.shown_tick != 0;
}

// The game drew the picture for the head pose it read, so it is placed in the world at that pose
// and the runtime reprojects it as the head moves. Eye offsets come from the runtime.
void PlaceViews(XrTime time, XrCompositionLayerProjection& layer,
                XrCompositionLayerProjectionView (&views)[2]) {
	XrViewState state {XR_TYPE_VIEW_STATE};
	XrView      located[2] {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
	uint32_t    count = 0;
	const bool  valid = LocatePrimaryViews(time, state, located, count);
	if (valid && count >= 2) {
		RecordDeviceInfo(located);
	}
	const auto& head = g.shown_head;
	// The submitted projection matches the FOV the guest libraries report.
	const auto  device = SubmittedDeviceInfo();
	const float out    = std::atan(device.fov_tan[0]);
	const float in     = std::atan(device.fov_tan[1]);
	const float top    = std::atan(device.fov_tan[2]);
	const float bottom = std::atan(device.fov_tan[3]);
	const float eye_offset = device.ipd_m * 0.5f;
	// The located views carry the runtime's own eye separation; keep their
	// orientations and midpoint but re-space them to the reported IPD so the
	// submitted projection matches what the game rendered with.
	XrPosef tracked[2];
	if (valid && count >= 2) {
		tracked[0] = located[0].pose;
		tracked[1] = located[1].pose;
		const auto& p0 = located[0].pose.position;
		const auto& p1 = located[1].pose.position;
		const float dx = p1.x - p0.x, dy = p1.y - p0.y, dz = p1.z - p0.z;
		const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
		if (len > 1e-5f && device.ipd_m > 0.0f) {
			const float ux = dx / len, uy = dy / len, uz = dz / len;
			const XrVector3f mid {(p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f,
			                      (p0.z + p1.z) * 0.5f};
			const float half = device.ipd_m * 0.5f;
			tracked[0].position = {mid.x - ux * half, mid.y - uy * half, mid.z - uz * half};
			tracked[1].position = {mid.x + ux * half, mid.y + uy * half, mid.z + uz * half};
		}
	}
	for (int eye = 0; eye < 2; eye++) {
		const float side = eye == 0 ? -eye_offset : eye_offset;
		auto&       view = views[eye];
		view.pose = valid ? tracked[eye] : XrPosef {{0, 0, 0, 1}, {side, 0, 0}};
		if (head.valid) {
			view.pose = ToXr(Compose(head, FromXr(view.pose)));
		}
		view.fov                = {eye == 0 ? -out : -in, eye == 0 ? in : out, top, -bottom};
		view.subImage.swapchain = g.swapchain;
		view.subImage.imageRect = {
		    {0, 0}, {static_cast<int32_t>(g.eye.width), static_cast<int32_t>(g.eye.height)}};
		view.subImage.imageArrayIndex = static_cast<uint32_t>(eye);
	}
	layer.space     = head.valid ? g.local_space : g.view_space;
	layer.viewCount = 2;
	layer.views     = views;
}

void ApplyHaptic(int hand, float amplitude, float frequency) {
	if (!g.actions_attached || g.session == XR_NULL_HANDLE ||
	    g.actions[HAPTIC] == XR_NULL_HANDLE || g.hand_path[hand] == XR_NULL_PATH) {
		return;
	}
	XrHapticActionInfo info {XR_TYPE_HAPTIC_ACTION_INFO};
	info.action        = g.actions[HAPTIC];
	info.subactionPath = g.hand_path[hand];
	XrHapticVibration vibration {XR_TYPE_HAPTIC_VIBRATION};
	// Re-applied every frame while active, so a short duration is enough.
	vibration.duration  = 100000000; // 100 ms
	vibration.frequency = std::max(1.0f, frequency * 160.0f);
	vibration.amplitude = std::clamp(amplitude, 0.0f, 1.0f);
	const auto* header = reinterpret_cast<const XrHapticBaseHeader*>(&vibration);
	(void)xrApplyHapticFeedback(g.session, &info, header);
}

void PollHaptics() {
	for (int hand = 0; hand < 2; hand++) {
		const float amplitude = g_haptic_amplitude[hand].load(std::memory_order_relaxed);
		const float frequency = g_haptic_frequency[hand].load(std::memory_order_relaxed);
		if (amplitude <= 0.0f) {
			if (g.haptic_applied[hand] > 0.0f) {
				ApplyHaptic(hand, 0.0f, frequency);
				g.haptic_applied[hand] = 0.0f;
			}
			continue;
		}
		ApplyHaptic(hand, amplitude, frequency);
		g.haptic_applied[hand] = amplitude;
	}
}

void ThreadMain() {
	while (g.running) {
		HandleEvents();
		XrFrameWaitInfo wait {XR_TYPE_FRAME_WAIT_INFO};
		XrFrameState    frame {XR_TYPE_FRAME_STATE};
		if (!g.session_running || !Ok(xrWaitFrame(g.session, &wait, &frame), "xrWaitFrame")) {
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			continue;
		}
		g.last_display_time.store(frame.predictedDisplayTime, std::memory_order_release);
		PollInput(frame.predictedDisplayTime);
		PollHaptics();
		XrFrameBeginInfo begin {XR_TYPE_FRAME_BEGIN_INFO};
		{
			Common::LockGuard queue_lock(g.graphics->queue_mutex);
			if (!Ok(xrBeginFrame(g.session, &begin), "xrBeginFrame")) {
				continue;
			}
		}
		XrCompositionLayerProjection     layer {XR_TYPE_COMPOSITION_LAYER_PROJECTION};
		XrCompositionLayerProjectionView views[2] {{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
		                                           {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}};
		const auto*    layers = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&layer);
		XrFrameEndInfo end {XR_TYPE_FRAME_END_INFO};
		end.displayTime          = frame.predictedDisplayTime;
		end.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
		if (frame.shouldRender == XR_TRUE && UpdateSwapchain()) {
			PlaceViews(frame.predictedDisplayTime, layer, views);
			end.layerCount = 1;
			end.layers     = &layers;
		}
		Common::LockGuard queue_lock(g.graphics->queue_mutex);
		(void)Ok(xrEndFrame(g.session, &end), "xrEndFrame");
	}
}

// The VrBackend view of the OpenXR session, registered while it runs.
class OpenXrBackend final : public VrBackend {
public:
	bool IsActive() const override { return g.session_running.load(); }

	VrHeadState GetHead() override {
		VrHeadState head {};
		if (!g.session_running.load()) {
			return head;
		}
		std::lock_guard lock(g.input_mutex);
		head.pose      = g.head;
		head.gaze      = g.gaze;
		head.gaze_valid = g.gaze_valid;
		if (head.pose.valid) {
			g.last_head_read = head.pose;
		}
		// Without XR_EXT_user_presence the headset counts as worn whenever the
		// session runs.
		head.proximity = !g.user_presence_supported || g.user_present.load();
		head.eyes_closed = VirtualEyeClosed();
		return head;
	}

	VrPose GetOriginInStage() override {
		if (!g.session_running.load()) {
			return {};
		}
		std::lock_guard lock(g.input_mutex);
		return g.origin_in_stage;
	}

	VrSenseState GetController(int hand) override {
		VrSenseState out {};
		if (!g.session_running.load() || hand < 0 || hand > 1) {
			return out;
		}
		std::lock_guard lock(g.input_mutex);
		const auto&    in = g.input[hand];
		out.connected      = in.connected;
		out.pose           = in.pose;
		// Pad VR reads the rotation from a separate field; report the tracked
		// orientation there as well.
		if (in.pose.valid) {
			std::memcpy(out.orientation, in.pose.orientation, sizeof(out.orientation));
		}
		out.trigger        = in.trigger;
		out.grip           = in.squeeze;
		out.stick_x        = in.stick_x;
		out.stick_y        = in.stick_y;
		out.stick_click    = in.stick_click;
		out.primary        = in.primary;
		out.secondary      = in.secondary;
		// The menu binding exists on the left hand only, but it is the PSVR2
		// Options button, which lives on the right controller.
		out.menu           = hand == 1 && g.input[0].menu;
		// Simple finger model: the grip closes the fingers, the trigger extends
		// the index.
		out.fingers[0] = in.squeeze * 0.5f;
		out.fingers[1] = std::max(0.0f, in.squeeze - in.trigger * 0.9f);
		out.fingers[2] = in.squeeze;
		out.fingers[3] = in.squeeze;
		out.fingers[4] = in.squeeze;
		out.trigger_resistance = g_trigger_resistance[hand].load(std::memory_order_relaxed);
		out.timestamp          = LibKernel::KernelGetProcessTime();
		return out;
	}

	void SubmitEyeImage(Graphics::CommandBuffer& command,
	                    const Graphics::VulkanImage& source) override {
		OpenXrQueueEyeSource(command, source);
	}

	void SetHaptics(int hand, float amplitude, float frequency) override {
		if (hand < 0 || hand > 1) {
			return;
		}
		g_haptic_amplitude[hand].store(std::clamp(amplitude, 0.0f, 1.0f),
		                               std::memory_order_relaxed);
		g_haptic_frequency[hand].store(std::clamp(frequency, 0.0f, 1.0f),
		                               std::memory_order_relaxed);
	}

	void SetTriggerResistance(int hand, int mode) override {
		if (hand >= 0 && hand < 2) {
			g_trigger_resistance[hand].store(mode, std::memory_order_relaxed);
		}
	}

	VrDeviceInfo GetDeviceInfo() override {
		// The lifecycle lock keeps xrLocateViews from racing OpenXrShutdown,
		// which clears session_running and destroys the session under it.
		std::lock_guard lifecycle(g.lifecycle_mutex);
		// Populate the measured IPD/FOV before the first submit when a display
		// time is already known.
		if (!g.device_info_valid.load(std::memory_order_acquire) &&
		    g.session_running.load() && g.last_display_time.load() != 0) {
			XrViewState state {XR_TYPE_VIEW_STATE};
			XrView      located[2] {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
			uint32_t    count = 0;
			if (LocatePrimaryViews(g.last_display_time.load(), state, located, count) &&
			    count >= 2) {
				RecordDeviceInfo(located);
			}
		}
		return ReportedDeviceInfo();
	}

	int GetPlayAreaBoundary(float points[][3], int max_points) override {
		if (!g.session_running.load()) {
			return 0;
		}
		std::lock_guard lock(g.input_mutex);
		const int count = std::min(g.boundary_count, max_points);
		for (int i = 0; i < count; i++) {
			std::memcpy(points[i], g.boundary[i], sizeof(points[i]));
		}
		return count;
	}
};

OpenXrBackend g_backend;

} // namespace

void OpenXrInit() {
	if (!Config::VrEnabled()) {
		return;
	}
	if (const char* env = std::getenv("KYTY_OPENXR");
	    env != nullptr && std::strcmp(env, "0") == 0) {
		return;
	}
	const char*          extensions[] = {XR_KHR_VULKAN_ENABLE_EXTENSION_NAME};
	XrInstanceCreateInfo info {XR_TYPE_INSTANCE_CREATE_INFO};
	std::strcpy(info.applicationInfo.applicationName, "KytyPS5");
	std::strcpy(info.applicationInfo.engineName, "Kyty");
	info.applicationInfo.apiVersion = XR_API_VERSION_1_0;
	// Optional extensions, enabled only when the runtime lists them: requesting
	// an unsupported one fails the whole instance creation.
	uint32_t instance_ext_count = 0;
	xrEnumerateInstanceExtensionProperties(nullptr, 0, &instance_ext_count, nullptr);
	std::vector<XrExtensionProperties> instance_exts(
	    instance_ext_count, {XR_TYPE_EXTENSION_PROPERTIES});
	if (instance_ext_count > 0) {
		xrEnumerateInstanceExtensionProperties(nullptr, instance_ext_count,
		                                       &instance_ext_count, instance_exts.data());
	}
	const auto has_ext = [&](const char* name) {
		return std::any_of(instance_exts.begin(), instance_exts.end(), [&](const auto& ext) {
			return std::strcmp(ext.extensionName, name) == 0;
		});
	};
	std::vector<const char*> enabled_extensions {std::begin(extensions), std::end(extensions)};
	if (has_ext(XR_EXT_EYE_GAZE_INTERACTION_EXTENSION_NAME)) {
		enabled_extensions.push_back(XR_EXT_EYE_GAZE_INTERACTION_EXTENSION_NAME);
		g.eye_gaze_ext = true;
	}
	if (has_ext(XR_EXT_USER_PRESENCE_EXTENSION_NAME)) {
		enabled_extensions.push_back(XR_EXT_USER_PRESENCE_EXTENSION_NAME);
		g.user_presence_ext = true;
	}
	info.enabledExtensionCount  = static_cast<uint32_t>(enabled_extensions.size());
	info.enabledExtensionNames  = enabled_extensions.data();
	if (XR_FAILED(xrCreateInstance(&info, &g.instance))) {
		DestroyInstance("no runtime available");
		return;
	}
	XrSystemGetInfo system {XR_TYPE_SYSTEM_GET_INFO};
	system.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
	if (XR_FAILED(xrGetSystem(g.instance, &system, &g.system))) {
		DestroyInstance("no headset available");
		return;
	}
	PFN_xrGetVulkanGraphicsRequirementsKHR get_requirements = nullptr;
	PFN_xrGetVulkanInstanceExtensionsKHR   get_extensions[2] {};
	xrGetInstanceProcAddr(g.instance, "xrGetVulkanGraphicsRequirementsKHR",
	                      reinterpret_cast<PFN_xrVoidFunction*>(&get_requirements));
	xrGetInstanceProcAddr(g.instance, "xrGetVulkanInstanceExtensionsKHR",
	                      reinterpret_cast<PFN_xrVoidFunction*>(&get_extensions[0]));
	// Both queries share one signature.
	xrGetInstanceProcAddr(g.instance, "xrGetVulkanDeviceExtensionsKHR",
	                      reinterpret_cast<PFN_xrVoidFunction*>(&get_extensions[1]));
	xrGetInstanceProcAddr(g.instance, "xrGetVulkanGraphicsDeviceKHR",
	                      reinterpret_cast<PFN_xrVoidFunction*>(&g.get_graphics_device));
	XrGraphicsRequirementsVulkanKHR requirements {XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN_KHR};
	if (get_requirements == nullptr || get_extensions[0] == nullptr ||
	    get_extensions[1] == nullptr || g.get_graphics_device == nullptr ||
	    XR_FAILED(get_requirements(g.instance, g.system, &requirements))) {
		DestroyInstance("the runtime does not support XR_KHR_vulkan_enable");
		return;
	}
	for (int i = 0; i < 2; i++) {
		uint32_t size = 0;
		get_extensions[i](g.instance, g.system, 0, &size, nullptr);
		std::string names(size, '\0');
		get_extensions[i](g.instance, g.system, size, &size, names.data());
		g.extensions[i] = Common::Split(names.c_str(), ' ');
	}
	XrViewConfigurationView views[2] {{XR_TYPE_VIEW_CONFIGURATION_VIEW},
	                                  {XR_TYPE_VIEW_CONFIGURATION_VIEW}};
	uint32_t                count = 0;
	xrEnumerateViewConfigurationViews(g.instance, g.system,
	                                  XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 2, &count, views);
	g.eye = {views[0].recommendedImageRectWidth, views[0].recommendedImageRectHeight};
	// --vr-eye-scale renders each eye below (or above) the runtime recommendation.
	const auto scale = Config::GetVrEyeScale();
	if (scale != 100) {
		const auto scaled_width  = static_cast<uint64_t>(g.eye.width) * scale / 100;
		const auto scaled_height = static_cast<uint64_t>(g.eye.height) * scale / 100;
		g.eye.width              = static_cast<uint32_t>(std::max<uint64_t>(16, scaled_width));
		g.eye.height             = static_cast<uint32_t>(std::max<uint64_t>(16, scaled_height));
	}
	uint32_t max_eye_w = 0, max_eye_h = 0;
	for (uint32_t i = 0; i < count && i < 2; i++) {
		max_eye_w = std::max(max_eye_w, views[i].maxImageRectWidth);
		max_eye_h = std::max(max_eye_h, views[i].maxImageRectHeight);
	}
	g.eye.width  = std::min(g.eye.width, max_eye_w);
	g.eye.height = std::min(g.eye.height, max_eye_h);
	XrSystemUserPresencePropertiesEXT   presence_props {
	    XR_TYPE_SYSTEM_USER_PRESENCE_PROPERTIES_EXT};
	XrSystemEyeGazeInteractionPropertiesEXT eye_props {
	    XR_TYPE_SYSTEM_EYE_GAZE_INTERACTION_PROPERTIES_EXT};
	XrSystemProperties properties {XR_TYPE_SYSTEM_PROPERTIES};
	if (g.user_presence_ext) {
		properties.next = &presence_props;
	}
	if (g.eye_gaze_ext) {
		eye_props.next = properties.next;
		properties.next = &eye_props;
	}
	const bool properties_ok = XR_SUCCEEDED(xrGetSystemProperties(g.instance, g.system, &properties));
	g.eye_gaze_supported = properties_ok && g.eye_gaze_ext &&
	                       eye_props.supportsEyeGazeInteraction == XR_TRUE;
	g.user_presence_supported = properties_ok && g.user_presence_ext &&
	                            presence_props.supportsUserPresence == XR_TRUE;
	if (!properties_ok) {
		Log::WriteToConsoleAndLog("OpenXR: system properties query failed\n");
	}
	Log::WriteToConsoleAndLog(fmt::format("OpenXR: headset '{}' ready (eye gaze {}, user presence {})\n",
	                                      properties.systemName,
	                                      g.eye_gaze_supported ? "yes" : "no",
	                                      g.user_presence_supported ? "yes" : "no"));
}

void OpenXrAppendExtensions(std::vector<const char*>&                   out,
                            const std::vector<vk::ExtensionProperties>& available, bool device) {
	if (g.instance == XR_NULL_HANDLE) {
		return;
	}
	for (const auto& name: g.extensions[device ? 1 : 0]) {
		const auto same = [&](const char* other) { return name == other; };
		if (std::any_of(available.begin(), available.end(),
		                [&](const auto& extension) { return same(extension.extensionName); }) &&
		    std::none_of(out.begin(), out.end(), same)) {
			out.push_back(name.c_str());
		}
	}
}

bool OpenXrPhysicalDevice(vk::Instance instance, vk::PhysicalDevice& out) {
	VkPhysicalDevice device = VK_NULL_HANDLE;
	if (g.instance == XR_NULL_HANDLE ||
	    XR_FAILED(g.get_graphics_device(g.instance, g.system, static_cast<VkInstance>(instance),
	                                    &device))) {
		return false;
	}
	out = vk::PhysicalDevice(device);
	return true;
}

void OpenXrStartSession(GraphicContext& graphics) {
	if (g.instance == XR_NULL_HANDLE) {
		return;
	}
	// The runtime must be asked for its GPU before a session is created.
	vk::PhysicalDevice required;
	if (!OpenXrPhysicalDevice(graphics.instance, required) ||
	    required != graphics.physical_device) {
		DestroyInstance("the headset runs on another GPU; select it with --gpu-index");
		return;
	}
	g.graphics = &graphics;
	XrGraphicsBindingVulkanKHR binding {XR_TYPE_GRAPHICS_BINDING_VULKAN_KHR};
	binding.instance         = static_cast<VkInstance>(graphics.instance);
	binding.physicalDevice   = static_cast<VkPhysicalDevice>(graphics.physical_device);
	binding.device           = static_cast<VkDevice>(graphics.device);
	binding.queueFamilyIndex = graphics.queue_family;
	binding.queueIndex       = 0;
	XrSessionCreateInfo info {XR_TYPE_SESSION_CREATE_INFO};
	info.next     = &binding;
	info.systemId = g.system;
	XrReferenceSpaceCreateInfo space {XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
	space.poseInReferenceSpace = {{0, 0, 0, 1}, {0, 0, 0}};
	const auto reference       = [&](XrReferenceSpaceType type, XrSpace& out) {
		space.referenceSpaceType = type;
		return Ok(xrCreateReferenceSpace(g.session, &space, &out), "xrCreateReferenceSpace");
	};
	if (!Ok(xrCreateSession(g.instance, &info, &g.session), "xrCreateSession") ||
	    !reference(XR_REFERENCE_SPACE_TYPE_VIEW, g.view_space) ||
	    !reference(XR_REFERENCE_SPACE_TYPE_LOCAL, g.local_space) || !CreateSwapchain()) {
		DestroyInstance("the headset session could not be created");
		return;
	}
	if (!reference(XR_REFERENCE_SPACE_TYPE_STAGE, g.stage_space)) {
		g.stage_space = XR_NULL_HANDLE;
	}
	if (!CreateInput()) {
		g.action_set = XR_NULL_HANDLE;
	}
	vk::CommandPoolCreateInfo pool {};
	pool.queueFamilyIndex = graphics.queue_family;
	pool.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	(void)graphics.device.createCommandPool(&pool, nullptr, &g.pool);
	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = g.pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = 1;
	(void)graphics.device.allocateCommandBuffers(&allocate, &g.command);
	vk::FenceCreateInfo fence {};
	(void)graphics.device.createFence(&fence, nullptr, &g.fence);

	{
		std::lock_guard lock(g.input_mutex);
		g.device_info_valid.store(false, std::memory_order_release);
		g.device_ipd_m      = 0.0f;
		g.device_fov_tan[0] = g.device_fov_tan[1] = 0.0f;
		g.device_fov_tan[2] = g.device_fov_tan[3] = 0.0f;
		g.reported_valid    = false;
		g.last_head_read    = {};
	}
	g.last_display_time.store(0, std::memory_order_release);
	g.user_present.store(true);
	g.running      = true;
	g.thread       = std::thread(ThreadMain);
	SetBackend(&g_backend);
}

void OpenXrShutdown() {
	g.running = false;
	if (g.thread.joinable()) {
		g.thread.join();
	}
	{
		// Hold the lifecycle lock while the session handles are cleared so a
		// concurrent GetDeviceInfo either finishes its locate first or sees
		// session_running already false.
		std::lock_guard lifecycle(g.lifecycle_mutex);
		g.session_running.store(false);
		SetBackend(nullptr);
		DestroyInstance(nullptr);
	}
	if (g.graphics == nullptr) {
		return;
	}
	{
		Common::LockGuard queue_lock(g.graphics->queue_mutex);
		(void)g.graphics->device.waitIdle();
	}
	for (auto& slot: g.staging) {
		if (slot.image.image != nullptr) {
			g.graphics->DeleteImage(slot.image);
		}
	}
	g.graphics->device.destroyFence(g.fence, nullptr);
	g.graphics->device.destroyCommandPool(g.pool, nullptr);
	g.actions_attached = false;
	g.graphics = nullptr;
}

void OpenXrQueueEyeSource(CommandBuffer& command, const VulkanImage& source) {
	if (!g.running) {
		return;
	}
	std::lock_guard lock(g.mutex);
	int             index = 0;
	while (index == g.held || index == g.latest) {
		index++;
	}
	auto&      slot       = g.staging[index];
	const auto vk_command = command.Handle();
	Barrier(vk_command, slot.image.image, vk::ImageLayout::eUndefined,
	        vk::ImageLayout::eTransferDstOptimal, 1, TRANSFER, TRANSFER_WRITE);
	vk::ImageBlit blit {};
	blit.srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	blit.srcOffsets[1]  = vk::Offset3D {static_cast<int32_t>(source.extent.width),
	                                    static_cast<int32_t>(source.extent.height), 1};
	blit.dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	blit.dstOffsets[1]  = vk::Offset3D {static_cast<int32_t>(slot.image.extent.width),
	                                    static_cast<int32_t>(slot.image.extent.height), 1};
	vk_command.blitImage(source.image, vk::ImageLayout::eTransferSrcOptimal, slot.image.image,
	                     vk::ImageLayout::eTransferDstOptimal, 1, &blit, vk::Filter::eLinear);
	Barrier(vk_command, slot.image.image, vk::ImageLayout::eTransferDstOptimal,
	        vk::ImageLayout::eTransferSrcOptimal, 1, TRANSFER_WRITE, TRANSFER_READ);
	auto& scheduler = command.GetContext().GetCommandScheduler();
	slot.tick       = scheduler.CurrentTick();
	g.semaphore     = &scheduler.GetMasterSemaphore();
	g.latest        = index;
	std::lock_guard input_lock(g.input_mutex);
	slot.head = g.last_head_read;
}

} // namespace Libs::Vr
