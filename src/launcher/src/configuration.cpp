#include "configuration.h"

#include <QRegularExpression>

QString Configuration::NormalizeResolution(const QString& text) {
	// Older settings stored the enum key, e.g. "R1920X1080".
	static const QRegularExpression re(QStringLiteral("^\\s*R?(\\d+)\\s*[xX]\\s*(\\d+)\\s*$"));
	const auto match = re.match(text);
	if (!match.hasMatch()) {
		return {};
	}
	const int width  = match.captured(1).toInt();
	const int height = match.captured(2).toInt();
	if (width < MIN_SCREEN_SIZE || height < MIN_SCREEN_SIZE || width > MAX_SCREEN_SIZE ||
	    height > MAX_SCREEN_SIZE) {
		return {};
	}
	return QStringLiteral("%1x%2").arg(width).arg(height);
}

QVariantMap Configuration::GameSettings() const {
	QVariantMap values;
#define KYTY_CFG_SET(n) values.insert(QStringLiteral(#n), QVariant::fromValue(n).toString())
	KYTY_CFG_SET(screen_resolution);
	KYTY_CFG_SET(user_name);
	KYTY_CFG_SET(user_id);
	KYTY_CFG_SET(audio_input_device);
	KYTY_CFG_SET(audio_output);
	KYTY_CFG_SET(audio_3d_enabled);
	KYTY_CFG_SET(present_mode);
	KYTY_CFG_SET(gpu_index);
	KYTY_CFG_SET(fullscreen_enabled);
	KYTY_CFG_SET(hdr_enabled);
	KYTY_CFG_SET(hide_cursor_enabled);
	KYTY_CFG_SET(stretch_enabled);
	KYTY_CFG_SET(readback_linear_images);
	KYTY_CFG_SET(readback_tiled_images);
	KYTY_CFG_SET(readback_storage_images);
	KYTY_CFG_SET(sync_raw_image_buffers);
	KYTY_CFG_SET(flush_draws);
	KYTY_CFG_SET(tessellation_enabled);
	KYTY_CFG_SET(occlusion_queries_enabled);
	KYTY_CFG_SET(relaxed_shader_float);
	KYTY_CFG_SET(native_rt);
	KYTY_CFG_SET(shader_cache_enabled);
	KYTY_CFG_SET(trophy_enabled);
	KYTY_CFG_SET(trophy_duration_seconds);
	KYTY_CFG_SET(perf_overlay_enabled);
	KYTY_CFG_SET(skip_notice_screen);
	KYTY_CFG_SET(network_connected);
	KYTY_CFG_SET(psn_emulation_enabled);
	KYTY_CFG_SET(vblank_frequency);
	KYTY_CFG_SET(console_language);
	KYTY_CFG_SET(vulkan_validation_enabled);
	KYTY_CFG_SET(shader_validation_enabled);
	KYTY_CFG_SET(shader_log_direction);
	KYTY_CFG_SET(shader_log_folder);
	KYTY_CFG_SET(command_buffer_dump_enabled);
	KYTY_CFG_SET(command_buffer_dump_folder);
	KYTY_CFG_SET(printf_direction);
	KYTY_CFG_SET(printf_output_file);
	KYTY_CFG_SET(profiler_enabled);
	KYTY_CFG_SET(renderdoc_enabled);
	KYTY_CFG_SET(pro_enabled);
	KYTY_CFG_SET(pssr_upscaler);
	KYTY_CFG_SET(dlss_folder);
	KYTY_CFG_SET(fsr_folder);
	KYTY_CFG_SET(amd_cpu_enabled);
	KYTY_CFG_SET(guest_tsc_enabled);
#if defined(_WIN32)
	KYTY_CFG_SET(red_zone_protection_enabled);
#endif
	KYTY_CFG_SET(elf);
	values.insert(QStringLiteral("vr_screen_view"), QVariant::fromValue(vr_screen_view).toString());
	values.insert(QStringLiteral("vr_eye_scale"), QVariant::fromValue(vr_eye_scale).toString());
	values.insert(QStringLiteral("vr_focal_distance"), QVariant::fromValue(vr_focal_distance).toString());
	values.insert(QStringLiteral("vr_eye_tracking"), QVariant::fromValue(vr_eye_tracking).toString());
	values.insert(QStringLiteral("vr_force"), QVariant::fromValue(vr_force).toString());
	values.insert(QStringLiteral("vr_enable_controller"), QVariant::fromValue(vr_enable_controller).toString());
	values.insert(QStringLiteral("vr_two_mice"), QVariant::fromValue(vr_two_mice).toString());
	values.insert(QStringLiteral("vr_mouse_left"), QVariant::fromValue(vr_mouse_left).toString());
	values.insert(QStringLiteral("vr_mouse_right"), QVariant::fromValue(vr_mouse_right).toString());
	values.insert(QStringLiteral("vr_input_mode"), QVariant::fromValue(vr_input_mode).toString());
	values.insert(QStringLiteral("vr_ipd"), QVariant::fromValue(vr_ipd).toString());
	values.insert(QStringLiteral("vr_fov_tan_out"), QVariant::fromValue(vr_fov_tan_out).toString());
	values.insert(QStringLiteral("vr_fov_tan_in"), QVariant::fromValue(vr_fov_tan_in).toString());
	values.insert(QStringLiteral("vr_fov_tan_top"), QVariant::fromValue(vr_fov_tan_top).toString());
	values.insert(QStringLiteral("vr_fov_tan_bottom"), QVariant::fromValue(vr_fov_tan_bottom).toString());
	values.insert(QStringLiteral("vr_play_area_width"), QVariant::fromValue(vr_play_area_width).toString());
	values.insert(QStringLiteral("vr_play_area_depth"), QVariant::fromValue(vr_play_area_depth).toString());
	values.insert(QStringLiteral("vr_play_area_height"), QVariant::fromValue(vr_play_area_height).toString());
#undef KYTY_CFG_SET
	return values;
}

template <class Settings>
void Configuration::ReadGameSettingsValues(const Settings& s) {
#define KYTY_CFG_GET(n) n = s.value(QStringLiteral(#n)).template value<decltype(n)>()
	const auto resolution = NormalizeResolution(s.value("screen_resolution").toString());
	screen_resolution     = resolution.isEmpty() ? QStringLiteral("1280x720") : resolution;
	user_name          = s.value("user_name", user_name).toString();
	bool user_id_ok    = false;
	auto saved_user_id = s.value("user_id", user_id).toInt(&user_id_ok);
	user_id            = user_id_ok && Config::IsConfiguredUserIdValid(saved_user_id)
	                         ? saved_user_id
	                         : Config::DEFAULT_USER_ID;
	audio_input_device = s.value("audio_input_device", audio_input_device).toString();
	KYTY_CFG_GET(audio_output);
	KYTY_CFG_GET(audio_3d_enabled);
	KYTY_CFG_GET(present_mode);
	gpu_index = s.value("gpu_index", -1).toInt();
	if (EnumToText(present_mode).isEmpty()) {
		present_mode = PresentMode::Mailbox;
	}
	KYTY_CFG_GET(fullscreen_enabled);
	KYTY_CFG_GET(hdr_enabled);
	KYTY_CFG_GET(hide_cursor_enabled);
	KYTY_CFG_GET(stretch_enabled);
	KYTY_CFG_GET(readback_linear_images);
	KYTY_CFG_GET(readback_tiled_images);
	KYTY_CFG_GET(readback_storage_images);
	KYTY_CFG_GET(sync_raw_image_buffers);
	KYTY_CFG_GET(flush_draws);
	KYTY_CFG_GET(tessellation_enabled);
	KYTY_CFG_GET(occlusion_queries_enabled);
	KYTY_CFG_GET(relaxed_shader_float);
	KYTY_CFG_GET(native_rt);
	shader_cache_enabled = s.value("shader_cache_enabled", shader_cache_enabled).toBool();
	trophy_enabled       = s.value("trophy_enabled", trophy_enabled).toBool();
	KYTY_CFG_GET(trophy_duration_seconds);
	KYTY_CFG_GET(perf_overlay_enabled);
	KYTY_CFG_GET(skip_notice_screen);
	KYTY_CFG_GET(network_connected);
	KYTY_CFG_GET(psn_emulation_enabled);
	vblank_frequency = s.value("vblank_frequency", vblank_frequency).toInt();
	console_language = s.value("console_language", console_language).toInt();
	if (console_language < 0 || console_language > MAX_CONSOLE_LANGUAGE) {
		console_language = DEFAULT_CONSOLE_LANGUAGE;
	}
	KYTY_CFG_GET(vulkan_validation_enabled);
	KYTY_CFG_GET(shader_validation_enabled);
	KYTY_CFG_GET(shader_log_direction);
	KYTY_CFG_GET(shader_log_folder);
	KYTY_CFG_GET(command_buffer_dump_enabled);
	KYTY_CFG_GET(command_buffer_dump_folder);
	KYTY_CFG_GET(printf_direction);
	KYTY_CFG_GET(printf_output_file);
	KYTY_CFG_GET(profiler_enabled);
	KYTY_CFG_GET(renderdoc_enabled);
	KYTY_CFG_GET(guest_tsc_enabled);
	KYTY_CFG_GET(pssr_upscaler);
	KYTY_CFG_GET(dlss_folder);
	KYTY_CFG_GET(fsr_folder);
	pro_enabled     = s.value("pro_enabled", false).toBool();
	amd_cpu_enabled = s.value("amd_cpu_enabled", false).toBool();
#if defined(_WIN32)
	red_zone_protection_enabled =
	    s.value("red_zone_protection_enabled", red_zone_protection_enabled).toBool();
#endif
	elf = s.value("elf", elf).toString();
	// Saved as the enum name like the other game settings; older settings may
	// still hold the numeric value.
	const auto screen_view_text = s.value("vr_screen_view").toString();
	if (!screen_view_text.isEmpty()) {
		auto screen_view = TextToEnum<VrScreenView>(screen_view_text);
		if (EnumToText(screen_view).isEmpty()) {
			bool ok = false;
			screen_view = static_cast<VrScreenView>(screen_view_text.toInt(&ok));
			if (!ok) {
				screen_view = VrScreenView::SideBySide;
			}
		}
		if (EnumToText(screen_view).isEmpty()) {
			screen_view = VrScreenView::SideBySide;
		}
		vr_screen_view = screen_view;
	}
	vr_eye_scale = qBound(25, s.value("vr_eye_scale", vr_eye_scale).toInt(), 400);
	vr_focal_distance = qBound(0.0, s.value("vr_focal_distance", vr_focal_distance).toDouble(), 20.0);
	KYTY_CFG_GET(vr_eye_tracking);
	KYTY_CFG_GET(vr_force);
	KYTY_CFG_GET(vr_enable_controller);
	KYTY_CFG_GET(vr_two_mice);
	vr_mouse_left  = s.value("vr_mouse_left", vr_mouse_left).toString();
	vr_mouse_right = s.value("vr_mouse_right", vr_mouse_right).toString();
	KYTY_CFG_GET(vr_input_mode);
	if (EnumToText(vr_input_mode).isEmpty()) {
		vr_input_mode = VrInputMode::DualSense;
	}
	vr_ipd = qBound(40.0, s.value("vr_ipd", vr_ipd).toDouble(), 100.0);
	vr_fov_tan_out   = qBound(0.05, s.value("vr_fov_tan_out", vr_fov_tan_out).toDouble(), 5.0);
	vr_fov_tan_in    = qBound(0.05, s.value("vr_fov_tan_in", vr_fov_tan_in).toDouble(), 5.0);
	vr_fov_tan_top   = qBound(0.05, s.value("vr_fov_tan_top", vr_fov_tan_top).toDouble(), 5.0);
	vr_fov_tan_bottom = qBound(0.05, s.value("vr_fov_tan_bottom", vr_fov_tan_bottom).toDouble(), 5.0);
	vr_play_area_width  = qBound(0.25, s.value("vr_play_area_width", vr_play_area_width).toDouble(), 20.0);
	vr_play_area_depth  = qBound(0.25, s.value("vr_play_area_depth", vr_play_area_depth).toDouble(), 20.0);
	vr_play_area_height = qBound(0.25, s.value("vr_play_area_height", vr_play_area_height).toDouble(), 20.0);
#undef KYTY_CFG_GET
}

void Configuration::WriteSettings(QSettings* s) const {
	const auto values = GameSettings();
	for (auto it = values.constBegin(); it != values.constEnd(); ++it) {
		s->setValue(it.key(), it.value());
	}
	s->setValue("name", name);
	s->setValue("basedir", basedir);
	s->setValue("game_path", game_path);
	s->setValue("custom_settings", QVariant::fromValue(custom_settings).toString());
	s->setValue("host_input_mapping", host_input_mapping);
	s->setValue("vr_input_mapping", vr_input_mapping);
	s->setValue("vr_input_mode", EnumToText(vr_input_mode));
}

void Configuration::ReadSettings(QSettings* s) {
	ReadGameSettingsValues(*s);
	name               = s->value("name").toString();
	basedir            = s->value("basedir").toString();
	game_path          = s->value("game_path").toString();
	custom_settings    = s->value("custom_settings").toBool();
	host_input_mapping = s->value("host_input_mapping", host_input_mapping).toStringList();
	vr_input_mapping   = s->value("vr_input_mapping", vr_input_mapping).toStringList();
	vr_input_mode      = TextToEnum<VrInputMode>(s->value("vr_input_mode", EnumToText(vr_input_mode)).toString());
	if (EnumToText(vr_input_mode).isEmpty()) {
		vr_input_mode = VrInputMode::DualSense;
	}
}

bool Configuration::SetGameSettings(const QJsonObject& settings, QString& error) {
	const auto fail = [&error](const QString& message) {
		error = message;
		return false;
	};
	auto values = GameSettings();
	for (auto it = settings.constBegin(); it != settings.constEnd(); ++it) {
		if (!values.contains(it.key())) {
			return fail(tr("Unknown game setting: %1").arg(it.key()));
		}
		if (!it.value().isString()) {
			return fail(tr("Game setting %1 must be a string.").arg(it.key()));
		}
		const auto value = it.value().toString();
		values.insert(it.key(), it.key() == "screen_resolution" ? NormalizeResolution(value)
		                                                       : value);
	}

	ReadGameSettingsValues(values);
	const auto canonical = GameSettings();
	for (auto it = settings.constBegin(); it != settings.constEnd(); ++it) {
		if (canonical.value(it.key()) != values.value(it.key())) {
			return fail(tr("Invalid value for game setting: %1").arg(it.key()));
		}
	}
	if (user_name.trimmed().isEmpty() || user_name.toUtf8().size() > Config::MAX_USER_NAME_LENGTH) {
		return fail(tr("User name must contain 1-16 UTF-8 bytes."));
	}
	if (gpu_index < -1) {
		return fail(tr("GPU index must be -1 or greater."));
	}
	if (vblank_frequency < 30 || vblank_frequency > 360) {
		return fail(tr("Vblank frequency must be between 30 and 360."));
	}
	if (flush_draws < 0) {
		return fail(tr("Draws per GPU submit must be 0 or greater."));
	}
	if (trophy_duration_seconds < 5 || trophy_duration_seconds > 10) {
		return fail(tr("Trophy notification duration must be between 5 and 10 seconds."));
	}
	if ((shader_log_direction == LogDirection::File && shader_log_folder.isEmpty()) ||
	    (printf_direction == LogDirection::File && printf_output_file.isEmpty()) ||
	    (command_buffer_dump_enabled && command_buffer_dump_folder.isEmpty())) {
		return fail(tr("Enabled logging and command buffer dumps require an output path."));
	}

	return true;
}
