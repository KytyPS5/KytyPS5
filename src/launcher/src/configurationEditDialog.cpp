#include "configurationEditDialog.h"

#include "common/emulatorConfig.h"
#include "configuration.h"
#include "mandatoryLineEdit.h"
#include <SDL3/SDL.h>

#include <QAbstractItemView>
#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QListView>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPushButton>
#include <QResizeEvent>
#include <QScreen>
#include <QScrollArea>
#include <QSettings>
#include <QSlider>
#include <QSpinBox>
#include <QStyle>
#include <QToolButton>
#include <QTreeView>
#include <QVBoxLayout>
#include <QtAlgorithms>

#if QT_CONFIG(vulkan)
#include <QVulkanInstance>
#include <QVulkanWindow>
#endif

#include "ui_configuration_edit_dialog.h"

constexpr char SETTINGS_CFG_DIALOG[]               = "ConfigurationEditDialog";
constexpr char SETTINGS_CFG_LAST_GEOMETRY[]        = "geometry";
constexpr int  GLOBAL_SETTINGS_GAME_DIRS_MIN_WIDTH = 400;

// Dirty bits for the PSVR page: a field is written back on save only when the
// user changed its control, so values the controls cannot represent exactly
// (out-of-range focal distance, extra FOV decimals) survive unrelated edits.
enum VrField : uint32_t {
	VR_VIEW          = 1u << 0,
	VR_EYE_SCALE     = 1u << 1,
	VR_FOCAL         = 1u << 2,
	VR_EYE_TRACKING  = 1u << 3,
	VR_FORCE         = 1u << 4,
	VR_IPD           = 1u << 5,
	VR_FOV_OUT       = 1u << 6,
	VR_FOV_IN        = 1u << 7,
	VR_FOV_TOP       = 1u << 8,
	VR_FOV_BOTTOM    = 1u << 9,
	VR_PLAY_W        = 1u << 10,
	VR_PLAY_D            = 1u << 11,
	VR_PLAY_H            = 1u << 12,
	VR_ENABLE_CONTROLLER = 1u << 13,
	VR_ALL               = 0x3FFFu,
};

static void UpdateControllerColorButton(QPushButton* button, const QString& hex) {
	const QColor color(hex);
	if (!color.isValid()) {
		button->setProperty("controllerColor", QString {});
		button->setText(QObject::tr("Custom"));
		button->setStyleSheet({});
		return;
	}
	const auto normalized = color.name(QColor::HexRgb);
	button->setProperty("controllerColor", normalized);
	button->setText(normalized.toUpper());
	button->setStyleSheet(QStringLiteral("background-color: %1; color: %2;")
	                          .arg(normalized, color.lightness() < 128 ? QStringLiteral("white")
	                                                                   : QStringLiteral("black")));
}

const QStringList CONSOLE_LANGUAGE_NAMES = {
    "Japanese",
    "English (United States)",
    "French (France)",
    "Spanish (Spain)",
    "German",
    "Italian",
    "Dutch",
    "Portuguese (Portugal)",
    "Russian",
    "Korean",
    "Chinese (Traditional)",
    "Chinese (Simplified)",
    "Finnish",
    "Swedish",
    "Danish",
    "Norwegian",
    "Polish",
    "Portuguese (Brazil)",
    "English (United Kingdom)",
    "Turkish",
    "Spanish (Latin America)",
    "Arabic",
    "French (Canada)",
    "Czech",
    "Hungarian",
    "Greek",
    "Romanian",
    "Thai",
    "Vietnamese",
    "Indonesian",
    "Ukrainian",
};

static QString NormalizeGameDirectory(const QString& dir) {
	const auto trimmed = dir.trimmed();
	if (trimmed.isEmpty()) {
		return {};
	}

	return QDir::cleanPath(QDir(trimmed).absolutePath());
}

static QString GameDirectoryKey(const QString& dir) {
	const auto normalized = NormalizeGameDirectory(dir);
	if (normalized.isEmpty()) {
		return {};
	}

	auto canonical = QFileInfo(normalized).canonicalFilePath();
	if (canonical.isEmpty()) {
		canonical = normalized;
	}
	canonical = QDir::cleanPath(canonical);

#ifdef __linux__
	return canonical;
#else
	return canonical.toCaseFolded();
#endif
}

ConfigurationEditDialog::ConfigurationEditDialog(Configuration& info, QWidget* parent)
    : QDialog(parent, Qt::WindowMaximizeButtonHint | Qt::WindowCloseButtonHint),
      m_ui(new Ui::ConfigurationEditDialog), m_info(info) {
	m_ui->setupUi(this);
	InitVrTabs();
	MakeTabsScrollable();
	InitGameDirectories();
	m_ui->controller_group->setVisible(false);
	m_ui->settings_button->setVisible(false);

	connect(m_ui->ok_button, &QPushButton::clicked, this, &ConfigurationEditDialog::save);
	connect(m_ui->cancel_button, &QPushButton::clicked, this, &QDialog::reject);
	connect(m_ui->clear_button, &QPushButton::clicked, this, &ConfigurationEditDialog::clear);
	connect(m_ui->button_controller_color, &QPushButton::clicked, this, [this]() {
		const auto current = m_ui->button_controller_color->property("controllerColor").toString();
		const auto initial =
		    current.isEmpty() ? QColor(QStringLiteral("#0070d1")) : QColor(current);
		const auto color = QColorDialog::getColor(initial, this, tr("DualSense lightbar color"));
		if (color.isValid()) {
			const auto hex = color.name(QColor::HexRgb);
			UpdateControllerColorButton(m_ui->button_controller_color, hex);
			emit PreviewControllerColor(hex);
		}
	});
	connect(m_ui->button_controller_color_reset, &QPushButton::clicked, this, [this]() {
		UpdateControllerColorButton(m_ui->button_controller_color, {});
		emit PreviewControllerColor({});
	});
	connect(m_ui->slider_controller_vibration, &QSlider::valueChanged, this, [this](int value) {
		m_ui->label_controller_vibration_value->setText(tr("%1%").arg(value));
	});
	connect(m_ui->slider_controller_volume, &QSlider::valueChanged, this, [this](int value) {
		m_ui->label_controller_volume_value->setText(tr("%1%").arg(value));
	});
	connect(m_ui->comboBox_shader_log_direction, &QComboBox::currentTextChanged, this,
	        [this](const QString& text) {
		        auto log = TextToEnum<Configuration::LogDirection>(text);
		        m_ui->lineEdit_shader_log_folder->setEnabled(
		            log == Configuration::LogDirection::File);
	        });
	// Pro mode shows the upscaler and its folder.
	const auto show_pssr = [this] {
		const bool pro = m_ui->checkBox_pro->isChecked();
		const auto upscaler =
		    TextToEnum<Configuration::PssrUpscaler>(m_ui->comboBox_pssr_upscaler->currentText());
		m_ui->pssrLayout->setRowVisible(0, pro);
		m_ui->pssrLayout->setRowVisible(1, pro && upscaler == Configuration::PssrUpscaler::DLSS);
		m_ui->pssrLayout->setRowVisible(2, pro && upscaler == Configuration::PssrUpscaler::FSR);
	};
	connect(m_ui->checkBox_pro, &QCheckBox::toggled, this, show_pssr);
	connect(m_ui->comboBox_pssr_upscaler, &QComboBox::currentTextChanged, this, show_pssr);
	connect(m_ui->checkBox_cmd_dump, &QCheckBox::toggled, this,
	        [this](bool flag) { m_ui->lineEdit_cmd_dump_folder->setEnabled(flag); });
	connect(m_ui->comboBox_printf_direction, &QComboBox::currentTextChanged, this,
	        [this](const QString& text) {
		        auto log = TextToEnum<Configuration::LogDirection>(text);
		        m_ui->lineEdit_printf_file->setEnabled(log == Configuration::LogDirection::File);
	        });

	setSizeGripEnabled(true);

	Init(info);
	m_geometry_restored = restoreGeometry(g_last_geometry);
	if (!m_geometry_restored) {
		GrowToFitContents();
	}
}

QByteArray ConfigurationEditDialog::g_last_geometry;

ConfigurationEditDialog::~ConfigurationEditDialog() {
	delete m_ui;
}

void ConfigurationEditDialog::WriteSettings(QSettings& s) {
	s.beginGroup(SETTINGS_CFG_DIALOG);

	if (!g_last_geometry.isEmpty()) {
		s.setValue(SETTINGS_CFG_LAST_GEOMETRY, g_last_geometry);
	}

	s.endGroup();
}

void ConfigurationEditDialog::ReadSettings(QSettings& s) {
	s.beginGroup(SETTINGS_CFG_DIALOG);

	g_last_geometry = s.value(SETTINGS_CFG_LAST_GEOMETRY, g_last_geometry).toByteArray();

	s.endGroup();
}

template <class T>
static void ListInit(QComboBox* combo, T value) {
	combo->clear();
	combo->addItems(EnumToList<T>());
	combo->setCurrentText(EnumToText(value));
}

void ConfigurationEditDialog::Init(const Configuration& info) {
	m_ui->lineEdit_user_name->setMaxLength(static_cast<int>(Config::MAX_USER_NAME_LENGTH));
	m_ui->lineEdit_user_name->setText(info.user_name);
	m_ui->spinBox_user_id->setMaximum(Config::MAX_USER_ID);
	m_ui->spinBox_user_id->setValue(info.user_id);
	UpdateControllerColorButton(m_ui->button_controller_color, info.controller.color);
	m_ui->slider_controller_vibration->setValue(info.controller.vibration_intensity);
	m_ui->slider_controller_volume->setValue(info.controller.speaker_volume);
	auto* keyboard_player = m_ui->comboBox_keyboard_player;
	keyboard_player->clear();
	keyboard_player->addItem(tr("Shared with player 1 (default)"), 0);
	for (int player = 1; player <= Config::MAX_PLAYERS; player++) {
		keyboard_player->addItem(tr("Player %1").arg(player), player);
	}
	keyboard_player->setCurrentIndex(
	    qMax(0, keyboard_player->findData(info.controller.keyboard_player)));
	auto* microphone = m_ui->comboBox_audio_input_device;
	microphone->clear();
	microphone->addItem(tr("None"), QString {});
	microphone->setToolTip(tr("Microphone used by games. None supplies silence."));
	if (SDL_InitSubSystem(SDL_INIT_AUDIO)) {
		int                device_count = 0;
		SDL_AudioDeviceID* devices      = SDL_GetAudioRecordingDevices(&device_count);
		for (int i = 0; i < device_count; i++) {
			if (const auto* device = SDL_GetAudioDeviceName(devices[i]); device != nullptr) {
				const auto name = QString::fromUtf8(device);
				if (microphone->findData(name) < 0) {
					microphone->addItem(name, name);
				}
			}
		}
		SDL_free(devices);
		SDL_QuitSubSystem(SDL_INIT_AUDIO);
	} else {
		microphone->setToolTip(tr("Microphones could not be listed: %1")
		                           .arg(QString::fromUtf8(SDL_GetError())));
	}
	if (microphone->findData(info.audio_input_device) < 0) {
		microphone->addItem(tr("%1 (unavailable)").arg(info.audio_input_device),
		                    info.audio_input_device);
	}
	microphone->setCurrentIndex(microphone->findData(info.audio_input_device));
	m_ui->checkBox_audio_3d->setChecked(info.audio_3d_enabled);
	m_ui->comboBox_audio_output->setCurrentIndex(static_cast<int>(info.audio_output));
	m_ui->comboBox_screen_resolution->setCurrentText(info.screen_resolution);
	ListInit(m_ui->comboBox_present_mode, info.present_mode);
	m_ui->comboBox_gpu->clear();
	m_ui->comboBox_gpu->addItem(tr("Auto"));
	// Keep Auto when Qt is built without Vulkan support.
#if QT_CONFIG(vulkan)
#if defined(__APPLE__)
	if (!qEnvironmentVariableIsSet("QT_VULKAN_LIB")) {
		const auto base    = QCoreApplication::applicationDirPath();
		auto       library = base + "/libMoltenVK.dylib";
		if (!QFileInfo::exists(library)) {
			library = base + "/../Frameworks/libMoltenVK.dylib";
		}
		if (QFileInfo::exists(library)) {
			qputenv("QT_VULKAN_LIB", library.toUtf8());
		}
	}
#endif
	QVulkanInstance instance;
	instance.setApiVersion(QVersionNumber(1, 3, 0));
#if !defined(__APPLE__) && QT_VERSION >= QT_VERSION_CHECK(6, 6, 0)
	instance.setFlags(QVulkanInstance::NoPortabilityDrivers);
#endif
	if (instance.create()) {
		QVulkanWindow window;
		window.setVulkanInstance(&instance);
		for (const auto& device: window.availablePhysicalDevices()) {
			m_ui->comboBox_gpu->addItem(QString::fromUtf8(device.deviceName));
		}
	}
#endif
	m_ui->comboBox_gpu->setCurrentIndex(
	    info.gpu_index >= 0 && info.gpu_index < m_ui->comboBox_gpu->count() - 1 ? info.gpu_index + 1
	                                                                            : 0);
	m_ui->checkBox_fullscreen->setChecked(info.fullscreen_enabled);
	m_ui->checkBox_hdr->setChecked(info.hdr_enabled);
	m_ui->checkBox_hide_cursor->setChecked(info.hide_cursor_enabled);
	m_ui->checkBox_stretch->setChecked(info.stretch_enabled);
	m_ui->checkBox_readback->setChecked(info.readback_linear_images);
	m_ui->checkBox_readback_tiled->setChecked(info.readback_tiled_images);
	m_ui->checkBox_readback_storage->setChecked(info.readback_storage_images);
	m_ui->checkBox_sync_raw_image_buffers->setChecked(info.sync_raw_image_buffers);
	m_ui->spinBox_flush_draws->setValue(info.flush_draws);
	m_ui->checkBox_tessellation->setChecked(info.tessellation_enabled);
	m_ui->checkBox_occlusion_queries->setChecked(info.occlusion_queries_enabled);
	m_ui->checkBox_relaxed_shader_float->setChecked(info.relaxed_shader_float);
	m_ui->checkBox_native_rt->setChecked(info.native_rt);
	m_ui->checkBox_shader_cache->setChecked(info.shader_cache_enabled);
	m_ui->checkBox_skip_notice_screen->setChecked(info.skip_notice_screen);
	m_ui->checkBox_network_connected->setChecked(info.network_connected);
	m_ui->checkBox_psn_emulation->setChecked(info.psn_emulation_enabled);
	m_ui->checkBox_trophy_notifications->setChecked(info.trophy_enabled);
	m_ui->spinBox_trophy_duration->setValue(info.trophy_duration_seconds);
	m_ui->checkBox_perf_overlay->setChecked(info.perf_overlay_enabled);
	m_ui->spinBox_vblank_frequency->setValue(info.vblank_frequency);
	m_ui->comboBox_console_language->clear();
	m_ui->comboBox_console_language->addItems(CONSOLE_LANGUAGE_NAMES);
	m_ui->comboBox_console_language->setCurrentIndex(
	    info.console_language >= 0 && info.console_language < CONSOLE_LANGUAGE_NAMES.size()
	        ? info.console_language
	        : Configuration::DEFAULT_CONSOLE_LANGUAGE);
	m_ui->checkBox_shader_validation->setChecked(info.shader_validation_enabled);
	m_ui->checkBox_vulkan_validation->setChecked(info.vulkan_validation_enabled);
	m_ui->checkBox_renderdoc_capture->setChecked(info.renderdoc_enabled);
	m_ui->checkBox_pro->setChecked(info.pro_enabled);
	ListInit(m_ui->comboBox_pssr_upscaler, info.pssr_upscaler);
	m_ui->lineEdit_dlss_folder->setText(info.dlss_folder);
	m_ui->lineEdit_fsr_folder->setText(info.fsr_folder);
	m_ui->checkBox_amd_cpu->setChecked(info.amd_cpu_enabled);
	m_ui->checkBox_guest_tsc->setChecked(info.guest_tsc_enabled);
#if !defined(_WIN32)
	// Unsupported upscalers are hidden; their saved choice falls back to Linear.
	auto* upscaler = m_ui->comboBox_pssr_upscaler;
	upscaler->removeItem(upscaler->findText(EnumToText(Configuration::PssrUpscaler::FSR)));
#if defined(__APPLE__)
	upscaler->removeItem(upscaler->findText(EnumToText(Configuration::PssrUpscaler::DLSS)));
#endif
	upscaler->setCurrentIndex(qMax(0, upscaler->findText(EnumToText(info.pssr_upscaler))));
#endif
#if defined(__APPLE__)
	m_ui->checkBox_amd_cpu->setVisible(false);
#endif
#if defined(_WIN32)
	m_ui->checkBox_red_zone_protection->setChecked(info.red_zone_protection_enabled);
#else
	m_ui->checkBox_red_zone_protection->setVisible(false);
#endif
	ListInit(m_ui->comboBox_shader_log_direction, info.shader_log_direction);
	m_ui->lineEdit_shader_log_folder->setText(info.shader_log_folder);
	m_ui->lineEdit_shader_log_folder->setEnabled(info.shader_log_direction ==
	                                             Configuration::LogDirection::File);
	m_ui->checkBox_cmd_dump->setChecked(info.command_buffer_dump_enabled);
	m_ui->lineEdit_cmd_dump_folder->setText(info.command_buffer_dump_folder);
	m_ui->lineEdit_cmd_dump_folder->setEnabled(info.command_buffer_dump_enabled);
	ListInit(m_ui->comboBox_printf_direction, info.printf_direction);
	m_ui->lineEdit_printf_file->setText(info.printf_output_file);
	m_ui->lineEdit_printf_file->setEnabled(info.printf_direction ==
	                                       Configuration::LogDirection::File);
	m_ui->checkBox_profiler->setChecked(info.profiler_enabled);
	LoadVrInfo(info);
}

void ConfigurationEditDialog::InitGameDirectories() {
	m_game_dirs_group = new QGroupBox(tr("Game folders"), this);

	auto* group_layout = new QVBoxLayout(m_game_dirs_group);
	group_layout->setContentsMargins(8, 8, 8, 8);
	group_layout->setSpacing(6);

	m_game_dirs_list = new QListWidget(m_game_dirs_group);
	m_game_dirs_list->setMinimumHeight(120);
	m_game_dirs_list->setSelectionMode(QAbstractItemView::ExtendedSelection);
	group_layout->addWidget(m_game_dirs_list);

	auto* button_layout = new QHBoxLayout;
	button_layout->setContentsMargins(0, 0, 0, 0);
	button_layout->setSpacing(4);

	auto* add_button = new QToolButton(m_game_dirs_group);
	add_button->setIcon(style()->standardIcon(QStyle::SP_DirOpenIcon));
	add_button->setToolTip(tr("Add game folder"));
	add_button->setAutoRaise(true);
	button_layout->addWidget(add_button);

	m_remove_game_dir_button = new QToolButton(m_game_dirs_group);
	m_remove_game_dir_button->setIcon(style()->standardIcon(QStyle::SP_DialogDiscardButton));
	m_remove_game_dir_button->setToolTip(tr("Remove selected game folders"));
	m_remove_game_dir_button->setAutoRaise(true);
	button_layout->addWidget(m_remove_game_dir_button);

	button_layout->addStretch(1);
	group_layout->addLayout(button_layout);

	group_layout->addWidget(new QLabel(tr("Add-ons folder"), m_game_dirs_group));
	auto* addons_layout = new QHBoxLayout;
	addons_layout->setContentsMargins(0, 0, 0, 0);
	addons_layout->setSpacing(4);
	m_addons_dir_edit = new QLineEdit(m_game_dirs_group);
	m_addons_dir_edit->setPlaceholderText(tr("Folder containing extracted add-on (DLC) packages"));
	addons_layout->addWidget(m_addons_dir_edit, 1);
	auto* addons_button = new QToolButton(m_game_dirs_group);
	addons_button->setIcon(style()->standardIcon(QStyle::SP_DirOpenIcon));
	addons_button->setToolTip(tr("Select add-ons folder"));
	addons_button->setAutoRaise(true);
	addons_layout->addWidget(addons_button);
	group_layout->addLayout(addons_layout);
	connect(addons_button, &QToolButton::clicked, this, [this]() {
		const auto dir = QFileDialog::getExistingDirectory(
		    this, tr("Select add-ons folder"),
		    m_addons_dir_edit->text().isEmpty() ? QDir::homePath() : m_addons_dir_edit->text());
		if (!dir.isEmpty()) {
			m_addons_dir_edit->setText(QDir::toNativeSeparators(dir));
		}
	});

	m_ui->gridLayout->addWidget(m_game_dirs_group, 1, 0, 1, 1);
	m_game_dirs_group->setVisible(false);

	connect(add_button, &QToolButton::clicked, this, &ConfigurationEditDialog::add_game_directory);
	connect(m_remove_game_dir_button, &QToolButton::clicked, this,
	        &ConfigurationEditDialog::remove_selected_game_directories);
	connect(m_game_dirs_list, &QListWidget::itemSelectionChanged, this,
	        &ConfigurationEditDialog::update_game_directory_buttons);

	update_game_directory_buttons();
}

void ConfigurationEditDialog::SetGlobalSettings(const QStringList& dirs, const QString& addons_dir) {
	m_global_settings = true;
	m_addons_dir_edit->setText(QDir::toNativeSeparators(addons_dir));
	auto* menu = new QMenu(m_ui->settings_button);
	menu->addAction(tr("Import..."), this, &ConfigurationEditDialog::ImportGameSettings);
	menu->addAction(tr("Export..."), this, &ConfigurationEditDialog::ExportGameSettings);
	m_ui->settings_button->setMenu(menu);
	m_ui->settings_button->setVisible(true);
	m_game_dirs_list->clear();
	m_game_dirs_group->setMinimumWidth(GLOBAL_SETTINGS_GAME_DIRS_MIN_WIDTH);

	for (const auto& dir: dirs) {
		AddGameDirectoryItem(dir);
	}

	m_game_dirs_group->setVisible(true);
	m_ui->controller_group->setVisible(true);
	update_game_directory_buttons();
	if (!m_geometry_restored) {
		GrowToFitContents();
	}
}

void ConfigurationEditDialog::MakeTabsScrollable() {
	auto* tabs = m_ui->settings_tabs;
	for (int i = 0; i < tabs->count(); i++) {
		auto* page   = tabs->widget(i);
		auto  title  = tabs->tabText(i);
		auto* scroll = new QScrollArea;
		scroll->setWidgetResizable(true);
		scroll->setFrameShape(QFrame::NoFrame);
		tabs->removeTab(i);
		scroll->setWidget(page);
		tabs->insertTab(i, scroll, title);
	}
	tabs->setCurrentIndex(0);
}

void ConfigurationEditDialog::GrowToFitContents() {
	layout()->activate();
	auto* tabs = m_ui->settings_tabs;
	QSize content;
	for (int i = 0; i < tabs->count(); i++) {
		content = content.expandedTo(
		    static_cast<QScrollArea*>(tabs->widget(i))->widget()->minimumSizeHint());
	}
	const QSize chrome = size() - tabs->currentWidget()->size();
	resize(size().expandedTo(content + chrome).boundedTo(screen()->availableGeometry().size()));
}

void ConfigurationEditDialog::ShowTab(QWidget* page) {
	auto* tabs = m_ui->settings_tabs;
	for (int i = 0; i < tabs->count(); i++) {
		if (tabs->widget(i)->isAncestorOf(page)) {
			tabs->setCurrentIndex(i);
			return;
		}
	}
}

QString ConfigurationEditDialog::GetAddonsDirectory() const {
	return m_global_settings ? m_addons_dir_edit->text().trimmed() : QString();
}

QStringList ConfigurationEditDialog::GetGameDirectories() const {
	QStringList dirs;
	if (!m_global_settings) {
		return dirs;
	}

	for (int index = 0; index < m_game_dirs_list->count(); index++) {
		auto* item = m_game_dirs_list->item(index);
		dirs.append(item->text());
	}

	return dirs;
}

void ConfigurationEditDialog::AddGameDirectoryItem(const QString& dir) {
	const auto normalized = NormalizeGameDirectory(dir);
	const auto key        = GameDirectoryKey(normalized);
	if (normalized.isEmpty() || key.isEmpty()) {
		return;
	}

	for (int index = 0; index < m_game_dirs_list->count(); index++) {
		auto* item = m_game_dirs_list->item(index);
		if (GameDirectoryKey(item->text()) == key) {
			return;
		}
	}

	auto* item = new QListWidgetItem(normalized, m_game_dirs_list);
	item->setToolTip(normalized);
}

void ConfigurationEditDialog::moveEvent(QMoveEvent* event) {
	QDialog::moveEvent(event);
	g_last_geometry = saveGeometry();
}

void ConfigurationEditDialog::resizeEvent(QResizeEvent* event) {
	QDialog::resizeEvent(event);
	g_last_geometry = saveGeometry();
}

static void UpdateInfo(Configuration& info, Ui::ConfigurationEditDialog& ui, bool global_settings) {
	info.user_name = ui.lineEdit_user_name->text().trimmed();
	info.user_id   = ui.spinBox_user_id->value();
	info.audio_input_device = ui.comboBox_audio_input_device->currentData().toString();
	info.audio_3d_enabled = ui.checkBox_audio_3d->isChecked();
	info.audio_output =
	    static_cast<Configuration::AudioOutput>(ui.comboBox_audio_output->currentIndex());
	if (global_settings) {
		info.controller.color = ui.button_controller_color->property("controllerColor").toString();
		info.controller.vibration_intensity = ui.slider_controller_vibration->value();
		info.controller.speaker_volume      = ui.slider_controller_volume->value();
		info.controller.keyboard_player     = ui.comboBox_keyboard_player->currentData().toInt();
	}
	info.screen_resolution =
	    Configuration::NormalizeResolution(ui.comboBox_screen_resolution->currentText());
	info.present_mode =
	    TextToEnum<Configuration::PresentMode>(ui.comboBox_present_mode->currentText());
	info.gpu_index                 = ui.comboBox_gpu->currentIndex() - 1;
	info.fullscreen_enabled        = ui.checkBox_fullscreen->isChecked();
	info.hdr_enabled               = ui.checkBox_hdr->isChecked();
	info.hide_cursor_enabled       = ui.checkBox_hide_cursor->isChecked();
	info.stretch_enabled           = ui.checkBox_stretch->isChecked();
	info.readback_linear_images    = ui.checkBox_readback->isChecked();
	info.readback_tiled_images     = ui.checkBox_readback_tiled->isChecked();
	info.readback_storage_images   = ui.checkBox_readback_storage->isChecked();
	info.sync_raw_image_buffers    = ui.checkBox_sync_raw_image_buffers->isChecked();
	info.flush_draws               = ui.spinBox_flush_draws->value();
	info.tessellation_enabled      = ui.checkBox_tessellation->isChecked();
	info.occlusion_queries_enabled = ui.checkBox_occlusion_queries->isChecked();
	info.relaxed_shader_float      = ui.checkBox_relaxed_shader_float->isChecked();
	info.native_rt                 = ui.checkBox_native_rt->isChecked();
	info.shader_cache_enabled      = ui.checkBox_shader_cache->isChecked();
	info.skip_notice_screen        = ui.checkBox_skip_notice_screen->isChecked();
	info.network_connected         = ui.checkBox_network_connected->isChecked();
	info.psn_emulation_enabled     = ui.checkBox_psn_emulation->isChecked();
	info.trophy_enabled            = ui.checkBox_trophy_notifications->isChecked();
	info.trophy_duration_seconds   = ui.spinBox_trophy_duration->value();
	info.perf_overlay_enabled      = ui.checkBox_perf_overlay->isChecked();
	info.vblank_frequency          = ui.spinBox_vblank_frequency->value();
	info.console_language          = ui.comboBox_console_language->currentIndex();
	info.vulkan_validation_enabled = ui.checkBox_vulkan_validation->isChecked();
	info.shader_validation_enabled = ui.checkBox_shader_validation->isChecked();
	info.renderdoc_enabled         = ui.checkBox_renderdoc_capture->isChecked();
	info.pro_enabled               = ui.checkBox_pro->isChecked();
	info.pssr_upscaler =
	    TextToEnum<Configuration::PssrUpscaler>(ui.comboBox_pssr_upscaler->currentText());
	info.dlss_folder               = ui.lineEdit_dlss_folder->text();
	info.fsr_folder                = ui.lineEdit_fsr_folder->text();
	info.amd_cpu_enabled           = ui.checkBox_amd_cpu->isChecked();
	info.guest_tsc_enabled         = ui.checkBox_guest_tsc->isChecked();
#if defined(_WIN32)
	info.red_zone_protection_enabled = ui.checkBox_red_zone_protection->isChecked();
#endif
	info.shader_log_direction = TextToEnum<Configuration::LogDirection>(
	    ui.comboBox_shader_log_direction->currentText());
	info.shader_log_folder           = ui.lineEdit_shader_log_folder->text();
	info.command_buffer_dump_enabled = ui.checkBox_cmd_dump->isChecked();
	info.command_buffer_dump_folder  = ui.lineEdit_cmd_dump_folder->text();
	info.printf_direction =
	    TextToEnum<Configuration::LogDirection>(ui.comboBox_printf_direction->currentText());
	info.printf_output_file = ui.lineEdit_printf_file->text();
	info.profiler_enabled = ui.checkBox_profiler->isChecked();
}

void ConfigurationEditDialog::save() {
	for (auto* field:
	     {m_ui->lineEdit_dlss_folder, m_ui->lineEdit_fsr_folder, m_ui->lineEdit_shader_log_folder,
	      m_ui->lineEdit_printf_file, m_ui->lineEdit_cmd_dump_folder}) {
		if (field->isEnabled() && !field->isHidden() && field->text().isEmpty()) {
			ShowTab(field);
			field->setFocus();
			break;
		}
	}
	if (MandatoryLineEdit::FindEmpty(this)) {
		QMessageBox::critical(this, tr("Save failed"), tr("Please fill all mandatory fields"));
		return;
	}

	const auto user_name = m_ui->lineEdit_user_name->text().trimmed();
	if (user_name.isEmpty() || user_name.toUtf8().size() > Config::MAX_USER_NAME_LENGTH) {
		QMessageBox::critical(this, tr("Save failed"),
		                      tr("User name must contain 1-16 UTF-8 bytes"));
		return;
	}
	m_ui->lineEdit_user_name->setText(user_name);
	if (!Config::IsConfiguredUserIdValid(m_ui->spinBox_user_id->value())) {
		QMessageBox::critical(this, tr("Save failed"),
		                      tr("User ID cannot be 254 (everyone) or 255 (system)"));
		return;
	}
	if (Configuration::NormalizeResolution(m_ui->comboBox_screen_resolution->currentText())
	        .isEmpty()) {
		ShowTab(m_ui->settings_tab);
		m_ui->comboBox_screen_resolution->setFocus();
		QMessageBox::critical(this, tr("Save failed"),
		                      tr("Screen resolution must be WIDTHxHEIGHT, each between %1 and %2")
		                          .arg(Configuration::MIN_SCREEN_SIZE)
		                          .arg(Configuration::MAX_SCREEN_SIZE));
		return;
	}

	UpdateInfo(m_info, *m_ui, m_global_settings);
	UpdateVrInfo(m_info);

	emit accept();
}

void ConfigurationEditDialog::clear() {
	Configuration default_info;
	Init(default_info);
	// A reset marks every VR field as edited so the defaults are written back.
	m_vr_touched = VR_ALL;

	if (m_global_settings) {
		emit PreviewControllerColor({});
		m_game_dirs_list->clear();
		update_game_directory_buttons();
	}
}

void ConfigurationEditDialog::add_game_directory() {
	QString start_dir = QDir::homePath();
	if (m_game_dirs_list->count() > 0) {
		start_dir = m_game_dirs_list->item(m_game_dirs_list->count() - 1)->text();
	}

#if defined(__APPLE__)
	// Use the native macOS picker to browse mounted volumes.
	const auto dir = QFileDialog::getExistingDirectory(this, tr("Select game folder"), start_dir);
	if (dir.isEmpty()) {
		return;
	}
	AddGameDirectoryItem(dir);
#else
	QFileDialog dialog(this, tr("Select game folders"), start_dir);
	dialog.setFileMode(QFileDialog::Directory);
	dialog.setOption(QFileDialog::ShowDirsOnly, true);
	dialog.setOption(QFileDialog::DontUseNativeDialog, true);
	dialog.setLabelText(QFileDialog::Accept, tr("Add"));

	auto* list_view = dialog.findChild<QListView*>(QStringLiteral("listView"));
	if (list_view != nullptr) {
		list_view->setSelectionMode(QAbstractItemView::ExtendedSelection);
	}
	auto* tree_view = dialog.findChild<QTreeView*>(QStringLiteral("treeView"));
	if (tree_view != nullptr) {
		tree_view->setSelectionMode(QAbstractItemView::ExtendedSelection);
	}

	if (dialog.exec() != QDialog::Accepted) {
		return;
	}

	for (const auto& dir: dialog.selectedFiles()) {
		AddGameDirectoryItem(dir);
	}
#endif

	update_game_directory_buttons();
}

void ConfigurationEditDialog::remove_selected_game_directories() {
	qDeleteAll(m_game_dirs_list->selectedItems());
	update_game_directory_buttons();
}

void ConfigurationEditDialog::update_game_directory_buttons() {
	m_remove_game_dir_button->setEnabled(!m_game_dirs_list->selectedItems().isEmpty());
}

void ConfigurationEditDialog::InitVrTabs() {
	auto* tabs = m_ui->settings_tabs;

	// ---- PSVR settings page ----
	auto* page        = new QWidget(this);
	auto* page_layout = new QVBoxLayout(page);
	page_layout->setSpacing(10);

	auto* experimental = new QLabel(tr("PSVR support is experimental."), page);
	experimental->setWordWrap(true);
	page_layout->addWidget(experimental);

	auto* view_row = new QHBoxLayout;
	view_row->addWidget(new QLabel(tr("Screen view"), page));
	m_vr_view = new QComboBox(page);
	m_vr_view->addItem(tr("Left eye"),
	                   static_cast<int>(Configuration::VrScreenView::LeftEye));
	m_vr_view->addItem(tr("Right eye"),
	                   static_cast<int>(Configuration::VrScreenView::RightEye));
	m_vr_view->addItem(tr("Side-by-side"),
	                   static_cast<int>(Configuration::VrScreenView::SideBySide));
	m_vr_view->addItem(tr("Off"), static_cast<int>(Configuration::VrScreenView::Off));
	m_vr_view->setToolTip(
	    tr("Which eye image the window mirrors while the headset port is active. "
	       "Off keeps showing the normal game output."));
	view_row->addWidget(m_vr_view);
	view_row->addStretch(1);
	page_layout->addLayout(view_row);

	auto* scale_row = new QHBoxLayout;
	scale_row->addWidget(new QLabel(tr("Per-eye render scale"), page));
	m_vr_eye_scale = new QSpinBox(page);
	m_vr_eye_scale->setRange(25, 400);
	m_vr_eye_scale->setSuffix(QStringLiteral(" %"));
	m_vr_eye_scale->setToolTip(
	    tr("Renders each eye at this percentage of the recommended resolution. "
	       "Experimental; applies to OpenXR headsets."));
	scale_row->addWidget(m_vr_eye_scale);
	scale_row->addStretch(1);
	page_layout->addLayout(scale_row);

	auto* focal_row = new QHBoxLayout;
	focal_row->addWidget(new QLabel(tr("Focal distance"), page));
	m_vr_focal_mode = new QComboBox(page);
	m_vr_focal_mode->addItem(tr("Auto"), 0.0);
	m_vr_focal_mode->addItem(tr("Custom"), 1.0);
	focal_row->addWidget(m_vr_focal_mode);
	m_vr_focal = new QDoubleSpinBox(page);
	m_vr_focal->setRange(0.1, 20.0);
	m_vr_focal->setSingleStep(0.1);
	m_vr_focal->setDecimals(2);
	m_vr_focal->setSuffix(QStringLiteral(" m"));
	m_vr_focal->setValue(2.0);
	m_vr_focal->setEnabled(false);
	m_vr_focal->setToolTip(
	    tr("Virtual image distance reported to the game. Experimental."));
	focal_row->addWidget(m_vr_focal);
	focal_row->addStretch(1);
	page_layout->addLayout(focal_row);
	connect(m_vr_focal_mode, &QComboBox::currentIndexChanged, this,
	        [this](int index) { m_vr_focal->setEnabled(index == 1); });

	m_vr_eye_tracking = new QCheckBox(tr("Eye tracking"), page);
	m_vr_eye_tracking->setToolTip(
	    tr("Report gaze from eye tracking. When off, games fall back to the "
	       "screen centre. Experimental."));
	page_layout->addWidget(m_vr_eye_tracking);

	m_vr_force = new QCheckBox(tr("Use VR in unsupported games"), page);
	m_vr_force->setToolTip(
	    tr("Allow the VR stack in games that do not declare VR support. "
	       "Experimental."));
	page_layout->addWidget(m_vr_force);

	m_vr_enable_controller = new QCheckBox(tr("Abilitare emulazione controller mentre si usa il PSVR2"), page);
	m_vr_enable_controller->setToolTip(
	    tr("When disabled (default), games only see the PSVR2 Sense controllers. "
	       "When enabled, games see a connected DualSense instead of the PSVR2 Sense controllers."));
	page_layout->addWidget(m_vr_enable_controller);

	// Fallback headset values, used when the runtime cannot report the real
	// ones (for example the virtual headset or a runtime without eye metrics).
	auto* stubs_group = new QGroupBox(tr("Headset fallback values"), page);
	stubs_group->setToolTip(
	    tr("Reported to games when the runtime cannot measure the real values. "
	       "Experimental."));
	auto* grid = new QGridLayout(stubs_group);
	grid->setHorizontalSpacing(8);

	const auto add_spin = [&](int row, const QString& label, QDoubleSpinBox*& slot,
	                          double minimum, double maximum, const QString& suffix,
	                          const QString& tip) {
		grid->addWidget(new QLabel(label, stubs_group), row, 0);
		slot = new QDoubleSpinBox(stubs_group);
		slot->setRange(minimum, maximum);
		slot->setSingleStep(0.1);
		slot->setDecimals(3);
		slot->setSuffix(suffix);
		slot->setToolTip(tip);
		grid->addWidget(slot, row, 1);
	};
	add_spin(0, tr("IPD (lens separation)"), m_vr_ipd, 40.0, 100.0, QStringLiteral(" mm"),
	         tr("Interpupillary distance reported to the game when the headset "
	            "cannot measure it."));
	add_spin(1, tr("FOV tangent, out"), m_vr_fov_out, 0.05, 5.0, QString(),
	         tr("Outermost (temporal) field-of-view tangent per eye."));
	add_spin(2, tr("FOV tangent, in"), m_vr_fov_in, 0.05, 5.0, QString(),
	         tr("Innermost (nasal) field-of-view tangent per eye."));
	add_spin(3, tr("FOV tangent, top"), m_vr_fov_top, 0.05, 5.0, QString(),
	         tr("Upper field-of-view tangent."));
	add_spin(4, tr("FOV tangent, bottom"), m_vr_fov_bottom, 0.05, 5.0, QString(),
	         tr("Lower field-of-view tangent."));
	add_spin(5, tr("Play area width"), m_vr_play_w, 0.25, 20.0, QStringLiteral(" m"),
	         tr("Fallback play area used when the runtime has no stage bounds."));
	add_spin(6, tr("Play area depth"), m_vr_play_d, 0.25, 20.0, QStringLiteral(" m"),
	         tr("Fallback play area depth."));
	add_spin(7, tr("Play area height"), m_vr_play_h, 0.25, 20.0, QStringLiteral(" m"),
	         tr("Fallback play area height, centred on the tracking origin."));
	grid->setColumnStretch(1, 1);
	page_layout->addWidget(stubs_group);

	page_layout->addStretch(1);
	tabs->addTab(page, tr("PSVR"));

	// Mark each VR field dirty on user edits only; LoadVrInfo resets the mask
	// after filling the controls.
	const auto touch = [this](uint32_t bit) {
		return [this, bit] { m_vr_touched |= bit; };
	};
	connect(m_vr_view, &QComboBox::currentIndexChanged, this, touch(VR_VIEW));
	connect(m_vr_eye_scale, qOverload<int>(&QSpinBox::valueChanged), this,
	        touch(VR_EYE_SCALE));
	connect(m_vr_focal_mode, &QComboBox::currentIndexChanged, this, touch(VR_FOCAL));
	connect(m_vr_focal, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_FOCAL));
	connect(m_vr_eye_tracking, &QCheckBox::toggled, this, touch(VR_EYE_TRACKING));
	connect(m_vr_force, &QCheckBox::toggled, this, touch(VR_FORCE));
	connect(m_vr_enable_controller, &QCheckBox::toggled, this, touch(VR_ENABLE_CONTROLLER));
	connect(m_vr_ipd, qOverload<double>(&QDoubleSpinBox::valueChanged), this, touch(VR_IPD));
	connect(m_vr_fov_out, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_FOV_OUT));
	connect(m_vr_fov_in, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_FOV_IN));
	connect(m_vr_fov_top, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_FOV_TOP));
	connect(m_vr_fov_bottom, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_FOV_BOTTOM));
	connect(m_vr_play_w, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_PLAY_W));
	connect(m_vr_play_d, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_PLAY_D));
	connect(m_vr_play_h, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
	        touch(VR_PLAY_H));
}



void ConfigurationEditDialog::LoadVrInfo(const Configuration& info) {
	const int view_index =
	    qMax(0, m_vr_view->findData(static_cast<int>(info.vr_screen_view)));
	m_vr_view->setCurrentIndex(view_index);
	m_vr_eye_scale->setValue(info.vr_eye_scale);
	const bool focal_auto = info.vr_focal_distance <= 0.0;
	m_vr_focal_mode->setCurrentIndex(focal_auto ? 0 : 1);
	m_vr_focal->setValue(focal_auto ? 2.0 : info.vr_focal_distance);
	m_vr_focal->setEnabled(!focal_auto);
	m_vr_eye_tracking->setChecked(info.vr_eye_tracking);
	m_vr_force->setChecked(info.vr_force);
	m_vr_enable_controller->setChecked(info.vr_enable_controller);
	m_vr_ipd->setValue(info.vr_ipd);
	m_vr_fov_out->setValue(info.vr_fov_tan_out);
	m_vr_fov_in->setValue(info.vr_fov_tan_in);
	m_vr_fov_top->setValue(info.vr_fov_tan_top);
	m_vr_fov_bottom->setValue(info.vr_fov_tan_bottom);
	m_vr_play_w->setValue(info.vr_play_area_width);
	m_vr_play_d->setValue(info.vr_play_area_depth);
	m_vr_play_h->setValue(info.vr_play_area_height);
	// Programmatic fills above fire the change signals; only edits made after
	// this point count.
	m_vr_touched = 0;
}


void ConfigurationEditDialog::UpdateVrInfo(Configuration& info) {
	if (m_vr_touched & VR_VIEW) {
		info.vr_screen_view = static_cast<Configuration::VrScreenView>(
		    m_vr_view->currentData().toInt());
	}
	if (m_vr_touched & VR_EYE_SCALE) {
		info.vr_eye_scale = m_vr_eye_scale->value();
	}
	if (m_vr_touched & VR_FOCAL) {
		// Explicit Auto selection still saves 0.0.
		info.vr_focal_distance =
		    m_vr_focal_mode->currentIndex() == 0 ? 0.0 : m_vr_focal->value();
	}
	if (m_vr_touched & VR_EYE_TRACKING) {
		info.vr_eye_tracking = m_vr_eye_tracking->isChecked();
	}
	if (m_vr_touched & VR_FORCE) {
		info.vr_force = m_vr_force->isChecked();
	}
	if (m_vr_touched & VR_ENABLE_CONTROLLER) {
		info.vr_enable_controller = m_vr_enable_controller->isChecked();
	}
	if (m_vr_touched & VR_IPD) {
		info.vr_ipd = m_vr_ipd->value();
	}
	if (m_vr_touched & VR_FOV_OUT) {
		info.vr_fov_tan_out = m_vr_fov_out->value();
	}
	if (m_vr_touched & VR_FOV_IN) {
		info.vr_fov_tan_in = m_vr_fov_in->value();
	}
	if (m_vr_touched & VR_FOV_TOP) {
		info.vr_fov_tan_top = m_vr_fov_top->value();
	}
	if (m_vr_touched & VR_FOV_BOTTOM) {
		info.vr_fov_tan_bottom = m_vr_fov_bottom->value();
	}
	if (m_vr_touched & VR_PLAY_W) {
		info.vr_play_area_width = m_vr_play_w->value();
	}
	if (m_vr_touched & VR_PLAY_D) {
		info.vr_play_area_depth = m_vr_play_d->value();
	}
	if (m_vr_touched & VR_PLAY_H) {
		info.vr_play_area_height = m_vr_play_h->value();
	}
}
