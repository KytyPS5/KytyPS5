#include "vrInputMappingDialog.h"

#include "inputCaptureDialog.h"

#include <SDL3/SDL.h>

#include <QAbstractItemView>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QPoint>
#include <QPushButton>
#include <QScrollArea>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <QtAlgorithms>

#include <vector>

#ifdef Q_OS_WIN
#include <windows.h>
#endif

namespace {

constexpr char VR_MOUSE_SENSITIVITY[] = "VrMouseSensitivity=";
constexpr char VR_USE_DEFAULTS[]      = "VrUseDefaults=";
constexpr char VR_TWO_MICE[]          = "VrTwoMice=";
constexpr char VR_LEFT_MOUSE[]        = "VrLeftMouse=";
constexpr char VR_RIGHT_MOUSE[]       = "VrRightMouse=";
constexpr char VR_EYE_BLINK[]         = "VrEye:Blink";
constexpr char VR_STICK_TOGGLE[]      = "VrMode:StickToggle";

constexpr double DEFAULT_MOUSE_SENSITIVITY = 1.0;

struct VrControl {
	const char* id;
	const char* label;
	const char* dualsense_source; // PS5 control feeding this in DualSense mode.
	const char* keyboard_default; // Custom-mode fallback binding.
};

// PSVR2 controls. The PSVR2 has no touchpad and its PS/Create buttons are
// stubs, so they are not listed. The sticks are a single analog field each,
// bindable to a pad stick of any player ("Pad:<n>:<Left|Right>Stick").
constexpr VrControl VR_CONTROLS[] = {
    // Head
    {"VrHead:FunctionButton", "Tasto PS (stub)", nullptr, "F13"},
    {"VrHead:ToggleWorn", "Toggle headset worn", "Up", nullptr},
    // Left hand
    {"VrLeft:Trigger", "Trigger L2", "L2", "Z"},
    {"VrLeft:Grip", "Grip L1", "L1", "X"},
    {"VrLeft:Primary", "Quadrato", "Cross", "I"},
    {"VrLeft:Secondary", "Triangolo", "Square", "K"},
    {"VrLeft:Stick", "Left Stick", nullptr, nullptr},
    {"VrLeft:StickClick", "L3 (stick click)", "L3", "Left Shift"},
    // Right hand
    {"VrRight:Trigger", "Trigger R2", "R2", "C"},
    {"VrRight:Grip", "Grip R1", "R1", "V"},
    {"VrRight:Primary", "Croce", "Circle", "J"},
    {"VrRight:Secondary", "Cerchio", "Triangle", "L"},
    {"VrRight:Menu", "Tasto Options", "Options", "Return"},
    {"VrRight:Stick", "Right Stick", nullptr, nullptr},
    {"VrRight:StickClick", "R3 (stick click)", "R3", "Left Ctrl"},
    // Mode switching
    {"VrMode:Next", "Next mode", nullptr, "Right"},
    {"VrMode:Prev", "Previous mode", nullptr, "Left"},
    {"VrMode:Camera", "Headset mode (hold 2s to reset hands)", "Down", "F9"},
    {"VrMode:LeftHand", "Left hand mode", "Left", "F10"},
    {"VrMode:RightHand", "Right hand mode", "Right", "F12"},
    {"VrMode:Lifted", "Lifted mode", nullptr, "F14"},
    {"VrMode:Recenter", "Recenter", nullptr, "Up"},
    {"VrMode:StickToggle", "Toggle sticks (camera/hands vs PSVR2)", "Create / Share", nullptr},
    // Eye blink: no DualSense equivalent, always user-assignable.
    {"VrEye:Blink", "Eye blink", nullptr, nullptr},
};

const VrControl* FindControl(const QString& id) {
	for (const auto& control: VR_CONTROLS) {
		if (id == QLatin1String(control.id)) {
			return &control;
		}
	}
	return nullptr;
}

QHash<QString, QString> ParseBindings(const QStringList& mapping,
                                      QSet<QString>* cleared = nullptr) {
	QHash<QString, QString> result;
	for (const auto& entry: mapping) {
		if (!entry.startsWith(QLatin1String("Vr")) ||
		    entry.startsWith(QLatin1String(VR_USE_DEFAULTS)) ||
		    entry.startsWith(QLatin1String(VR_TWO_MICE)) ||
		    entry.startsWith(QLatin1String(VR_LEFT_MOUSE)) ||
		    entry.startsWith(QLatin1String(VR_RIGHT_MOUSE)) ||
		    entry.startsWith(QLatin1String(VR_MOUSE_SENSITIVITY))) {
			continue;
		}
		const auto separator = entry.indexOf(QLatin1Char('='));
		if (separator > 0 && separator + 1 < entry.size()) {
			const auto id    = entry.left(separator);
			const auto value = entry.mid(separator + 1);
			if (cleared != nullptr && value == QLatin1String("None")) {
				cleared->insert(id);
				result.remove(id);
			} else {
				result.insert(id, value);
			}
		}
	}
	bool use_defaults = true;
	for (const auto& entry: mapping) {
		if (entry.startsWith(QLatin1String(VR_USE_DEFAULTS))) {
			use_defaults = entry.endsWith(QLatin1Char('1'));
		}
	}
	if (cleared != nullptr && !use_defaults) {
		for (const auto& control: VR_CONTROLS) {
			const QString id = QString::fromLatin1(control.id);
			if (!result.contains(id)) {
				cleared->insert(id);
			}
		}
	}
	return result;
}

double ParseSensitivity(const QStringList& mapping) {
	for (const auto& entry: mapping) {
		if (entry.startsWith(QLatin1String(VR_MOUSE_SENSITIVITY))) {
			bool ok = false;
			const double value =
			    entry.mid(sizeof(VR_MOUSE_SENSITIVITY) - 1).toDouble(&ok);
			if (ok && value > 0.0) {
				return value;
			}
		}
	}
	return DEFAULT_MOUSE_SENSITIVITY;
}

QString ComboMouseStableId(const QComboBox* combo) {
	return combo->currentData().toString();
}

} // namespace

#ifdef Q_OS_WIN
// The Raw Input device path identifies the physical mouse independently of
// enumeration order; empty when the device has no Raw Input entry. Must match
// PersistentMousePath in virtualHeadset.cpp.
QString PersistentMousePath(SDL_MouseID which) {
	UINT count = 0;
	if (GetRawInputDeviceList(nullptr, &count, sizeof(RAWINPUTDEVICELIST)) ==
	        static_cast<UINT>(-1) ||
	    count == 0) {
		return {};
	}
	std::vector<RAWINPUTDEVICELIST> devices(count);
	if (GetRawInputDeviceList(devices.data(), &count, sizeof(RAWINPUTDEVICELIST)) ==
	    static_cast<UINT>(-1)) {
		return {};
	}
	for (const auto& device : devices) {
		// SDL_MouseID is the truncated Raw Input handle, like SDL itself uses.
		if (device.dwType != RIM_TYPEMOUSE ||
		    static_cast<SDL_MouseID>(reinterpret_cast<uintptr_t>(device.hDevice)) != which) {
			continue;
		}
		wchar_t path[1024];
		// pcbSize counts characters for RIDI_DEVICENAME, not bytes.
		UINT    size = static_cast<UINT>(sizeof(path) / sizeof(path[0]));
		if (GetRawInputDeviceInfoW(device.hDevice, RIDI_DEVICENAME, path, &size) ==
		    static_cast<UINT>(-1)) {
			return {};
		}
		return QString::fromWCharArray(path);
	}
	return {};
}
#endif

// "<index>#<name>", kept as the fallback for platforms without a persistent
// device path and when the Raw Input lookup fails.
QString StableMouseId(int index, const char* name) {
	return QString::number(index) + QLatin1Char('#') +
	       QString::fromUtf8(name != nullptr ? name : "mouse");
}

// Stable across processes: the Raw Input device path on Windows, the
// "<index>#<name>" form elsewhere. The emulator rebuilds the same string
// before comparing.
QString MouseStableId(SDL_MouseID id, int index, const char* name) {
#ifdef Q_OS_WIN
	if (const auto path = PersistentMousePath(id); !path.isEmpty()) {
		return path;
	}
#endif
	return StableMouseId(index, name);
}

QList<VrInputMappingDialog::MouseDevice> VrInputMappingDialog::ListMice() {
	QList<MouseDevice> devices;
	const bool video_initialized = SDL_WasInit(SDL_INIT_VIDEO) != 0;
	if (!video_initialized && !SDL_InitSubSystem(SDL_INIT_VIDEO)) {
		return devices;
	}
	int          count = 0;
	SDL_MouseID* mice  = SDL_GetMice(&count);
	for (int i = 0; i < count; i++) {
		const char* name = SDL_GetMouseNameForID(mice[i]);
		devices.append({QString::fromUtf8(name != nullptr ? name : "Mouse"),
		                static_cast<int>(mice[i]), MouseStableId(mice[i], i, name)});
	}
	SDL_free(mice);
	if (!video_initialized) {
		SDL_QuitSubSystem(SDL_INIT_VIDEO);
	}
	return devices;
}

VrInputMappingDialog::VrInputMappingDialog(const QStringList& mapping,
                                           Configuration::VrInputMode mode,
                                           bool two_mice, const QString& mouse_left,
                                           const QString& mouse_right,
                                           ControllerPreview* preview, QWidget* parent)
    : QWidget(parent),
      m_bindings(ParseBindings(mapping, &m_cleared)),
      m_mode(mode),
      m_two_mice(two_mice),
      m_mouse_left_id(mouse_left),
      m_mouse_right_id(mouse_right),
      m_preview(preview) {
	m_sensitivity = ParseSensitivity(mapping);
	m_mice = ListMice();
	BuildUi();
	RefreshButtons();
}

void VrInputMappingDialog::BuildUi() {
	auto* layout = new QVBoxLayout(this);
	layout->setSpacing(10);

	// Mode selector
	auto* mode_layout = new QHBoxLayout();
	mode_layout->addWidget(new QLabel(tr("Input mode:"), this));
	m_mode_combo = new QComboBox(this);
	m_mode_combo->addItem(tr("DualSense (inherit from Gamepad/Keyboard)"),
	                      static_cast<int>(Configuration::VrInputMode::DualSense));
	m_mode_combo->addItem(tr("Custom (independent PSVR2 bindings)"),
	                      static_cast<int>(Configuration::VrInputMode::Custom));
	m_mode_combo->setCurrentIndex(m_mode == Configuration::VrInputMode::Custom ? 1 : 0);
	connect(m_mode_combo, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
	        [this](int index) {
		        m_mode = static_cast<Configuration::VrInputMode>(
		            m_mode_combo->itemData(index).toInt());
		        RefreshButtons();
		});
	mode_layout->addWidget(m_mode_combo);
	mode_layout->addStretch();
	layout->addLayout(mode_layout);

	m_info_label = new QLabel(this);
	m_info_label->setWordWrap(true);
	layout->addWidget(m_info_label);

	// Scrollable content
	auto* scroll = new QScrollArea(this);
	scroll->setWidgetResizable(true);
	auto* content = new QWidget(scroll);
	auto* content_layout = new QVBoxLayout(content);
	content_layout->setSpacing(10);

	BuildBindingSection(tr("Head"), "VrHead:", content_layout);
	BuildBindingSection(tr("Left hand"), "VrLeft:", content_layout);
	BuildBindingSection(tr("Right hand"), "VrRight:", content_layout);
	BuildBindingSection(tr("Mode switching"), "VrMode:", content_layout);
	BuildBindingSection(tr("Eye blink"), "VrEye:", content_layout);

	// Two mice mode section
	auto* mice_group  = new QGroupBox(tr("Two mice mode"), content);
	auto* mice_layout = new QVBoxLayout(mice_group);
	mice_layout->setSpacing(6);

	m_two_mice_checkbox = new QCheckBox(tr("Enable"), mice_group);
	m_two_mice_checkbox->setToolTip(
	    tr("A second physical mouse drives the other hand directly. "
	       "Requires at least 2 input devices."));
	m_two_mice_checkbox->setChecked(m_two_mice);
	mice_layout->addWidget(m_two_mice_checkbox);

	m_devices_list = new QTreeWidget(mice_group);
	m_devices_list->setObjectName(QStringLiteral("vrMouseDevices"));
	m_devices_list->setRootIsDecorated(false);
	m_devices_list->setHeaderLabels({tr("Device"), tr("ID")});
	m_devices_list->setEditTriggers(QAbstractItemView::NoEditTriggers);
	m_devices_list->setSelectionMode(QAbstractItemView::NoSelection);
	m_devices_list->setMaximumHeight(140);
	m_devices_list->header()->setStretchLastSection(false);
	m_devices_list->header()->setSectionResizeMode(0, QHeaderView::Stretch);
	for (const auto& device: m_mice) {
		auto* item = new QTreeWidgetItem(m_devices_list);
		item->setText(0, device.name);
		item->setText(1, QString::number(device.id));
	}
	if (m_mice.isEmpty()) {
		auto* item = new QTreeWidgetItem(m_devices_list);
		item->setText(0, tr("No mouse devices detected"));
		item->setText(1, QStringLiteral("—"));
	}
	mice_layout->addWidget(m_devices_list);

	m_left_mouse_combo  = new QComboBox(mice_group);
	m_right_mouse_combo = new QComboBox(mice_group);
	m_left_mouse_combo->setObjectName(QStringLiteral("vrLeftMouse"));
	m_right_mouse_combo->setObjectName(QStringLiteral("vrRightMouse"));
	FillMouseCombo(m_left_mouse_combo, m_mouse_left_id);
	FillMouseCombo(m_right_mouse_combo, m_mouse_right_id);
	SyncMouseCombos();

	auto* mice_row = new QHBoxLayout;
	mice_row->addWidget(new QLabel(tr("Left hand mouse"), mice_group));
	mice_row->addWidget(m_left_mouse_combo, 1);
	mice_row->addWidget(new QLabel(tr("Right hand mouse"), mice_group));
	mice_row->addWidget(m_right_mouse_combo, 1);
	mice_layout->addLayout(mice_row);

	connect(m_left_mouse_combo, &QComboBox::currentIndexChanged, this,
	        [this](int) { SyncMouseCombos(); });
	connect(m_right_mouse_combo, &QComboBox::currentIndexChanged, this,
	        [this](int) { SyncMouseCombos(); });

	m_mouse_sensitivity = new QDoubleSpinBox(mice_group);
	m_mouse_sensitivity->setObjectName(QStringLiteral("vrMouseSensitivity"));
	m_mouse_sensitivity->setRange(0.1, 2.0);
	m_mouse_sensitivity->setSingleStep(0.1);
	m_mouse_sensitivity->setDecimals(1);
	m_mouse_sensitivity->setSuffix(QStringLiteral("×"));
	m_mouse_sensitivity->setValue(m_sensitivity);
	m_mouse_sensitivity->setToolTip(
	    tr("Scales mouse look sensitivity for the virtual headset."));

	auto* sens_row = new QHBoxLayout;
	sens_row->addWidget(new QLabel(tr("Mouse sensitivity"), mice_group));
	sens_row->addWidget(m_mouse_sensitivity);
	sens_row->addStretch(1);
	mice_layout->addLayout(sens_row);

	// Two mice needs two distinct devices; without them the mode cannot be
	// enabled, but a saved selection is kept (and can still be switched off)
	// so it survives the mouse being unplugged.
	const bool enough_mice = m_mice.size() >= 2;
	m_two_mice_checkbox->setEnabled(enough_mice || m_two_mice_checkbox->isChecked());
	auto update_mice_state = [this] {
		const bool checked = m_two_mice_checkbox->isChecked();
		m_devices_list->setEnabled(checked);
		m_left_mouse_combo->setEnabled(checked);
		m_right_mouse_combo->setEnabled(checked);
		if (checked) {
			// Pre-fill the first two devices so both hands get an explicit pick.
			if (leftMouseId().isEmpty() && !m_mice.isEmpty()) {
				m_left_mouse_combo->setCurrentIndex(0);
			}
			if (rightMouseId().isEmpty() || rightMouseId() == leftMouseId()) {
				for (int i = 0; i < m_right_mouse_combo->count(); i++) {
					if (m_right_mouse_combo->itemData(i).toString() != leftMouseId()) {
						m_right_mouse_combo->setCurrentIndex(i);
						break;
					}
				}
			}
		}
	};
	connect(m_two_mice_checkbox, &QCheckBox::toggled, this, update_mice_state);
	update_mice_state();

	content_layout->addWidget(mice_group);
	content_layout->addStretch();
	scroll->setWidget(content);
	layout->addWidget(scroll, 1);
}

void VrInputMappingDialog::BuildBindingSection(const QString& title, const char* prefix,
                                               QVBoxLayout* content_layout) {
	auto* group = new QGroupBox(title, this);
	auto* rows  = new QVBoxLayout(group);
	rows->setSpacing(6);
	for (const auto& control: VR_CONTROLS) {
		if (!QString::fromLatin1(control.id).startsWith(QLatin1String(prefix))) {
			continue;
		}
		auto* row_layout = new QHBoxLayout();
		auto* label      = new QLabel(tr(control.label), group);
		const QString id = QString::fromLatin1(control.id);
		row_layout->addWidget(label);

		if (IsStickControl(id)) {
			auto* combo = new QComboBox(group);
			combo->setMinimumWidth(220);
			FillStickCombo(combo, m_bindings.value(id));
			m_stick_combos.insert(id, combo);
			connect(combo, &QComboBox::currentIndexChanged, this, [this, id, combo](int) {
				const auto value = combo->currentData().toString();
				if (value.isEmpty()) {
					m_bindings.remove(id);
					m_cleared.remove(id);
				} else {
					m_bindings.insert(id, value);
					m_cleared.remove(id);
				}
			});
			row_layout->addWidget(combo, 1);
		} else {
			auto* button = new QPushButton(tr("Unbound"), group);
			button->setEnabled(false);
			button->setMinimumWidth(100);
			button->setAutoDefault(false);
			button->setContextMenuPolicy(Qt::CustomContextMenu);
			m_buttons.insert(id, button);
			row_layout->addWidget(button);
			connect(button, &QPushButton::clicked, this, [this, id] { ChangeBinding(id); });
			connect(button, &QPushButton::customContextMenuRequested, this,
			        [this, id, button](const QPoint&) { ShowBindingMenu(id, button); });
		}

		row_layout->addStretch();
		rows->addLayout(row_layout);
	}
	content_layout->addWidget(group);
}

bool VrInputMappingDialog::IsCustomEditable(const QString& id) const {
	// In DualSense mode every control inherits the Gamepad/Keyboard mapping,
	// except eye blink and stick-mode toggle which are always assignable.
	return m_mode == Configuration::VrInputMode::Custom ||
	       id == QLatin1String(VR_EYE_BLINK) ||
	       id == QLatin1String(VR_STICK_TOGGLE);
}

bool VrInputMappingDialog::IsStickControl(const QString& id) const {
	return id.endsWith(QLatin1String(":Stick"));
}

void VrInputMappingDialog::FillStickCombo(QComboBox* combo, const QString& keep) const {
	combo->clear();
	combo->addItem(tr("Default"), QString());
	for (int player = 0; player < Config::MAX_PLAYERS; ++player) {
		combo->addItem(tr("Pad %1 — left stick").arg(player + 1),
		               QStringLiteral("Pad:%1:LeftStick").arg(player));
		combo->addItem(tr("Pad %1 — right stick").arg(player + 1),
		               QStringLiteral("Pad:%1:RightStick").arg(player));
	}
	// Keep a saved source selectable even if it is no longer offered.
	if (!keep.isEmpty() && combo->findData(keep) < 0) {
		combo->addItem(keep, keep);
	}
	combo->setCurrentIndex(keep.isEmpty() ? 0 : qMax(0, combo->findData(keep)));
}

QString VrInputMappingDialog::EffectiveBinding(const QString& id) const {
	if (m_cleared.contains(id)) {
		return {};
	}
	const auto custom = m_bindings.value(id);
	if (!custom.isEmpty()) {
		return custom;
	}
	const auto* control = FindControl(id);
	return control != nullptr && control->keyboard_default != nullptr
	           ? QString::fromLatin1(control->keyboard_default)
	           : QString();
}

void VrInputMappingDialog::RefreshButtons() {
	const bool custom = (m_mode == Configuration::VrInputMode::Custom);
	m_info_label->setText(
	    custom ? tr("Custom mode: every PSVR2 control can be bound to a keyboard key, "
	               "mouse button, or controller button. Click a binding, then press the input you want.")
	           : tr("DualSense mode: PSVR2 controls inherit the Gamepad/Keyboard "
	               "mappings. Only the eye blink key can be changed here."));

	for (const auto& control: VR_CONTROLS) {
		const QString id     = QString::fromLatin1(control.id);
		auto*       button  = m_buttons.value(id);
		if (button == nullptr) {
			continue;
		}
		button->setEnabled(IsCustomEditable(id));

		if (custom) {
			const auto binding = EffectiveBinding(id);
			// QPushButton reads '&' as a mnemonic marker; escape it for display
			// while the stored binding keeps the literal character.
			button->setText(binding.isEmpty()
			                    ? tr("Unbound")
			                    : QString(binding).replace(QLatin1Char('&'), QLatin1String("&&")));
			button->setStyleSheet(m_bindings.contains(id) ? QString() : QStringLiteral("color: #888;"));
			button->setToolTip(tr("%1: %2. Click to change, right-click for options.")
			                       .arg(tr(control.label), binding.isEmpty() ? tr("unbound") : binding));
		} else if (id == QLatin1String(VR_EYE_BLINK) ||
		           id == QLatin1String(VR_STICK_TOGGLE)) {
			const auto binding = m_bindings.value(id);
			const QString fallback =
			    id == QLatin1String(VR_STICK_TOGGLE) ? tr("Create / Share") : tr("Inherited");
			button->setText(binding.isEmpty()
			                    ? fallback
			                    : QString(binding).replace(QLatin1Char('&'), QLatin1String("&&")));
			button->setStyleSheet(binding.isEmpty() ? QStringLiteral("color: #888;") : QString());
			button->setToolTip(tr("%1. Click to assign a custom binding.").arg(tr(control.label)));
		} else {
			button->setText(control.dualsense_source != nullptr
			                    ? tr(control.dualsense_source)
			                    : tr("Unbound"));
			button->setStyleSheet(QStringLiteral("color: #888; font-style: italic;"));
			button->setToolTip(tr("Inherited from the Gamepad/Keyboard mapping."));
		}
	}
	for (auto item = m_stick_combos.begin(); item != m_stick_combos.end(); ++item) {
		item.value()->setEnabled(custom);
	}
}

void VrInputMappingDialog::ChangeBinding(const QString& id) {
	if (!IsCustomEditable(id)) {
		return;
	}
	const auto* control = FindControl(id);
	InputCaptureDialog dialog(this, m_preview);
	dialog.setWindowTitle(tr("Set binding — %1")
	                         .arg(control != nullptr ? tr(control->label) : id));
	if (dialog.exec() == QDialog::Accepted) {
		m_bindings.insert(id, dialog.Binding());
		m_cleared.remove(id);
	}
	RefreshButtons();
}

void VrInputMappingDialog::ClearBinding(const QString& id) {
	m_bindings.remove(id);
	m_cleared.insert(id);
	RefreshButtons();
}

void VrInputMappingDialog::RestoreDefault(const QString& id) {
	m_bindings.remove(id);
	m_cleared.remove(id);
	RefreshButtons();
}

void VrInputMappingDialog::ShowBindingMenu(const QString& id, QPushButton* button) {
	QMenu menu(button);
	const auto* control = FindControl(id);
	const bool  has_default = control != nullptr && control->keyboard_default != nullptr;

	const bool custom = (m_mode == Configuration::VrInputMode::Custom);
	auto* unbind = menu.addAction(tr("Unbind"));
	unbind->setEnabled(custom ? !EffectiveBinding(id).isEmpty()
	                          : !m_bindings.value(id).isEmpty());
	auto* restore = menu.addAction(tr("Restore default"));
	restore->setEnabled(m_mode == Configuration::VrInputMode::Custom && has_default &&
	                    (m_cleared.contains(id) || m_bindings.contains(id)));
	auto* chosen = menu.exec(button->mapToGlobal(QPoint(0, button->height())));
	if (chosen == unbind) {
		ClearBinding(id);
	} else if (chosen == restore) {
		RestoreDefault(id);
	}
}

void VrInputMappingDialog::FillMouseCombo(QComboBox* combo, const QString& keep_id) const {
	combo->clear();
	for (const auto& device: m_mice) {
		combo->addItem(QStringLiteral("%1 — #%2").arg(device.name).arg(device.id),
		               device.stable_id);
	}
	// Keep a saved id selectable even when the device is currently unplugged.
	if (combo->findData(keep_id) < 0 && !keep_id.isEmpty()) {
		combo->insertItem(0, tr("Unavailable device %1").arg(keep_id), keep_id);
	}
	// No implicit selection: an unset id stays empty until the user picks one.
	combo->setCurrentIndex(!keep_id.isEmpty() ? qMax(0, combo->findData(keep_id)) : -1);
}

void VrInputMappingDialog::SyncMouseCombos() {
	const auto left  = ComboMouseStableId(m_left_mouse_combo);
	const auto right = ComboMouseStableId(m_right_mouse_combo);
	// A hand cannot drive the same physical mouse as the other hand.
	if (!left.isEmpty() && left == right) {
		for (int i = 0; i < m_right_mouse_combo->count(); i++) {
			if (m_right_mouse_combo->itemData(i).toString() != left) {
				m_right_mouse_combo->setCurrentIndex(i);
				break;
			}
		}
	}
}

bool VrInputMappingDialog::twoMiceEnabled() const {
	return m_two_mice_checkbox->isChecked() && !leftMouseId().isEmpty() &&
	       !rightMouseId().isEmpty() && leftMouseId() != rightMouseId();
}

QString VrInputMappingDialog::leftMouseId() const {
	return ComboMouseStableId(m_left_mouse_combo);
}

QString VrInputMappingDialog::rightMouseId() const {
	return ComboMouseStableId(m_right_mouse_combo);
}

void VrInputMappingDialog::RestoreDefaults() {
	m_bindings.clear();
	m_cleared.clear();
	m_mode = Configuration::VrInputMode::DualSense;
	m_mode_combo->setCurrentIndex(0);
	m_two_mice_checkbox->setChecked(false);
	FillMouseCombo(m_left_mouse_combo, QString());
	FillMouseCombo(m_right_mouse_combo, QString());
	for (auto item = m_stick_combos.begin(); item != m_stick_combos.end(); ++item) {
		item.value()->setCurrentIndex(0);
	}
	m_mouse_sensitivity->setValue(DEFAULT_MOUSE_SENSITIVITY);
	RefreshButtons();
}

QStringList VrInputMappingDialog::Mapping() const {
	QStringList result;
	result << QString::fromLatin1(VR_USE_DEFAULTS) +
	              (m_mode == Configuration::VrInputMode::Custom ? QStringLiteral("0")
	                                                             : QStringLiteral("1"));

	if (m_mode == Configuration::VrInputMode::Custom) {
		// Custom mode writes the complete effective map: built-in defaults plus
		// user overrides, minus explicit unbinds.
		for (const auto& control: VR_CONTROLS) {
			const QString id       = QString::fromLatin1(control.id);
			const auto   binding   = EffectiveBinding(id);
			if (!binding.isEmpty()) {
				result << id + QLatin1Char('=') + binding;
			}
		}
		for (const QString& id: m_cleared) {
			if (!id.isEmpty() && !result.contains(id + QLatin1Char('='))) {
				result << id + QLatin1Char('=') + QStringLiteral("None");
			}
		}
	} else {
		// DualSense mode inherits every control; user bindings are kept so they
		// survive a mode switch. The emulator only honors the eye blink there.
		// Cleared entries are written too so unbinds survive a round trip.
		for (auto it = m_bindings.begin(); it != m_bindings.end(); ++it) {
			if (!it.value().isEmpty()) {
				result << it.key() + QLatin1Char('=') + it.value();
			}
		}
		for (const QString& id: m_cleared) {
			if (!id.isEmpty() && !result.contains(id + QLatin1Char('='))) {
				result << id + QLatin1Char('=') + QStringLiteral("None");
			}
		}
	}

	if (m_mouse_sensitivity->value() != DEFAULT_MOUSE_SENSITIVITY) {
		result << QString::fromLatin1(VR_MOUSE_SENSITIVITY) +
		              QString::number(m_mouse_sensitivity->value(), 'f', 1);
	}

	return result;
}
