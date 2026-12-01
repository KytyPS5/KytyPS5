#include "vrInputMappingDialog.h"

#include "controllerPreview.h"
#include <SDL3/SDL.h>

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QScreen>
#include <QStringList>
#include <QVBoxLayout>

#include <QtAlgorithms>

namespace {

constexpr char VR_MOUSE_SENSITIVITY[] = "VrMouseSensitivity=";

struct VrControl {
	const char* id;
	const char* label;
	const char* ps5_name;
	const char* gamepad_default;
	const char* keyboard_default;
};

// PSVR2 controls mapped to DualSense/gamepad equivalents.
constexpr VrControl VR_CONTROLS[] = {
    // Head
    {"VrHead:FunctionButton", "Function button", "PSVR2 Function", "Back", "F13"},
    // Left hand
    {"VrLeft:Trigger", "Trigger", "PSVR2 L Trigger", "LeftTrigger", "Z"},
    {"VrLeft:Grip", "Grip", "PSVR2 L Grip", "LeftShoulder", "Q"},
    {"VrLeft:Primary", "Primary", "PSVR2 L Primary", "South", "J"},
    {"VrLeft:Secondary", "Secondary", "PSVR2 L Secondary", "West", "K"},
    {"VrLeft:StickClick", "Stick click", "PSVR2 L3", "LeftStick", "Left Shift"},
    {"VrLeft:Menu", "Menu", "PSVR2 L Menu", "Back", "Tab"},
    {"VrLeft:Touchpad", "Touchpad", "PSVR2 L Touch", "Touchpad", "Backspace"},
    // Right hand
    {"VrRight:Trigger", "Trigger", "PSVR2 R Trigger", "RightTrigger", "C"},
    {"VrRight:Grip", "Grip", "PSVR2 R Grip", "RightShoulder", "E"},
    {"VrRight:Primary", "Primary", "PSVR2 R Primary", "East", "L"},
    {"VrRight:Secondary", "Secondary", "PSVR2 R Secondary", "North", "I"},
    {"VrRight:StickClick", "Stick click", "PSVR2 R3", "RightStick", "Left Ctrl"},
    {"VrRight:Menu", "Menu", "PSVR2 R Menu", "Start", "Return"},
    {"VrRight:Touchpad", "Touchpad", "PSVR2 R Touch", "Touchpad", "Tab"},
    // Mode switching
    {"VrMode:Next", "Next mode", "PSVR2 Mode Next", "DpadUp", "Right"},
    {"VrMode:Prev", "Previous mode", "PSVR2 Mode Prev", "DpadDown", "Left"},
    {"VrMode:Camera", "Headset mode", "PSVR2 Camera", "DpadLeft", "F9"},
    {"VrMode:LeftHand", "Left hand mode", "PSVR2 Left Hand", "DpadRight", "F10"},
    {"VrMode:RightHand", "Right hand mode", "PSVR2 Right Hand", "DpadLeft", "F12"},
    {"VrMode:Lifted", "Lifted mode", "PSVR2 Lifted", "DpadRight", "F14"},
    {"VrMode:Recenter", "Recenter", "PSVR2 Recenter", "DpadUp", "Up"},
    // Eye blink (custom only, no default)
    {"VrEye:Blink", "Eye blink", "PSVR2 Blink", nullptr, nullptr},
};

QHash<QString, QString> ParseMapping(const QStringList& mapping) {
	QHash<QString, QString> result;
	for (const auto& entry: mapping) {
		if (!entry.startsWith(QLatin1String("Vr"))) {
			continue;
		}
		const auto separator = entry.indexOf(QLatin1Char('='));
		if (separator > 0 && separator + 1 < entry.size()) {
			result.insert(entry.left(separator), entry.mid(separator + 1));
		}
	}
	return result;
}

QStringList GetMouseDeviceNames() {
	QStringList names;
	if (SDL_InitSubSystem(SDL_INIT_EVENTS)) {
		int              count = 0;
		SDL_MouseID*     mice = SDL_GetMice(&count);
		for (int i = 0; i < count; i++) {
			const char* name = SDL_GetMouseNameForID(mice[i]);
			names << QString::fromUtf8(name ? name : QStringLiteral("Mouse %1").arg(i + 1).toUtf8().constData());
		}
		SDL_free(mice);
		SDL_QuitSubSystem(SDL_INIT_EVENTS);
	}
	if (names.isEmpty()) {
		names << QStringLiteral("Mouse 1") << QStringLiteral("Mouse 2");
	}
	return names;
}

} // namespace

VrInputMappingDialog::VrInputMappingDialog(const QStringList& mapping,
                                           Configuration::VrInputMode mode,
                                           ControllerPreview* preview, QWidget* parent)
    : QWidget(parent), m_mode(mode), m_preview(preview) {
	m_mapping  = mapping;
	m_bindings = ParseMapping(mapping);

	BuildUi();
	RefreshInheritedLabels();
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
		        m_mode = static_cast<Configuration::VrInputMode>(m_mode_combo->itemData(index).toInt());
		        RefreshInheritedLabels();
		        // Enable/disable binding buttons based on mode.
		        const bool custom = (m_mode == Configuration::VrInputMode::Custom);
		        for (auto* button: m_buttons) {
			    button->setEnabled(custom);
		        }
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

	// Head section
	auto* head_group = new QGroupBox(tr("Head"), content);
	auto* head_layout = new QVBoxLayout(head_group);
	head_layout->setSpacing(6);
	for (const auto& control: VR_CONTROLS) {
	    if (QString::fromLatin1(control.id).startsWith("VrHead:")) {
		    auto* row_layout = new QHBoxLayout();
		    auto* label = new QLabel(tr(control.label), head_group);
		    auto* ps5_label = new QLabel(tr(control.ps5_name), head_group);
		    ps5_label->setStyleSheet("color: #888;");
		    ps5_label->setFixedWidth(120);
		    auto* button = new QPushButton(tr("Unbound"), head_group);
		    button->setEnabled(false);
		    button->setMinimumWidth(100);
		    const QString id = QString::fromLatin1(control.id);
		    m_buttons.insert(id, button);
		    m_labels.insert(id, label);
		    row_layout->addWidget(label);
		    row_layout->addWidget(ps5_label);
		    row_layout->addWidget(button);
		    row_layout->addStretch();
		    head_layout->addLayout(row_layout);
	    }
	}
	content_layout->addWidget(head_group);

	// Left hand section
	auto* left_group = new QGroupBox(tr("Left hand"), content);
	auto* left_layout = new QVBoxLayout(left_group);
	left_layout->setSpacing(6);
	for (const auto& control: VR_CONTROLS) {
	    if (QString::fromLatin1(control.id).startsWith("VrLeft:")) {
		    auto* row_layout = new QHBoxLayout();
		    auto* label = new QLabel(tr(control.label), left_group);
		    auto* ps5_label = new QLabel(tr(control.ps5_name), left_group);
		    ps5_label->setStyleSheet("color: #888;");
		    ps5_label->setFixedWidth(120);
		    auto* button = new QPushButton(tr("Unbound"), left_group);
		    button->setEnabled(false);
		    button->setMinimumWidth(100);
		    const QString id = QString::fromLatin1(control.id);
		    m_buttons.insert(id, button);
		    m_labels.insert(id, label);
		    row_layout->addWidget(label);
		    row_layout->addWidget(ps5_label);
		    row_layout->addWidget(button);
		    row_layout->addStretch();
		    left_layout->addLayout(row_layout);
	    }
	}
	content_layout->addWidget(left_group);

	// Right hand section
	auto* right_group = new QGroupBox(tr("Right hand"), content);
	auto* right_layout = new QVBoxLayout(right_group);
	right_layout->setSpacing(6);
	for (const auto& control: VR_CONTROLS) {
	    if (QString::fromLatin1(control.id).startsWith("VrRight:")) {
		    auto* row_layout = new QHBoxLayout();
		    auto* label = new QLabel(tr(control.label), right_group);
		    auto* ps5_label = new QLabel(tr(control.ps5_name), right_group);
		    ps5_label->setStyleSheet("color: #888;");
		    ps5_label->setFixedWidth(120);
		    auto* button = new QPushButton(tr("Unbound"), right_group);
		    button->setEnabled(false);
		    button->setMinimumWidth(100);
		    const QString id = QString::fromLatin1(control.id);
		    m_buttons.insert(id, button);
		    m_labels.insert(id, label);
		    row_layout->addWidget(label);
		    row_layout->addWidget(ps5_label);
		    row_layout->addWidget(button);
		    row_layout->addStretch();
		    right_layout->addLayout(row_layout);
	    }
	}
	content_layout->addWidget(right_group);

	// Mode switching section
	auto* mode_group = new QGroupBox(tr("Mode switching"), content);
	auto* mode_switch_layout = new QVBoxLayout(mode_group);
	mode_switch_layout->setSpacing(6);
	for (const auto& control: VR_CONTROLS) {
	    if (QString::fromLatin1(control.id).startsWith("VrMode:")) {
		    auto* row_layout = new QHBoxLayout();
		    auto* label = new QLabel(tr(control.label), mode_group);
		    auto* ps5_label = new QLabel(tr(control.ps5_name), mode_group);
		    ps5_label->setStyleSheet("color: #888;");
		    ps5_label->setFixedWidth(120);
		    auto* button = new QPushButton(tr("Unbound"), mode_group);
		    button->setEnabled(false);
		    button->setMinimumWidth(100);
		    const QString id = QString::fromLatin1(control.id);
		    m_buttons.insert(id, button);
		    m_labels.insert(id, label);
		    row_layout->addWidget(label);
		    row_layout->addWidget(ps5_label);
		    row_layout->addWidget(button);
		    row_layout->addStretch();
		    mode_switch_layout->addLayout(row_layout);
	    }
	}
	content_layout->addWidget(mode_group);

	// Two mice mode section
	auto* mice_group  = new QGroupBox(tr("Two mice mode"), content);
	auto* mice_layout = new QVBoxLayout(mice_group);
	mice_layout->setSpacing(6);

	m_two_mice_checkbox = new QCheckBox(tr("Enable"), mice_group);
	m_two_mice_checkbox->setToolTip(
	    tr("A second physical mouse drives the other hand directly. "
	       "Requires at least 2 input devices."));
	mice_layout->addWidget(m_two_mice_checkbox);

	m_left_mouse_combo  = new QComboBox(mice_group);
	m_right_mouse_combo = new QComboBox(mice_group);

	// Fill mouse combos with detected devices
	const auto mouse_names = GetMouseDeviceNames();
	m_left_mouse_combo->addItem(tr("Automatic"), -1);
	m_right_mouse_combo->addItem(tr("Automatic"), -1);
	for (int i = 0; i < mouse_names.size(); i++) {
	    const auto& name = mouse_names.at(i);
	    m_left_mouse_combo->addItem(name, i);
	    m_right_mouse_combo->addItem(name, i);
	}

	auto* mice_row = new QHBoxLayout;
	mice_row->addWidget(new QLabel(tr("Left controller mouse"), mice_group));
	mice_row->addWidget(m_left_mouse_combo);
	mice_row->addWidget(new QLabel(tr("Right controller mouse"), mice_group));
	mice_row->addWidget(m_right_mouse_combo);
	mice_row->addStretch(1);
	mice_layout->addLayout(mice_row);

	m_mouse_sensitivity = new QDoubleSpinBox(mice_group);
	m_mouse_sensitivity->setObjectName(QStringLiteral("vrMouseSensitivity"));
	m_mouse_sensitivity->setRange(0.1, 5.0);
	m_mouse_sensitivity->setSingleStep(0.1);
	m_mouse_sensitivity->setDecimals(1);
	m_mouse_sensitivity->setSuffix(QStringLiteral("×"));

	auto* sens_row = new QHBoxLayout;
	sens_row->addWidget(new QLabel(tr("Mouse sensitivity"), mice_group));
	sens_row->addWidget(m_mouse_sensitivity);
	sens_row->addStretch(1);
	mice_layout->addLayout(sens_row);

	// Disable two mice if less than 2 devices
	if (mouse_names.size() < 2) {
	    m_two_mice_checkbox->setEnabled(false);
	    m_two_mice_checkbox->setChecked(false);
	    m_left_mouse_combo->setEnabled(false);
	    m_right_mouse_combo->setEnabled(false);
	    m_mouse_sensitivity->setEnabled(false);
	} else {
	    connect(m_two_mice_checkbox, &QCheckBox::toggled, this, [this](bool checked) {
		    m_left_mouse_combo->setEnabled(checked);
		    m_right_mouse_combo->setEnabled(checked);
		    m_mouse_sensitivity->setEnabled(checked);
	    });
	}

	content_layout->addWidget(mice_group);

	// Eye blink section (custom only)
	auto* blink_group = new QGroupBox(tr("Eye blink"), content);
	auto* blink_layout = new QVBoxLayout(blink_group);
	blink_layout->setSpacing(6);
	for (const auto& control: VR_CONTROLS) {
	    if (QString::fromLatin1(control.id).startsWith("VrEye:")) {
		    auto* row_layout = new QHBoxLayout();
		    auto* label = new QLabel(tr(control.label), blink_group);
		    auto* ps5_label = new QLabel(tr(control.ps5_name), blink_group);
		    ps5_label->setStyleSheet("color: #888;");
		    ps5_label->setFixedWidth(120);
		    auto* button = new QPushButton(tr("Unbound"), blink_group);
		    button->setEnabled(false);
		    button->setMinimumWidth(100);
		    const QString id = QString::fromLatin1(control.id);
		    m_buttons.insert(id, button);
		    m_labels.insert(id, label);
		    row_layout->addWidget(label);
		    row_layout->addWidget(ps5_label);
		    row_layout->addWidget(button);
		    row_layout->addStretch();
		    blink_layout->addLayout(row_layout);
	    }
	}
	blink_group->setToolTip(tr("Eye blink binding (prepared for future implementation)"));
	content_layout->addWidget(blink_group);

	content_layout->addStretch();
	scroll->setWidget(content);
	layout->addWidget(scroll, 1);

	// Initial state
	const bool custom = (m_mode == Configuration::VrInputMode::Custom);
	for (auto* button: m_buttons) {
	    button->setEnabled(custom);
	}
}

void VrInputMappingDialog::RefreshInheritedLabels() {
	const bool custom = (m_mode == Configuration::VrInputMode::Custom);

	if (custom) {
		m_info_label->setText(tr("Custom mode: PSVR2 bindings are independent. "
		                        "You can assign any keyboard key, mouse button, or gamepad input."));
	} else {
		m_info_label->setText(tr("DualSense mode: PSVR2 bindings inherit from Gamepad/Keyboard mappings. "
		                        "Changes to Gamepad bindings automatically update PSVR2 bindings."));
	}

	// Update button labels
	for (const auto& control: VR_CONTROLS) {
	    const QString id = QString::fromLatin1(control.id);
	    auto* button = m_buttons.value(id);
	    if (button == nullptr) {
		    continue;
	    }

	    if (custom) {
		    // Show custom binding if set, otherwise show default.
		    const auto binding = m_bindings.value(id);
		    if (!binding.isEmpty()) {
			    button->setText(binding);
		    } else if (control.keyboard_default != nullptr) {
			    button->setText(QString::fromLatin1(control.keyboard_default));
		    } else {
			    button->setText(tr("Unbound"));
		    }
		    button->setStyleSheet("");
	    } else {
		    // Show inherited gamepad binding.
		    const auto gamepad = QString::fromLatin1(control.gamepad_default);
		    if (control.gamepad_default != nullptr) {
			    button->setText(tr("%1 (inherited)").arg(gamepad));
		    } else {
			    button->setText(tr("Unbound"));
		    }
		    button->setStyleSheet("color: #888; font-style: italic;");
	    }
	}
}

bool VrInputMappingDialog::IsInherited(const QString& id) const {
	return m_mode == Configuration::VrInputMode::DualSense;
}

void VrInputMappingDialog::UpdateBindings(const QString& id, const QString& binding) {
	m_bindings.insert(id, binding);
}

QStringList VrInputMappingDialog::Mapping() const {
	QStringList result;

	// Add mode indicator
	if (m_mode == Configuration::VrInputMode::Custom) {
	    result << QStringLiteral("VrUseDefaults=0");
	} else {
	    result << QStringLiteral("VrUseDefaults=1");
	}

	// Add custom bindings (only in Custom mode)
	if (m_mode == Configuration::VrInputMode::Custom) {
	    for (auto it = m_bindings.begin(); it != m_bindings.end(); ++it) {
		    if (!it.value().isEmpty()) {
			    result << it.key() + QLatin1Char('=') + it.value();
		    }
	    }
	}

	// Add two mice settings
	if (m_two_mice_checkbox->isChecked()) {
	    result << QStringLiteral("VrTwoMice=1");
	    result << QStringLiteral("VrLeftMouse=%1").arg(m_left_mouse_combo->currentData().toInt());
	    result << QStringLiteral("VrRightMouse=%1").arg(m_right_mouse_combo->currentData().toInt());
	    if (m_mouse_sensitivity->value() != 1.0) {
		    result << QStringLiteral("VrMouseSensitivity=%1").arg(m_mouse_sensitivity->value(), 0, 'f', 1);
	    }
	}

	return result;
}
