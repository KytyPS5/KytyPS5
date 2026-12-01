#ifndef LAUNCHER_INCLUDE_VR_INPUT_MAPPING_DIALOG_H_
#define LAUNCHER_INCLUDE_VR_INPUT_MAPPING_DIALOG_H_

#include "configuration.h"

#include <QWidget>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QHash>
#include <QString>
#include <QStringList>

class ControllerPreview;
class QGroupBox;
class QLabel;
class QPushButton;

class VrInputMappingDialog final: public QWidget {
	Q_OBJECT

public:
	VrInputMappingDialog(const QStringList& mapping, Configuration::VrInputMode mode,
	                     ControllerPreview* preview, QWidget* parent = nullptr);

	[[nodiscard]] QStringList Mapping() const;
	[[nodiscard]] Configuration::VrInputMode Mode() const { return m_mode; }

	// Two mice mode accessors
	[[nodiscard]] bool twoMiceEnabled() const { return m_two_mice_checkbox->isChecked(); }
	[[nodiscard]] int  leftMouseIndex() const { return m_left_mouse_combo->currentData().toInt(); }
	[[nodiscard]] int  rightMouseIndex() const { return m_right_mouse_combo->currentData().toInt(); }

	void setTwoMiceEnabled(bool enabled) { m_two_mice_checkbox->setChecked(enabled); }
	void setLeftMouseIndex(int index) { m_left_mouse_combo->setCurrentIndex(qMax(0, m_left_mouse_combo->findData(index))); }
	void setRightMouseIndex(int index) { m_right_mouse_combo->setCurrentIndex(qMax(0, m_right_mouse_combo->findData(index))); }
	void setMouseSensitivity(double value) { m_mouse_sensitivity->setValue(value); }

private:
	void                BuildUi();
	void                UpdateBindings(const QString& id, const QString& binding);
	void                RefreshInheritedLabels();
	[[nodiscard]] bool  IsInherited(const QString& id) const;

	QStringList              m_mapping;
	Configuration::VrInputMode m_mode;
	ControllerPreview*       m_preview;
	QHash<QString, QString>  m_bindings; // Custom bindings only.
	QHash<QString, QString>  m_inherited; // Gamepad bindings for display.
	QComboBox*               m_mode_combo = nullptr;
	QLabel*                  m_info_label = nullptr;
	QHash<QString, QPushButton*> m_buttons;
	QHash<QString, QLabel*>     m_labels;
	// Two mice mode
	QCheckBox*               m_two_mice_checkbox = nullptr;
	QComboBox*               m_left_mouse_combo  = nullptr;
	QComboBox*               m_right_mouse_combo = nullptr;
	QDoubleSpinBox*          m_mouse_sensitivity = nullptr;
};

#endif /* LAUNCHER_INCLUDE_VR_INPUT_MAPPING_DIALOG_H_ */
