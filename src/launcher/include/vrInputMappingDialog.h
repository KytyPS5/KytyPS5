#ifndef LAUNCHER_INCLUDE_VR_INPUT_MAPPING_DIALOG_H_
#define LAUNCHER_INCLUDE_VR_INPUT_MAPPING_DIALOG_H_

#include "configuration.h"

#include <QWidget>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QHash>
#include <QList>
#include <QSet>
#include <QString>
#include <QStringList>

class ControllerPreview;
class QGroupBox;
class QLabel;
class QPushButton;
class QTreeWidget;
class QVBoxLayout;

// PSVR2 input mapping page: DualSense mode inherits the Gamepad/Keyboard
// bindings, Custom mode assigns an independent key or mouse button to every
// PSVR2 control. Also hosts the two-mice mode device assignment.
class VrInputMappingDialog final: public QWidget {
	Q_OBJECT

public:
	VrInputMappingDialog(const QStringList& mapping, Configuration::VrInputMode mode,
	                     bool two_mice, const QString& mouse_left, const QString& mouse_right,
	                     ControllerPreview* preview = nullptr, QWidget* parent = nullptr);

	[[nodiscard]] QStringList Mapping() const;
	[[nodiscard]] Configuration::VrInputMode Mode() const { return m_mode; }

	// Two mice mode accessors; mouse ids are stable device-path strings (the
	// "<index>#<name>" fallback elsewhere), empty when unset. SDL_MouseID
	// values are only valid inside one process.
	[[nodiscard]] bool     twoMiceEnabled() const;
	[[nodiscard]] QString  leftMouseId() const;
	[[nodiscard]] QString  rightMouseId() const;
	void                  RestoreDefaults();

private:
	struct MouseDevice {
		QString name;
		int     id        = -1; // SDL_MouseID, valid in this process only.
		QString stable_id;       // Device path (or "<index>#<name>"), stable across processes.
	};

	void                BuildUi();
	void                BuildBindingSection(const QString& title, const char* prefix,
	                                        QVBoxLayout* content_layout);
	void                RefreshButtons();
	void                ChangeBinding(const QString& id);
	void                ClearBinding(const QString& id);
	void                RestoreDefault(const QString& id);
	void                ShowBindingMenu(const QString& id, QPushButton* button);
	[[nodiscard]] bool  IsCustomEditable(const QString& id) const;
	[[nodiscard]] QString EffectiveBinding(const QString& id) const;
	void                SyncMouseCombos();
	void                FillMouseCombo(QComboBox* combo, const QString& keep_id) const;
	[[nodiscard]] bool  IsStickControl(const QString& id) const;
	void                FillStickCombo(QComboBox* combo, const QString& keep) const;
	[[nodiscard]] static QList<MouseDevice> ListMice();

	QSet<QString>               m_cleared;  // Controls explicitly unbound in Custom mode.
	QHash<QString, QString>     m_bindings; // User-assigned bindings (Custom mode).
	Configuration::VrInputMode  m_mode;
	bool                        m_two_mice       = false;
	QString                     m_mouse_left_id;
	QString                     m_mouse_right_id;
	ControllerPreview*          m_preview        = nullptr;
	double                      m_sensitivity    = 1.0;
	QList<MouseDevice>          m_mice;
	QComboBox*                  m_mode_combo        = nullptr;
	QLabel*                     m_info_label        = nullptr;
	QHash<QString, QPushButton*> m_buttons;
	QHash<QString, QComboBox*>   m_stick_combos;
	// Two mice mode
	QCheckBox*               m_two_mice_checkbox = nullptr;
	QTreeWidget*             m_devices_list      = nullptr;
	QComboBox*               m_left_mouse_combo  = nullptr;
	QComboBox*               m_right_mouse_combo = nullptr;
	QDoubleSpinBox*          m_mouse_sensitivity = nullptr;
};

#endif /* LAUNCHER_INCLUDE_VR_INPUT_MAPPING_DIALOG_H_ */
