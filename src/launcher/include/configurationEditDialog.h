#ifndef CONFIGURATION_EDIT_DIALOG_H
#define CONFIGURATION_EDIT_DIALOG_H

#include <QDialog>
#include <QHash>
#include <QString>
#include <QStringList>
class QByteArray;
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QGridLayout;
class QGroupBox;
class QLabel;
class QPushButton;
class QLineEdit;
class QListWidget;
class QMoveEvent;
class QResizeEvent;
class QSpinBox;
class QToolButton;
class QSettings;
class QWidget;

class Configuration;
class VrInputMappingDialog;
namespace Ui {
class ConfigurationEditDialog;
} // namespace Ui

class ConfigurationEditDialog: public QDialog {
	Q_OBJECT

public:
	explicit ConfigurationEditDialog(Configuration& info, QWidget* parent = nullptr);
	~ConfigurationEditDialog() override;

	static void WriteSettings(QSettings& s);
	static void ReadSettings(QSettings& s);

	void                      SetGlobalSettings(const QStringList& dirs, const QString& addons_dir);
	[[nodiscard]] QString     GetAddonsDirectory() const;
	[[nodiscard]] QStringList GetGameDirectories() const;

signals:
	void PreviewControllerColor(const QString& color);
	void ImportGameSettings();
	void ExportGameSettings();

private:
	Ui::ConfigurationEditDialog* m_ui = nullptr;
	Configuration&               m_info;
	QGroupBox*                   m_game_dirs_group        = nullptr;
	QListWidget*                 m_game_dirs_list         = nullptr;
	QLineEdit*                   m_addons_dir_edit        = nullptr;
	QToolButton*                 m_remove_game_dir_button = nullptr;
	bool                         m_global_settings        = false;
	bool                         m_geometry_restored      = false;

	// PSVR settings page (experimental). Input mapping handled by VrInputMappingDialog.
	QComboBox*      m_vr_view         = nullptr;
	QSpinBox*       m_vr_eye_scale    = nullptr;
	QComboBox*      m_vr_focal_mode   = nullptr;
	QDoubleSpinBox* m_vr_focal        = nullptr;
	QCheckBox*      m_vr_eye_tracking = nullptr;
	QCheckBox*      m_vr_force        = nullptr;
	bool            m_vr_touched      = false;
	VrInputMappingDialog* m_vr_input_widget = nullptr;

protected:
	void Init(const Configuration& info);
	void InitGameDirectories();
	void InitVrTabs();
	void LoadVrInfo(const Configuration& info);
	void UpdateVrInfo(Configuration& info);
	void AddGameDirectoryItem(const QString& dir);
	void MakeTabsScrollable();
	void GrowToFitContents();
	void ShowTab(QWidget* page);

	void moveEvent(QMoveEvent* event) override;
	void resizeEvent(QResizeEvent* event) override;

	static QByteArray g_last_geometry;

	/*slots:*/

	void save();
	void clear();
	void add_game_directory();
	void remove_selected_game_directories();
	void update_game_directory_buttons();
};

#endif // CONFIGURATION_EDIT_DIALOG_H
