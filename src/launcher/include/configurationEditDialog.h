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

	// PSVR settings page (experimental). Input mapping lives in the Controls dialog.
	QComboBox*      m_vr_view         = nullptr;
	QSpinBox*       m_vr_eye_scale    = nullptr;
	QComboBox*      m_vr_focal_mode   = nullptr;
	QDoubleSpinBox* m_vr_focal        = nullptr;
	QCheckBox*      m_vr_eye_tracking      = nullptr;
	QCheckBox*      m_vr_force             = nullptr;
	QCheckBox*      m_vr_enable_controller = nullptr;
	QDoubleSpinBox* m_vr_ipd          = nullptr;
	QDoubleSpinBox* m_vr_fov_out      = nullptr;
	QDoubleSpinBox* m_vr_fov_in       = nullptr;
	QDoubleSpinBox* m_vr_fov_top      = nullptr;
	QDoubleSpinBox* m_vr_fov_bottom   = nullptr;
	QDoubleSpinBox* m_vr_play_w       = nullptr;
	QDoubleSpinBox* m_vr_play_d       = nullptr;
	QDoubleSpinBox* m_vr_play_h       = nullptr;
	// Bitmask of VR fields the user edited; untouched fields keep their
	// configured values so control clamping/rounding cannot corrupt them.
	uint32_t        m_vr_touched      = 0;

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
