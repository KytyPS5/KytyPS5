#ifndef LAUNCHER_INCLUDE_INPUT_CAPTURE_DIALOG_H_
#define LAUNCHER_INCLUDE_INPUT_CAPTURE_DIALOG_H_

#include <QDialog>
#include <QSet>
#include <QString>

class ControllerPreview;
class QLabel;
class QKeyEvent;
class QMouseEvent;

// Modal dialog that captures the next keyboard key, mouse button, or
// controller button press and returns it as a binding string
// ("J", "Left Shift", "Mouse:Left", "Pad:South", ...).
class InputCaptureDialog final: public QDialog {
public:
	explicit InputCaptureDialog(QWidget* parent = nullptr, ControllerPreview* preview = nullptr);

	[[nodiscard]] const QString& Binding() const { return m_binding; }

protected:
	void keyPressEvent(QKeyEvent* event) override;
	void mousePressEvent(QMouseEvent* event) override;

private:
	QLabel*       m_label = nullptr;
	QString       m_binding;
	QSet<QString> m_held;
};

#endif /* LAUNCHER_INCLUDE_INPUT_CAPTURE_DIALOG_H_ */
