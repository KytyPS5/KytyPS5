#ifndef LAUNCHER_INCLUDE_INPUT_CAPTURE_DIALOG_H_
#define LAUNCHER_INCLUDE_INPUT_CAPTURE_DIALOG_H_

#include <QDialog>
#include <QString>

class QLabel;
class QKeyEvent;
class QMouseEvent;

// Modal dialog that captures the next keyboard key or mouse button press and
// returns it as a binding string ("J", "Left Shift", "Mouse:Left", ...).
class InputCaptureDialog final: public QDialog {
public:
	explicit InputCaptureDialog(QWidget* parent = nullptr);

	[[nodiscard]] const QString& Binding() const { return m_binding; }

protected:
	void keyPressEvent(QKeyEvent* event) override;
	void mousePressEvent(QMouseEvent* event) override;

private:
	QLabel*  m_label   = nullptr;
	QString  m_binding;
};

#endif /* LAUNCHER_INCLUDE_INPUT_CAPTURE_DIALOG_H_ */
