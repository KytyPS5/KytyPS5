#include "inputCaptureDialog.h"

#include "controllerPreview.h"

#include <QKeyEvent>
#include <QKeySequence>
#include <QLabel>
#include <QMouseEvent>
#include <QVBoxLayout>

namespace {

QString KeypadName(int key) {
	if (key >= Qt::Key_0 && key <= Qt::Key_9) {
		return QStringLiteral("Keypad %1").arg(key - Qt::Key_0);
	}

	switch (key) {
		case Qt::Key_Return:
		case Qt::Key_Enter: return QStringLiteral("Keypad Enter");
		case Qt::Key_Slash: return QStringLiteral("Keypad /");
		case Qt::Key_Asterisk: return QStringLiteral("Keypad *");
		case Qt::Key_Minus: return QStringLiteral("Keypad -");
		case Qt::Key_Plus: return QStringLiteral("Keypad +");
		case Qt::Key_Period: return QStringLiteral("Keypad .");
		case Qt::Key_Equal: return QStringLiteral("Keypad =");
		case Qt::Key_Comma: return QStringLiteral("Keypad ,");
		default: return {};
	}
}

QString KeyName(const QKeyEvent& event) {
	const int key = event.key();
	if (event.modifiers().testFlag(Qt::KeypadModifier)) {
		return KeypadName(key);
	}
	if (key >= Qt::Key_A && key <= Qt::Key_Z) {
		return QChar(key);
	}
	if (key >= Qt::Key_0 && key <= Qt::Key_9) {
		return QChar(key);
	}
	if (key >= Qt::Key_F1 && key <= Qt::Key_F24) {
		return QStringLiteral("F%1").arg(key - Qt::Key_F1 + 1);
	}

	switch (key) {
		case Qt::Key_Space: return QStringLiteral("Space");
		case Qt::Key_Return:
		case Qt::Key_Enter: return QStringLiteral("Return");
		case Qt::Key_Backspace: return QStringLiteral("Backspace");
		case Qt::Key_Tab: return QStringLiteral("Tab");
		case Qt::Key_Shift: return QStringLiteral("Left Shift");
		case Qt::Key_Control: return QStringLiteral("Left Ctrl");
		case Qt::Key_Alt: return QStringLiteral("Left Alt");
		case Qt::Key_Meta: return QStringLiteral("Left GUI");
		case Qt::Key_Insert: return QStringLiteral("Insert");
		case Qt::Key_Delete: return QStringLiteral("Delete");
		case Qt::Key_Home: return QStringLiteral("Home");
		case Qt::Key_End: return QStringLiteral("End");
		case Qt::Key_PageUp: return QStringLiteral("PageUp");
		case Qt::Key_PageDown: return QStringLiteral("PageDown");
		case Qt::Key_Left: return QStringLiteral("Left");
		case Qt::Key_Right: return QStringLiteral("Right");
		case Qt::Key_Up: return QStringLiteral("Up");
		case Qt::Key_Down: return QStringLiteral("Down");
		case Qt::Key_CapsLock: return QStringLiteral("CapsLock");
		case Qt::Key_NumLock: return QStringLiteral("Numlock");
		case Qt::Key_ScrollLock: return QStringLiteral("ScrollLock");
		case Qt::Key_Pause: return QStringLiteral("Pause");
		case Qt::Key_Print: return QStringLiteral("PrintScreen");
		default: break;
	}

	if (event.modifiers() != Qt::NoModifier) {
		return {};
	}
	const auto name = QKeySequence(key).toString(QKeySequence::PortableText);
	return name.size() == 1 ? name : QString();
}

} // namespace

InputCaptureDialog::InputCaptureDialog(QWidget* parent, ControllerPreview* preview)
    : QDialog(parent) {
	setWindowTitle(tr("Set Binding"));
	setModal(true);
	setMinimumWidth(360);

	auto* layout = new QVBoxLayout(this);
	m_label      = new QLabel(
	    preview != nullptr
	        ? tr("Press a key, mouse button, or controller button.\n"
	             "F1, F2, F7, F8, and F11 are reserved; Esc cancels.")
	        : tr("Press a key or mouse button.\n"
	             "F1, F2, F7, F8, and F11 are reserved; Esc cancels."),
	    this);
	m_label->setAlignment(Qt::AlignCenter);
	layout->addWidget(m_label);

	if (preview != nullptr) {
		// Inputs already held when the dialog opens must be released before they count.
		m_held = preview->RawPressed();
		connect(preview, &ControllerPreview::StateChanged, this, [this, preview] {
			const auto& pressed = preview->RawPressed();
			m_held.intersect(pressed);
			for (const auto& name: pressed) {
				if (!m_held.contains(name)) {
					m_binding = QStringLiteral("Pad:") + name;
					accept();
					return;
				}
			}
		});
	}
}

void InputCaptureDialog::keyPressEvent(QKeyEvent* event) {
	if (event->isAutoRepeat()) {
		return;
	}
	if (event->key() == Qt::Key_Escape) {
		reject();
		return;
	}
	if (event->key() == Qt::Key_F1 || event->key() == Qt::Key_F2 ||
	    event->key() == Qt::Key_F7 || event->key() == Qt::Key_F8 ||
	    event->key() == Qt::Key_F11) {
		m_label->setText(tr("That key is reserved by the emulator."));
		return;
	}

	m_binding = KeyName(*event);
	if (!m_binding.isEmpty()) {
		accept();
	} else {
		m_label->setText(tr("That key is not supported."));
	}
}

void InputCaptureDialog::mousePressEvent(QMouseEvent* event) {
	switch (event->button()) {
		case Qt::LeftButton: m_binding = QStringLiteral("Mouse:Left"); break;
		case Qt::RightButton: m_binding = QStringLiteral("Mouse:Right"); break;
		case Qt::MiddleButton: m_binding = QStringLiteral("Mouse:Middle"); break;
		case Qt::BackButton: m_binding = QStringLiteral("Mouse:X1"); break;
		case Qt::ForwardButton: m_binding = QStringLiteral("Mouse:X2"); break;
		default: return;
	}
	accept();
}
