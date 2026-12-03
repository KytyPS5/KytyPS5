#ifndef KYTY_PACKAGE_IMPORT_H
#define KYTY_PACKAGE_IMPORT_H

#include <QString>

class QWidget;

// Returns the installed dump directory, or an empty string on cancellation/failure.
QString ImportPs5Package(QWidget* parent);

#endif
