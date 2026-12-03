#include "packageImport.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QInputDialog>
#include <QLineEdit>
#include <QMessageBox>
#include <QProcess>
#include <QProgressDialog>
#include <QStandardPaths>
#include <QSettings>
#include <QTemporaryDir>

QString ImportPs5Package(QWidget* parent) {
	const auto tr = [](const char* text) { return QCoreApplication::translate("PackageImport", text); };
	const auto package = QFileDialog::getOpenFileName(parent, tr("Import PS5 PKG"), {},
	                                                 tr("PS5 packages (*.pkg *.fpkg)"));
	if (package.isEmpty()) {
		return {};
	}
	QFile source(package);
	if (!source.open(QIODevice::ReadOnly)) {
		QMessageBox::warning(parent, tr("Import PS5 PKG"), source.errorString());
		return {};
	}
	const auto magic = source.read(4);
	source.close();
	if (magic == QByteArray::fromHex("7f4c4948")) {
		QMessageBox::warning(parent, tr("Import PS5 PKG"),
		                    tr("This is an LIH patch package. Import the full base FIH package instead. "
		                       "Standalone patch installation is not supported."));
		return {};
	}
	if (magic != QByteArray::fromHex("7f464948")) {
		QMessageBox::warning(parent, tr("Import PS5 PKG"),
		                    tr("Expected a PS5 debug FIH package. Retail encrypted packages and "
		                       "PS4 packages are not supported by this importer."));
		return {};
	}

	QSettings settings;
	QString extractor = settings.value("PackageImport/extractor").toString();
	if (!QFileInfo(extractor).isExecutable()) {
		extractor.clear();
	}
	for (const auto& candidate: {QStringLiteral("alembic"), QStringLiteral("tools/alembic/alembic"),
	                             QStringLiteral("tools/alembic/alembic-v0.7.2-windows-x64/alembic")}) {
#ifdef _WIN32
		const auto path = QDir(QCoreApplication::applicationDirPath()).filePath(candidate + ".exe");
#else
		const auto path = QDir(QCoreApplication::applicationDirPath()).filePath(candidate);
#endif
		if (extractor.isEmpty() && QFileInfo(path).isExecutable()) {
			extractor = path;
			break;
		}
	}
	if (extractor.isEmpty()) {
		extractor = QStandardPaths::findExecutable(QStringLiteral("alembic"));
	}
	if (extractor.isEmpty()) {
		QMessageBox::information(parent, tr("Package extractor required"),
		                        tr("Install the Alembic CLI from https://github.com/fthdgn-gh/Alembic/releases "
		                           "and select its executable. On Windows you can run tools/Setup-PkgExtractor.ps1."));
		extractor = QFileDialog::getOpenFileName(parent, tr("Select Alembic package extractor"));
	}
	if (extractor.isEmpty()) {
		return {};
	}
	settings.setValue("PackageImport/extractor", extractor);
	bool accepted = false;
	const auto passcode = QInputDialog::getText(parent, tr("Package passcode"),
	                                          tr("Debug passcode (blank uses the default):"),
	                                          QLineEdit::Password, {}, &accepted);
	if (!accepted) {
		return {};
	}
	const auto folder = QFileDialog::getExistingDirectory(parent, tr("Select game library folder"));
	if (folder.isEmpty()) {
		return {};
	}
	const auto destination = QDir(folder).filePath(QFileInfo(package).completeBaseName());
	if (QFileInfo::exists(destination)) {
		QMessageBox::warning(parent, tr("Import PS5 PKG"), tr("Destination already exists: %1").arg(destination));
		return {};
	}
	QTemporaryDir staging(QDir(folder).filePath(".kyty-pkg-XXXXXX"));
	if (!staging.isValid()) {
		QMessageBox::warning(parent, tr("Import PS5 PKG"), tr("Cannot create extraction directory."));
		return {};
	}
	const auto dump = QDir(staging.path()).filePath("game");
	QStringList args {"convert", package, dump, "--to", "folder", "--no-fake-sign", "--progress"};
	if (!passcode.isEmpty()) {
		args << "--passcode" << passcode;
	}
	QProcess process;
	process.setProcessChannelMode(QProcess::MergedChannels);
	QProgressDialog progress(tr("Extracting PS5 package. This can require hundreds of GB of free space."),
	                         tr("Cancel"), 0, 0, parent);
	progress.setWindowTitle(tr("Import PS5 PKG"));
	progress.setWindowModality(Qt::ApplicationModal);
	progress.setMinimumDuration(0);
	QString log;
	bool canceled = false;
	QObject::connect(&process, &QProcess::readyReadStandardOutput, &progress, [&] {
		log += QString::fromUtf8(process.readAllStandardOutput());
		log = log.right(8192);
	});
	QObject::connect(&process, &QProcess::finished, &progress, &QProgressDialog::accept);
	QObject::connect(&process, &QProcess::errorOccurred, &progress, &QProgressDialog::reject);
	QObject::connect(&progress, &QProgressDialog::canceled, &progress, [&] {
		canceled = true;
		process.kill();
		progress.reject();
	});
	process.start(extractor, args);
	progress.exec();
	if (process.state() != QProcess::NotRunning) {
		process.kill();
		process.waitForFinished();
	}
	log += QString::fromUtf8(process.readAllStandardOutput());
	if (canceled) {
		return {};
	}
	if (process.error() == QProcess::FailedToStart || process.exitStatus() != QProcess::NormalExit ||
	    process.exitCode() != 0 || !QFileInfo(QDir(dump).filePath("eboot.bin")).isFile() ||
	    !QFileInfo(QDir(dump).filePath("sce_sys/param.json")).isFile()) {
		QMessageBox::warning(parent, tr("Import PS5 PKG"),
		                    tr("Package import failed. A readable PS5 base package containing eboot.bin "
		                       "and sce_sys/param.json is required.\n\n%1\n%2")
		                        .arg(process.errorString(), log.right(8192)));
		return {};
	}
	if (!QDir().rename(dump, destination)) {
		staging.setAutoRemove(false);
		QMessageBox::warning(parent, tr("Import PS5 PKG"),
		                    tr("Could not move the extracted game. Files were retained at %1.").arg(dump));
		return {};
	}
	return destination;
}
