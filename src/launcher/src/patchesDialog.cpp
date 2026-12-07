#include "patchesDialog.h"

#include "cheatFile.h"
#include "configuration.h"

#include <QCoreApplication>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QFontDatabase>
#include <QFontMetricsF>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonObject>
#include <QLabel>
#include <QListWidget>
#include <QMessageBox>
#include <QPainter>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSplitter>
#include <QStringList>
#include <QSyntaxHighlighter>
#include <QTabWidget>
#include <QTemporaryFile>
#include <QTextBlock>
#include <QTreeWidget>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>
#include <utility>

class JsonHighlighter final: public QSyntaxHighlighter {
public:
	explicit JsonHighlighter(QTextDocument* parent, bool dark_theme);

protected:
	void highlightBlock(const QString& text) override;

private:
	QTextCharFormat m_key_format;
	QTextCharFormat m_string_format;
	QTextCharFormat m_number_format;
	QTextCharFormat m_keyword_format;
	QTextCharFormat m_brace_format;
};

JsonHighlighter::JsonHighlighter(QTextDocument* parent, bool dark_theme)
    : QSyntaxHighlighter(parent) {
	if (dark_theme) {
		m_key_format.setForeground(QColor(197, 134, 192));     // purple
		m_string_format.setForeground(QColor(206, 145, 120));  // brown/terracotta
		m_number_format.setForeground(QColor(181, 206, 168));  // soft green-blue
		m_keyword_format.setForeground(QColor(78, 201, 176));  // green/teal
		m_brace_format.setForeground(QColor(212, 212, 212));
	} else {
		m_key_format.setForeground(QColor(136, 19, 145));      // purple (Notepad++ style)
		m_string_format.setForeground(QColor(145, 72, 24));    // brown (Notepad++ style)
		m_number_format.setForeground(QColor(0, 102, 204));    // blue
		m_keyword_format.setForeground(QColor(0, 136, 96));    // green/teal
		m_brace_format.setForeground(QColor(60, 60, 60));
	}
	m_keyword_format.setFontWeight(QFont::Bold);
	m_brace_format.setFontWeight(QFont::Bold);
}

void JsonHighlighter::highlightBlock(const QString& text) {
	static const QRegularExpression keyword_re(QStringLiteral("\\b(?:true|false|null)\\b"));
	static const QRegularExpression number_re(
	    QStringLiteral("(?<![\\w\"])-?(?:0|[1-9]\\d*)(?:\\.\\d+)?(?:[eE][+-]?\\d+)?\\b"));
	static const QRegularExpression brace_re(QStringLiteral("[\\{\\}\\[\\]]"));

	auto it = keyword_re.globalMatch(text);
	while (it.hasNext()) {
		const auto m = it.next();
		setFormat(m.capturedStart(), m.capturedLength(), m_keyword_format);
	}

	it = number_re.globalMatch(text);
	while (it.hasNext()) {
		const auto m = it.next();
		setFormat(m.capturedStart(), m.capturedLength(), m_number_format);
	}

	it = brace_re.globalMatch(text);
	while (it.hasNext()) {
		const auto m = it.next();
		setFormat(m.capturedStart(), m.capturedLength(), m_brace_format);
	}

	// Highlight JSON strings last so keywords/numbers inside quotes keep string/key color.
	static const QRegularExpression string_re(QStringLiteral("\"(?:\\\\.|[^\"\\\\])*\""));
	it = string_re.globalMatch(text);
	while (it.hasNext()) {
		const auto m     = it.next();
		const int  start = static_cast<int>(m.capturedStart());
		const int  len   = static_cast<int>(m.capturedLength());
		int        after = start + len;
		while (after < text.size() && text.at(after).isSpace()) {
			++after;
		}
		const bool is_key = (after < text.size() && text.at(after) == QLatin1Char(':'));
		setFormat(start, len, is_key ? m_key_format : m_string_format);
	}
}

class JsonCodeEditor final: public QPlainTextEdit {
public:
	explicit JsonCodeEditor(QWidget* parent = nullptr);

	void SetErrorLine(int line);
	int  LineNumberAreaWidth() const;
	void LineNumberAreaPaintEvent(QPaintEvent* event);

protected:
	void resizeEvent(QResizeEvent* event) override;

private:
	class LineNumberArea final: public QWidget {
	public:
		explicit LineNumberArea(JsonCodeEditor* editor) : QWidget(editor), m_editor(editor) {}
		QSize sizeHint() const override {
			return {m_editor->LineNumberAreaWidth(), 0};
		}

	protected:
		void paintEvent(QPaintEvent* event) override {
			m_editor->LineNumberAreaPaintEvent(event);
		}

	private:
		JsonCodeEditor* m_editor;
	};

	void UpdateLineNumberAreaWidth(int new_block_count);
	void UpdateLineNumberArea(const QRect& rect, int dy);
	void UpdateExtraSelections();

	LineNumberArea* m_line_number_area = nullptr;
	int             m_error_line       = 0;
};

JsonCodeEditor::JsonCodeEditor(QWidget* parent)
    : QPlainTextEdit(parent), m_line_number_area(new LineNumberArea(this)) {
	setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
	setLineWrapMode(QPlainTextEdit::NoWrap);
	setTabStopDistance(QFontMetricsF(font()).horizontalAdvance(QLatin1Char(' ')) * 2);
	const bool dark_theme = palette().color(QPalette::Base).lightness() < 128;
	new JsonHighlighter(document(), dark_theme);

	connect(this, &QPlainTextEdit::blockCountChanged, this,
	        &JsonCodeEditor::UpdateLineNumberAreaWidth);
	connect(this, &QPlainTextEdit::updateRequest, this, &JsonCodeEditor::UpdateLineNumberArea);
	UpdateLineNumberAreaWidth(0);
}

void JsonCodeEditor::SetErrorLine(int line) {
	m_error_line = line;
	UpdateExtraSelections();
	m_line_number_area->update();
}

int JsonCodeEditor::LineNumberAreaWidth() const {
	int digits = 1;
	int max    = qMax(1, blockCount());
	while (max >= 10) {
		max /= 10;
		++digits;
	}
	return 12 + fontMetrics().horizontalAdvance(QLatin1Char('9')) * digits;
}

void JsonCodeEditor::UpdateLineNumberAreaWidth(int /*new_block_count*/) {
	setViewportMargins(LineNumberAreaWidth(), 0, 0, 0);
}

void JsonCodeEditor::UpdateLineNumberArea(const QRect& rect, int dy) {
	if (dy != 0) {
		m_line_number_area->scroll(0, dy);
	} else {
		m_line_number_area->update(0, rect.y(), m_line_number_area->width(), rect.height());
	}
	if (rect.contains(viewport()->rect())) {
		UpdateLineNumberAreaWidth(0);
	}
}

void JsonCodeEditor::resizeEvent(QResizeEvent* event) {
	QPlainTextEdit::resizeEvent(event);
	const QRect cr = contentsRect();
	m_line_number_area->setGeometry(
	    QRect(cr.left(), cr.top(), LineNumberAreaWidth(), cr.height()));
}

void JsonCodeEditor::LineNumberAreaPaintEvent(QPaintEvent* event) {
	QPainter painter(m_line_number_area);
	QColor   gutter_bg = palette().color(QPalette::Base);
	gutter_bg          = gutter_bg.lightness() < 128 ? gutter_bg.lighter(115) : gutter_bg.darker(106);
	painter.fillRect(event->rect(), gutter_bg);

	QColor normal_fg = palette().color(QPalette::Text);
	normal_fg.setAlpha(130);
	const QColor error_fg(224, 82, 82);

	QTextBlock block        = firstVisibleBlock();
	int        block_number = block.blockNumber();
	int        top    = qRound(blockBoundingGeometry(block).translated(contentOffset()).top());
	int        bottom = top + qRound(blockBoundingRect(block).height());

	while (block.isValid() && top <= event->rect().bottom()) {
		if (block.isVisible() && bottom >= event->rect().top()) {
			const int line_number = block_number + 1;
			const bool is_error   = (line_number == m_error_line);
			painter.setPen(is_error ? error_fg : normal_fg);
			auto f = font();
			f.setBold(is_error);
			painter.setFont(f);
			painter.drawText(0, top, m_line_number_area->width() - 6, fontMetrics().height(),
			                 Qt::AlignRight | Qt::AlignVCenter, QString::number(line_number));
		}
		block        = block.next();
		top          = bottom;
		bottom       = top + qRound(blockBoundingRect(block).height());
		++block_number;
	}
}

void JsonCodeEditor::UpdateExtraSelections() {
	QList<QTextEdit::ExtraSelection> selections;
	if (m_error_line > 0) {
		const QTextBlock block = document()->findBlockByNumber(m_error_line - 1);
		if (block.isValid()) {
			QTextEdit::ExtraSelection selection;
			selection.format.setBackground(QColor(217, 83, 79, 55));
			selection.format.setForeground(QColor(255, 110, 110));
			selection.format.setProperty(QTextFormat::FullWidthSelection, true);
			selection.cursor = QTextCursor(block);
			selection.cursor.clearSelection();
			selections.append(selection);
		}
	}
	setExtraSelections(selections);
}

namespace {

void ShowMods(QListWidget* list, const QJsonDocument& document, bool checkable) {
	list->clear();
	for (const auto& value: document.object().value(QStringLiteral("mods")).toArray()) {
		const auto mod  = value.toObject();
		auto*      item = new QListWidgetItem(mod.value(QStringLiteral("name")).toString(), list);
		if (checkable) {
			item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
			item->setCheckState(mod.value(QStringLiteral("enabled")).toBool(true) ? Qt::Checked
			                                                                      : Qt::Unchecked);
		}
	}
}

QLabel* StatusLabel(QWidget* parent) {
	auto* label = new QLabel(parent);
	label->setWordWrap(true);
	label->setTextFormat(Qt::PlainText);
	return label;
}

} // namespace

PatchesDialog::PatchesDialog(const Configuration& game, QWidget* parent)
    : QDialog(parent), m_game_name(game.name), m_title_id(game.title_id.trimmed().toUpper()),
      m_version(game.gameVersion),
      m_process(QFileInfo(game.elf.isEmpty() ? QStringLiteral("eboot.bin") : game.elf).fileName()) {
	setAttribute(Qt::WA_DeleteOnClose);
	setWindowTitle(tr("Cheats and patches (experimental) - %1").arg(game.name));
	resize(800, 640);

	auto* layout     = new QVBoxLayout(this);
	auto* game_label = StatusLabel(this);
	game_label->setText(tr("%1 · Installed version: %2")
	                        .arg(m_title_id, m_version.isEmpty() ? tr("Unknown") : m_version));
	layout->addWidget(game_label);
	m_tabs = new QTabWidget(this);
	layout->addWidget(m_tabs);

	auto* remote        = new QWidget(m_tabs);
	auto* remote_layout = new QVBoxLayout(remote);
	m_tabs->addTab(remote, tr("Remote"));
	auto* credits = new QLabel(
	    tr("Patches and cheats by <a "
		   "href=\"https://github.com/KytyPS5/KytyPS5-Modules\">KytyPS5-Modules"
		   "</a> and <a href=\"https://github.com/TeeKay87/HEN-Cheats-Collection\">TeeKay87 / HEN "
		   "Cheats Collection</a> and their contributors."),
	    remote);
	credits->setOpenExternalLinks(true);
	credits->setWordWrap(true);
	remote_layout->addWidget(credits);
	auto* support = StatusLabel(remote);
	support->setText(tr("Select a file to preview its cheats."));
	remote_layout->addWidget(support);
	auto* split = new QSplitter(Qt::Vertical, remote);
	m_files     = new QTreeWidget(split);
	m_files->setHeaderLabels({tr("Version"), tr("Type"), tr("Name")});
	m_files->setRootIsDecorated(false);
	m_files->setSelectionMode(QAbstractItemView::SingleSelection);
	m_files->header()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
	m_files->header()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
	m_files->header()->setSectionResizeMode(2, QHeaderView::Stretch);
	m_preview = new QListWidget(split);
	remote_layout->addWidget(split, 1);
	m_remote_status  = StatusLabel(remote);
	m_preview_status = StatusLabel(remote);
	remote_layout->addWidget(m_remote_status);
	remote_layout->addWidget(m_preview_status);
	auto* remote_buttons = new QDialogButtonBox(remote);
	m_refresh            = remote_buttons->addButton(tr("Refresh"), QDialogButtonBox::ActionRole);
	m_import = remote_buttons->addButton(tr("Import to Local"), QDialogButtonBox::ActionRole);
	m_import->setEnabled(false);
	remote_layout->addWidget(remote_buttons);

	auto* local        = new QWidget(m_tabs);
	auto* local_layout = new QVBoxLayout(local);
	m_tabs->addTab(local, tr("Local"));
	m_patches = new QListWidget(local);
	m_status  = StatusLabel(local);
	local_layout->addWidget(m_patches, 1);
	local_layout->addWidget(m_status);
	auto* selection   = new QDialogButtonBox(local);
	auto* disable_all = selection->addButton(tr("Disable all"), QDialogButtonBox::ActionRole);
	auto* enable_all  = selection->addButton(tr("Enable all"), QDialogButtonBox::ActionRole);
	local_layout->addWidget(selection);
	auto* local_buttons = new QDialogButtonBox(local);
	auto* reload        = local_buttons->addButton(tr("Reload"), QDialogButtonBox::ActionRole);
	m_apply = local_buttons->addButton(tr("Apply selection"), QDialogButtonBox::ActionRole);
	local_layout->addWidget(local_buttons);
	auto set_all = [this](Qt::CheckState state) {
		for (int i = 0; i < m_patches->count(); ++i)
		{
			m_patches->item(i)->setCheckState(state);
		}
	};
	connect(enable_all, &QPushButton::clicked, this, [set_all] { set_all(Qt::Checked); });
	connect(disable_all, &QPushButton::clicked, this, [set_all] { set_all(Qt::Unchecked); });
	connect(m_patches, &QListWidget::itemDoubleClicked, this,
	        &PatchesDialog::OpenLocalPatchInEditor);

	m_create_tab              = new QWidget(m_tabs);
	auto* create_patch_layout = new QVBoxLayout(m_create_tab);
	m_tabs->addTab(m_create_tab, tr("Create Patch"));
	auto* editor_hint = StatusLabel(m_create_tab);
	editor_hint->setText(
	    tr("Edit the patch JSON below. Syntax and basic structure are checked as you type."));
	create_patch_layout->addWidget(editor_hint);
	m_editor = new JsonCodeEditor(m_create_tab);
	create_patch_layout->addWidget(m_editor, 1);
	m_editor_status = StatusLabel(m_create_tab);
	create_patch_layout->addWidget(m_editor_status);
	auto* create_buttons = new QDialogButtonBox(m_create_tab);
	auto* open_external =
	    create_buttons->addButton(tr("Open in External Editor"), QDialogButtonBox::ActionRole);
	auto* reset_patch = create_buttons->addButton(tr("Reset"), QDialogButtonBox::ActionRole);
	auto* save_patch  = create_buttons->addButton(tr("Save"), QDialogButtonBox::ActionRole);
	create_patch_layout->addWidget(create_buttons);
	connect(m_editor, &QPlainTextEdit::textChanged, this, &PatchesDialog::ValidatePatchEditor);
	connect(open_external, &QPushButton::clicked, this, &PatchesDialog::OpenInExternalEditor);
	connect(reset_patch, &QPushButton::clicked, this, &PatchesDialog::ResetPatchEditor);
	connect(save_patch, &QPushButton::clicked, this, &PatchesDialog::SavePatchEditor);

	auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
	layout->addWidget(buttons);
	connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::close);
	connect(reload, &QPushButton::clicked, this, &PatchesDialog::Load);
	connect(m_apply, &QPushButton::clicked, this, &PatchesDialog::Save);
	connect(m_refresh, &QPushButton::clicked, this, &PatchesDialog::LoadRemote);
	connect(m_import, &QPushButton::clicked, this, &PatchesDialog::ImportRemote);
	connect(m_files, &QTreeWidget::currentItemChanged, this, &PatchesDialog::PreviewRemote);

	m_repository = new Cheats::CheatRepository(this);
	connect(
	    m_repository, &Cheats::CheatRepository::CatalogLoaded, this,
	    [this](QList<Cheats::RemoteFile> files, const QString& error) {
		    std::stable_sort(files.begin(), files.end(), [this](const auto& a, const auto& b) {
			    return (a.version == m_version) > (b.version == m_version);
		    });
		    m_remote_files = std::move(files);
		    for (qsizetype index = 0; index < m_remote_files.size(); ++index) {
			    const auto& file = m_remote_files[index];
			    auto*       item = new QTreeWidgetItem(
			        m_files, {file.version == m_version ? tr("%1 (installed)").arg(file.version)
					                                    : file.version,
					          file.kind, file.name});
			    item->setData(0, Qt::UserRole, index);
			    for (int column = 0; column < 3; ++column) {
				    item->setToolTip(column, file.title);
			    }
		    }
		    auto status =
		        m_remote_files.isEmpty() && error.isEmpty()
		            ? tr("No remote cheats found for %1.").arg(m_title_id)
		            : tr("%1 remote file(s) for %2.").arg(m_remote_files.size()).arg(m_title_id);
		    if (!error.isEmpty()) {
			    status = tr("%1\nCould not load the complete collection: %2\nUse Refresh to retry.")
			                 .arg(status, error);
		    }
		    m_remote_status->setText(status);
		    m_refresh->setEnabled(true);
	    });
	connect(
	    m_repository, &Cheats::CheatRepository::FileLoaded, this,
	    [this](const QByteArray& data, QString error) {
		    if (error.isEmpty()) {
			    error = Cheats::ParseDocument(data, &m_remote_document);
		    }
		    if (!error.isEmpty()) {
			    m_preview_status->setText(
			        tr("Could not preview this file: %1\nSelect another file or refresh to retry.")
			            .arg(error));
			    return;
		    }
		    ShowMods(m_preview, m_remote_document, false);
		    error = Cheats::ValidateImport(m_remote_document, m_title_id, m_version, m_process);
		    const auto  root = m_remote_document.object();
		    QStringList creators;
		    for (const auto& value: root.value(QStringLiteral("credits")).toArray()) {
			    if (value.isString()) {
				    creators.append(value.toString());
			    }
		    }
		    const auto metadata =
		        tr("%1\nCredits: %2 · Version: %3")
		            .arg(root.value(QStringLiteral("name")).toString(),
		                 creators.isEmpty() ? root.value(QStringLiteral("author")).toString()
		                                    : creators.join(QStringLiteral(", ")),
		                 root.value(QStringLiteral("version")).toString());
		    m_preview_status->setText(
		        metadata + QStringLiteral("\n\n") +
		        (error.isEmpty() ? tr("Import to Local, then select the cheats to enable. Changes "
		                              "take effect on the next game launch.")
		                         : error));
		    m_import->setEnabled(error.isEmpty());
	    });
	Load();
	LoadRemote();
	ResetPatchEditor();
}

void PatchesDialog::Load() {
	m_patches->clear();
	m_local_data.clear();
	m_local_document = {};
	m_local_readable = false;
	m_apply->setEnabled(false);
	const auto path = Cheats::PlanPath(m_title_id);
	if (path.isEmpty()) {
		m_status->setText(tr("Unsupported title ID."));
		return;
	}
	QFile file(path);
	if (!file.exists()) {
		m_local_readable = true;
		m_status->setText(tr("No local cheat file: %1").arg(path));
		return;
	}
	if (!file.open(QIODevice::ReadOnly)) {
		m_status->setText(tr("Could not read cheat file: %1").arg(file.errorString()));
		return;
	}
	m_local_data = file.readAll();
	if (file.error() != QFile::NoError) {
		m_status->setText(tr("Could not read cheat file: %1").arg(file.errorString()));
		return;
	}
	m_local_readable = true;
	const auto error = Cheats::ParseDocument(m_local_data, &m_local_document);
	if (!error.isEmpty()) {
		m_status->setText(tr("%1\n%2").arg(error, path));
		return;
	}
	ShowMods(m_patches, m_local_document, true);
	m_apply->setEnabled(m_patches->count() > 0);
	m_status->setText(tr("Loaded %1 cheat(s) from %2.").arg(m_patches->count()).arg(path));
}

void PatchesDialog::Save() {
	QList<bool> enabled;
	for (int index = 0; index < m_patches->count(); ++index) {
		enabled.append(m_patches->item(index)->checkState() == Qt::Checked);
	}
	const auto document = Cheats::WithSelection(m_local_document, enabled);
	const auto error = Cheats::SaveDocument(Cheats::PlanPath(m_title_id), document, m_local_data);
	if (!error.isEmpty()) {
		m_status->setText(error);
		return;
	}
	m_local_document = document;
	m_local_data     = document.toJson();
	m_status->setText(tr("Cheat selection saved. Changes take effect on the next game launch."));
}

void PatchesDialog::LoadRemote() {
	m_repository->CancelFetch();
	m_files->clear();
	m_remote_files.clear();
	m_preview->clear();
	m_remote_document = {};
	m_import->setEnabled(false);
	m_refresh->setEnabled(false);
	m_preview_status->clear();
	m_remote_status->setText(tr("Loading remote cheats…"));
	m_repository->Load(m_title_id);
}

void PatchesDialog::PreviewRemote() {
	m_repository->CancelFetch();
	m_preview->clear();
	m_remote_document = {};
	m_import->setEnabled(false);
	m_preview_status->clear();
	const auto* item = m_files->currentItem();
	if (item == nullptr) {
		return;
	}
	const auto index = item->data(0, Qt::UserRole).toInt();
	if (index < 0 || index >= m_remote_files.size()) {
		return;
	}
	m_preview_status->setText(tr("Loading cheat preview…"));
	m_repository->Fetch(m_remote_files[index]);
}

void PatchesDialog::ImportRemote() {
	const auto error = Cheats::ValidateImport(m_remote_document, m_title_id, m_version, m_process);
	if (!error.isEmpty()) {
		m_preview_status->setText(error);
		return;
	}
	if (!m_local_readable) {
		m_preview_status->setText(
		    tr("Could not read the local cheat file. Open Local and reload it before importing."));
		return;
	}
	const auto path     = Cheats::PlanPath(m_title_id);
	auto       document = Cheats::Merge({}, m_remote_document, m_process);
	if (QFile::exists(path)) {
		const auto  merged = Cheats::Merge(m_local_document, m_remote_document, m_process);
		QMessageBox box(
		    QMessageBox::Question, tr("Import to Local"),
		    tr("A local cheat file for %1 exists. Imported cheats will start unchecked.")
		        .arg(m_title_id),
		    QMessageBox::Cancel, this);
		const auto* replace = box.addButton(tr("Replace"), QMessageBox::DestructiveRole);
		const auto* keep    = merged == document
		                          ? nullptr
		                          : box.addButton(tr("Keep other cheats"), QMessageBox::AcceptRole);
		box.setDefaultButton(QMessageBox::Cancel);
		box.exec();
		if (keep != nullptr && box.clickedButton() == keep) {
			document = merged;
		} else if (box.clickedButton() != replace) {
			return;
		}
	}
	const auto save_error = Cheats::SaveDocument(path, document, m_local_data);
	if (!save_error.isEmpty()) {
		m_preview_status->setText(save_error);
		return;
	}
	Load();
	m_status->setText(
	    tr("Imported %1 cheat(s). Select cheats and apply your selection for the next game launch.")
	        .arg(m_remote_document.object().value(QStringLiteral("mods")).toArray().size()));
	m_tabs->setCurrentIndex(1);
}

void PatchesDialog::OpenLocalPatchInEditor(QListWidgetItem* item) {
	if (item == nullptr || !m_local_document.isObject()) {
		return;
	}
	const auto json_text =
	    m_local_data.trimmed().isEmpty()
	        ? QString::fromUtf8(m_local_document.toJson(QJsonDocument::Indented))
	        : QString::fromUtf8(m_local_data);
	m_editor->setPlainText(json_text);
	m_tabs->setCurrentWidget(m_create_tab);

	const auto mod_name = item->text();
	if (!mod_name.isEmpty()) {
		const auto serialized =
		    QString::fromUtf8(QJsonDocument(QJsonArray {mod_name}).toJson(QJsonDocument::Compact));
		const auto search_term =
		    serialized.size() >= 2 ? serialized.mid(1, serialized.size() - 2) : QString {};
		if (search_term.isEmpty() || !m_editor->find(search_term)) {
			m_editor->moveCursor(QTextCursor::Start);
		}
	}
	m_editor->setFocus();
}

void PatchesDialog::OpenInExternalEditor() {
	QJsonDocument document;
	QString       id = m_title_id;
	const auto    editor_bytes = m_editor->toPlainText().toUtf8();
	if (Cheats::ValidateJsonSyntax(editor_bytes, &document).isEmpty()) {
		const auto doc_id =
		    document.object().value(QStringLiteral("id")).toString().trimmed().toUpper();
		if (!doc_id.isEmpty()) {
			id = doc_id;
		}
	}
	static const QRegularExpression safe_id_pattern(QStringLiteral("\\A[A-Za-z0-9._-]+\\z"));
	if (id.isEmpty() || id == QStringLiteral(".") || id == QStringLiteral("..") ||
	    !safe_id_pattern.match(id).hasMatch()) {
		QMessageBox::warning(this, tr("Open in External Editor"),
		                     tr("Invalid game ID \"%1\" for the output filename.").arg(id));
		return;
	}

	const auto path = Cheats::IsSupportedTitleId(id)
	                      ? Cheats::PlanPath(id)
	                      : QDir(QCoreApplication::applicationDirPath())
	                            .filePath(QStringLiteral("_Patches/%1.json").arg(id));

	const bool is_valid_patch =
	    Cheats::ValidateJsonSyntax(editor_bytes, &document).isEmpty() &&
	    Cheats::ValidatePatchContent(document).isEmpty();

	auto write_temp_file = [&]() -> QString {
		QTemporaryFile temp(
		    QDir::temp().filePath(QStringLiteral("kyty_%1_XXXXXX.json").arg(id)));
		temp.setAutoRemove(false);
		if (!temp.open() || temp.write(editor_bytes) != editor_bytes.size()) {
			QMessageBox::warning(
			    this, tr("Open in External Editor"),
			    tr("Could not create temporary patch file:\n%1").arg(temp.errorString()));
			return {};
		}
		const auto temp_path = temp.fileName();
		temp.close();
		return temp_path;
	};

	auto write_active_file = [&]() -> bool {
		if (!QDir().mkpath(QFileInfo(path).absolutePath())) {
			QMessageBox::warning(this, tr("Open in External Editor"),
			                     tr("Could not create the local patches directory."));
			return false;
		}
		QSaveFile output(path);
		if (!output.open(QIODevice::WriteOnly) ||
		    output.write(editor_bytes) != editor_bytes.size() || !output.commit()) {
			QMessageBox::warning(this, tr("Open in External Editor"),
			                     tr("Could not save patch file:\n%1").arg(output.errorString()));
			return false;
		}
		m_editor->document()->setModified(false);
		if (id.compare(m_title_id, Qt::CaseInsensitive) == 0) {
			Load();
		}
		return true;
	};

	QString target_path = path;
	if (!QFile::exists(path)) {
		if (is_valid_patch) {
			if (!write_active_file()) {
				return;
			}
		} else {
			target_path = write_temp_file();
			if (target_path.isEmpty()) {
				return;
			}
		}
	} else if (m_editor->document()->isModified()) {
		bool differs_from_disk = true;
		{
			QFile disk_file(path);
			if (disk_file.open(QIODevice::ReadOnly)) {
				differs_from_disk = (disk_file.readAll() != editor_bytes);
				disk_file.close();
			}
		}
		if (differs_from_disk) {
			QMessageBox box(
			    QMessageBox::Question, tr("Open in External Editor"),
			    is_valid_patch
			        ? tr("The editor has unsaved changes and a patch file already exists at:\n%1\n\n"
			             "How would you like to open it?")
			              .arg(QDir::toNativeSeparators(path))
			        : tr("The editor contains an incomplete or invalid patch draft, and a patch "
			             "file already exists at:\n%1\n\nOpen a temporary copy of the draft or "
			             "open the existing file?")
			              .arg(QDir::toNativeSeparators(path)),
			    QMessageBox::Cancel, this);
			auto* temp_btn =
			    box.addButton(tr("Open Temporary Copy"), QMessageBox::AcceptRole);
			auto* save_btn =
			    is_valid_patch ? box.addButton(tr("Save and Open"), QMessageBox::DestructiveRole)
			                   : nullptr;
			auto* disk_btn = box.addButton(tr("Open Existing File"), QMessageBox::ActionRole);
			box.setDefaultButton(temp_btn);
			box.exec();

			if (save_btn != nullptr && box.clickedButton() == save_btn) {
				if (!write_active_file()) {
					return;
				}
			} else if (box.clickedButton() == temp_btn) {
				target_path = write_temp_file();
				if (target_path.isEmpty()) {
					return;
				}
			} else if (box.clickedButton() != disk_btn) {
				return;
			}
		}
	}

	if (!QDesktopServices::openUrl(QUrl::fromLocalFile(target_path))) {
		QMessageBox::warning(
		    this, tr("Open in External Editor"),
		    tr("Could not open %1 with the system default editor.")
		        .arg(QDir::toNativeSeparators(target_path)));
		return;
	}
	m_editor_status->setStyleSheet({});
	m_editor_status->setText(
	    target_path == path
	        ? tr("Opened %1 in external editor. Use Reload in Local after saving external changes.")
	              .arg(QDir::toNativeSeparators(target_path))
	        : tr("Opened temporary copy %1 in external editor.")
	              .arg(QDir::toNativeSeparators(target_path)));
}

void PatchesDialog::ResetPatchEditor() {
	m_editor->setPlainText(
	    Cheats::CreateTemplateJson(m_game_name, m_title_id, m_version, m_process));
}

void PatchesDialog::ValidatePatchEditor() {
	QJsonDocument document;
	int           error_line = 0;
	const auto    error =
	    Cheats::ValidateJsonSyntax(m_editor->toPlainText().toUtf8(), &document, &error_line);
	m_editor->SetErrorLine(error_line);
	if (!error.isEmpty()) {
		m_editor_status->setStyleSheet(QStringLiteral("color: #d9534f;"));
		m_editor_status->setText(error);
		return;
	}

	const auto root = document.object();
	if (root.value(QStringLiteral("id")).toString().trimmed().isEmpty()) {
		m_editor_status->setStyleSheet(QStringLiteral("color: #d99b26;"));
		m_editor_status->setText(tr("Valid JSON, but the \"id\" field is empty."));
		return;
	}
	const auto mods = root.value(QStringLiteral("mods"));
	if (!mods.isArray() || mods.toArray().isEmpty()) {
		m_editor_status->setStyleSheet(QStringLiteral("color: #d99b26;"));
		m_editor_status->setText(tr("Valid JSON (note: \"mods\" array is missing or empty)."));
		return;
	}
	m_editor_status->setStyleSheet({});
	m_editor_status->setText(tr("Valid JSON."));
}

void PatchesDialog::SavePatchEditor() {
	const auto    text = m_editor->toPlainText().toUtf8();
	QJsonDocument document;
	const auto    error = Cheats::ValidateJsonSyntax(text, &document);
	if (!error.isEmpty()) {
		ValidatePatchEditor();
		QMessageBox::warning(this, tr("Create Patch"),
		                     tr("Cannot save invalid JSON:\n%1").arg(error));
		m_editor->setFocus();
		return;
	}
	const auto content_error = Cheats::ValidatePatchContent(document);
	if (!content_error.isEmpty()) {
		m_editor_status->setStyleSheet(QStringLiteral("color: #d99b26;"));
		m_editor_status->setText(content_error);
		QMessageBox::warning(
		    this, tr("Create Patch"),
		    tr("Cannot save incomplete or invalid patch:\n%1").arg(content_error));
		m_editor->setFocus();
		return;
	}

	auto id = document.object().value(QStringLiteral("id")).toString().trimmed().toUpper();
	if (id.isEmpty()) {
		id = m_title_id;
	}
	static const QRegularExpression safe_id_pattern(QStringLiteral("\\A[A-Za-z0-9._-]+\\z"));
	if (id.isEmpty() || id == QStringLiteral(".") || id == QStringLiteral("..") ||
	    !safe_id_pattern.match(id).hasMatch()) {
		QMessageBox::warning(this, tr("Create Patch"),
		                     tr("Invalid game ID \"%1\" for the output filename.").arg(id));
		m_editor->setFocus();
		return;
	}

	const auto path = Cheats::IsSupportedTitleId(id)
	                      ? Cheats::PlanPath(id)
	                      : QDir(QCoreApplication::applicationDirPath())
	                            .filePath(QStringLiteral("_Patches/%1.json").arg(id));

	QByteArray output_data = text;
	if (QFile::exists(path)) {
		QFile         existing_file(path);
		QByteArray    existing_bytes;
		QJsonDocument existing_doc;
		bool          can_merge = false;
		if (existing_file.open(QIODevice::ReadOnly)) {
			existing_bytes = existing_file.readAll();
			can_merge      = existing_file.error() == QFile::NoError &&
			            Cheats::ValidateJsonSyntax(existing_bytes, &existing_doc).isEmpty();
			existing_file.close();
		}

		QMessageBox box(
		    QMessageBox::Question, tr("Create Patch"),
		    can_merge
		        ? tr("A patch file already exists at:\n%1\n\nMerge mods into the existing file or "
		             "replace it?")
		              .arg(path)
		        : tr("A patch file already exists at:\n%1\n\nOverwrite it?").arg(path),
		    QMessageBox::Cancel, this);
		auto* merge_btn =
		    can_merge ? box.addButton(tr("Merge"), QMessageBox::AcceptRole) : nullptr;
		auto* replace_btn = box.addButton(tr("Replace"), QMessageBox::DestructiveRole);
		box.setDefaultButton(merge_btn != nullptr ? merge_btn : replace_btn);
		box.exec();

		if (merge_btn != nullptr && box.clickedButton() == merge_btn) {
			QFile check_file(path);
			if (!check_file.open(QIODevice::ReadOnly) || check_file.error() != QFile::NoError ||
			    check_file.readAll() != existing_bytes) {
				QMessageBox::warning(
				    this, tr("Create Patch"),
				    tr("The patch file changed on disk while this dialog was open. Please reload "
				       "before merging."));
				return;
			}
			output_data = Cheats::MergePatchMods(existing_doc, document).toJson(QJsonDocument::Indented);
		} else if (box.clickedButton() != replace_btn) {
			return;
		}
	}

	if (!QDir().mkpath(QFileInfo(path).absolutePath())) {
		QMessageBox::warning(this, tr("Create Patch"),
		                     tr("Could not create the local patches directory."));
		return;
	}
	QSaveFile output(path);
	if (!output.open(QIODevice::WriteOnly) || output.write(output_data) != output_data.size() ||
	    !output.commit()) {
		QMessageBox::warning(this, tr("Create Patch"),
		                     tr("Could not save patch file:\n%1").arg(output.errorString()));
		return;
	}

	m_editor_status->setStyleSheet({});
	m_editor_status->setText(tr("Saved to %1").arg(path));
	if (id.compare(m_title_id, Qt::CaseInsensitive) == 0) {
		Load();
	}
}
