#include "cheatFile.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSet>
#include <QXmlStreamReader>

extern "C" {
#include <libavutil/aes.h>
#include <libavutil/mem.h>
}

namespace Cheats {

namespace {

QString Tr(const char* text) {
	return QCoreApplication::translate("Cheats", text);
}

QString EscapeJsonString(const QString& value) {
	const auto serialized = QJsonDocument(QJsonArray {value}).toJson(QJsonDocument::Compact);
	// QJsonDocument serializes ["..."], so strip the outer brackets.
	if (serialized.size() >= 2) {
		return QString::fromUtf8(serialized.mid(1, serialized.size() - 2));
	}
	return QStringLiteral("\"\"");
}

QString ValidateDocument(const QJsonDocument& document) {
	if (!document.isObject()) {
		return Tr("Invalid cheat JSON.");
	}
	const auto mods = document.object().value(QStringLiteral("mods"));
	if (!mods.isArray()) {
		return Tr("Cheat JSON has no \"mods\" array.");
	}
	for (const auto& value: mods.toArray()) {
		const auto mod     = value.toObject();
		const auto name    = mod.value(QStringLiteral("name"));
		const auto enabled = mod.value(QStringLiteral("enabled"));
		if (!value.isObject() || !name.isString() || name.toString().isEmpty() ||
		    (!enabled.isUndefined() && !enabled.isBool())) {
			return Tr("Invalid cheat entry.");
		}
	}
	return {};
}

QString ValidateMods(const QJsonArray& mods, bool reject_unsupported_addressing) {
	if (mods.isEmpty()) {
		return Tr("The cheat file contains no cheats.");
	}
	static const QRegularExpression offset_pattern(
	    QStringLiteral("\\A(?:0[xX])?[0-9a-fA-F]{1,16}\\z"));
	static const QRegularExpression bytes_pattern(QStringLiteral("\\A(?:[0-9a-fA-F]{2})+\\z"));
	for (const auto& value: mods) {
		const auto mod    = value.toObject();
		const auto memory = mod.value(QStringLiteral("memory"));
		if (reject_unsupported_addressing && mod.contains(QStringLiteral("module_name"))) {
			return Tr("This JSON uses module-specific cheats, which are not supported yet.");
		}
		if (!memory.isArray() || memory.toArray().isEmpty()) {
			return Tr("Unsupported memory entries in cheat \"%1\".")
			    .arg(mod.value(QStringLiteral("name")).toString());
		}
		for (const auto& entry: memory.toArray()) {
			const auto write    = entry.toObject();
			const auto offset   = write.value(QStringLiteral("offset")).toString();
			const auto off      = write.value(QStringLiteral("off")).toString();
			const auto on       = write.value(QStringLiteral("on")).toString();
			const auto absolute = write.value(QStringLiteral("absolute"));
			const auto expected = write.value(QStringLiteral("expected"));
			if (reject_unsupported_addressing &&
			    ((!absolute.isUndefined() && (!absolute.isBool() || absolute.toBool())) ||
			     (!expected.isUndefined() &&
			      (!expected.isString() ||
			       expected.toString().compare(off, Qt::CaseInsensitive) != 0)) ||
			     write.contains(QStringLiteral("section")) ||
			     write.contains(QStringLiteral("sectionName")) ||
			     write.contains(QStringLiteral("sectionProtection")) ||
			     write.contains(QStringLiteral("logicalOffset")) ||
			     write.contains(QStringLiteral("sectionOffset")))) {
				return Tr(
				    "This cheat file uses memory addressing features that are not supported yet.");
			}
			if (!entry.isObject() || !offset_pattern.match(offset).hasMatch() ||
			    !bytes_pattern.match(off).hasMatch() || !bytes_pattern.match(on).hasMatch() ||
			    off.size() != on.size()) {
				return Tr("Unsupported memory entries in cheat \"%1\".")
				    .arg(mod.value(QStringLiteral("name")).toString());
			}
		}
	}
	return {};
}

// MC4 is base64 of AES-256-CBC with a fixed key and IV. The XML reader stops at the root end tag,
// before the padding.
void Decrypt(QByteArray* data) {
	static const uint8_t key[] = "304c6528f659c766110239a51cl5dd9c";
	uint8_t              iv[]  = "u@}kzW2u[u(8DWar";
	*data                      = QByteArray::fromBase64(*data);
	auto* aes                  = av_aes_alloc();
	auto* blocks               = reinterpret_cast<uint8_t*>(data->data());
	av_aes_init(aes, key, 256, 1);
	av_aes_crypt(aes, blocks, blocks, static_cast<int>(data->size() / 16), iv, 1);
	av_free(aes);
}

} // namespace

QString ConvertTrainer(QByteArray* data, bool encrypted) {
	if (encrypted) {
		Decrypt(data);
	}
	QXmlStreamReader xml(*data);
	if (!xml.readNextStartElement() || xml.name() != u"Trainer") {
		return Tr("Invalid cheat XML.");
	}
	const auto trainer = xml.attributes();
	QJsonArray mods;
	while (xml.readNextStartElement()) {
		if (xml.name() != u"Cheat") {
			xml.skipCurrentElement();
			continue;
		}
		QJsonObject mod {{QStringLiteral("name"), xml.attributes().value(u"Text").toString()}};
		QJsonArray  memory;
		while (xml.readNextStartElement()) {
			QJsonObject write;
			while (xml.readNextStartElement()) {
				const auto field = xml.name().toString();
				auto       value = xml.readElementText().trimmed();
				if (field == u"Offset") {
					write.insert(QStringLiteral("offset"), value);
				} else if (field == u"ValueOn") {
					write.insert(QStringLiteral("on"), value.remove(QLatin1Char('-')));
				} else if (field == u"ValueOff") {
					write.insert(QStringLiteral("off"), value.remove(QLatin1Char('-')));
				} else if (field == u"Section" && value != u"0") {
					// Section-relative and absolute writes are rejected on import.
					write.insert(QStringLiteral("section"), value);
				} else if (field == u"Absolute") {
					write.insert(QStringLiteral("absolute"), true);
				}
			}
			memory.append(write);
		}
		mod.insert(QStringLiteral("memory"), memory);
		mods.append(mod);
	}
	if (xml.hasError()) {
		return Tr("Invalid cheat XML.");
	}
	const QJsonObject root {
	    {QStringLiteral("name"), trainer.value(u"Game").toString()},
	    {QStringLiteral("id"), trainer.value(u"Cusa").toString()},
	    {QStringLiteral("version"), trainer.value(u"Version").toString()},
	    {QStringLiteral("process"), trainer.value(u"Process").toString()},
	    {QStringLiteral("credits"), QJsonArray {trainer.value(u"Moder").toString()}},
	    {QStringLiteral("mods"), mods}};
	*data = QJsonDocument(root).toJson();
	return {};
}

bool IsSupportedTitleId(const QString& title_id) {
	static const QRegularExpression pattern(QStringLiteral("\\APPSA[0-9]{5}\\z"));
	return pattern.match(title_id.trimmed().toUpper()).hasMatch();
}

QString PlanPath(const QString& title_id) {
	if (!IsSupportedTitleId(title_id)) {
		return {};
	}
	return QDir(QCoreApplication::applicationDirPath())
	    .filePath(QStringLiteral("_Patches/%1.json").arg(title_id.trimmed().toUpper()));
}

QString ParseDocument(const QByteArray& data, QJsonDocument* document) {
	const auto parsed = QJsonDocument::fromJson(data);
	const auto error  = ValidateDocument(parsed);
	*document         = error.isEmpty() ? parsed : QJsonDocument();
	return error;
}

QString ValidateImport(const QJsonDocument& document, const QString& title_id,
                       const QString& version, const QString& process) {
	const auto parse_error = ValidateDocument(document);
	if (!parse_error.isEmpty()) {
		return parse_error;
	}
	const auto root = document.object();
	if (!IsSupportedTitleId(title_id) ||
	    root.value(QStringLiteral("id"))
	            .toString()
	            .compare(title_id.trimmed(), Qt::CaseInsensitive) != 0) {
		return Tr("The cheat file does not match this game's title ID.");
	}
	if (version.isEmpty() || root.value(QStringLiteral("version")).toString() != version) {
		return Tr("The cheat file does not match this game's version (%1).").arg(version);
	}
	const auto doc_process = root.value(QStringLiteral("process"));
	if (process.isEmpty() || (!doc_process.isUndefined() &&
	                          doc_process.toString().compare(process, Qt::CaseInsensitive) != 0)) {
		return Tr("The cheat file does not match this game's executable (%1).").arg(process);
	}
	const auto mods = root.value(QStringLiteral("mods")).toArray();
	if (root.contains(QStringLiteral("master"))) {
		return Tr("This JSON uses master codes, which are not supported yet.");
	}
	return ValidateMods(mods, true);
}

QJsonDocument WithSelection(const QJsonDocument& document, const QList<bool>& enabled) {
	auto root = document.object();
	auto mods = root.value(QStringLiteral("mods")).toArray();
	if (mods.size() != enabled.size()) {
		return {};
	}
	for (qsizetype index = 0; index < mods.size(); ++index) {
		auto mod = mods[index].toObject();
		mod.insert(QStringLiteral("enabled"), enabled[index]);
		mods[index] = mod;
	}
	root.insert(QStringLiteral("mods"), mods);
	return QJsonDocument(root);
}

QJsonDocument Merge(const QJsonDocument& local, const QJsonDocument& imported,
                    const QString& process) {
	auto          root = imported.object();
	QJsonArray    mods;
	QSet<QString> names;
	for (const auto& value: root.value(QStringLiteral("mods")).toArray()) {
		auto mod = value.toObject();
		names.insert(mod.value(QStringLiteral("name")).toString());
		mod.insert(QStringLiteral("enabled"), false);
		mods.append(mod);
	}
	qsizetype kept = 0;
	if (ValidateImport(local, root.value(QStringLiteral("id")).toString(),
	                   root.value(QStringLiteral("version")).toString(), process)
	        .isEmpty()) {
		for (const auto& mod: local.object().value(QStringLiteral("mods")).toArray()) {
			if (!names.contains(mod.toObject().value(QStringLiteral("name")).toString())) {
				mods.insert(kept++, mod);
			}
		}
	}
	root.insert(QStringLiteral("mods"), mods);
	root.insert(QStringLiteral("process"), process);
	return QJsonDocument(root);
}

QString SaveDocument(const QString& path, const QJsonDocument& document,
                     const QByteArray& expected_data) {
	if (path.isEmpty() || !document.isObject()) {
		return Tr("Invalid cheat file.");
	}
	QFile input(path);
	if (input.exists()) {
		if (!input.open(QIODevice::ReadOnly)) {
			return Tr("Could not read cheat file: %1").arg(input.errorString());
		}
		const auto current = input.readAll();
		if (input.error() != QFile::NoError) {
			return Tr("Could not read cheat file: %1").arg(input.errorString());
		}
		if (current != expected_data) {
			return Tr("Cheat file changed; reload the dialog.");
		}
	} else if (!expected_data.isEmpty()) {
		return Tr("Cheat file changed; reload the dialog.");
	}
	input.close();
	if (!QDir().mkpath(QFileInfo(path).absolutePath())) {
		return Tr("Could not create the local cheats directory.");
	}
	QSaveFile  output(path);
	const auto data = document.toJson();
	if (!output.open(QIODevice::WriteOnly) || output.write(data) != data.size() ||
	    !output.commit()) {
		return Tr("Could not save cheat file: %1").arg(output.errorString());
	}
	return {};
}

QString CreateTemplateJson(const QString& name, const QString& title_id, const QString& version,
                           const QString& process) {
	return QStringLiteral("{\n"
	                      "  \"name\": %1,\n"
	                      "  \"id\": %2,\n"
	                      "  \"version\": %3,\n"
	                      "  \"process\": %4,\n"
	                      "  \"mods\": [\n"
	                      "    {\n"
	                      "      \"name\": \"\",\n"
	                      "      \"description\": \"\",\n"
	                      "      \"type\": \"checkbox\",\n"
	                      "      \"memory\": [\n"
	                      "        {\n"
	                      "          \"offset\": \"\",\n"
	                      "          \"on\": \"\",\n"
	                      "          \"off\": \"\"\n"
	                      "        }\n"
	                      "      ]\n"
	                      "    }\n"
	                      "  ],\n"
	                      "  \"credits\": [\n"
	                      "    \"\"\n"
	                      "  ]\n"
	                      "}\n")
	    .arg(EscapeJsonString(name), EscapeJsonString(title_id.trimmed().toUpper()),
	         EscapeJsonString(version), EscapeJsonString(process));
}

QString ValidateJsonSyntax(const QByteArray& data, QJsonDocument* document, int* error_line) {
	if (document != nullptr) {
		*document = {};
	}
	if (error_line != nullptr) {
		*error_line = 0;
	}
	if (data.trimmed().isEmpty()) {
		return Tr("JSON is empty.");
	}
	QJsonParseError parse_error;
	const auto      parsed = QJsonDocument::fromJson(data, &parse_error);
	if (parse_error.error != QJsonParseError::NoError) {
		const qsizetype offset =
		    qBound(qsizetype {0}, static_cast<qsizetype>(parse_error.offset), data.size());
		const auto      prefix  = data.left(offset);
		const int       line    = static_cast<int>(prefix.count('\n')) + 1;
		const qsizetype last_nl = prefix.lastIndexOf('\n');
		const int       column =
		    static_cast<int>(last_nl < 0 ? offset : (offset - last_nl - 1)) + 1;
		if (error_line != nullptr) {
			*error_line = line;
		}
		return Tr("JSON syntax error at line %1, column %2: %3")
		    .arg(line)
		    .arg(column)
		    .arg(parse_error.errorString());
	}
	if (!parsed.isObject()) {
		if (error_line != nullptr) {
			*error_line = 1;
		}
		return Tr("Root JSON value must be an object.");
	}
	if (document != nullptr) {
		*document = parsed;
	}
	return {};
}

QString ValidatePatchContent(const QJsonDocument& document) {
	const auto doc_error = ValidateDocument(document);
	if (!doc_error.isEmpty()) {
		return doc_error;
	}
	return ValidateMods(document.object().value(QStringLiteral("mods")).toArray(), false);
}

QJsonDocument MergePatchMods(const QJsonDocument& existing, const QJsonDocument& incoming) {
	if (!existing.isObject()) {
		return incoming;
	}
	if (!incoming.isObject()) {
		return existing;
	}

	auto                 root = existing.object();
	auto                 mods = root.value(QStringLiteral("mods")).toArray();
	QHash<QString, int>  name_to_index;
	for (int i = 0; i < mods.size(); ++i) {
		const auto mod_name = mods[i].toObject().value(QStringLiteral("name")).toString();
		if (!mod_name.isEmpty() && !name_to_index.contains(mod_name)) {
			name_to_index.insert(mod_name, i);
		}
	}

	const auto incoming_obj = incoming.object();
	for (const auto& value: incoming_obj.value(QStringLiteral("mods")).toArray()) {
		if (!value.isObject()) {
			continue;
		}
		auto       mod      = value.toObject();
		const auto mod_name = mod.value(QStringLiteral("name")).toString();
		if (!mod_name.isEmpty() && name_to_index.contains(mod_name)) {
			const int  idx          = name_to_index.value(mod_name);
			const auto existing_mod = mods[idx].toObject();
			if (!mod.contains(QStringLiteral("enabled")) &&
			    existing_mod.contains(QStringLiteral("enabled"))) {
				mod.insert(QStringLiteral("enabled"),
				           existing_mod.value(QStringLiteral("enabled")));
			}
			mods[idx] = mod;
		} else {
			if (!mod_name.isEmpty()) {
				name_to_index.insert(mod_name, static_cast<int>(mods.size()));
			}
			mods.append(mod);
		}
	}
	root.insert(QStringLiteral("mods"), mods);

	auto          credits = root.value(QStringLiteral("credits")).toArray();
	QSet<QString> existing_credits;
	for (const auto& c: credits) {
		if (c.isString()) {
			existing_credits.insert(c.toString());
		}
	}
	for (const auto& c: incoming_obj.value(QStringLiteral("credits")).toArray()) {
		const auto credit = c.toString();
		if (!credit.isEmpty() && !existing_credits.contains(credit)) {
			existing_credits.insert(credit);
			credits.append(credit);
		}
	}
	if (!credits.isEmpty()) {
		root.insert(QStringLiteral("credits"), credits);
	}

	return QJsonDocument(root);
}

} // namespace Cheats
