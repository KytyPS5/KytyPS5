#ifndef GAME_CONTENT_H
#define GAME_CONTENT_H

#include <QByteArray>
#include <QList>
#include <QString>
#include <QStringList>

#include <cstdint>
#include <filesystem>

namespace GameContent {

inline constexpr uint64_t MaxMetadataSize      = uint64_t {1} << 20u;
inline constexpr uint64_t MaxImageSize         = uint64_t {32} << 20u;

struct ScannedFolder {
	QString path;
	bool    game = false; // Holds eboot.bin.
};

[[nodiscard]] std::filesystem::path ToPath(const QString& path);
[[nodiscard]] QString               FromPath(const std::filesystem::path& path);
[[nodiscard]] bool                  IsArchive(const QString& base);
[[nodiscard]] std::filesystem::path Resolve(const QString& base, const QString& relative);
[[nodiscard]] bool                  FileExists(const QString& base, const QString& relative);
[[nodiscard]] QByteArray            ReadPath(const std::filesystem::path& path, uint64_t max_size);
[[nodiscard]] QByteArray  ReadFile(const QString& base, const QString& relative, uint64_t max_size);
[[nodiscard]] QStringList ListFiles(const QString& base, const QString& relative);
// The folders a scan of one game folder visits, in order: the folder itself, then those below it
// breadth-first. A game is not searched further.
[[nodiscard]] QList<ScannedFolder> ScanGameFolder(const QString& root);

} // namespace GameContent

#endif // GAME_CONTENT_H
