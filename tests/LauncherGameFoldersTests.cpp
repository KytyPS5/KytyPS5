#include "gameContent.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <cstdio>
#include <cstdlib>

namespace {

void Check(bool value, const char *message) {
  if (!value) {
    std::fprintf(stderr, "LauncherGameFoldersTests: failed: %s\n", message);
    std::abort();
  }
}

void MakeFolder(const QDir &root, const QString &relative) {
  Check(root.mkpath(relative), "cannot create a folder");
}

void MakeGame(const QDir &root, const QString &relative) {
  MakeFolder(root, relative);
  QFile eboot(root.filePath(relative + QStringLiteral("/eboot.bin")));
  Check(eboot.open(QIODevice::WriteOnly), "cannot create eboot.bin");
}

} // namespace

int main() {
  {
    // The user added a game's own directory as a game folder.
    QTemporaryDir temp;
    const QDir    root(temp.path());
    MakeGame(root, QStringLiteral("."));
    MakeFolder(root, QStringLiteral("sce_sys"));
    MakeGame(root, QStringLiteral("data/nested"));

    const auto folders = GameContent::ScanGameFolder(root.absolutePath());
    Check(!folders.isEmpty() && folders[0].path == root.absolutePath() && folders[0].game,
          "a game folder that is a game is not listed");
    Check(folders.size() == 1, "a game is searched further");
  }

  {
    QTemporaryDir temp;
    const QDir    root(temp.path());
    MakeGame(root, QStringLiteral("a"));
    MakeGame(root, QStringLiteral("a/nested"));
    MakeGame(root, QStringLiteral("b/c"));
    MakeFolder(root, QStringLiteral("d"));

    const auto folders = GameContent::ScanGameFolder(root.absolutePath());
    Check(folders.size() == 5, "a library folder is not walked down to its games");
    const struct {
      const char *relative;
      bool        game;
    } expected[] = {{".", false}, {"a", true}, {"b", false}, {"d", false}, {"b/c", true}};
    for (qsizetype i = 0; i < folders.size(); i++) {
      Check(folders[i].path == QDir::cleanPath(root.absoluteFilePath(expected[i].relative)),
            "the folders are not visited breadth-first");
      Check(folders[i].game == expected[i].game, "a folder's game flag is wrong");
    }
  }

  std::printf("LauncherGameFoldersTests: passed\n");
  return 0;
}
