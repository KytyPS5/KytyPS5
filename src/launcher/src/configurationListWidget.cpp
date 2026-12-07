#include "configurationListWidget.h"

#include "additionalContentDialog.h"
#include "cheatFile.h"
#include "common/archive.h"
#include "common/systemInfo.h"
#include "common/trophies.h"
#include "compatibilityDatabase.h"
#include "configuration.h"
#include "configurationEditDialog.h"
#include "configurationItem.h"
#include "gameContent.h"
#include "gameViews.h"
#include "inputMappingDialog.h"
#include "kytyGitVersion.h"
#include "mainDialog.h"
#include "patchesDialog.h"
#include "trophyViewerDialog.h"

#include <QAbstractItemModel>
#include <QAbstractItemView>
#include <QAction>
#include <QApplication>
#include <QClipboard>
#include <QComboBox>
#include <QCoreApplication>
#include <QCursor>
#include <QDesktopServices>
#include <QDialog>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QHeaderView>
#include <QIcon>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QKeySequence>
#include <QLineEdit>
#include <QListView>
#include <QMenu>
#include <QMessageBox>
#include <QMimeData>
#include <QPainter>
#include <QPalette>
#include <QPointer>
#include <QProcess>
#include <QProgressDialog>
#include <QPromise>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSet>
#include <QSettings>
#include <QSignalBlocker>
#include <QSlider>
#include <QStyle>
#include <QSysInfo>
#include <QToolButton>
#include <QTreeWidget>
#include <QUrl>
#include <QUrlQuery>
#include <QVersionNumber>
#include <QtConcurrentRun>
#include <QtCore>

#if QT_CONFIG(vulkan)
#include <QVulkanFunctions>
#include <QVulkanInstance>
#include <vulkan/vulkan.h>
#endif

#ifdef __linux__
#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusPendingCallWatcher>
#endif

#if defined(_WIN32)
#include <windows.h> // IWYU pragma: keep
#include <winreg.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#endif

#include <algorithm>
#include <atomic>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "ui_configuration_list_widget.h"

constexpr char CONF_FILE_NAME[]    = "Kyty.ini";
constexpr char CONF_ORG_NAME[]     = "Kyty";
constexpr char CONF_APP_NAME[]     = "Kyty";
constexpr char CONF_SECTION_NAME[] = "GameConfigurations";
constexpr char CONF_LAUNCHER[]     = "Launcher";
constexpr char CONF_GAME_DIR[]     = "game_dir";
constexpr char CONF_GAME_DIRS[]    = "game_dirs";
constexpr char CONF_ADDONS_DIR[]   = "addons_dir";
constexpr char CONF_ADDCONT[]      = "AdditionalContent";
constexpr char CONF_GLOBAL[]       = "GlobalConfiguration";
constexpr char SAVE_DATA_DIR[]     = "_SaveData";

namespace {

struct ReportField {
	const char* id;
	QString     value;
};

struct RegistryGpuInfo {
	QString driver_version;
	quint64 vram_bytes = 0;
};

struct GpuReport {
	QString description;
	quint64 vram_bytes = 0;
};

struct HostReport {
	QString os;
	QString cpu;
	QString gpu;
	QString memory;
};

#if defined(_WIN32)
QString RegistryString(HKEY root, const QString& path, const QString& value_name) {
	HKEY key = nullptr;
	if (RegOpenKeyExW(root, reinterpret_cast<LPCWSTR>(path.utf16()), 0, KEY_READ, &key) !=
	    ERROR_SUCCESS) {
		return {};
	}

	const auto name = reinterpret_cast<LPCWSTR>(value_name.utf16());
	DWORD      type = 0;
	DWORD      size = 0;
	if (RegQueryValueExW(key, name, nullptr, &type, nullptr, &size) != ERROR_SUCCESS ||
	    (type != REG_SZ && type != REG_EXPAND_SZ) || size == 0) {
		RegCloseKey(key);
		return {};
	}

	const auto   characters = static_cast<size_t>(size) / sizeof(wchar_t);
	std::wstring buffer(characters + 1, L'\0');
	DWORD        actual = static_cast<DWORD>(characters * sizeof(wchar_t));
	const auto   result = RegQueryValueExW(key, name, nullptr, nullptr,
	                                       reinterpret_cast<LPBYTE>(buffer.data()), &actual);
	RegCloseKey(key);
	return result == ERROR_SUCCESS ? QString::fromStdWString(buffer.c_str()) : QString();
}

bool RegistryDWord(HKEY root, const QString& path, const QString& value_name, DWORD* result) {
	HKEY key = nullptr;
	if (RegOpenKeyExW(root, reinterpret_cast<LPCWSTR>(path.utf16()), 0, KEY_READ, &key) !=
	    ERROR_SUCCESS) {
		return false;
	}

	DWORD      type  = 0;
	DWORD      size  = sizeof(DWORD);
	DWORD      value = 0;
	const auto ok =
	    RegQueryValueExW(key, reinterpret_cast<LPCWSTR>(value_name.utf16()), nullptr, &type,
	                     reinterpret_cast<LPBYTE>(&value), &size) == ERROR_SUCCESS &&
	    type == REG_DWORD && size >= sizeof(DWORD);
	RegCloseKey(key);
	if (ok) {
		*result = value;
	}
	return ok;
}

bool RegistryQWord(HKEY root, const QString& path, const QString& value_name, quint64* result) {
	HKEY key = nullptr;
	if (RegOpenKeyExW(root, reinterpret_cast<LPCWSTR>(path.utf16()), 0, KEY_READ, &key) !=
	    ERROR_SUCCESS) {
		return false;
	}

	DWORD      type  = 0;
	DWORD      size  = sizeof(quint64);
	quint64    value = 0;
	const auto ok =
	    RegQueryValueExW(key, reinterpret_cast<LPCWSTR>(value_name.utf16()), nullptr, &type,
	                     reinterpret_cast<LPBYTE>(&value), &size) == ERROR_SUCCESS &&
	    type == REG_QWORD && size >= sizeof(quint64);
	RegCloseKey(key);
	if (ok) {
		*result = value;
	}
	return ok;
}

QStringList RegistrySubKeys(HKEY root, const QString& path) {
	HKEY key = nullptr;
	if (RegOpenKeyExW(root, reinterpret_cast<LPCWSTR>(path.utf16()), 0, KEY_READ, &key) !=
	    ERROR_SUCCESS) {
		return {};
	}

	QStringList keys;
	DWORD       index = 0;
	wchar_t     name[256];
	while (true) {
		DWORD size = static_cast<DWORD>(std::size(name));
		if (RegEnumKeyExW(key, index++, name, &size, nullptr, nullptr, nullptr, nullptr) !=
		    ERROR_SUCCESS) {
			break;
		}
		keys.append(QString::fromWCharArray(name, size));
	}
	RegCloseKey(key);
	return keys;
}

RegistryGpuInfo FindRegistryGpu(quint32 vendor_id, quint32 device_id) {
	RegistryGpuInfo info;
	const QString   base = QStringLiteral(
	    "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}");
	static const QRegularExpression id_pattern(
	    QStringLiteral("VEN_([0-9A-Fa-f]{4})&DEV_([0-9A-Fa-f]{4})"));

	for (const auto& subkey: RegistrySubKeys(HKEY_LOCAL_MACHINE, base)) {
		if (subkey.size() != 4 ||
		    !std::all_of(subkey.begin(), subkey.end(), [](QChar c) { return c.isDigit(); })) {
			continue;
		}

		const auto path = base + QLatin1Char('\\') + subkey;
		const auto matching =
		    RegistryString(HKEY_LOCAL_MACHINE, path, QStringLiteral("MatchingDeviceId"));
		const auto match = id_pattern.match(matching);
		if (!match.hasMatch() || match.captured(1).toUInt(nullptr, 16) != vendor_id ||
		    match.captured(2).toUInt(nullptr, 16) != device_id) {
			continue;
		}

		info.driver_version =
		    RegistryString(HKEY_LOCAL_MACHINE, path, QStringLiteral("DriverVersion"));
		quint64 vram = 0;
		if (RegistryQWord(HKEY_LOCAL_MACHINE, path,
		                  QStringLiteral("HardwareInformation.qwMemorySize"), &vram)) {
			info.vram_bytes = vram;
		}
		return info;
	}

	return info;
}
#endif

quint64 SystemMemoryBytes() {
#if defined(_WIN32)
	MEMORYSTATUSEX status {};
	status.dwLength = sizeof(status);
	return GlobalMemoryStatusEx(&status) ? status.ullTotalPhys : 0;
#elif defined(__APPLE__)
	uint64_t memory = 0;
	size_t   size   = sizeof(memory);
	return sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) == 0 ? memory : 0;
#elif defined(__linux__)
	struct sysinfo info {};
	return sysinfo(&info) == 0 ? static_cast<quint64>(info.totalram) * info.mem_unit : 0;
#else
	return 0;
#endif
}

QString OsDescription() {
#if defined(_WIN32)
	{
		QStringList parts;
		const auto  add = [&parts](const QString& value) {
			if (!value.trimmed().isEmpty()) {
				parts.append(value.trimmed());
			}
		};

		const QString base = QStringLiteral("SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion");
		auto product_name = RegistryString(HKEY_LOCAL_MACHINE, base, QStringLiteral("ProductName"));
		QString    build = RegistryString(HKEY_LOCAL_MACHINE, base, QStringLiteral("CurrentBuild"));
		if (build.toInt() >= 22000 && product_name.startsWith(QLatin1String("Windows 10"))) {
			product_name.replace(0, 10, QStringLiteral("Windows 11"));
		}
		add(product_name);
		add(RegistryString(HKEY_LOCAL_MACHINE, base, QStringLiteral("DisplayVersion")));

		DWORD ubr = 0;
		if (!build.isEmpty() &&
		    RegistryDWord(HKEY_LOCAL_MACHINE, base, QStringLiteral("UBR"), &ubr)) {
			build += QLatin1Char('.');
			build += QString::number(ubr);
		}
		if (!build.isEmpty()) {
			parts.append(QStringLiteral("build %1").arg(build));
		}
		if (!parts.isEmpty()) {
			return parts.join(QLatin1Char(' '));
		}
	}
#endif

	QStringList parts;
	const auto  add = [&parts](const QString& value) {
		if (!value.trimmed().isEmpty()) {
			parts.append(value.trimmed());
		}
	};
	const auto pretty = QSysInfo::prettyProductName().trimmed();
	add(pretty);
	const auto product_version = QSysInfo::productVersion().trimmed();
	if (!product_version.isEmpty() && !pretty.contains(product_version, Qt::CaseInsensitive)) {
		add(product_version);
	}
	const auto kernel_version = QSysInfo::kernelVersion().trimmed();
	if (!kernel_version.isEmpty()) {
		add(QStringLiteral("kernel %1").arg(kernel_version));
	}
	return parts.join(QLatin1Char(' '));
}

QString CpuDescription() {
	const auto name = Common::GetSystemInfo().ProcessorName;
	const auto text =
	    QString::fromUtf8(name.data(), static_cast<qsizetype>(name.size())).simplified();
	return text.isEmpty() ? QSysInfo::currentCpuArchitecture() : text;
}

QString KytyVersion() {
	const auto describe = QString::fromLatin1(KYTY_GIT_VERSION).trimmed();
	if (describe.isEmpty() || describe == QLatin1String("unknown")) {
		return QString::fromLatin1(KYTY_VERSION);
	}
	return describe;
}

QString CompatibilityStatusText(Configuration::GameStatus status) {
	switch (status) {
		case Configuration::GameStatus::InGame: return QStringLiteral("In game");
		case Configuration::GameStatus::Logo: return QStringLiteral("Logo");
		case Configuration::GameStatus::DoesntBoot: return QStringLiteral("Doesn't boot");
		case Configuration::GameStatus::MainMenu: return QStringLiteral("Main menu");
		case Configuration::GameStatus::Unknown: break;
	}
	return {};
}

QString FormatMemory(quint64 bytes, const char* unit) {
	if (bytes == 0) {
		return QStringLiteral("Unknown %1").arg(QLatin1String(unit));
	}

	const double gib  = bytes / 1073741824.0;
	QString      text = QString::number(gib, 'f', 1);
	if (text.endsWith(QLatin1String(".0"))) {
		text.chop(2);
	}
	return text + QStringLiteral(" GB ") + QLatin1String(unit);
}

QString MemoryDescription(quint64 ram_bytes, quint64 vram_bytes) {
	return FormatMemory(ram_bytes, "RAM") + QStringLiteral(" / ") +
	       FormatMemory(vram_bytes, "VRAM");
}

#if QT_CONFIG(vulkan)
struct VulkanDeviceReport {
	VkPhysicalDevice           handle = nullptr;
	VkPhysicalDeviceProperties properties {};
	QString                    driver_name;
	QString                    driver_info;
	quint64                    vram_bytes = 0;
	bool                       eligible   = false;
};

bool IsVulkanDeviceEligible(QVulkanFunctions* functions, VkPhysicalDevice handle,
                            const VkPhysicalDeviceProperties& properties) {
	if (properties.apiVersion < VK_API_VERSION_1_3 ||
	    properties.limits.maxSamplerAnisotropy < 16.0f) {
		return false;
	}

	uint32_t queue_count = 0;
	functions->vkGetPhysicalDeviceQueueFamilyProperties(handle, &queue_count, nullptr);
	if (queue_count == 0) {
		return false;
	}
	std::vector<VkQueueFamilyProperties> queues(queue_count);
	functions->vkGetPhysicalDeviceQueueFamilyProperties(handle, &queue_count, queues.data());
	const bool has_universal_queue = std::any_of(
	    queues.begin(), queues.end(), [](const VkQueueFamilyProperties& q) {
		    constexpr VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
		    return q.queueCount > 0 && (q.queueFlags & required) == required;
	    });
	if (!has_universal_queue) {
		return false;
	}

	VkPhysicalDeviceImageViewMinLodFeaturesEXT min_lod {};
	min_lod.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;

	VkPhysicalDeviceDepthClipEnableFeaturesEXT clip_enable {};
	clip_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
	clip_enable.pNext = &min_lod;

	VkPhysicalDeviceDepthClipControlFeaturesEXT clip_control {};
	clip_control.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
	clip_control.pNext = &clip_enable;

	VkPhysicalDeviceFeatures2 features2 {};
	features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
	features2.pNext = &clip_control;
	functions->vkGetPhysicalDeviceFeatures2(handle, &features2);

	if (min_lod.minLod != VK_TRUE || clip_control.depthClipControl != VK_TRUE) {
		return false;
	}
#if !defined(__APPLE__)
	if (clip_enable.depthClipEnable != VK_TRUE || features2.features.depthClamp != VK_TRUE) {
		return false;
	}
#endif
	return true;
}

std::vector<VulkanDeviceReport> VulkanDevices() {
	std::vector<VulkanDeviceReport> devices;

#if defined(__APPLE__)
	if (!qEnvironmentVariableIsSet("QT_VULKAN_LIB")) {
		const auto base    = QCoreApplication::applicationDirPath();
		auto       library = base + QStringLiteral("/libMoltenVK.dylib");
		if (!QFileInfo::exists(library)) {
			library = base + QStringLiteral("/../Frameworks/libMoltenVK.dylib");
		}
		if (QFileInfo::exists(library)) {
			qputenv("QT_VULKAN_LIB", library.toUtf8());
		}
	}
#endif

	QVulkanInstance instance;
	instance.setApiVersion(QVersionNumber(1, 3, 0));
#if !defined(__APPLE__) && QT_VERSION >= QT_VERSION_CHECK(6, 6, 0)
	instance.setFlags(QVulkanInstance::NoPortabilityDrivers);
#endif
	if (!instance.create()) {
		return devices;
	}

	auto* functions = instance.functions();
	if (functions == nullptr) {
		return devices;
	}

	const auto vk_instance = instance.vkInstance();
	uint32_t   count       = 0;
	if (functions->vkEnumeratePhysicalDevices(vk_instance, &count, nullptr) != VK_SUCCESS ||
	    count == 0) {
		return devices;
	}

	std::vector<VkPhysicalDevice> handles(count);
	if (functions->vkEnumeratePhysicalDevices(vk_instance, &count, handles.data()) != VK_SUCCESS) {
		return devices;
	}
	handles.resize(count);

	for (const auto handle: handles) {
		VulkanDeviceReport device;
		device.handle = handle;
		functions->vkGetPhysicalDeviceProperties(handle, &device.properties);

		if (device.properties.apiVersion >= VK_API_VERSION_1_2) {
			VkPhysicalDeviceProperties2      properties2 {};
			VkPhysicalDeviceDriverProperties driver_properties {};
			properties2.sType       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
			properties2.pNext       = &driver_properties;
			driver_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
			functions->vkGetPhysicalDeviceProperties2(handle, &properties2);
			device.driver_name = QString::fromUtf8(driver_properties.driverName);
			device.driver_info = QString::fromUtf8(driver_properties.driverInfo);
		}
		device.eligible = IsVulkanDeviceEligible(functions, handle, device.properties);

		VkPhysicalDeviceMemoryProperties memory_properties {};
		functions->vkGetPhysicalDeviceMemoryProperties(handle, &memory_properties);
		for (uint32_t heap = 0; heap < memory_properties.memoryHeapCount; heap++) {
			if (memory_properties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
				device.vram_bytes += memory_properties.memoryHeaps[heap].size;
			}
		}
		devices.push_back(device);
	}

	return devices;
}

const VulkanDeviceReport* SelectVulkanDevice(const std::vector<VulkanDeviceReport>& devices,
                                             int                                    gpu_index) {
	if (devices.empty()) {
		return nullptr;
	}
	if (gpu_index >= 0 && gpu_index < static_cast<int>(devices.size())) {
		return &devices[static_cast<size_t>(gpu_index)];
	}

	const VulkanDeviceReport* best = nullptr;
	for (const auto& device: devices) {
		if (!device.eligible) {
			continue;
		}
		if (best == nullptr ||
		    device.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
			best = &device;
		}
	}
	if (best != nullptr) {
		return best;
	}

	int selected = -1;
	for (size_t index = 0; index < devices.size(); index++) {
		if (devices[index].properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
			selected = static_cast<int>(index);
		}
	}
	return &devices[selected >= 0 ? static_cast<size_t>(selected) : 0];
}
#endif

GpuReport GpuReportForIndex(int gpu_index) {
#if QT_CONFIG(vulkan)
	const auto  devices = VulkanDevices();
	const auto* device  = SelectVulkanDevice(devices, gpu_index);
	GpuReport   report;
	if (device == nullptr) {
		report.description = QStringLiteral("Unknown");
		return report;
	}

	report.description = QString::fromUtf8(device->properties.deviceName).simplified();
	if (report.description.isEmpty()) {
		report.description = QStringLiteral("Unknown");
	}

	QString driver = device->driver_info;
	if (driver.isEmpty()) {
		driver = device->driver_name;
	}
	quint64 vram = device->vram_bytes;
#if defined(_WIN32)
	const auto registry = FindRegistryGpu(device->properties.vendorID, device->properties.deviceID);
	if (driver.isEmpty()) {
		driver = registry.driver_version;
	}
	if (registry.vram_bytes != 0) {
		vram = registry.vram_bytes;
	}
#endif
	if (!driver.isEmpty()) {
		report.description += QStringLiteral(", driver %1").arg(driver);
	}
	report.vram_bytes = vram;
	return report;
#else
	Q_UNUSED(gpu_index);
	GpuReport report;
	report.description = QStringLiteral("Unknown");
	return report;
#endif
}

HostReport GameStatusHostReport(int gpu_index) {
	const auto gpu = GpuReportForIndex(gpu_index);

	HostReport report;
	report.os     = OsDescription();
	report.cpu    = CpuDescription();
	report.gpu    = gpu.description;
	report.memory = MemoryDescription(SystemMemoryBytes(), gpu.vram_bytes);
	return report;
}

std::vector<ReportField> GameStatusReportFields(const Configuration& info) {
	std::vector<ReportField> fields;
	const auto               add = [&fields](const char* id, const QString& value) {
		if (!value.trimmed().isEmpty()) {
			fields.push_back({id, value});
		}
	};

	auto title = info.name.trimmed().isEmpty() ? info.title_id.trimmed() : info.name.trimmed();
	if (title.isEmpty()) {
		title = QStringLiteral("Unknown");
	}
	add("title", QStringLiteral("[GAME STATUS]: %1").arg(title));
	add("game-title", title);
	add("game-id",
	    info.title_id.trimmed().isEmpty() ? QStringLiteral("Unknown") : info.title_id.trimmed());
	add("kyty-version", KytyVersion());

	const auto host = GameStatusHostReport(info.gpu_index);
	add("os", host.os);
	add("cpu", host.cpu);
	add("gpu", host.gpu);
	add("ram-vram", host.memory);
	add("steps-to-reproduce", QStringLiteral("1. Open KytyPS5.\n2. Boot the game.\n3. "));
	add("compatibility-status", CompatibilityStatusText(info.game_status));
	return fields;
}

QUrl GameStatusReportUrl(const Configuration& info) {
	QUrlQuery query;
	query.addQueryItem(QStringLiteral("template"), QStringLiteral("kytyps5-game-emulation.yaml"));
	for (const auto& field: GameStatusReportFields(info)) {
		query.addQueryItem(QString::fromLatin1(field.id),
		                   QString::fromLatin1(QUrl::toPercentEncoding(field.value)));
	}
	return QUrl(QStringLiteral("https://github.com/KytyPS5/KytyPS5/issues/new?") +
	            query.toString(QUrl::FullyEncoded));
}

QString GameLogFile(const Configuration& info, const QString& runtime_directory) {
	auto file = info.printf_output_file.trimmed();
	if (file.isEmpty()) {
		file = QStringLiteral("_kyty.txt");
	}
	if (QFileInfo(file).isAbsolute()) {
		return QDir::cleanPath(file);
	}
	if (runtime_directory.isEmpty()) {
		return {};
	}
	return QDir::cleanPath(QDir(runtime_directory).absoluteFilePath(file));
}

QString ReadLogTitleId(const QString& log_path) {
	QFile file(log_path);
	if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
		return {};
	}
	const auto header = QString::fromUtf8(file.read(4096));
	static const QRegularExpression pattern(
	    QStringLiteral("^Title ID:\\s*(\\S+)"), QRegularExpression::MultilineOption);
	const auto match = pattern.match(header);
	return match.hasMatch() ? match.captured(1).trimmed() : QString();
}

} // namespace

static QString NormalizeGameDirectory(const QString& dir) {
	const auto trimmed = dir.trimmed();
	if (trimmed.isEmpty()) {
		return {};
	}

	return QDir::cleanPath(QDir(trimmed).absolutePath());
}

static QString PathKey(const QString& path) {
	auto normalized = NormalizeGameDirectory(path);
	if (normalized.isEmpty()) {
		normalized = QDir::cleanPath(path.trimmed());
	}
	if (normalized.isEmpty()) {
		return {};
	}

	auto canonical = QFileInfo(normalized).canonicalFilePath();
	if (canonical.isEmpty()) {
		canonical = normalized;
	}
	canonical = QDir::cleanPath(canonical);

#ifdef __linux__
	return canonical;
#else
	return canonical.toCaseFolded();
#endif
}

static QStringList NormalizeGameDirectories(const QStringList& dirs) {
	QStringList   dirs_ret;
	QSet<QString> seen;

	for (const auto& dir: dirs) {
		const auto normalized = NormalizeGameDirectory(dir);
		const auto key        = PathKey(normalized);
		if (normalized.isEmpty() || key.isEmpty() || seen.contains(key)) {
			continue;
		}

		seen.insert(key);
		dirs_ret.append(normalized);
	}

	return dirs_ret;
}

static QStringList SettingsStringList(const QVariant& value) {
	auto list = value.toStringList();
	if (!list.isEmpty()) {
		return list;
	}

	const auto text = value.toString();
	return text.isEmpty() ? QStringList() : QStringList({text});
}

static void AddSaveDataDir(QStringList* dirs, QSet<QString>* seen, const QString& root,
                           const QString& title_id) {
	const auto path = QDir(root).filePath(
	    QStringLiteral("%1/%2").arg(QString::fromLatin1(SAVE_DATA_DIR), title_id));
	QDir dir(path);
	if (!dir.exists()) {
		return;
	}

	const auto absolute  = dir.absolutePath();
	auto       canonical = QFileInfo(absolute).canonicalFilePath();
	if (canonical.isEmpty()) {
		canonical = absolute;
	}
	canonical = QDir::cleanPath(canonical);

	if (!seen->contains(canonical)) {
		seen->insert(canonical);
		dirs->append(absolute);
	}
}

static QStringList GetSaveDataDirs(const Configuration& info) {
	QStringList dirs;
	if (info.title_id.trimmed().isEmpty()) {
		return dirs;
	}

	QSet<QString> seen;
	QStringList   roots({QDir::currentPath(), QCoreApplication::applicationDirPath()});

	QDir current_parent(QDir::currentPath());
	if (current_parent.cdUp()) {
		roots.append(current_parent.absolutePath());
	}

	QDir app_parent(QCoreApplication::applicationDirPath());
	if (app_parent.cdUp()) {
		roots.append(app_parent.absolutePath());
	}

	for (const auto& root: roots) {
		AddSaveDataDir(&dirs, &seen, root, info.title_id.trimmed());
	}

	return dirs;
}

ConfigurationListWidget::ConfigurationListWidget(QWidget* parent)
    : QWidget(parent), m_ui(new Ui::ConfigurationListWidget) {
	m_compatibility = new CompatibilityDatabase(
	    QCoreApplication::arguments().contains(QStringLiteral("--local")), this);
	m_ui->setupUi(this);

	m_ui->refresh_action->setShortcuts(QKeySequence::Refresh);
	m_ui->refresh_button->setDefaultAction(m_ui->refresh_action);
	addAction(m_ui->refresh_action);

	UpdateToolbarIcons();
	m_ui->global_settings_button->setToolTip(tr("Edit global settings and game folders"));
	m_ui->input_mapping_button->setToolTip(tr("Edit global input mapping"));

	m_ui->delete_button->setEnabled(false);
	m_ui->edit_button->setEnabled(false);

	m_ui->cfgs_list->setContextMenuPolicy(Qt::CustomContextMenu);
	m_ui->cfgs_list->setAllColumnsShowFocus(true);
	m_ui->cfgs_list->setTextElideMode(Qt::ElideMiddle);
	m_ui->cfgs_list->setIconSize(QSize(48, 48));
	m_ui->cfgs_list->setItemDelegateForColumn(GAME_NAME_COLUMN,
	                                          new GameListNameDelegate(m_ui->cfgs_list));
	m_ui->cfgs_list->setUniformRowHeights(true);
	m_ui->cfgs_list->setSortingEnabled(true);
	m_ui->cfgs_list->setColumnWidth(GAME_NAME_COLUMN, 320);
	m_ui->cfgs_list->setColumnWidth(GAME_SERIAL_COLUMN, 110);
	m_ui->cfgs_list->setColumnWidth(GAME_VERSION_COLUMN, 120);
	m_ui->cfgs_list->setColumnWidth(GAME_FIRMWARE_VERSION_COLUMN, 150);
	m_ui->cfgs_list->setColumnWidth(GAME_SIZE_COLUMN, 100);
	m_ui->cfgs_list->setColumnWidth(GAME_PATH_COLUMN, 320);
	m_ui->cfgs_list->setColumnWidth(GAME_STATUS_COLUMN, 150);
	m_ui->cfgs_list->setColumnWidth(GAME_COMMENT_COLUMN, 240);
	m_ui->cfgs_list->sortItems(GAME_NAME_COLUMN, Qt::AscendingOrder);
	SetupGameGrid(m_ui->cfgs_list, m_ui->cfgs_grid);
	m_ui->cfgs_grid->setContextMenuPolicy(Qt::CustomContextMenu);

	connect(m_ui->refresh_action, &QAction::triggered, this,
	        &ConfigurationListWidget::ScanGameDirectory);
	connect(m_ui->global_settings_button, &QToolButton::clicked, this,
	        &ConfigurationListWidget::edit_global_settings);
	connect(m_ui->input_mapping_button, &QToolButton::clicked, this,
	        &ConfigurationListWidget::edit_input_mapping);
	connect(m_ui->edit_button, &QToolButton::clicked, this,
	        &ConfigurationListWidget::edit_configuration);
	connect(m_ui->delete_button, &QToolButton::clicked, this,
	        &ConfigurationListWidget::delete_configuartion);
	connect(m_ui->trophy_overview_button, &QToolButton::clicked, this,
	        &ConfigurationListWidget::ViewTrophyOverview);
	connect(m_ui->cfgs_list, &QTreeWidget::currentItemChanged, this,
	        &ConfigurationListWidget::SelectItem);
	connect(m_ui->cfgs_list, &QTreeWidget::itemDoubleClicked, this,
	        &ConfigurationListWidget::list_itemDoubleClicked);
	connect(m_ui->cfgs_list, &QTreeWidget::customContextMenuRequested, this,
	        [this](const QPoint& pos) { ShowContextMenu(m_ui->cfgs_list->itemAt(pos)); });
	connect(m_ui->cfgs_grid, &QListView::doubleClicked, this, [this](const QModelIndex& index) {
		list_itemDoubleClicked(m_ui->cfgs_list->itemFromIndex(index), GAME_NAME_COLUMN);
	});
	connect(m_ui->cfgs_grid, &QListView::customContextMenuRequested, this,
	        [this](const QPoint& pos) {
		        ShowContextMenu(m_ui->cfgs_list->itemFromIndex(m_ui->cfgs_grid->indexAt(pos)));
	        });
	connect(m_ui->grid_view_button, &QToolButton::toggled, this, [this](bool grid) {
		m_ui->grid_size_slider->setVisible(grid);
		auto* view = grid ? static_cast<QAbstractItemView*>(m_ui->cfgs_grid) : m_ui->cfgs_list;
		m_ui->game_views->setCurrentWidget(view);
		view->setCurrentIndex(view->currentIndex().siblingAtColumn(GAME_NAME_COLUMN));
		view->scrollTo(view->currentIndex());
		view->setFocus();
	});
	connect(m_ui->grid_view_button, &QToolButton::clicked, this,
	        &ConfigurationListWidget::WriteSettings);
	connect(m_ui->cfgs_list->model(), &QAbstractItemModel::layoutChanged, this, [this]() {
		filter_configurations(m_ui->search_line_edit->text());
	});
	connect(m_ui->search_line_edit, &QLineEdit::textChanged, this,
	        &ConfigurationListWidget::filter_configurations);
	connect(m_compatibility, &CompatibilityDatabase::Updated, this,
	        &ConfigurationListWidget::ApplyCompatibility);

	ReadSettings();
	m_ui->grid_size_slider->setVisible(m_ui->grid_view_button->isChecked());
	const int grid_size = m_ui->grid_size_slider->value();
	m_ui->cfgs_grid->setIconSize(QSize(grid_size, grid_size));
	connect(m_ui->grid_size_slider, &QSlider::valueChanged, this, [this](int width) {
		m_ui->cfgs_grid->setIconSize(QSize(width, width));
		if (!m_ui->grid_size_slider->isSliderDown()) {
			WriteSettings();
		}
	});
	connect(m_ui->grid_size_slider, &QSlider::sliderReleased, this,
	        &ConfigurationListWidget::WriteSettings);
	if (m_compatibility->IsLocal()) {
		m_compatibility->Load();
	}
	ScanGameDirectory();
	if (!m_compatibility->IsLocal()) {
		m_compatibility->Load();
	}
}

ConfigurationListWidget::~ConfigurationListWidget() {
	qDeleteAll(m_custom_infos);
	delete m_ui;
}

void ConfigurationListWidget::changeEvent(QEvent* event) {
	QWidget::changeEvent(event);
	if (event->type() == QEvent::ApplicationPaletteChange || event->type() == QEvent::PaletteChange) {
		UpdateToolbarIcons();
	}
}

void ConfigurationListWidget::UpdateToolbarIcons() {
	const auto color = palette().color(QPalette::Window).lightness() < 128 ? QColor(Qt::white)
	                                                                      : QColor(Qt::black);
	const auto set_icon = [&color](QToolButton* button, const QString& resource) {
		auto pixmap = QIcon(resource).pixmap(button->iconSize(), button->devicePixelRatioF());
		QPainter painter(&pixmap);
		painter.setCompositionMode(QPainter::CompositionMode_SourceIn);
		painter.fillRect(pixmap.rect(), color);
		button->setIcon(QIcon(pixmap));
	};

	set_icon(m_ui->refresh_button, QStringLiteral(":/icons/refresh.svg"));
	m_ui->refresh_action->setIcon(m_ui->refresh_button->icon());
	set_icon(m_ui->global_settings_button, QStringLiteral(":/icons/global-settings.svg"));
	set_icon(m_ui->input_mapping_button, QStringLiteral(":/icons/input-mapping.svg"));
	set_icon(m_ui->edit_button, QStringLiteral(":/icons/edit-configuration.svg"));
	set_icon(m_ui->delete_button, QStringLiteral(":/icons/remove-configuration.svg"));
	set_icon(m_ui->trophy_overview_button, QStringLiteral(":/icons/trophy.svg"));
	set_icon(m_ui->grid_view_button, QStringLiteral(":/icons/grid-view.svg"));
}

void ConfigurationListWidget::WriteSettings() {
	QFile                      file = QFile(QDir(".").absoluteFilePath(CONF_FILE_NAME));
	std::unique_ptr<QSettings> s;
	if (file.exists()) {
		s = std::make_unique<QSettings>(CONF_FILE_NAME, QSettings::IniFormat);
	} else {
#ifdef __linux__
		s = std::make_unique<QSettings>(QSettings::IniFormat, QSettings::UserScope, CONF_ORG_NAME,
		                                CONF_APP_NAME);
#else
		s = std::make_unique<QSettings>(QSettings::IniFormat, QSettings::SystemScope, CONF_ORG_NAME,
		                                CONF_APP_NAME);
#endif
	}

	MainDialog::WriteSettings(*s);
	ConfigurationEditDialog::WriteSettings(*s);

	s->beginGroup(CONF_LAUNCHER);
	m_game_dirs = NormalizeGameDirectories(m_game_dirs);
	s->setValue(CONF_GAME_DIRS, m_game_dirs);
	s->setValue(CONF_ADDONS_DIR, m_addons_dir);
	s->setValue("grid_view", m_ui->grid_view_button->isChecked());
	s->setValue("grid_icon_width", m_ui->grid_size_slider->value());
	s->remove(CONF_GAME_DIR);
	s->endGroup();

	s->remove(CONF_ADDCONT);
	s->beginGroup(CONF_ADDCONT);
	for (auto it = m_addcont.constBegin(); it != m_addcont.constEnd(); ++it) {
		s->setValue(it.key(), it.value());
	}
	s->endGroup();

	s->remove(CONF_GLOBAL);
	s->beginGroup(CONF_GLOBAL);
	m_global_info.WriteSettings(s.get());
	m_global_info.controller.WriteSettings(s.get());
	s->endGroup();

	s->remove(CONF_SECTION_NAME);
	s->beginWriteArray(CONF_SECTION_NAME);
	int i = 0;
	for (auto it = m_custom_infos.constBegin(); it != m_custom_infos.constEnd(); ++it) {
		s->setArrayIndex(i++);
		it.value()->WriteSettings(s.get());
	}
	s->endArray();
}

void ConfigurationListWidget::ReadSettings() {
	QFile                      file = QFile(QDir(".").absoluteFilePath(CONF_FILE_NAME));
	std::unique_ptr<QSettings> s;
	if (file.exists()) {
		s = std::make_unique<QSettings>(CONF_FILE_NAME, QSettings::IniFormat);
	} else {
#ifdef __linux__
		s = std::make_unique<QSettings>(QSettings::IniFormat, QSettings::UserScope, CONF_ORG_NAME,
		                                CONF_APP_NAME);
#else
		s = std::make_unique<QSettings>(QSettings::IniFormat, QSettings::SystemScope, CONF_ORG_NAME,
		                                CONF_APP_NAME);
#endif
	}

	m_settings_file = s->fileName();

	MainDialog::ReadSettings(*s);
	ConfigurationEditDialog::ReadSettings(*s);

	s->beginGroup(CONF_LAUNCHER);
	m_ui->grid_view_button->setChecked(s->value("grid_view", false).toBool());
	m_ui->grid_size_slider->setValue(
	    s->value("grid_icon_width", m_ui->grid_size_slider->value()).toInt());
	m_game_dirs = NormalizeGameDirectories(SettingsStringList(s->value(CONF_GAME_DIRS)));
	if (m_game_dirs.isEmpty()) {
		m_game_dirs = NormalizeGameDirectories(SettingsStringList(s->value(CONF_GAME_DIR)));
	}
	m_addons_dir = NormalizeGameDirectory(s->value(CONF_ADDONS_DIR).toString());
	s->endGroup();

	m_addcont.clear();
	s->beginGroup(CONF_ADDCONT);
	for (const auto& title_id: s->childKeys()) {
		m_addcont.insert(title_id, SettingsStringList(s->value(title_id)));
	}
	s->endGroup();

	s->beginGroup(CONF_GLOBAL);
	if (!s->childKeys().isEmpty()) {
		m_global_info.ReadSettings(s.get());
	}
	m_global_info.controller.ReadSettings(s.get());
	s->endGroup();

	qDeleteAll(m_custom_infos);
	m_custom_infos.clear();

	int size = s->beginReadArray(CONF_SECTION_NAME);

	for (int i = 0; i < size; i++) {
		s->setArrayIndex(i);
		auto* info = new Configuration;
		info->ReadSettings(s.get());
		info->custom_settings = true;
		if (!info->game_path.isEmpty()) {
			m_custom_infos.insert(info->game_path, info);
		} else {
			delete info;
		}
	}
	s->endArray();
}

void ConfigurationListWidget::ApplyCompatibility() {
	const bool sorting_enabled = m_ui->cfgs_list->isSortingEnabled();
	const int  sort_column     = m_ui->cfgs_list->sortColumn();
	const auto sort_order      = m_ui->cfgs_list->header()->sortIndicatorOrder();
	m_ui->cfgs_list->setSortingEnabled(false);

	for (int index = 0; index < m_ui->cfgs_list->topLevelItemCount(); index++) {
		auto*       item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->topLevelItem(index));
		const auto& title_id = item->GetInfo().title_id;
		const auto* entry    = m_compatibility->Find(title_id);
		item->GetInfo().game_status =
		    entry != nullptr ? entry->status : Configuration::GameStatus::Unknown;
		item->GetInfo().game_comment = entry != nullptr ? entry->comment : QString();

		const QSignalBlocker blocker(item->GetStatusCombo());
		item->Update();
		item->SetCompatibilityEditable(m_compatibility->IsLocal() && !title_id.trimmed().isEmpty());
	}

	m_ui->cfgs_list->setSortingEnabled(sorting_enabled);
	if (sorting_enabled) {
		m_ui->cfgs_list->sortItems(sort_column, sort_order);
	}
}

std::unique_ptr<Configuration>
ConfigurationListWidget::CreateConfiguration(const ConfigurationItem& item) const {
	auto        info   = std::make_unique<Configuration>();
	const auto* custom = m_custom_infos.value(item.GetInfo().game_path);
	info->CopyGameInfoFrom(item.GetInfo());
	info->CopyEmulatorSettingsFrom(custom != nullptr ? *custom : m_global_info);
	info->controller = m_global_info.controller;
	if (custom != nullptr && !custom->elf.isEmpty()) {
		info->elf = custom->elf;
	}
	info->host_input_mapping = m_global_info.host_input_mapping;
	info->addons_dir         = m_addons_dir;
	info->addcont            = m_addcont.value(item.GetInfo().title_id.trimmed().toUpper());
	return info;
}

struct GameMetadata {
	QString title_name;
	QString title_id;
	QString gameVersion;
	QString firmwareVer;
	bool    pro_supported   = false;
	bool    vr_supported    = false;
	bool    activity_intent = false;
};

static QString GetJsonString(const QJsonObject& obj, const QString& key) {
	return obj.value(key).toString().trimmed();
}

static QString GetLocalizedTitleName(const QJsonObject& root) {
	const auto localized = root.value(QStringLiteral("localizedParameters")).toObject();
	if (localized.isEmpty()) {
		return {};
	}

	const auto default_language = GetJsonString(localized, QStringLiteral("defaultLanguage"));
	if (!default_language.isEmpty()) {
		const auto title = GetJsonString(localized.value(default_language).toObject(),
		                                 QStringLiteral("titleName"));
		if (!title.isEmpty()) {
			return title;
		}
	}

	const auto english_title = GetJsonString(localized.value(QStringLiteral("en-US")).toObject(),
	                                         QStringLiteral("titleName"));
	if (!english_title.isEmpty()) {
		return english_title;
	}

	for (auto it = localized.constBegin(); it != localized.constEnd(); ++it) {
		const auto title = GetJsonString(it.value().toObject(), QStringLiteral("titleName"));
		if (!title.isEmpty()) {
			return title;
		}
	}

	return {};
}

static QString GetFirmwareVersion(const QJsonObject& root) {
	const auto encoded = GetJsonString(root, QStringLiteral("requiredSystemSoftwareVersion"));
	static const QRegularExpression version_pattern(
	    QStringLiteral("^0[xX]([0-9]{6})[0-9A-Fa-f]{10}$"));
	const auto match = version_pattern.match(encoded);
	if (!match.hasMatch()) {
		return {};
	}

	const auto digits = match.captured(1);
	bool       valid  = false;
	const int  major  = digits.left(2).toInt(&valid, 10);
	if (!valid) {
		return {};
	}

	QString    version = QStringLiteral("%1.%2").arg(major).arg(digits.mid(2, 2));
	const auto patch   = digits.mid(4, 2);
	if (patch != QStringLiteral("00")) {
		version += QStringLiteral(".") + patch;
	}

	return version;
}

static GameMetadata GetGameMetadata(const QByteArray& param_data, const QString& fallback) {
	GameMetadata ret;
	ret.title_name = fallback;

	if (param_data.isEmpty()) {
		return ret;
	}

	QJsonParseError parse_error;
	const auto      doc = QJsonDocument::fromJson(param_data, &parse_error);
	if (parse_error.error != QJsonParseError::NoError || !doc.isObject()) {
		return ret;
	}

	const auto root  = doc.object();
	const auto title = GetLocalizedTitleName(root);
	if (!title.isEmpty()) {
		ret.title_name = title;
	}

	ret.title_id = GetJsonString(root, QStringLiteral("titleId"));
	if (ret.title_id.isEmpty()) {
		const auto content_id = GetJsonString(root, QStringLiteral("contentId"));
		if (content_id.size() == 36 && content_id[6] == '-' && content_id[16] == '_') {
			ret.title_id = content_id.mid(7, 9);
		}
	}
	ret.gameVersion = GetJsonString(root, QStringLiteral("appVersion"));
	if (ret.gameVersion.isEmpty()) {
		ret.gameVersion = GetJsonString(root, QStringLiteral("contentVersion"));
	}
	ret.firmwareVer       = GetFirmwareVersion(root);
	const auto attribute3 = root.value(QStringLiteral("attribute3")).toInteger();
	ret.pro_supported     = (attribute3 & (1 << 22)) != 0;
	ret.vr_supported      = (attribute3 & 0xC00) != 0;

	const auto intents  = root.value("gameIntent").toObject().value("permittedIntents").toArray();
	ret.activity_intent = std::any_of(intents.begin(), intents.end(), [](const QJsonValue& intent) {
		return intent.toObject().value("intentType").toString() == "launchActivity";
	});

	return ret;
}

static void SetGameFiles(Configuration& info, const QString& game_dir, const QString& game_path,
                         const GameMetadata& metadata, bool archive) {
	const QFileInfo game(game_dir);

	info.game_path     = game_path;
	info.basedir       = archive ? game.absoluteFilePath() : QDir(game_dir).absolutePath();
	info.name          = metadata.title_name;
	info.title_id      = metadata.title_id;
	info.gameVersion   = metadata.gameVersion;
	info.firmwareVer   = metadata.firmwareVer;
	info.pro_supported = metadata.pro_supported;
	info.vr_supported  = metadata.vr_supported;

	if (info.name.isEmpty()) {
		info.name = archive ? game.completeBaseName() : QDir(game_dir).dirName();
	}
	info.activity_intent = metadata.activity_intent;
}

static Configuration* FindCustomInfo(QMap<QString, Configuration*>* custom_infos,
                                     const QString& game_path, const QString& legacy_game_path) {
	auto custom = custom_infos->find(game_path);
	if (custom != custom_infos->end()) {
		return custom.value();
	}

	custom = custom_infos->find(legacy_game_path);
	if (custom == custom_infos->end()) {
		return nullptr;
	}

	auto* info = custom.value();
	custom_infos->erase(custom);
	info->game_path = game_path;
	custom_infos->insert(game_path, info);

	return info;
}

bool ConfigurationListWidget::EnsureGameDirectory() {
	if (HasValidGameDirectory()) {
		return true;
	}

	QMessageBox::information(this, tr("Game folders"),
	                         tr("Add at least one game folder in global settings."));
	edit_global_settings();

	return HasValidGameDirectory();
}

bool ConfigurationListWidget::HasValidGameDirectory() const {
	for (const auto& dir: m_game_dirs) {
		if (!dir.isEmpty() && QDir(dir).exists()) {
			return true;
		}
	}

	return false;
}

void ConfigurationListWidget::ScanGameDirectory() {
	// Commit an active inline editor before destroying its row or replacing its data.
	if (auto* focused = QApplication::focusWidget();
	    focused != nullptr && m_ui->cfgs_list->isAncestorOf(focused)) {
		m_ui->cfgs_list->setFocus();
	}

	const auto selected_path =
	    m_selected_item != nullptr ? m_selected_item->GetInfo().game_path : QString();
	const bool           sorting_enabled = m_ui->cfgs_list->isSortingEnabled();
	const int            sort_column     = m_ui->cfgs_list->sortColumn();
	const auto           sort_order      = m_ui->cfgs_list->header()->sortIndicatorOrder();
	const QSignalBlocker blocker(m_ui->cfgs_list);
	m_ui->cfgs_list->setSortingEnabled(false);
	m_selected_item = nullptr;

	// MainDialog tracks the running item, so keep its identity even if its
	// directory is no longer present. Other rows can be rebuilt from disk.
	QMap<QString, ConfigurationItem*> running_items;
	for (int index = m_ui->cfgs_list->topLevelItemCount() - 1; index >= 0; index--) {
		auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->topLevelItem(index));
		if (item->IsRunning()) {
			running_items.insert(PathKey(item->GetInfo().game_path), item);
		} else {
			delete item;
		}
	}

	const QString eboot_name = QStringLiteral("eboot.bin");
	QSet<QString> found_games;
	const auto add_game = [this, &found_games, &eboot_name,
	                       &running_items](const QString& base, const QString& game_path,
	                                       const QString& legacy_game_path, const QString& fallback,
	                                       bool archive) {
		const QString game_key = PathKey(game_path);
		if (game_key.isEmpty() || found_games.contains(game_key)) {
			return;
		}
		// Keep the index and decompression cache alive through validation, metadata and icon
		// reads, after rejecting duplicate candidates from overlapping game folders.
		const auto reader = archive ? Common::OpenArchive(GameContent::ToPath(base)) : nullptr;
		if (archive && (reader == nullptr || !GameContent::FileExists(base, eboot_name))) {
			return;
		}
		found_games.insert(game_key);

		const auto metadata =
		    GetGameMetadata(GameContent::ReadFile(base, QStringLiteral("sce_sys/param.json"),
		                                          GameContent::MaxMetadataSize),
		                    fallback);
		auto info = std::make_unique<Configuration>();
		info->custom_settings =
		    FindCustomInfo(&m_custom_infos, game_path, legacy_game_path) != nullptr;

		SetGameFiles(*info, base, game_path, metadata, archive);
		const auto* compatibility = m_compatibility->Find(info->title_id);
		if (compatibility != nullptr) {
			info->game_status  = compatibility->status;
			info->game_comment = compatibility->comment;
		}

		if (auto* item = running_items.value(game_key); item != nullptr) {
			// Refresh metadata without losing the running row's identity.
			const QSignalBlocker status_blocker(item->GetStatusCombo());
			item->GetInfo().CopyGameInfoFrom(*info);
			item->Update(true);
			item->SetCompatibilityEditable(m_compatibility->IsLocal() &&
			                               !item->GetInfo().title_id.trimmed().isEmpty());
			return;
		}

		auto* item = new ConfigurationItem(std::move(info), m_ui->cfgs_list);
		item->SetCompatibilityEditable(m_compatibility->IsLocal() &&
		                               !item->GetInfo().title_id.trimmed().isEmpty());
		connect(item->GetStatusCombo(), &QComboBox::currentIndexChanged, item,
		        [this, item](int /*index*/) {
			        if (!m_compatibility->IsLocal()) {
				        return;
			        }

			        const auto& title_id = item->GetInfo().title_id;
			        if (title_id.trimmed().isEmpty()) {
				        return;
			        }
			        item->GetInfo().game_status = static_cast<Configuration::GameStatus>(
			            item->GetStatusCombo()->currentData().toInt());
			        item->Update();
			        m_compatibility->SetStatus(title_id, item->GetInfo().game_status);
			        m_ui->cfgs_list->setCurrentItem(item);
			        SelectItem(item);
		        });
		connect(item->GetCommentEdit(), &QLineEdit::editingFinished, item, [this, item]() {
			if (!m_compatibility->IsLocal()) {
				return;
			}

			const auto& title_id = item->GetInfo().title_id;
			if (title_id.trimmed().isEmpty()) {
				return;
			}
			item->GetInfo().game_comment = item->GetCommentEdit()->text();
			item->Update();
			m_compatibility->SetComment(title_id, item->GetInfo().game_comment);
			m_ui->cfgs_list->setCurrentItem(item);
			SelectItem(item);
		});
	};
	const auto scan_archives = [&add_game](const QDir& directory, const QDir& root) {
		const auto entries = directory.entryInfoList(QDir::Files | QDir::NoSymLinks, QDir::Name);
		for (const auto& archive: entries) {
			const auto base = archive.absoluteFilePath();
			if (!Common::IsSupportedArchive(GameContent::ToPath(base))) {
				continue;
			}
			add_game(base, QDir::cleanPath(base), root.relativeFilePath(base),
			         archive.completeBaseName(), true);
		}
	};

	for (const auto& root_path: m_game_dirs) {
		QDir root(root_path);
		if (root_path.isEmpty() || !root.exists()) {
			continue;
		}

		scan_archives(root, root);
		QList<QDir> pending_dirs;
		const auto  root_subdirs =
		    root.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks);
		for (const auto& subdir: root_subdirs) {
			pending_dirs.append(QDir(subdir.absoluteFilePath()));
		}

		while (!pending_dirs.isEmpty()) {
			QDir game_dir = pending_dirs.takeFirst();
			scan_archives(game_dir, root);

			if (game_dir.exists(eboot_name)) {
				const QString game_path        = NormalizeGameDirectory(game_dir.absolutePath());
				const QString legacy_game_path = root.relativeFilePath(game_dir.absolutePath());
				add_game(game_dir.absolutePath(), game_path, legacy_game_path, game_dir.dirName(),
				         false);
				continue;
			}

			const auto subdirs =
			    game_dir.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks);
			for (const auto& subdir: subdirs) {
				pending_dirs.append(QDir(subdir.absoluteFilePath()));
			}
		}
	}

	m_ui->cfgs_list->setSortingEnabled(sorting_enabled);
	if (sorting_enabled) {
		m_ui->cfgs_list->sortItems(sort_column, sort_order);
	}
	filter_configurations(m_ui->search_line_edit->text());

	ConfigurationItem* selected_item = nullptr;
	for (int index = 0; index < m_ui->cfgs_list->topLevelItemCount(); index++) {
		auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->topLevelItem(index));
		if (!item->isHidden() && item->GetInfo().game_path == selected_path) {
			selected_item = item;
			break;
		}
	}
	m_ui->cfgs_list->setCurrentItem(selected_item);
	SelectItem(selected_item);
}

void ConfigurationListWidget::edit_configuration() {
	auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->currentItem());
	if (item == nullptr) {
		return;
	}

	auto                    info = CreateConfiguration(*item);
	ConfigurationEditDialog dlg(*info, this);
	dlg.setWindowTitle(tr("Edit game config"));
	connect(&dlg, &ConfigurationEditDialog::PreviewControllerColor, this,
	        &ConfigurationListWidget::PreviewControllerColor);

	if (dlg.exec() == QDialog::Accepted) {
		info->custom_settings           = true;
		item->GetInfo().custom_settings = true;
		auto game_path                  = info->game_path;
		delete m_custom_infos.take(game_path);
		m_custom_infos.insert(game_path, info.release());
		WriteSettings();
		item->Update();
		SelectItem(item);
	} else {
		emit Select();
	}
}

void ConfigurationListWidget::delete_configuartion() {
	auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->currentItem());
	if (item == nullptr || !item->GetInfo().custom_settings) {
		return;
	}

	if (QMessageBox::Yes == QMessageBox::question(this, tr("Clear game config"),
	                                              tr("Clear this game's config and use global settings?"))) {
		delete m_custom_infos.take(item->GetInfo().game_path);
		item->GetInfo().custom_settings = false;
		WriteSettings();
		item->Update();
		SelectItem(item);
	}
}

void ConfigurationListWidget::edit_global_settings() {
	Configuration info;
	info.CopyEmulatorSettingsFrom(m_global_info);
	info.controller = m_global_info.controller;
	info.name = tr("Global settings");

	ConfigurationEditDialog dlg(info, this);
	dlg.setWindowTitle(tr("Global settings"));
	dlg.SetGlobalSettings(m_game_dirs, m_addons_dir);
	connect(&dlg, &ConfigurationEditDialog::PreviewControllerColor, this,
	        &ConfigurationListWidget::PreviewControllerColor);
	connect(&dlg, &ConfigurationEditDialog::ImportGameSettings, this,
	        [this, &dlg]() { ImportGameSettings(&dlg); });
	connect(&dlg, &ConfigurationEditDialog::ExportGameSettings, this,
	        [this, &dlg]() { ExportGameSettings(&dlg); });

	if (dlg.exec() == QDialog::Accepted) {
		m_global_info.CopyEmulatorSettingsFrom(info);
		m_global_info.controller     = info.controller;
		const auto game_dirs         = NormalizeGameDirectories(dlg.GetGameDirectories());
		const bool game_dirs_changed = game_dirs != m_game_dirs;
		m_game_dirs                  = game_dirs;
		m_addons_dir                 = NormalizeGameDirectory(dlg.GetAddonsDirectory());
		WriteSettings();
		if (game_dirs_changed) {
			ScanGameDirectory();
		}
	}
	SelectItem(m_ui->cfgs_list->currentItem());
}

static bool IsGameSettingsTitleId(const QString& title_id) {
	static const QRegularExpression pattern(QStringLiteral("\\APPSA[0-9]{5}\\z"));
	return pattern.match(title_id).hasMatch();
}

void ConfigurationListWidget::ImportGameSettings(QWidget* parent) {
	const auto path = QFileDialog::getOpenFileName(parent, tr("Import game configs"), {},
	                                               tr("JSON files (*.json)"));
	if (path.isEmpty()) {
		return;
	}
	QFile file(path);
	if (!file.open(QIODevice::ReadOnly)) {
		QMessageBox::warning(parent, tr("Import failed"), file.errorString());
		return;
	}
	const auto document = QJsonDocument::fromJson(file.readAll());
	if (!document.isObject() || document.object().isEmpty()) {
		QMessageBox::warning(
		    parent, tr("Import failed"),
		    tr("Expected a JSON object containing game configs keyed by PPSA code."));
		return;
	}
	const auto settings = document.object();
	for (auto it = settings.constBegin(); it != settings.constEnd(); ++it) {
		Configuration info;
		QString       error;
		if (!IsGameSettingsTitleId(it.key()) || !it.value().isObject() ||
		    it.value().toObject().isEmpty() ||
		    !info.SetGameSettings(it.value().toObject(), error)) {
			QMessageBox::warning(parent, tr("Import failed"),
			                     tr("Invalid game config for %1. %2").arg(it.key(), error));
			return;
		}
	}
	struct ImportedGame {
		ConfigurationItem*             item;
		std::unique_ptr<Configuration> info;
	};
	std::vector<ImportedGame> imported;
	auto                      unmatched = settings.keys();
	for (int index = 0; index < m_ui->cfgs_list->topLevelItemCount(); ++index) {
		auto*      item     = static_cast<ConfigurationItem*>(m_ui->cfgs_list->topLevelItem(index));
		const auto title_id = item->GetInfo().title_id.trimmed().toUpper();
		if (!settings.contains(title_id)) {
			continue;
		}
		auto    info = CreateConfiguration(*item);
		QString error;
		if (!info->SetGameSettings(settings.value(title_id).toObject(), error)) {
			QMessageBox::warning(parent, tr("Import failed"),
			                     tr("Invalid game config for %1. %2").arg(title_id, error));
			return;
		}
		info->custom_settings = true;
		imported.push_back({item, std::move(info)});
		unmatched.removeAll(title_id);
	}
	auto message = imported.empty() ? tr("No matching games found in the library.")
	                                : tr("Configs will be updated for the following games:\n");
	for (const auto& game: imported) {
		message += tr("\n%1 — %2").arg(game.info->title_id.trimmed().toUpper(), game.info->name);
	}
	if (!unmatched.isEmpty()) {
		message += tr("\nGames not found: %1").arg(unmatched.join(QStringLiteral(", ")));
	}
	if (imported.empty()) {
		QMessageBox::information(parent, tr("Import game configs"), message);
		return;
	}
	QMessageBox confirmation(QMessageBox::Question, tr("Import game configs"), message,
	                         QMessageBox::Apply | QMessageBox::Cancel, parent);
	confirmation.setTextFormat(Qt::PlainText);
	confirmation.setDefaultButton(QMessageBox::Cancel);
	if (confirmation.exec() != QMessageBox::Apply) {
		return;
	}
	for (auto& [item, info]: imported) {
		const auto game_path = info->game_path;
		delete m_custom_infos.take(game_path);
		m_custom_infos.insert(game_path, info.release());
		item->GetInfo().custom_settings = true;
		item->Update();
	}
	WriteSettings();
}

void ConfigurationListWidget::ExportGameSettings(QWidget* parent) const {
	QMap<QString, const ConfigurationItem*> games;
	for (int index = 0; index < m_ui->cfgs_list->topLevelItemCount(); ++index) {
		const auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->topLevelItem(index));
		const auto& game = item->GetInfo();
		const auto  title_id = game.title_id.trimmed().toUpper();
		if (m_custom_infos.contains(game.game_path) && IsGameSettingsTitleId(title_id)) {
			games.insert(tr("%1 — %2 (%3)").arg(title_id, game.name, game.game_path), item);
		}
	}
	if (games.isEmpty()) {
		QMessageBox::information(parent, tr("Export game config"),
		                         tr("No game configs with a PPSA code were found."));
		return;
	}
	bool       accepted = false;
	const auto selected = QInputDialog::getItem(parent, tr("Export game config"), tr("Game:"),
	                                            games.keys(), 0, false, &accepted);
	if (!accepted) {
		return;
	}
	const auto& game     = games.value(selected)->GetInfo();
	const auto  title_id = game.title_id.trimmed().toUpper();
	const auto  path =
	    QFileDialog::getSaveFileName(parent, tr("Export game config"),
	                                 title_id + QStringLiteral(".json"), tr("JSON files (*.json)"));
	if (path.isEmpty()) {
		return;
	}
	const auto settings =
	    QJsonObject::fromVariantMap(m_custom_infos.value(game.game_path)->GameSettings());
	const auto data =
	    QJsonDocument(QJsonObject {{title_id, settings}}).toJson(QJsonDocument::Indented);
	QSaveFile file(path);
	if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit()) {
		QMessageBox::warning(parent, tr("Export failed"), file.errorString());
	}
}

void ConfigurationListWidget::edit_input_mapping() {
	InputMappingDialog dialog(m_global_info.host_input_mapping, m_controller_preview, this);
	if (dialog.exec() == QDialog::Accepted) {
		m_global_info.host_input_mapping = dialog.Mapping();
		WriteSettings();
	}
}

void ConfigurationListWidget::ViewTrophies() {
	auto* current = static_cast<ConfigurationItem*>(m_ui->cfgs_list->currentItem());
	auto* item    = current != nullptr ? current : m_selected_item;
	if (item == nullptr) {
		return;
	}

	const auto config = CreateConfiguration(*item);
	TrophyViewerDialog::ShowForGame(config.get(), m_runtime_directory, this);
}

void ConfigurationListWidget::ViewTrophyOverview() {
	std::vector<std::unique_ptr<Configuration>> configurations;
	std::vector<const Configuration*>            games;
	configurations.reserve(static_cast<size_t>(m_ui->cfgs_list->topLevelItemCount()));
	games.reserve(static_cast<size_t>(m_ui->cfgs_list->topLevelItemCount()));
	for (int index = 0; index < m_ui->cfgs_list->topLevelItemCount(); ++index) {
		const auto* item =
		    static_cast<const ConfigurationItem*>(m_ui->cfgs_list->topLevelItem(index));
		configurations.push_back(CreateConfiguration(*item));
		games.push_back(configurations.back().get());
	}
	TrophyViewerDialog::ShowOverview(games, m_runtime_directory, this);
}

void ConfigurationListWidget::open_game_folder() {
	auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->currentItem());
	if (item == nullptr) {
		return;
	}

	const auto base       = item->GetInfo().basedir;
	const bool is_archive = GameContent::IsArchive(base);
	const QDir game_dir(is_archive ? QFileInfo(base).absolutePath() : base);
	if (!game_dir.exists()) {
		QMessageBox::warning(this, tr("Open game folder"), tr("Game folder does not exist."));
		return;
	}

	const auto open_directory = [this, game_dir] {
		if (!QDesktopServices::openUrl(QUrl::fromLocalFile(game_dir.absolutePath()))) {
			QMessageBox::warning(this, tr("Open game folder"), tr("Could not open game folder."));
		}
	};
	if (is_archive) {
		const auto path = QFileInfo(base).absoluteFilePath();
#if defined(_WIN32)
		QProcess explorer;
		explorer.setProgram("explorer.exe");
		explorer.setNativeArguments(
		    QStringLiteral("/select,\"%1\"").arg(QDir::toNativeSeparators(path)));
		if (explorer.startDetached()) {
			return;
		}
#elif defined(__APPLE__)
		if (QProcess::startDetached("/usr/bin/open", {"-R", path})) {
			return;
		}
#elif defined(__linux__)
		auto request = QDBusMessage::createMethodCall("org.freedesktop.FileManager1",
		                                              "/org/freedesktop/FileManager1",
		                                              "org.freedesktop.FileManager1", "ShowItems");
		request << QStringList {QUrl::fromLocalFile(path).toString(QUrl::FullyEncoded)}
		        << QString();
		auto* watcher = new QDBusPendingCallWatcher(
		    QDBusConnection::sessionBus().asyncCall(request, 5000), this);
		connect(watcher, &QDBusPendingCallWatcher::finished, this,
		        [open_directory](QDBusPendingCallWatcher* call) {
			        call->deleteLater();
			        if (call->isError()) {
				        open_directory();
			        }
		        });
		return;
#endif
	}
	open_directory();
}

void ConfigurationListWidget::remove_save_data() {
	auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->currentItem());
	if (item == nullptr) {
		return;
	}

	const auto save_data_dirs = GetSaveDataDirs(item->GetInfo());
	if (save_data_dirs.isEmpty()) {
		QMessageBox::information(this, tr("Remove save data"),
		                         tr("No save data folder found for this game."));
		return;
	}

	const auto title =
	    !item->GetInfo().name.isEmpty() ? item->GetInfo().name : item->GetInfo().title_id;
	const auto text =
	    tr("Remove save data for \"%1\"?\n\nThis will delete:\n%2\n\nThis cannot be undone.")
	        .arg(title, save_data_dirs.join(QLatin1Char('\n')));

	if (QMessageBox::Yes != QMessageBox::question(this, tr("Remove save data"), text)) {
		return;
	}

	QStringList failed_dirs;
	for (const auto& path: save_data_dirs) {
		QDir dir(path);
		if (dir.exists() && !dir.removeRecursively()) {
			failed_dirs.append(path);
		}
	}

	if (!failed_dirs.isEmpty()) {
		QMessageBox::warning(this, tr("Remove save data"),
		                     tr("Could not remove:\n%1").arg(failed_dirs.join(QLatin1Char('\n'))));
	}
}

void ConfigurationListWidget::compress_game() {
	auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->currentItem());
	if (item == nullptr) {
		return;
	}

	const auto base    = item->GetInfo().basedir;
	const auto archive = base + QStringLiteral(".zar");
	const auto title   = tr("Compress to ZAR");
	if (QFileInfo::exists(archive)) {
		QMessageBox::warning(this, title,
		                     tr("%1 already exists.").arg(QDir::toNativeSeparators(archive)));
		return;
	}

	// Cancel through a flag, not the future, so a pack that already succeeded keeps its result.
	auto  canceled = std::make_shared<std::atomic_bool>(false);
	auto* progress = new QProgressDialog(
	    tr("Compressing %1...").arg(QDir::toNativeSeparators(base)), tr("Cancel"), 0, 1000, this);
	auto* watcher  = new QFutureWatcher<bool>(this);
	// Stay modal through finalization and fsync, which follow the last progress step.
	progress->setAutoReset(false);
	connect(progress, &QProgressDialog::canceled, this, [canceled] { *canceled = true; });
	connect(watcher, &QFutureWatcher<bool>::progressValueChanged, progress,
	        &QProgressDialog::setValue);
	connect(watcher, &QFutureWatcher<bool>::finished, this,
	        [this, progress, watcher, canceled, base, archive, title] {
		        // finished can arrive inside the modal dialog's setValue event processing.
		        progress->deleteLater();
		        watcher->deleteLater();
		        if (!watcher->result()) {
			        if (!*canceled) {
				        QMessageBox::warning(
				            this, title,
				            tr("Could not compress %1.").arg(QDir::toNativeSeparators(base)));
			        }
			        return;
		        }
		        if (QMessageBox::Yes ==
		                QMessageBox::question(this, title,
		                                      tr("Created %1.\n\nDelete the original folder %2?")
		                                          .arg(QDir::toNativeSeparators(archive),
		                                               QDir::toNativeSeparators(base)),
		                                      QMessageBox::Yes | QMessageBox::No, QMessageBox::No) &&
		            !QDir(base).removeRecursively()) {
			        QMessageBox::warning(
			            this, title, tr("Could not remove %1.").arg(QDir::toNativeSeparators(base)));
		        }
		        ScanGameDirectory();
	        });
	progress->open();
	watcher->setFuture(QtConcurrent::run(
	    [directory = GameContent::ToPath(base), path = GameContent::ToPath(archive),
	     canceled](QPromise<bool>& promise) {
		    promise.setProgressRange(0, 1000);
		    // A pack cancelled while queued must not touch a path a later pack may already own.
		    promise.addResult(
		        !*canceled &&
		        Common::PackArchive(directory, path, [&](uint64_t done, uint64_t total) {
			        promise.setProgressValue(static_cast<int>(done * 1000 / total));
			        return !*canceled;
		        }));
	    }));
}

void ConfigurationListWidget::report_game_status() {
	auto* item = static_cast<ConfigurationItem*>(m_ui->cfgs_list->currentItem());
	if (item == nullptr) {
		return;
	}

	const auto config        = CreateConfiguration(*item);
	const bool file_logging  = config->printf_direction == Configuration::LogDirection::File;
	const auto log_path      = GameLogFile(*config, m_runtime_directory);
	const bool log_found     = !log_path.isEmpty() && QFileInfo::exists(log_path);
	const auto expected_id   = config->title_id.trimmed();
	const auto log_title_id  = log_found ? ReadLogTitleId(log_path) : QString();
	const bool log_mismatch  = !expected_id.isEmpty() && !log_title_id.isEmpty() &&
	                          log_title_id.compare(expected_id, Qt::CaseInsensitive) != 0;
	const bool copy_log = file_logging && log_found && !log_mismatch;
	if (copy_log) {
		auto* mime = new QMimeData;
		mime->setUrls(QList<QUrl> {QUrl::fromLocalFile(log_path)});
		QApplication::clipboard()->setMimeData(mime);
	}

	if (!QDesktopServices::openUrl(GameStatusReportUrl(*config))) {
		QMessageBox::warning(this, tr("Report game status"),
		                     tr("Could not open the issue form in the default browser."));
		return;
	}
	if (!file_logging) {
		QMessageBox::warning(
		    this, tr("Report game status"),
		    tr("File logging is disabled for this game, so no log file was copied to the "
		       "clipboard.\nSet log output to File and re-run the game, or attach the log "
		       "manually."));
	} else if (!log_found) {
		QMessageBox::warning(this, tr("Report game status"),
		                     log_path.isEmpty()
		                         ? tr("KytyPS5 log file not found.")
		                         : tr("KytyPS5 log file not found:\n%1").arg(log_path));
	} else if (log_mismatch) {
		QMessageBox::warning(
		    this, tr("Report game status"),
		    tr("The log file belongs to another game (%1), so it was not copied to the "
		       "clipboard.\nRe-run this game with file logging enabled to generate its log.")
		        .arg(log_title_id));
	}
}

void ConfigurationListWidget::filter_configurations(const QString& text) {
	const auto query              = text.trimmed();
	const bool has_query          = !query.isEmpty();
	bool       selection_is_shown = false;

	for (int item_index = 0; item_index < m_ui->cfgs_list->topLevelItemCount(); item_index++) {
		auto* item = m_ui->cfgs_list->topLevelItem(item_index);
		if (item == nullptr) {
			continue;
		}

		const bool match = !has_query ||
		                   item->text(GAME_NAME_COLUMN).contains(query, Qt::CaseInsensitive) ||
		                   item->text(GAME_SERIAL_COLUMN).contains(query, Qt::CaseInsensitive);
		item->setHidden(!match);
		m_ui->cfgs_grid->setRowHidden(item_index, !match);

		if (match && item == m_selected_item) {
			selection_is_shown = true;
		}
	}

	if (m_selected_item != nullptr && !selection_is_shown) {
		m_ui->cfgs_list->clearSelection();
		m_ui->cfgs_list->setCurrentItem(nullptr);
		SelectItem(nullptr);
	}
}

void ConfigurationListWidget::SelectItem(QTreeWidgetItem* witem) {
	auto* item = static_cast<ConfigurationItem*>(witem);
	if (item == nullptr) {
		m_selected_item = nullptr;
		m_ui->game_views->SetBackgroundImage({});
		m_ui->edit_button->setEnabled(false);
		m_ui->delete_button->setEnabled(false);
		emit Select();
		return;
	}

	m_ui->delete_button->setEnabled(!item->IsRunning() && item->GetInfo().custom_settings);
	m_ui->edit_button->setEnabled(!item->IsRunning());

	m_selected_item = item;
	m_ui->game_views->SetBackgroundImage(item->GetInfo().basedir);

	emit Select();
}

void ConfigurationListWidget::list_itemDoubleClicked(QTreeWidgetItem* witem, int /*column*/) {
	SelectItem(witem);
	if (m_run_enabled) {
		emit Run();
	}
}

void ConfigurationListWidget::ShowContextMenu(QTreeWidgetItem* witem) {
	auto* item = static_cast<ConfigurationItem*>(witem);

	if (item != nullptr) {
		m_ui->cfgs_list->setCurrentItem(item);
		SelectItem(item);
	}

	QMenu      menu;
	const auto save_data_dirs = item != nullptr ? GetSaveDataDirs(item->GetInfo()) : QStringList();
	const bool has_trophy_data =
	    item != nullptr && TrophyViewerDialog::HasTrophyData(&item->GetInfo());

	QAction* action_run = menu.addAction(tr("Run"), this, SIGNAL(Run()));
	if (item != nullptr && item->GetInfo().activity_intent) {
		auto* action_activity = menu.addAction(
		    tr("Launch activity..."), this, [this, base = item->GetInfo().basedir]() {
			    QStringList activities;
			    for (const auto& id: Common::Trophies::LoadActivityIds(GameContent::Resolve(
			             base, GameContent::FromPath(Common::Trophies::UdsPackagePath(0))))) {
				    activities.append(QString::fromStdString(id));
			    }
			    if (activities.isEmpty()) {
				    QMessageBox::information(this, tr("Launch activity"),
					                         tr("The game lists no activities."));
				    return;
			    }
			    bool       ok       = false;
			    const auto activity = QInputDialog::getItem(
			        this, tr("Launch activity"), tr("Activity:"), activities, 0, false, &ok);
			    if (ok) {
				    emit Run(activity);
			    }
		    });
		action_activity->setDisabled(item->IsRunning() || !m_run_enabled);
	}
	QAction* action_open_folder =
	    menu.addAction(style()->standardIcon(QStyle::SP_DirOpenIcon), tr("Open game folder"), this,
	                   SLOT(open_game_folder()));
	QAction* action_view_trophies = menu.addAction(
	    style()->standardIcon(QStyle::SP_FileDialogContentsView), tr("View trophies..."));
	connect(action_view_trophies, &QAction::triggered, this,
	        &ConfigurationListWidget::ViewTrophies);
	QAction* action_patches = menu.addAction(tr("Cheats and patches (experimental)..."));
	connect(action_patches, &QAction::triggered, this,
	        [this, item = QPointer<ConfigurationItem>(item)]() {
		        if (item != nullptr) {
			        auto* dialog = new PatchesDialog(item->GetInfo(), this);
			        dialog->show();
		        }
	        });
	action_patches->setVisible(item != nullptr &&
	                           Cheats::IsSupportedTitleId(item->GetInfo().title_id));
	QAction* action_addcont = menu.addAction(
	    style()->standardIcon(QStyle::SP_DirIcon), tr("Additional Content..."));
	connect(action_addcont, &QAction::triggered, this,
	        [this, item = QPointer<ConfigurationItem>(item)]() {
		        if (item != nullptr) {
			        const auto title_id = item->GetInfo().title_id.trimmed().toUpper();
			        auto*      dialog   = new AdditionalContentDialog(
			            item->GetInfo(), m_addons_dir, m_addcont.value(title_id),
			            [this, title_id](const QStringList& entries) {
				            if (entries.isEmpty()) {
					            m_addcont.remove(title_id);
				            } else {
					            m_addcont.insert(title_id, entries);
				            }
				            WriteSettings();
			            },
			            this);
			        dialog->show();
		        }
	        });
	action_addcont->setEnabled(item != nullptr && !item->GetInfo().title_id.trimmed().isEmpty());
	QAction* action_compress =
	    menu.addAction(tr("Compress to ZAR..."), this, SLOT(compress_game()));
	QAction* action_remove_save_data =
	    menu.addAction(style()->standardIcon(QStyle::SP_DialogDiscardButton),
	                   tr("Remove save data..."), this, SLOT(remove_save_data()));
	QAction* action_report_status =
	    menu.addAction(tr("Report game status"), this, SLOT(report_game_status()));
	menu.addSeparator();
	QAction* action_edit =
	    menu.addAction(style()->standardIcon(QStyle::SP_FileIcon), tr("Edit game config..."),
	                   this, SLOT(edit_configuration()));
	QAction* action_delete =
	    menu.addAction(style()->standardIcon(QStyle::SP_DialogDiscardButton),
	                   tr("Clear game config"), this, SLOT(delete_configuartion()));

	if (item == nullptr) {
		menu.addSeparator();
		/*QAction *action_global = */ menu.addAction(
		    style()->standardIcon(QStyle::SP_FileDialogDetailedView), tr("Global settings..."),
		    this, SLOT(edit_global_settings()));
	}

	if (item != nullptr) {
		action_run->setDisabled(item->IsRunning());
		const auto& base = item->GetInfo().basedir;
		action_open_folder->setDisabled(!QDir(base).exists() && !GameContent::IsArchive(base));
		action_view_trophies->setDisabled(!has_trophy_data);
		action_compress->setDisabled(item->IsRunning() || !QDir(base).exists());
		action_remove_save_data->setDisabled(item->IsRunning() || save_data_dirs.isEmpty());
		action_report_status->setDisabled(item->IsRunning());
		action_edit->setDisabled(item->IsRunning());
		action_delete->setDisabled(item->IsRunning() || !item->GetInfo().custom_settings);
	} else {
		action_run->setDisabled(true);
		action_open_folder->setDisabled(true);
		action_view_trophies->setDisabled(true);
		action_compress->setDisabled(true);
		action_remove_save_data->setDisabled(true);
		action_report_status->setDisabled(true);
		action_edit->setDisabled(true);
		action_delete->setDisabled(true);
	}

	if (!m_run_enabled) {
		action_run->setDisabled(true);
	}

	menu.exec(QCursor::pos());
}
