#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <wchar.h>
#include <stddef.h>

namespace {

template <typename T, size_t N>
constexpr size_t ArrayCount(const T (&)[N]) noexcept {
    return N;
}

HMODULE g_self = nullptr;
HMODULE g_real = nullptr;
HMODULE g_jit = nullptr;
INIT_ONCE g_realOnce = INIT_ONCE_STATIC_INIT;
INIT_ONCE g_jitOnce = INIT_ONCE_STATIC_INIT;
volatile LONG g_jitInitState = 0;
volatile LONG g_jitInitError = ERROR_SUCCESS;

void Debug(const wchar_t* message) noexcept {
    OutputDebugStringW(L"[RuntimeCompatJIT version.dll] ");
    OutputDebugStringW(message);
    OutputDebugStringW(L"\r\n");
}

bool AppendFileName(wchar_t* path, size_t capacity, const wchar_t* fileName) noexcept {
    const size_t length = wcslen(path);
    if (length && path[length - 1] != L'\\' && path[length - 1] != L'/') {
        if (length + 1 >= capacity) return false;
        path[length] = L'\\';
        path[length + 1] = L'\0';
    }
    const size_t current = wcslen(path);
    const size_t fileLength = wcslen(fileName);
    if (current + fileLength + 1 > capacity) return false;
    return wcscpy_s(path + current, capacity - current, fileName) == 0;
}

BOOL CALLBACK LoadRealOnce(PINIT_ONCE, PVOID, PVOID*) {
    wchar_t path[32768]{};
    const UINT length = GetSystemDirectoryW(path, static_cast<UINT>(ArrayCount(path)));
    if (length == 0 || length >= ArrayCount(path) || !AppendFileName(path, ArrayCount(path), L"version.dll")) {
        Debug(L"cannot construct absolute System32\\version.dll path");
        return TRUE;
    }

    g_real = LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!g_real) {
        Debug(L"failed to load real System32\\version.dll");
        return TRUE;
    }
    Debug(L"loaded real System32\\version.dll");
    return TRUE;
}

FARPROC Real(const char* name) noexcept {
    InitOnceExecuteOnce(&g_realOnce, LoadRealOnce, nullptr, nullptr);
    FARPROC function = g_real ? GetProcAddress(g_real, name) : nullptr;
    if (!function) SetLastError(ERROR_PROC_NOT_FOUND);
    return function;
}

BOOL CALLBACK LoadJitOnce(PINIT_ONCE, PVOID, PVOID*) {
    wchar_t path[32768]{};
    const DWORD length = GetModuleFileNameW(g_self, path, static_cast<DWORD>(ArrayCount(path)));
    if (length == 0 || length >= ArrayCount(path) || !AppendFileName(path, ArrayCount(path), L"RuntimeCompatJIT.dll")) {
        InterlockedExchange(&g_jitInitError, static_cast<LONG>(ERROR_BUFFER_OVERFLOW));
        InterlockedExchange(&g_jitInitState, -1);
        Debug(L"cannot construct sibling RuntimeCompatJIT.dll path");
        return TRUE;
    }

    g_jit = LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!g_jit) {
        InterlockedExchange(&g_jitInitError, static_cast<LONG>(GetLastError()));
        InterlockedExchange(&g_jitInitState, -1);
        Debug(L"failed to load sibling RuntimeCompatJIT.dll");
        return TRUE;
    }

    using InitFn = BOOL(WINAPI*)(void);
    const auto initialize = reinterpret_cast<InitFn>(GetProcAddress(g_jit, "RuntimeCompatJIT_Initialize"));
    if (!initialize) {
        InterlockedExchange(&g_jitInitError, ERROR_PROC_NOT_FOUND);
        InterlockedExchange(&g_jitInitState, -1);
        Debug(L"RuntimeCompatJIT_Initialize export is missing");
        return TRUE;
    }

    if (!initialize()) {
        InterlockedExchange(&g_jitInitError, static_cast<LONG>(GetLastError()));
        InterlockedExchange(&g_jitInitState, -1);
        Debug(L"RuntimeCompatJIT_Initialize returned FALSE");
        return TRUE;
    }

    InterlockedExchange(&g_jitInitError, ERROR_SUCCESS);
    InterlockedExchange(&g_jitInitState, 1);
    Debug(L"RuntimeCompatJIT initialized successfully outside DllMain");
    return TRUE;
}

bool EnsureJit() noexcept {
    InitOnceExecuteOnce(&g_jitOnce, LoadJitOnce, nullptr, nullptr);
    return InterlockedCompareExchange(&g_jitInitState, 0, 0) == 1;
}

DWORD WINAPI JitThread(LPVOID) {
    (void)EnsureJit();
    return 0;
}

} // namespace

#define FWD(ret, name, params, args)                                          \
    extern "C" ret WINAPI Proxy_##name params {                               \
        (void)EnsureJit();                                                    \
        const auto function = reinterpret_cast<ret(WINAPI*)params>(Real(#name)); \
        return function ? function args : static_cast<ret>(0);                \
    }

FWD(BOOL,  GetFileVersionInfoA,       (LPCSTR f, DWORD h, DWORD l, LPVOID d),            (f, h, l, d))
FWD(BOOL,  GetFileVersionInfoW,       (LPCWSTR f, DWORD h, DWORD l, LPVOID d),           (f, h, l, d))
FWD(BOOL,  GetFileVersionInfoExA,     (DWORD fl, LPCSTR f, DWORD h, DWORD l, LPVOID d),  (fl, f, h, l, d))
FWD(BOOL,  GetFileVersionInfoExW,     (DWORD fl, LPCWSTR f, DWORD h, DWORD l, LPVOID d), (fl, f, h, l, d))
FWD(DWORD, GetFileVersionInfoSizeA,   (LPCSTR f, LPDWORD h),                             (f, h))
FWD(DWORD, GetFileVersionInfoSizeW,   (LPCWSTR f, LPDWORD h),                            (f, h))
FWD(DWORD, GetFileVersionInfoSizeExA, (DWORD fl, LPCSTR f, LPDWORD h),                   (fl, f, h))
FWD(DWORD, GetFileVersionInfoSizeExW, (DWORD fl, LPCWSTR f, LPDWORD h),                  (fl, f, h))
FWD(ULONG_PTR, GetFileVersionInfoByHandle, (ULONG_PTR a, ULONG_PTR b, ULONG_PTR c, ULONG_PTR d), (a, b, c, d))
FWD(BOOL,  VerQueryValueA,            (LPCVOID b, LPCSTR s, LPVOID* o, PUINT l),         (b, s, o, l))
FWD(BOOL,  VerQueryValueW,            (LPCVOID b, LPCWSTR s, LPVOID* o, PUINT l),        (b, s, o, l))
FWD(DWORD, VerFindFileA,   (DWORD fl, LPCSTR f, LPCSTR w, LPCSTR a, LPSTR c, PUINT cl, LPSTR d, PUINT dl), (fl, f, w, a, c, cl, d, dl))
FWD(DWORD, VerFindFileW,   (DWORD fl, LPCWSTR f, LPCWSTR w, LPCWSTR a, LPWSTR c, PUINT cl, LPWSTR d, PUINT dl), (fl, f, w, a, c, cl, d, dl))
FWD(DWORD, VerInstallFileA,(DWORD fl, LPCSTR s, LPCSTR d, LPCSTR sd, LPCSTR dd, LPCSTR cd, LPSTR t, PUINT tl), (fl, s, d, sd, dd, cd, t, tl))
FWD(DWORD, VerInstallFileW,(DWORD fl, LPCWSTR s, LPCWSTR d, LPCWSTR sd, LPCWSTR dd, LPCWSTR cd, LPWSTR t, PUINT tl), (fl, s, d, sd, dd, cd, t, tl))
FWD(DWORD, VerLanguageNameA,          (DWORD lang, LPSTR b, DWORD n),                    (lang, b, n))
FWD(DWORD, VerLanguageNameW,          (DWORD lang, LPWSTR b, DWORD n),                   (lang, b, n))

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = instance;
        DisableThreadLibraryCalls(instance);
        HANDLE thread = CreateThread(nullptr, 0, JitThread, nullptr, 0, nullptr);
        if (thread) CloseHandle(thread);
        else Debug(L"helper-thread creation failed; initialization will run on the first version.dll call");
    }
    return TRUE;
}
