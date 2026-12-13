#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define RUNTIMECOMPATJIT_EXPORTS
#include "RuntimeCompatJIT.h"

#include <Windows.h>
#include <TlHelp32.h>
#include <intrin.h>
#include <cstdarg>
#include <unordered_map>
#include <unordered_set>
#include <cctype>
#include <cstdlib>
#include <cwchar>

#include <algorithm>
#include <array>
#include <map>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <emmintrin.h>

#include <asmjit/asmjit.h>
#include <Zydis/Zydis.h>

#if !defined(_M_X64) && !defined(__x86_64__)
#  error RuntimeCompatJIT currently supports Windows x64 only.
#endif



namespace rcjit {

constexpr size_t kMaxInstruction = 15;
constexpr size_t kMaxStolen = 32;
constexpr size_t kCodePageSize = 0x10000; // 64 KiB per-site limit for expanded SSE2-only AVX/F16C translations
constexpr DWORD kPatchMin = 5; // rel32 JMP
constexpr DWORD kYmmThreadSlots = 65536; // power-of-two TID-indexed state slots
constexpr DWORD kYmmThreadHeaderBytes = 16; // owner TID + alignment padding
constexpr DWORD kYmmBlockBytes = kYmmThreadHeaderBytes + 256 + 320;

struct PatchRecord {
    uint8_t* site{};
    size_t length{};
    std::vector<uint8_t> original;
    void* trampoline{};
    size_t trampolineAllocation{};
};

struct JsonForceSsePatch {
    uint32_t rva{};
    std::vector<uint8_t> expected;
    std::vector<uint8_t> replacement;
};

struct JsonForceSseProfile {
    std::wstring moduleName;
    std::wstring fileName;
    std::string profileName;
    bool mainExecutable{};
    std::vector<std::wstring> aliases;
    uint16_t machine{ IMAGE_FILE_MACHINE_AMD64 };
    uint32_t imageSize{};
    uint32_t timeDateStamp{};
    uint32_t checksum{};
    uint32_t verifyRva{};
    std::vector<uint8_t> verifyBytes;
    std::vector<JsonForceSsePatch> patches;
};

struct SiteInfo {               // one translated AVX/BMI site
    void*    trampoline{};
    uint32_t length{};          // bytes that a JMP patch would overwrite
    LONG     hits{};            // updated with Interlocked* from many threads
    uint8_t  patched{};         // 1 once a permanent JMP or one-byte INT3 is installed
    uint8_t  tries{};
    uint8_t  padded{};          // stolen region spans more than one original instruction
    uint8_t  int3Only{};        // persistent one-byte breakpoint; does not cover following bytes
    uint8_t  guardedInt3{};     // temporary CPU-instruction guard while a prebuilt JIT site awaits promotion
    uint8_t  int3Eligible{};    // lazy-only translated instruction may use a one-byte INT3 site
    uint8_t  zeroUpperFast{};   // VZEROUPPER can clear the thread YMM-valid mask directly in VEH
    uint8_t  vzeroLoopTail{};   // VZEROUPPER; CLC; Jcc rel8 was relocated into a permanent JMP trampoline
    uint8_t  vzeroRetTail{};    // VZEROUPPER; RET; NOP was relocated into a permanent JMP trampoline
    uint8_t  vzeroRetBoundaryElide{}; // VZEROUPPER immediately followed by RET; replaced with three NOPs under Win64 ABI
    uint8_t  instructionLength{};
    uint8_t  bmiFaultStackBytes{};
    uint8_t  bmiFaultSavedGpr[3]{ 0xFF, 0xFF, 0xFF };
    uint8_t  orig[kMaxStolen]{};
};
struct Slab { uint8_t* base; size_t size; size_t used; };

constexpr size_t kFastInt3Capacity = 16384;
static_assert((kFastInt3Capacity & (kFastInt3Capacity - 1)) == 0, "Fast INT3 table capacity must be a power of two");
static_assert(std::atomic<uintptr_t>::is_always_lock_free, "Fast INT3 dispatch requires lock-free pointer atomics");
constexpr uintptr_t kFastInt3Registering = 1;
constexpr uintptr_t kFastInt3Tombstone = 2;
constexpr uint8_t kFastInt3ZeroUpper = 1;

struct FastInt3Entry {
    std::atomic<uintptr_t> site{ 0 };
    void* trampoline{};
    uint8_t instructionLength{};
    uint8_t flags{};
};

struct FastInt3Hit {
    void* trampoline{};
    uint8_t instructionLength{};
    uint8_t flags{};
};

std::array<FastInt3Entry, kFastInt3Capacity> g_fastInt3Sites{};

HMODULE g_self = nullptr;
HANDLE g_logFile = INVALID_HANDLE_VALUE;
std::map<uintptr_t, SiteInfo> g_sites;            // stable node addresses for asynchronous promotion, guarded by g_lock
std::vector<uintptr_t> g_hot;                      // sites ready for a permanent JMP patch
std::vector<Slab> g_slabs;                         // packed code-cache slabs (RWX, near the modules)
uint32_t g_promoteHits = 2;
SRWLOCK g_hotLock = SRWLOCK_INIT;      // guards g_hot only (tiny critical section)
SRWLOCK g_codePatchLock = SRWLOCK_INIT; // serializes code-page protection changes and byte writes across scanner/promoter threads
HANDLE  g_hotEvent = nullptr;
HANDLE  g_moduleEvent = nullptr;
HANDLE  g_resumeEvent = nullptr;
HANDLE  g_promotionWorker = nullptr;
HANDLE  g_startupThread = nullptr;
DWORD   g_resumeFallbackMs = 3000;
wchar_t g_boostNames[256] = L"audio;wwise;fmod;xaudio;mixer;ak::;sound";
int     g_boostPriority = 0;           // disabled by default; opt in only after latency testing
volatile LONG g_stopWorker = 0;
HANDLE g_worker = nullptr;
HANDLE g_diagnosticsThread = nullptr;
int g_diagnosticsEnabled = 1;
int g_audioProfile = 1;
int g_boostUnnamedHotThread = 0;
int g_akDispatchProbe = 0;
int g_akForceSse = 0; // legacy INI alias; adds AkConvolutionReverb.dll to ForceSseModules
std::vector<std::wstring> g_forceSseModules;
bool g_forceSseModulesTruncated = false;
std::vector<std::wstring> g_analyzeSseModules;
bool g_analyzeSseModulesTruncated = false;
int g_autoTranslateSseModules = 1;
volatile LONG g_mainSseAutoPrescanStarted = 0;
std::vector<JsonForceSseProfile> g_jsonForceSseProfiles;
std::vector<std::wstring> g_forceSseProfileFiles;
bool g_forceSseProfilesTruncated = false;
std::wstring g_sseProfileDir;
volatile LONG64 g_akSelectorProbeSite = 0;
volatile LONG64 g_akModuleBase = 0;
uint8_t g_akSelectorOriginalByte = 0xB8;
volatile LONG g_akSelectorHits = 0;
volatile LONG g_akSelectorFailures = 0;
volatile LONG g_akSelectorBranchMask = 0;
volatile LONG g_akSelectorRawMask = 0;
volatile LONG64 g_akSelectedTargets[3]{};
void* g_akDispatchThunkPage = nullptr;
void* g_akDispatchCounterPage = nullptr;
uintptr_t g_akDispatchThunks[7]{};
std::atomic<volatile LONG*> g_akDispatchCounters{ nullptr };
SRWLOCK g_akProbeLock = SRWLOCK_INIT;
SRWLOCK g_lock = SRWLOCK_INIT;
SRWLOCK g_promoteLock = SRWLOCK_INIT;
PVOID g_veh = nullptr;
void* g_bmiAvRelayAllocation = nullptr;
uint8_t* g_bmiAvRelayReadStub = nullptr;
bool g_initialized = false;
std::vector<PatchRecord> g_patches;
volatile LONG g_unsupported = 0;
volatile LONG g_emuCount = 0;
volatile LONG g_emuSessCount = 0;
volatile LONG g_lastError = ERROR_SUCCESS;
char g_lastMessage[256] = "not initialized";
// ---- new settings (rcjit.ini) and shared state ----
int   g_fmaMode = 1;                   // 0 = exact software blob, 1 = fast mul+add, 2 = precise (via double)
int   g_fastFmaDouble = 0;             // opt-in: non-fused packed-double fast path
DWORD g_tlsIdx = TLS_OUT_OF_INDEXES;   // TLS slot holding the direct pointer to the per-thread block
int   g_tlsFast = 1;
int   g_ymmRuntimeTrace = 0;
volatile LONG g_ymmTraceRemaining = 0;
volatile LONG g_ymmTraceSequence = 0;
constexpr LONG kYmmRuntimeTraceLimit = 160;
constexpr uint32_t kSyntheticXgetbvGpMarker = 0x31504758u; // "XGP1" after UD2
int   g_prescan = 0;                   // translate all VEX sites of a module in the background
int   g_prescanAudioPlugins = 1;       // legacy fallback when TargetModules is absent
int   g_elideVZeroUpperAtRet = 1;       // Win64 ABI: upper YMM halves are volatile across calls; skip VZEROUPPER immediately before RET
std::vector<std::wstring> g_targetModules;
bool g_targetModulesExplicit = false;
bool g_targetModulesTruncated = false;
int   g_scanModules = 1;               // scan DLLs (traps + prescan), not only the exe
// DLLs whose file name contains one of these (lower case, ; or , separated) are never touched:
// overlays / anti-cheat / DRM hooks and verifies its own code and import tables.
wchar_t g_scanExclude[512] = L"gameoverlayrenderer;easyanticheat;eossdk;beclient;battleye;denuvo;nahimic;rtsshooks;overlay";
int   g_inlineHook = 0;                // inline hook disabled; the IAT hook remains active
int   g_workerEnabled = 0;
int   g_earlyInstallEnabled = 0;
int   g_mainCpuScan = 0;
DWORD g_mainCpuScanDelayMs = 2500;
DWORD g_mainCpuScanWindowMs = 120000;
DWORD g_mainCpuScanBatchPages = 8;
volatile LONG g_initThreadId = 0;
int   g_spoofDlls = 0;                 // spoof CPUID also inside DLLs
bool  g_hostAes = false, g_hostClmul = false;
bool  g_hostBmi1 = false, g_hostBmi2 = false, g_hostLzcnt = false, g_hostMovbe = false;
static bool g_hostSse3 = false;
static bool g_forceSse2Baseline = false; // test-only: admit only SSE2-class host lowerings
static bool g_forceSse3Fallback = false; // test-only: do not emit SSE3 host lowerings
static bool g_forceSsse3Fallback = false; // test-only: do not emit SSSE3 host lowerings
static bool g_forceSse42Fallback = false; // test-only: force SSE4.2 string compares through VEH
static bool g_hostSsse3 = false;
static bool g_hostSse41 = false;
static bool g_hostSse42 = false;
static bool g_hostAvx = false;
static bool g_hostAvx2 = false;
static bool g_hostFma = false;
static bool g_hostF16c = false;
volatile LONG g_quiet = 0;             // suppresses "[err]" lines while prescanning
typedef BOOLEAN (WINAPI* RtlGenRandom_t)(PVOID, ULONG);
RtlGenRandom_t g_rtlGenRandom = nullptr;
std::unordered_set<uintptr_t> g_failedSites;   // guarded by g_lock
int g_udSkip = 0;
volatile LONG g_fallbackHits = 0;
volatile LONG g_cpuidTrapHits = 0;
volatile LONG g_xgetbvTrapHits = 0;
volatile LONG g_bmiTrapFallbackHits = 0;
volatile LONG g_int3JitDispatchHits = 0;
volatile LONG g_zeroUpperFastHits = 0;
volatile LONG g_udJitDispatchHits = 0;
volatile LONG g_vectorUdOwnerTraceCount = 0;

struct MnemStat {
    volatile LONG count{ 0 };
    volatile LONG sess{ 0 };
    volatile LONG fail{ 0 };   // sites the JIT could not translate (handled by fallback or fatal)
};

MnemStat g_mnemStats[ZYDIS_MNEMONIC_MAX_VALUE + 1];

struct ScopedSrwExclusive {
    SRWLOCK* lock;
    explicit ScopedSrwExclusive(SRWLOCK& value) noexcept : lock(&value) {
        AcquireSRWLockExclusive(lock);
    }
    ~ScopedSrwExclusive() noexcept {
        unlock();
    }
    void unlock() noexcept {
        if (lock) {
            ReleaseSRWLockExclusive(lock);
            lock = nullptr;
        }
    }
    ScopedSrwExclusive(const ScopedSrwExclusive&) = delete;
    ScopedSrwExclusive& operator=(const ScopedSrwExclusive&) = delete;
};

static size_t FastInt3Hash(uintptr_t address) noexcept {
    uint64_t value = static_cast<uint64_t>(address >> 4);
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    return static_cast<size_t>(value) & (kFastInt3Capacity - 1);
}

static bool RegisterFastInt3Site(uintptr_t address, void* trampoline,
    uint8_t instructionLength, bool zeroUpper) noexcept {
    if (!address || address <= kFastInt3Tombstone || (!zeroUpper && !trampoline))
        return false;

    const size_t start = FastInt3Hash(address);
    for (size_t probe = 0; probe < kFastInt3Capacity; ++probe) {
        FastInt3Entry& entry = g_fastInt3Sites[(start + probe) & (kFastInt3Capacity - 1)];
        uintptr_t present = entry.site.load(std::memory_order_acquire);
        if (present == address)
            return true;
        if (present != 0)
            continue;

        uintptr_t expected = 0;
        if (!entry.site.compare_exchange_strong(expected, kFastInt3Registering,
            std::memory_order_acq_rel, std::memory_order_relaxed)) {
            if (expected == address)
                return true;
            continue;
        }

        entry.trampoline = trampoline;
        entry.instructionLength = instructionLength;
        entry.flags = zeroUpper ? kFastInt3ZeroUpper : 0;
        entry.site.store(address, std::memory_order_release);
        return true;
    }
    return false;
}

static bool FindFastInt3Site(uintptr_t address, FastInt3Hit& hit) noexcept {
    const size_t start = FastInt3Hash(address);
    for (size_t probe = 0; probe < kFastInt3Capacity; ++probe) {
        const FastInt3Entry& entry = g_fastInt3Sites[(start + probe) & (kFastInt3Capacity - 1)];
        const uintptr_t present = entry.site.load(std::memory_order_acquire);
        if (present == 0)
            return false;
        if (present == address) {
            hit.trampoline = entry.trampoline;
            hit.instructionLength = entry.instructionLength;
            hit.flags = entry.flags;
            return true;
        }
    }
    return false;
}

static void UnregisterFastInt3Site(uintptr_t address) noexcept {
    if (!address || address <= kFastInt3Tombstone)
        return;
    const size_t start = FastInt3Hash(address);
    for (size_t probe = 0; probe < kFastInt3Capacity; ++probe) {
        FastInt3Entry& entry = g_fastInt3Sites[(start + probe) & (kFastInt3Capacity - 1)];
        uintptr_t present = entry.site.load(std::memory_order_acquire);
        if (present == 0)
            return;
        if (present == address) {
            entry.site.compare_exchange_strong(present, kFastInt3Tombstone,
                std::memory_order_acq_rel, std::memory_order_relaxed);
            return;
        }
    }
}

static void UnregisterFastInt3Range(uintptr_t lo, uintptr_t hi) noexcept {
    for (auto& entry : g_fastInt3Sites) {
        uintptr_t present = entry.site.load(std::memory_order_acquire);
        if (present > kFastInt3Tombstone && present >= lo && present < hi)
            entry.site.compare_exchange_strong(present, kFastInt3Tombstone,
                std::memory_order_acq_rel, std::memory_order_relaxed);
    }
}

static void ClearFastInt3Sites() noexcept {
    for (auto& entry : g_fastInt3Sites)
        entry.site.store(0, std::memory_order_relaxed);
}

void Log(const char* fmt, ...) noexcept {
    if (g_logFile == INVALID_HANDLE_VALUE) return;
    char buf[640];
    va_list ap; va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf) - 1, fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if (n > static_cast<int>(sizeof(buf)) - 1) n = static_cast<int>(sizeof(buf)) - 1;
    DWORD w = 0;
    WriteFile(g_logFile, buf, static_cast<DWORD>(n), &w, nullptr);
}

static volatile uintptr_t g_vinsertMemBase = 0;
static volatile uintptr_t g_vinsertMemAddress = 0;

static void YmmShadowTraceCallback(uint32_t op, uint32_t reg, uintptr_t laneAddress, uintptr_t ip, uint32_t aux) noexcept {
    LONG remaining = InterlockedCompareExchange(&g_ymmTraceRemaining, 0, 0);
    for (;;) {
        if (remaining <= 0) return;
        const LONG observed = InterlockedCompareExchange(&g_ymmTraceRemaining, remaining - 1, remaining);
        if (observed == remaining) break;
        remaining = observed;
    }

    const uintptr_t blockAddress = laneAddress - kYmmThreadHeaderBytes - static_cast<uintptr_t>(reg) * 16u;
    const DWORD owner = *reinterpret_cast<const volatile DWORD*>(blockAddress);
    const DWORD validMask = *reinterpret_cast<const volatile DWORD*>(blockAddress + 4);
    uint32_t value[4]{};
    if (validMask & (1u << reg))
        std::memcpy(value, reinterpret_cast<const void*>(laneAddress), sizeof(value));
    const LONG sequence = InterlockedIncrement(&g_ymmTraceSequence);
    Log("YMM-RUNTIME seq=%ld op=%s tid=%lu owner=%lu ymm=%u src2=%d block=%p lane=%p ip=%p data=%08X %08X %08X %08X\r\n",
        sequence, op ? "LOAD" : "STORE", static_cast<unsigned long>(GetCurrentThreadId()),
        static_cast<unsigned long>(owner), static_cast<unsigned>(reg), static_cast<int32_t>(aux),
        reinterpret_cast<void*>(blockAddress), reinterpret_cast<void*>(laneAddress),
        reinterpret_cast<void*>(ip), value[0], value[1], value[2], value[3]);

    if (static_cast<int32_t>(aux) == -2) {
        Log("VINSERT-MEM-RUNTIME base=%p ea=%p loaded=%08X %08X %08X %08X\r\n",
            reinterpret_cast<void*>(g_vinsertMemBase),
            reinterpret_cast<void*>(g_vinsertMemAddress),
            value[0], value[1], value[2], value[3]);
    }
}

// Page-protection helper used by code patching and trap installation.
static BOOL SetMemoryProtection(LPVOID address, SIZE_T size, DWORD protection, PDWORD oldProtection) noexcept {
    return VirtualProtect(address, size, protection, oldProtection);
}



void SetStatus(DWORD error, const char* message) noexcept {
    if (error != ERROR_SUCCESS && !g_quiet) Log("[err %lu] %s\r\n", static_cast<unsigned long>(error), message ? message : "");
    InterlockedExchange(reinterpret_cast<volatile LONG*>(&g_lastError), static_cast<LONG>(error));
    strncpy_s(g_lastMessage, message ? message : "", _TRUNCATE);
}

// Original AsmJit/Zydis mapper + existing AVX/F16C/AVX2 emitter, moved out of PE patcher.
class ZydisToAsmJitMapper {
public:
    static asmjit::x86::Gpq mapGpq(uint16_t zydisRegId) {
        static const uint16_t gpqMap[16] = {
            ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, ZYDIS_REGISTER_RBX,
            ZYDIS_REGISTER_RSP, ZYDIS_REGISTER_RBP, ZYDIS_REGISTER_RSI, ZYDIS_REGISTER_RDI,
            ZYDIS_REGISTER_R8, ZYDIS_REGISTER_R9, ZYDIS_REGISTER_R10, ZYDIS_REGISTER_R11,
            ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15
        };
        for (int i = 0; i < 16; ++i) if (zydisRegId == gpqMap[i]) return asmjit::x86::gpq(i);
        return asmjit::x86::Gpq();
    }
    static asmjit::x86::Xmm getXmmReg(uint16_t zydisRegId) {
        for (int i = 0; i < 16; ++i)
            if (zydisRegId == (uint16_t)(ZYDIS_REGISTER_XMM0 + i)) return asmjit::x86::xmm(i);
        return asmjit::x86::Xmm();
    }
    static asmjit::x86::Ymm getYmmReg(uint16_t zydisRegId) {
        for (int i = 0; i < 16; ++i)
            if (zydisRegId == (uint16_t)(ZYDIS_REGISTER_YMM0 + i)) return asmjit::x86::ymm(i);
        return asmjit::x86::Ymm();
    }
    static asmjit::Operand mapOperand(const ZydisDecodedInstruction& inst,
        const ZydisDecodedOperand& zydOp, uint64_t currentRIP) {
        if (zydOp.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            uint16_t reg = zydOp.reg.value;
            if (reg >= ZYDIS_REGISTER_YMM0 && reg <= ZYDIS_REGISTER_YMM15)
                return asmjit::x86::xmm(reg - ZYDIS_REGISTER_YMM0);
            if (reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15) return getXmmReg(reg);
            // 64-bit or 32-bit GPR
            int idx = gpArchIndex(reg);
            if (idx >= 0) {
                if (zydOp.size == 32) return asmjit::x86::gpd(idx);
                return asmjit::x86::gpq(idx);
            }
            asmjit::x86::Gpq gp = mapGpq(reg);
            if (gp.isReg()) return gp;
        }
        else if (zydOp.type == ZYDIS_OPERAND_TYPE_MEMORY) {
            asmjit::x86::Mem m;
            if (zydOp.mem.base == ZYDIS_REGISTER_RIP) {
                // Convert RIP-relative to absolute VA so the trampoline
                // (which lives at a different address) still reads the same data.
                // EA = (RIP of next instruction) + disp = currentRIP + inst.length + disp
                int64_t absAddr = static_cast<int64_t>(currentRIP) + inst.length + zydOp.mem.disp.value;
                m = asmjit::x86::ptr(static_cast<uint64_t>(absAddr));
            }
            else {
                if (zydOp.mem.base != ZYDIS_REGISTER_NONE) {
                    asmjit::x86::Gpq base = mapGpq(zydOp.mem.base);
                    if (base.isReg()) m.setBase(base);
                }
                if (zydOp.mem.index != ZYDIS_REGISTER_NONE) {
                    asmjit::x86::Gpq idx = mapGpq(zydOp.mem.index);
                    if (idx.isReg()) m.setIndex(idx);
                    m.setShift(zydOp.mem.scale == 2 ? 1 : zydOp.mem.scale == 4 ? 2 : zydOp.mem.scale == 8 ? 3 : 0);
                }
                m.setOffset(zydOp.mem.disp.value);
            }
            m.setSize(zydOp.size / 8);
            return m;
        }
        else if (zydOp.type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            return asmjit::Imm(zydOp.imm.value.s);
        }
        return asmjit::Operand();
    }
    static int gpArchIndex(uint16_t zydisRegId) {
        static const uint16_t gpq64[16] = {
            ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, ZYDIS_REGISTER_RBX,
            ZYDIS_REGISTER_RSP, ZYDIS_REGISTER_RBP, ZYDIS_REGISTER_RSI, ZYDIS_REGISTER_RDI,
            ZYDIS_REGISTER_R8, ZYDIS_REGISTER_R9, ZYDIS_REGISTER_R10, ZYDIS_REGISTER_R11,
            ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15
        };
        static const uint16_t gpd32[16] = {
            ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX, ZYDIS_REGISTER_EBX,
            ZYDIS_REGISTER_ESP, ZYDIS_REGISTER_EBP, ZYDIS_REGISTER_ESI, ZYDIS_REGISTER_EDI,
            ZYDIS_REGISTER_R8D, ZYDIS_REGISTER_R9D, ZYDIS_REGISTER_R10D, ZYDIS_REGISTER_R11D,
            ZYDIS_REGISTER_R12D, ZYDIS_REGISTER_R13D, ZYDIS_REGISTER_R14D, ZYDIS_REGISTER_R15D
        };
        for (int i = 0; i < 16; ++i)
            if (zydisRegId == gpq64[i] || zydisRegId == gpd32[i]) return i;
        return -1;
    }
    static asmjit::Operand mapBmiOperand(const ZydisDecodedInstruction& inst,
        const ZydisDecodedOperand& zydOp, uint64_t currentRIP) {
        if (zydOp.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            int idx = gpArchIndex(zydOp.reg.value);
            if (idx < 0) return asmjit::Operand();
            return (zydOp.size == 64)
                ? asmjit::Operand(asmjit::x86::gpq(idx))
                : asmjit::Operand(asmjit::x86::gpd(idx));
        }
        return mapOperand(inst, zydOp, currentRIP);
    }
};

class RuntimeEmitter {
private:
    // Per-thread emulation block: 16 YMM high halves (256 bytes) + 20 scratch slots (320 bytes).
    // One block per thread (indexed by thread id) so the game thread and the audio thread
    // never share YMM-high state or wide-vector staging slots.
    static constexpr DWORD YMM_SHADOW_BYTES = 256;
    static constexpr DWORD EMU_SCRATCH_BYTES = 320; // 20 slots: temps plus wide-vector staging (12..19)
    static constexpr DWORD THREAD_HEADER_BYTES = kYmmThreadHeaderBytes;
    static constexpr DWORD EMU_BLOCK_BYTES = THREAD_HEADER_BYTES + YMM_SHADOW_BYTES + EMU_SCRATCH_BYTES; // 592 (multiple of 16)
    static constexpr DWORD EMU_THREAD_SLOTS = kYmmThreadSlots; // power of two
    static constexpr DWORD EMU_HELPER_BYTES = 4096;
    static constexpr DWORD EMU_HELPER_OFF = (EMU_BLOCK_BYTES * (EMU_THREAD_SLOTS + 4u) + 4095u) & ~4095u;   // +4 spare blocks for probing
    static constexpr DWORD EMU_RESERVED = EMU_HELPER_OFF + EMU_HELPER_BYTES;
    static constexpr uint32_t kFma32Off = 0x6E0, kFma64Off = 0x750;
    static constexpr uint32_t kFmaBlobBytes = 1984;
    uint64_t m_helperVA = 0;
    uint64_t m_imageBase = 0;
    DWORD m_emuRVA = 0;
    uint64_t m_ymmHighVA = 0; // VA of YMM high shadow[0]
    uint64_t m_scratchVA = 0; // VA of scratch[0..3]
    uint64_t m_traceRva = 0;
    int32_t m_traceAux = -1;

    static void AdjustOperandRsp(asmjit::Operand& op, int delta) {
        if (op.isMem()) {
            auto mem = op.as<asmjit::x86::Mem>();
            if (mem.baseId() == asmjit::x86::Gp::kIdSp) {
                mem.addOffset(delta);
                op = mem;
            }
        }
    }

    // Absolute VA of thread-0 block (only used by the disabled kernel rewrite).
    uint64_t ymmHighAddr(int n) const {
        return m_ymmHighVA + THREAD_HEADER_BYTES + (uint64_t)n * 16;
    }
    uint64_t scratchAddr(int n) const {
        return m_ymmHighVA + THREAD_HEADER_BYTES + YMM_SHADOW_BYTES + (uint64_t)n * 16;
    }
    static int32_t shadowOff(int n) { return (int32_t)THREAD_HEADER_BYTES + (int32_t)(n * 16); }
    static int32_t scratchOff(int n) { return (int32_t)THREAD_HEADER_BYTES + (int32_t)YMM_SHADOW_BYTES + (int32_t)(n * 16); }

    DWORD m_stackShadowBytes = 0;
    DWORD m_stackShadowOff = 0;

    // Software FMA helper copied into a separate page owned by this DLL.
    // The source PE is never read or modified by the runtime engine.
    static const uint8_t* FmaBlob() {
        static const uint8_t blob[] = {
        0x41,0x56,0x48,0x63,0xC1,0x45,0x8D,0x59,0x01,0x41,0x55,0x41,0x54,0x55,0x57,0x56,
        0x53,0x8B,0x6C,0x24,0x60,0x48,0x8B,0x32,0x48,0x8B,0x7A,0x08,0xBA,0x01,0x00,0x00,
        0x00,0x8D,0x4D,0xFF,0x89,0xD3,0xD3,0xE3,0x42,0x8D,0x4C,0x0D,0x00,0x83,0xEB,0x01,
        0x48,0xD3,0xE0,0x29,0xDA,0x48,0x85,0xFF,0x0F,0x85,0xBA,0x00,0x00,0x00,0x48,0x0F,
        0xBD,0xCE,0x41,0xBA,0x40,0x00,0x00,0x00,0x48,0x83,0xF1,0x3F,0x41,0x29,0xC8,0x41,
        0x29,0xCA,0x41,0x83,0xC0,0x3F,0x44,0x39,0xC2,0x7F,0x65,0x44,0x89,0xD1,0x44,0x29,
        0xD9,0x85,0xC9,0x0F,0x8F,0xAE,0x00,0x00,0x00,0x44,0x89,0xD9,0x45,0x31,0xED,0x44,
        0x29,0xD1,0x48,0xD3,0xE6,0x83,0xE1,0x40,0x49,0x0F,0x45,0xF5,0x49,0x89,0xF2,0x4D,
        0x63,0xC0,0x48,0x63,0xDB,0x44,0x89,0xC9,0x49,0x8D,0x54,0x18,0xFF,0x48,0xD3,0xE2,
        0x89,0xE9,0x49,0x01,0xD2,0xBA,0x01,0x00,0x00,0x00,0xD3,0xE2,0x44,0x89,0xC9,0x83,
        0xEA,0x01,0x48,0x63,0xD2,0x48,0xD3,0xE2,0x49,0x39,0xD2,0x0F,0x83,0x17,0x01,0x00,
        0x00,0x5B,0x4C,0x09,0xD0,0x5E,0x5F,0x5D,0x41,0x5C,0x41,0x5D,0x41,0x5E,0xC3,0x90,
        0x89,0xD1,0x44,0x29,0xC1,0x41,0x29,0xCB,0x44,0x89,0xD1,0x44,0x29,0xD9,0x85,0xC9,
        0x0F,0x8F,0xC6,0x00,0x00,0x00,0x44,0x89,0xD9,0x45,0x31,0xE4,0x44,0x29,0xD1,0x48,
        0xD3,0xE6,0x83,0xE1,0x40,0x49,0x0F,0x45,0xF4,0x49,0x89,0xF2,0x44,0x39,0xC2,0x7F,
        0xC0,0xEB,0x8C,0x0F,0x1F,0x44,0x00,0x00,0x4C,0x0F,0xBD,0xD7,0xB9,0x80,0x00,0x00,
        0x00,0x49,0x83,0xF2,0x3F,0x45,0x29,0xD0,0x44,0x29,0xD1,0x41,0x83,0xC0,0x7F,0x44,
        0x39,0xC2,0x7F,0x7C,0x44,0x29,0xD9,0x49,0x89,0xF2,0x49,0x89,0xFB,0x45,0x31,0xE4,
        0x49,0x0F,0xAD,0xFA,0x49,0xD3,0xEB,0xF6,0xC1,0x40,0x4D,0x0F,0x45,0xD3,0x4D,0x0F,
        0x45,0xDC,0x45,0x31,0xF6,0x4D,0x89,0xD4,0x4D,0x89,0xDD,0x49,0xD3,0xE4,0x4D,0x0F,
        0xA5,0xD5,0xF6,0xC1,0x40,0x4D,0x0F,0x45,0xEC,0x4D,0x0F,0x45,0xE6,0x4C,0x29,0xE6,
        0x4C,0x19,0xEF,0x83,0xE9,0x01,0x45,0x31,0xED,0x45,0x31,0xF6,0xF6,0xC1,0x40,0x41,
        0x0F,0x94,0xC5,0x41,0x0F,0x95,0xC6,0x49,0xD3,0xE6,0x49,0xD3,0xE5,0x49,0x39,0xF5,
        0x4C,0x89,0xF1,0x48,0x19,0xF9,0x73,0x68,0x49,0x83,0xC2,0x01,0x44,0x39,0xC2,0x0F,
        0x8F,0x2C,0xFF,0xFF,0xFF,0xE9,0xF5,0xFE,0xFF,0xFF,0x66,0x0F,0x1F,0x44,0x00,0x00,
        0x41,0x89,0xD2,0x45,0x29,0xC2,0x45,0x29,0xD3,0x44,0x29,0xD9,0x45,0x31,0xD2,0x81,
        0xF9,0x80,0x00,0x00,0x00,0x0F,0x8F,0x06,0xFF,0xFF,0xFF,0x0F,0x85,0x66,0xFF,0xFF,
        0xFF,0x49,0xBE,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x80,0x45,0x31,0xED,0x45,0x31,
        0xD2,0xEB,0xAA,0x0F,0x1F,0x44,0x00,0x00,0x5B,0x48,0x09,0xD0,0x5E,0x5F,0x5D,0x41,
        0x5C,0x41,0x5D,0x41,0x5E,0xC3,0x66,0x2E,0x0F,0x1F,0x84,0x00,0x00,0x00,0x00,0x00,
        0x48,0x89,0xF1,0x48,0x89,0xFE,0x4C,0x31,0xE9,0x4C,0x31,0xF6,0x48,0x09,0xF1,0x0F,
        0x85,0xF7,0xFE,0xFF,0xFF,0x4C,0x89,0xD6,0x31,0xFF,0x83,0xE6,0x01,0x48,0x89,0xF1,
        0x48,0x09,0xF9,0x0F,0x85,0x6F,0xFF,0xFF,0xFF,0xE9,0xDE,0xFE,0xFF,0xFF,0x66,0x90,
        0x41,0x57,0x49,0x89,0xCA,0x44,0x89,0xC9,0x41,0x56,0x41,0x55,0x41,0x54,0x55,0x57,
        0x48,0x89,0xD7,0xBA,0x01,0x00,0x00,0x00,0x56,0x49,0x89,0xD7,0x48,0x89,0xD0,0x49,
        0x89,0xD6,0x53,0x49,0xD3,0xE7,0x4D,0x8D,0x5F,0xFF,0x48,0x81,0xEC,0x98,0x00,0x00,
        0x00,0x0F,0xB6,0x8C,0x24,0x00,0x01,0x00,0x00,0x44,0x8B,0xAC,0x24,0x00,0x01,0x00,
        0x00,0x8B,0x9C,0x24,0x08,0x01,0x00,0x00,0x8B,0xAC,0x24,0x10,0x01,0x00,0x00,0x48,
        0xD3,0xE0,0x45,0x01,0xCD,0x41,0x8D,0x49,0xFF,0x49,0xD3,0xE6,0x48,0x83,0xE8,0x01,
        0x44,0x89,0xE9,0x48,0xD3,0xE2,0x48,0x89,0xC6,0x44,0x89,0xC9,0x48,0xD3,0xE6,0x48,
        0x89,0x54,0x24,0x58,0x4C,0x09,0xF2,0x48,0x89,0x74,0x24,0x38,0x48,0x09,0xF2,0x85,
        0xDB,0x74,0x12,0x4C,0x89,0xD1,0x49,0x89,0xFA,0x48,0x89,0xCF,0x83,0xFB,0x01,0x0F,
        0x84,0xAB,0x02,0x00,0x00,0x4C,0x89,0x54,0x24,0x78,0x44,0x89,0xC9,0x4D,0x89,0xC1,
        0x4C,0x8D,0xA4,0x24,0x90,0x00,0x00,0x00,0x48,0x89,0xBC,0x24,0x88,0x00,0x00,0x00,
        0x48,0x8D,0x5C,0x24,0x78,0x4C,0x89,0x84,0x24,0x80,0x00,0x00,0x00,0x49,0x89,0xD0,
        0x4C,0x89,0xF2,0x4D,0x89,0xE6,0x4C,0x8B,0x23,0x4C,0x89,0xE6,0x48,0xD3,0xEE,0x48,
        0xF7,0xD6,0x48,0x85,0xC6,0x0F,0x84,0x05,0x02,0x00,0x00,0x48,0x83,0xC3,0x08,0x4C,
        0x39,0xF3,0x75,0xE2,0x4C,0x89,0xC2,0x4D,0x89,0xC8,0x4C,0x89,0xD3,0x41,0x89,0xC9,
        0x4C,0x89,0xC6,0x44,0x89,0xE9,0x4D,0x89,0xC4,0x48,0xD3,0xEE,0x48,0xD3,0xEB,0x31,
        0xF3,0x31,0xEB,0xD1,0xFD,0x89,0xDE,0x41,0x89,0xEE,0x48,0x89,0xFD,0x83,0xE6,0x01,
        0x89,0x74,0x24,0x34,0x48,0x89,0xFE,0x48,0xD3,0xEE,0x44,0x89,0xC9,0x49,0xD3,0xEC,
        0x41,0x31,0xF6,0x4C,0x89,0xD6,0x48,0xD3,0xED,0x48,0xD3,0xEE,0x41,0x21,0xC4,0x21,
        0xC5,0x21,0xC6,0x44,0x89,0x64,0x24,0x50,0x85,0xF6,0x89,0x6C,0x24,0x54,0x0F,0x94,
        0xC1,0x4D,0x21,0xDA,0x4C,0x89,0x54,0x24,0x40,0x41,0x0F,0x94,0xC2,0x44,0x21,0xD1,
        0x45,0x85,0xE4,0x41,0x0F,0x94,0xC2,0x4D,0x21,0xD8,0x4C,0x89,0x44,0x24,0x48,0x41,
        0x0F,0x94,0xC0,0x45,0x21,0xD0,0x39,0xC6,0x0F,0x84,0xA2,0x01,0x00,0x00,0x41,0x39,
        0xC4,0x0F,0x84,0x99,0x01,0x00,0x00,0x44,0x89,0xF3,0x83,0xE3,0x01,0x39,0xE8,0x0F,
        0x84,0xEB,0x01,0x00,0x00,0x85,0xED,0x41,0x0F,0x94,0xC2,0x49,0x21,0xFB,0x0F,0x94,
        0xC0,0x41,0x21,0xC2,0x84,0xC9,0x0F,0x85,0xB4,0x01,0x00,0x00,0x45,0x84,0xC0,0x0F,
        0x85,0xAB,0x01,0x00,0x00,0x85,0xF6,0x0F,0x84,0x13,0x02,0x00,0x00,0x4C,0x09,0x7C,
        0x24,0x40,0x8B,0x84,0x24,0x00,0x01,0x00,0x00,0x8D,0x48,0xFF,0xB8,0x01,0x00,0x00,
        0x00,0xD3,0xE0,0x8D,0x48,0xFF,0x29,0xCE,0x44,0x29,0xCE,0x45,0x85,0xE4,0x0F,0x84,
        0xDC,0x01,0x00,0x00,0x4C,0x09,0x7C,0x24,0x48,0x44,0x8B,0x44,0x24,0x50,0x48,0x8B,
        0x44,0x24,0x40,0x48,0xF7,0x64,0x24,0x48,0x41,0x29,0xC8,0x45,0x29,0xC8,0x41,0x01,
        0xF0,0x45,0x84,0xD2,0x0F,0x85,0xD6,0x01,0x00,0x00,0x85,0xED,0x0F,0x84,0x66,0x02,
        0x00,0x00,0x4D,0x09,0xFB,0x8B,0x6C,0x24,0x54,0x4C,0x89,0xDE,0x31,0xFF,0x4C,0x0F,
        0xBD,0xD0,0x29,0xCD,0x44,0x29,0xCD,0x48,0x85,0xD2,0x74,0x08,0x48,0x0F,0xBD,0xCA,
        0x44,0x8D,0x51,0x40,0xB9,0x7E,0x00,0x00,0x00,0x45,0x31,0xED,0x44,0x29,0xD1,0x48,
        0x0F,0xA5,0xC2,0x48,0xD3,0xE0,0xF6,0xC1,0x40,0x48,0x0F,0x45,0xD0,0x49,0x0F,0x45,
        0xC5,0x41,0x29,0xC8,0x4D,0x0F,0xBD,0xDB,0x49,0x83,0xF3,0x3F,0x45,0x31,0xF6,0x41,
        0x8D,0x4B,0x3F,0x48,0x0F,0xA5,0xF7,0x48,0xD3,0xE6,0xF6,0xC1,0x40,0x48,0x0F,0x45,
        0xFE,0x49,0x0F,0x45,0xF6,0x29,0xCD,0x49,0x89,0xF2,0x49,0x89,0xFB,0x41,0x39,0xE8,
        0x0F,0x8F,0x8A,0x01,0x00,0x00,0x75,0x0B,0x48,0x39,0xF0,0x48,0x89,0xD7,0x4C,0x19,
        0xDF,0x73,0x2A,0x89,0xE9,0x44,0x29,0xC1,0x41,0x89,0xE8,0x83,0xF9,0x7F,0x0F,0x8E,
        0xF5,0x01,0x00,0x00,0x8B,0x44,0x24,0x34,0x4C,0x89,0xDA,0x89,0x5C,0x24,0x34,0x89,
        0xC3,0x4C,0x89,0xD0,0x41,0xBA,0x01,0x00,0x00,0x00,0x45,0x31,0xDB,0x39,0x5C,0x24,
        0x34,0x0F,0x84,0xC1,0x01,0x00,0x00,0x4C,0x29,0xD0,0x4C,0x19,0xDA,0x48,0x89,0xC1,
        0x48,0x89,0xD3,0x31,0xD2,0x48,0x09,0xD8,0x74,0x28,0x48,0x89,0x4C,0x24,0x60,0x48,
        0x89,0x5C,0x24,0x68,0xE9,0x01,0x01,0x00,0x00,0x0F,0x1F,0x80,0x00,0x00,0x00,0x00,
        0x4D,0x85,0xDC,0x0F,0x84,0xF2,0xFD,0xFF,0xFF,0x49,0x89,0xD6,0x4C,0x89,0xE2,0x4C,
        0x09,0xF2,0x48,0x81,0xC4,0x98,0x00,0x00,0x00,0x48,0x89,0xD0,0x5B,0x5E,0x5F,0x5D,
        0x41,0x5C,0x41,0x5D,0x41,0x5E,0x41,0x5F,0xC3,0x0F,0x1F,0x80,0x00,0x00,0x00,0x00,
        0x84,0xC9,0x75,0xDE,0x45,0x84,0xC0,0x75,0xD9,0x39,0xC5,0x75,0x08,0x44,0x31,0xF3,
        0x83,0xE3,0x01,0x75,0xCD,0x48,0x63,0x54,0x24,0x34,0x48,0x8B,0x44,0x24,0x38,0x44,
        0x89,0xE9,0x48,0xD3,0xE2,0x48,0x09,0xC2,0xEB,0xB8,0x66,0x0F,0x1F,0x44,0x00,0x00,
        0x4C,0x89,0xC7,0x49,0x89,0xC8,0xE9,0x4A,0xFD,0xFF,0xFF,0x0F,0x1F,0x44,0x00,0x00,
        0x45,0x84,0xD2,0x74,0x3B,0x8B,0x54,0x24,0x34,0x44,0x89,0xE9,0x21,0xDA,0x48,0x63,
        0xD2,0x48,0xD3,0xE2,0xEB,0x8C,0x66,0x2E,0x0F,0x1F,0x84,0x00,0x00,0x00,0x00,0x00,
        0x48,0x8B,0x44,0x24,0x38,0x48,0x63,0xD3,0x44,0x89,0xE9,0x48,0xD3,0xE2,0x48,0x09,
        0xC2,0xE9,0x6C,0xFF,0xFF,0xFF,0x66,0x2E,0x0F,0x1F,0x84,0x00,0x00,0x00,0x00,0x00,
        0x48,0x8B,0x44,0x24,0x58,0x48,0x63,0xD3,0x44,0x89,0xE9,0x48,0xD3,0xE2,0x48,0xF7,
        0xD0,0x48,0x21,0xF8,0x48,0x09,0xC2,0xE9,0x46,0xFF,0xFF,0xFF,0x0F,0x1F,0x40,0x00,
        0xC7,0x44,0x24,0x50,0x01,0x00,0x00,0x00,0xE9,0x1C,0xFE,0xFF,0xFF,0x0F,0x1F,0x00,
        0xBE,0x01,0x00,0x00,0x00,0xE9,0xE8,0xFD,0xFF,0xFF,0x66,0x0F,0x1F,0x44,0x00,0x00,
        0x48,0x89,0x44,0x24,0x60,0x48,0x89,0x54,0x24,0x68,0x8B,0x84,0x24,0x00,0x01,0x00,
        0x00,0x8B,0x4C,0x24,0x34,0x48,0x8D,0x54,0x24,0x60,0x89,0x44,0x24,0x20,0xE8,0xFD,
        0xF9,0xFF,0xFF,0x48,0x89,0xC2,0xE9,0xF7,0xFE,0xFF,0xFF,0x0F,0x1F,0x44,0x00,0x00,
        0x44,0x89,0xC1,0x29,0xE9,0x83,0xF9,0x7F,0x0F,0x8F,0x96,0xFE,0xFF,0xFF,0x48,0xC7,
        0xC6,0xFF,0xFF,0xFF,0xFF,0x31,0xED,0x48,0xC7,0xC7,0xFF,0xFF,0xFF,0xFF,0x48,0xD3,
        0xE6,0xF6,0xC1,0x40,0x48,0x0F,0x45,0xFE,0x48,0x0F,0x45,0xF5,0x45,0x31,0xE4,0x48,
        0xF7,0xD6,0x48,0xF7,0xD7,0x4C,0x21,0xD6,0x4C,0x21,0xDF,0x4D,0x0F,0xAD,0xDA,0x49,
        0xD3,0xEB,0xF6,0xC1,0x40,0x48,0x89,0xF1,0x4D,0x0F,0x45,0xD3,0x4D,0x0F,0x45,0xDC,
        0x48,0x09,0xF9,0x0F,0x84,0x54,0xFE,0xFF,0xFF,0x49,0x83,0xCA,0x01,0xE9,0x4B,0xFE,
        0xFF,0xFF,0x66,0x0F,0x1F,0x44,0x00,0x00,0xC7,0x44,0x24,0x54,0x01,0x00,0x00,0x00,
        0xE9,0x90,0xFD,0xFF,0xFF,0x0F,0x1F,0x00,0x4C,0x89,0xD1,0x4C,0x89,0xDB,0x48,0x01,
        0xC1,0x48,0x11,0xD3,0xE9,0x41,0xFE,0xFF,0xFF,0x85,0xC9,0x74,0x21,0x8B,0x74,0x24,
        0x34,0x48,0x89,0xD7,0x89,0x5C,0x24,0x34,0x4C,0x89,0xDA,0x49,0x89,0xFB,0x89,0xF3,
        0x48,0x89,0xC6,0x4C,0x89,0xD0,0x49,0x89,0xF2,0xE9,0x60,0xFF,0xFF,0xFF,0x8B,0x4C,
        0x24,0x34,0x4C,0x89,0xD6,0x4C,0x89,0xDF,0x89,0x5C,0x24,0x34,0x49,0x89,0xC2,0x49,
        0x89,0xD3,0x48,0x89,0xF0,0x48,0x89,0xFA,0x89,0xCB,0xE9,0xDE,0xFD,0xFF,0xFF,0x90,
        0x85,0xD2,0x74,0x64,0x41,0x54,0x41,0x89,0xD4,0x55,0x44,0x89,0xC5,0x57,0x44,0x89,
        0xCF,0x56,0x48,0x89,0xCE,0x53,0x31,0xDB,0x48,0x83,0xEC,0x40,0x0F,0x1F,0x40,0x00,
        0x8D,0x53,0x08,0x8B,0x0C,0x9E,0x8D,0x43,0x10,0x41,0xB9,0x17,0x00,0x00,0x00,0x8B,
        0x14,0x96,0x89,0x7C,0x24,0x30,0x89,0x6C,0x24,0x28,0xC7,0x44,0x24,0x20,0x08,0x00,
        0x00,0x00,0x44,0x8B,0x04,0x86,0xE8,0xE5,0xFA,0xFF,0xFF,0x89,0x04,0x9E,0x48,0x83,
        0xC3,0x01,0x49,0x39,0xDC,0x75,0xC9,0x48,0x83,0xC4,0x40,0x5B,0x5E,0x5F,0x5D,0x41,
        0x5C,0xC3,0x66,0x0F,0x1F,0x44,0x00,0x00,0xC3,0x0F,0x1F,0x80,0x00,0x00,0x00,0x00,
        0x85,0xD2,0x74,0x64,0x41,0x54,0x41,0x89,0xD4,0x55,0x44,0x89,0xC5,0x57,0x44,0x89,
        0xCF,0x56,0x48,0x89,0xCE,0x53,0x31,0xDB,0x48,0x83,0xEC,0x40,0x0F,0x1F,0x40,0x00,
        0x8D,0x53,0x04,0x48,0x8B,0x0C,0xDE,0x8D,0x43,0x08,0x41,0xB9,0x34,0x00,0x00,0x00,
        0x48,0x8B,0x14,0xD6,0x89,0x7C,0x24,0x30,0x89,0x6C,0x24,0x28,0xC7,0x44,0x24,0x20,
        0x0B,0x00,0x00,0x00,0x4C,0x8B,0x04,0xC6,0xE8,0x73,0xFA,0xFF,0xFF,0x48,0x89,0x04,
        0xDE,0x48,0x83,0xC3,0x01,0x49,0x39,0xDC,0x75,0xC6,0x48,0x83,0xC4,0x40,0x5B,0x5E,
        0x5F,0x5D,0x41,0x5C,0xC3,0x0F,0x1F,0x00,0xC3,0x90,0x90,0x90,0x90,0x90,0x90,0x90,
        };
        return blob;
    }

    // ---- per-thread block access ----
    // Two modes:
    //  (a) session (m_sess): EmitInstr opened ONE block for the whole emulated instruction; m_blkId holds the
    //      block pointer and m_tmpId is a spare GPR. Helpers are then plain movups (no push/pop/pushfq).
    //  (b) standalone: every helper opens its own short block (RAX/RDX/FLAGS saved and restored).
    // The block is selected by TEB.ClientId.UniqueThread (gs:[0x48]) so threads never share YMM-high/scratch state.
    bool m_sess = false;
    int  m_blkId = 0, m_tmpId = 2, m_tmp2Id = -1;
    bool m_keepFlagsAtEnd = false;
    bool m_zeroUpper = true;
    uint32_t m_extraUsedMask = 0;
    bool m_forceSession = false;
    int  m_blkUses = 0;               // counted by the dry run to decide whether a session pays off
	int  m_pendingZeroYd = -1;        // set by EmitInstr: VEX.128 destination whose YMM-high must be cleared
    bool m_zeroDone = false;          // set by EmitInstrSess when the clearing was folded into the session
    bool m_dryRun = false;
    uint8_t m_lastBmiFaultStackBytes = 0;
    uint8_t m_lastBmiFaultSavedGpr[3] = { 0xFF, 0xFF, 0xFF };

    void emitBlockBeginRegs(asmjit::x86::Assembler& a, int blkId, int tmpId, int tmp2Id = -1) {
        asmjit::x86::Gp blk = asmjit::x86::gpq(blkId);
        asmjit::x86::Gp tmp64 = asmjit::x86::gpq(tmpId);
        asmjit::x86::Gp tmp32 = asmjit::x86::gpd(tmpId);
        a.pushfq();
        a.push(blk);
        a.push(tmp64);
        if (tmp2Id >= 0) a.push(asmjit::x86::gpq(tmp2Id));
        asmjit::Label done = a.newLabel();
        const bool useTls = (g_tlsIdx < 64);
        const uint32_t tlsOff = 0x1480u + g_tlsIdx * 8u;
        auto tlsAccess = [&](uint8_t opcode) {      // 0x8B: mov blk, gs:[off]   0x89: mov gs:[off], blk
            a.db(0x65);
            a.db((uint8_t)(0x48 | (blkId >= 8 ? 0x04 : 0)));
            a.db(opcode);
            a.db((uint8_t)(0x04 | ((blkId & 7) << 3)));
            a.db(0x25);
            a.db((uint8_t)tlsOff); a.db((uint8_t)(tlsOff >> 8)); a.db((uint8_t)(tlsOff >> 16)); a.db((uint8_t)(tlsOff >> 24));
        };
        if (useTls) { tlsAccess(0x8B); a.test(blk, blk); a.jnz(done); }   // fast path: pointer already cached
        // ---- slow path (unchanged): TID-hashed block with probing ----
        a.db(0x65);
        if (tmpId >= 8) a.db(0x44);
        a.db(0x8B);
        a.db((uint8_t)(0x04 | ((tmpId & 7) << 3)));
        a.db(0x25); a.db(0x48); a.db(0x00); a.db(0x00); a.db(0x00);
        a.shr(tmp32, asmjit::Imm(2));
        a.and_(tmp32, asmjit::Imm((int64_t)(EMU_THREAD_SLOTS - 1)));
        a.imul(tmp32, tmp32, asmjit::Imm((int64_t)EMU_BLOCK_BYTES));
        a.mov(blk, asmjit::Imm(static_cast<int64_t>(m_ymmHighVA)));
        a.add(blk, tmp64);
        a.db(0x65);
        if (tmpId >= 8) a.db(0x44);
        a.db(0x8B);
        a.db((uint8_t)(0x04 | ((tmpId & 7) << 3)));
        a.db(0x25); a.db(0x48); a.db(0x00); a.db(0x00); a.db(0x00);
        a.shr(tmp32, asmjit::Imm(2));
        a.and_(tmp32, asmjit::Imm((int64_t)(EMU_THREAD_SLOTS - 1)));
        asmjit::Label slotReady = a.newLabel(), claim = a.newLabel();
        for (int probe = 0; probe < 4; ++probe) {
            a.cmp(asmjit::x86::dword_ptr(blk), tmp32);
            a.je(slotReady);
            if (probe == 3) break;
            a.cmp(asmjit::x86::dword_ptr(blk), asmjit::Imm(0));
            a.je(claim);
            a.add(blk, asmjit::Imm((int64_t)EMU_BLOCK_BYTES));
        }
        a.bind(claim);
        a.mov(asmjit::x86::dword_ptr(blk), tmp32);
        a.mov(asmjit::x86::dword_ptr(blk, 4), asmjit::Imm(0));
        a.movups(asmjit::x86::ptr(blk, scratchOff(11)), asmjit::x86::xmm15);
        a.pxor(asmjit::x86::xmm15, asmjit::x86::xmm15);
        for (int i = 0; i < 16; ++i)
            a.movups(asmjit::x86::ptr(blk, shadowOff(i)), asmjit::x86::xmm15);
        a.movups(asmjit::x86::xmm15, asmjit::x86::ptr(blk, scratchOff(11)));
        a.bind(slotReady);
        if (useTls) tlsAccess(0x89);                  // cache the pointer for the next time
        a.bind(done);
    }
	
    void emitBlockEndRegs(asmjit::x86::Assembler& a, int blkId, int tmpId, int tmp2Id, bool keepFlags) {
        if (tmp2Id >= 0) a.pop(asmjit::x86::gpq(tmp2Id));
        a.pop(asmjit::x86::gpq(tmpId));
        a.pop(asmjit::x86::gpq(blkId));
        if (keepFlags) a.lea(asmjit::x86::rsp, asmjit::x86::ptr(asmjit::x86::rsp, 8));
        else a.popfq();
    }
    void emitBlockBegin(asmjit::x86::Assembler& a) { emitBlockBeginRegs(a, 0, 2, -1); } // rax = block, rdx = tmp
    void emitBlockEnd(asmjit::x86::Assembler& a) { emitBlockEndRegs(a, 0, 2, -1, false); }
    void emitBlockEnter(asmjit::x86::Assembler& a) { ++m_blkUses; if (!m_sess) emitBlockBegin(a); }
    void emitBlockLeave(asmjit::x86::Assembler& a) { if (!m_sess) emitBlockEnd(a); }
    asmjit::x86::Mem blockMem(int32_t off) const {
        return asmjit::x86::ptr(m_sess ? asmjit::x86::gpq(m_blkId) : asmjit::x86::rax, off);
    }
    asmjit::x86::Mem blockDwordMem(int32_t off) const {
        asmjit::x86::Mem m = blockMem(off);
        m.setSize(4);
        return m;
    }
    // 32-bit GPR usable as a constant carrier (in a session it is already saved; standalone it must be saved by the user)
    asmjit::x86::Gp constTmp() const {
        return m_sess ? asmjit::x86::gpd(m_tmpId) : asmjit::x86::eax;
    }

    void emitSaveXmmToScratch(asmjit::x86::Assembler& a, asmjit::x86::Xmm x, int slot) {
        emitBlockEnter(a);
        a.movups(blockMem(scratchOff(slot)), x);
        emitBlockLeave(a);
    }
    void emitLoadXmmFromScratch(asmjit::x86::Assembler& a, asmjit::x86::Xmm x, int slot) {
        emitBlockEnter(a);
        a.movups(x, blockMem(scratchOff(slot)));
        emitBlockLeave(a);
    }
    void emitYmmRuntimeTrace(asmjit::x86::Assembler& a, int n, bool isLoad) {
        if (!g_ymmRuntimeTrace) return;

        using namespace asmjit::x86;
        asmjit::Label skip = a.newLabel();
        asmjit::Label done = a.newLabel();

        a.pushfq();
        a.push(rax);
        a.mov(rax, asmjit::Imm(static_cast<int64_t>(reinterpret_cast<uintptr_t>(&g_ymmTraceRemaining))));
        a.cmp(dword_ptr(rax), asmjit::Imm(0));
        a.jle(skip);
        a.pop(rax);
        a.popfq();

        const int blockReg = m_sess ? m_blkId : 0;
        const bool preserveBlock = blockReg == 0 || blockReg == 1 || blockReg == 2 ||
            blockReg == 8 || blockReg == 9 || blockReg == 10 || blockReg == 11;
        const int baseReg = preserveBlock ? 3 : blockReg;

        a.pushfq();
        a.push(rax); a.push(rcx); a.push(rdx); a.push(rbx); a.push(rbp);
        a.push(rsi); a.push(rdi); a.push(r8); a.push(r9); a.push(r10);
        a.push(r11); a.push(r12); a.push(r13); a.push(r14); a.push(r15);
        a.mov(rbp, rsp);
        if (preserveBlock) a.mov(gpq(baseReg), gpq(blockReg));
        a.and_(rsp, asmjit::Imm(-16));
        a.sub(rsp, asmjit::Imm(320));

        // Win64 stack argument #5 lives at [rsp+32]. Keep it separate from
        // the saved XMM register bank; otherwise writing traceAux there
        // silently overwrites the low DWORD of the saved XMM0 value.
        for (int i = 0; i < 16; ++i)
            a.movdqu(ptr(rsp, 48 + i * 16), xmm(i));
        a.stmxcsr(ptr(rsp, 304));

        a.lea(rax, ptr(gpq(baseReg), shadowOff(n)));
        a.mov(r8, rax);
        a.mov(ecx, asmjit::Imm(isLoad ? 1 : 0));
        a.mov(edx, asmjit::Imm(n));
        a.mov(r9, asmjit::Imm(static_cast<int64_t>(m_traceRva)));
        a.mov(dword_ptr(rsp, 32), asmjit::Imm(static_cast<int64_t>(m_traceAux)));
        a.mov(rax, asmjit::Imm(static_cast<int64_t>(reinterpret_cast<uintptr_t>(&YmmShadowTraceCallback))));
        a.call(rax);

        a.ldmxcsr(ptr(rsp, 304));
        for (int i = 0; i < 16; ++i)
            a.movdqu(xmm(i), ptr(rsp, 48 + i * 16));

        if (preserveBlock) a.mov(gpq(blockReg), gpq(baseReg));
        a.mov(rsp, rbp);
        a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12); a.pop(r11);
        a.pop(r10); a.pop(r9); a.pop(r8); a.pop(rdi); a.pop(rsi);
        a.pop(rbp); a.pop(rbx); a.pop(rdx); a.pop(rcx); a.pop(rax);
        a.popfq();
        a.jmp(done);

        a.bind(skip);
        a.pop(rax);
        a.popfq();
        a.bind(done);
    }

    void emitInsertYmmHighFromShadow(asmjit::x86::Assembler& a, int n) {
        if (!g_hostAvx) return;
        asmjit::x86::Mem high = blockMem(shadowOff(n));
        high.setSize(16);
        a.vinsertf128(asmjit::x86::ymm(n), asmjit::x86::ymm(n), high, asmjit::Imm(1));
    }

    void emitLoadYmmHigh(asmjit::x86::Assembler& a, int n, asmjit::x86::Xmm scratch) {
        emitBlockEnter(a);
        if (g_hostAvx) {
            asmjit::x86::Mem high = blockMem(shadowOff(n));
            high.setSize(16);
            a.vextractf128(high, asmjit::x86::ymm(n), asmjit::Imm(1));
            a.pushfq();
            a.or_(blockDwordMem(4), asmjit::Imm(1u << n));
            a.popfq();
        }
        if (g_hostAvx) {
            a.movups(scratch, blockMem(shadowOff(n)));
        } else {
            asmjit::Label zero = a.newLabel();
            asmjit::Label loaded = a.newLabel();
            a.pushfq();
            a.test(blockDwordMem(4), asmjit::Imm(1u << n));
            a.jz(zero);
            a.popfq();
            a.movups(scratch, blockMem(shadowOff(n)));
            a.jmp(loaded);
            a.bind(zero);
            a.popfq();
            a.pxor(scratch, scratch);
            a.bind(loaded);
        }
        emitYmmRuntimeTrace(a, n, true);
        emitBlockLeave(a);
    }
    void emitStoreYmmHigh(asmjit::x86::Assembler& a, int n, asmjit::x86::Xmm src) {
        if (!m_sess && g_tlsIdx < 64 && !g_hostAvx && !g_ymmRuntimeTrace) {
            ++m_blkUses;
            asmjit::Label slow = a.newLabel();
            asmjit::Label done = a.newLabel();
            const uint32_t tlsOff = 0x1480u + g_tlsIdx * 8u;

            a.pushfq();
            a.push(asmjit::x86::rax);
            a.db(0x65);
            a.db(0x48);
            a.db(0x8B);
            a.db(0x04);
            a.db(0x25);
            a.db(static_cast<uint8_t>(tlsOff));
            a.db(static_cast<uint8_t>(tlsOff >> 8));
            a.db(static_cast<uint8_t>(tlsOff >> 16));
            a.db(static_cast<uint8_t>(tlsOff >> 24));
            a.test(asmjit::x86::rax, asmjit::x86::rax);
            a.jz(slow);
            a.movups(asmjit::x86::ptr(asmjit::x86::rax, shadowOff(n)), src);
            a.or_(asmjit::x86::dword_ptr(asmjit::x86::rax, 4), asmjit::Imm(1u << n));
            a.pop(asmjit::x86::rax);
            a.popfq();
            a.jmp(done);

            a.bind(slow);
            a.pop(asmjit::x86::rax);
            a.popfq();
            emitBlockBegin(a);
            a.movups(blockMem(shadowOff(n)), src);
            a.pushfq();
            a.or_(blockDwordMem(4), asmjit::Imm(1u << n));
            a.popfq();
            emitBlockEnd(a);
            a.bind(done);
            return;
        }

        emitBlockEnter(a);
        a.movups(blockMem(shadowOff(n)), src);
        a.pushfq();
        a.or_(blockDwordMem(4), asmjit::Imm(1u << n));
        a.popfq();
        emitInsertYmmHighFromShadow(a, n);
        emitYmmRuntimeTrace(a, n, false);
        emitBlockLeave(a);
    }

    static int ymmIndexFromOperand(const ZydisDecodedOperand& op) {
        if (op.type != ZYDIS_OPERAND_TYPE_REGISTER) return -1;
        uint16_t r = op.reg.value;
        if (r >= ZYDIS_REGISTER_YMM0 && r <= ZYDIS_REGISTER_YMM15)
            return (int)(r - ZYDIS_REGISTER_YMM0);
        if (r >= ZYDIS_REGISTER_XMM0 && r <= ZYDIS_REGISTER_XMM15)
            return (int)(r - ZYDIS_REGISTER_XMM0);
        return -1;
    }

    static bool isYmmOp(const ZydisDecodedOperand& op) {
        return op.type == ZYDIS_OPERAND_TYPE_REGISTER &&
            op.reg.value >= ZYDIS_REGISTER_YMM0 && op.reg.value <= ZYDIS_REGISTER_YMM15;
    }
    static bool is256BitOp(const ZydisDecodedOperand& op) {
        if (isYmmOp(op)) return true;
        if (op.type == ZYDIS_OPERAND_TYPE_MEMORY && (op.size == 256 || op.size == 32)) return true;
        if (op.size == 256 || op.size == 32) return true; // bits or bytes depending on Zydis
        return false;
    }

public:
    explicit RuntimeEmitter(uint64_t ymmShadowBase) { m_ymmHighVA = ymmShadowBase; }
    bool InstallFmaHelper() {
        if (!m_ymmHighVA || kFmaBlobBytes > EMU_HELPER_BYTES) return false;
        m_helperVA = m_ymmHighVA + EMU_HELPER_OFF;
        void* dst = reinterpret_cast<void*>(m_helperVA);
        std::memcpy(dst, FmaBlob(), kFmaBlobBytes);
        DWORD oldProtect{};
        if (!SetMemoryProtection(dst, EMU_HELPER_BYTES, PAGE_EXECUTE_READ, &oldProtect)) {
            m_helperVA = 0;
            return false;
        }
        FlushInstructionCache(GetCurrentProcess(), dst, kFmaBlobBytes);
        return true;
    }

    bool EmitVZeroUpperFast(asmjit::x86::Assembler& a) {
        InterlockedIncrement(&g_emuCount);
        InterlockedIncrement(&g_mnemStats[ZYDIS_MNEMONIC_VZEROUPPER].count);

        if (g_hostAvx || g_tlsIdx >= 64) {
            emitBlockEnter(a);
            a.mov(blockDwordMem(4), asmjit::Imm(0));
            if (g_hostAvx) a.vzeroupper();
            emitBlockLeave(a);
            return true;
        }

        asmjit::Label slow = a.newLabel();
        asmjit::Label done = a.newLabel();
        const uint32_t tlsOff = 0x1480u + g_tlsIdx * static_cast<uint32_t>(sizeof(void*));

        a.pushfq();
        a.push(asmjit::x86::rax);
        a.push(asmjit::x86::rdx);

        a.db(0x65); a.db(0x48); a.db(0x8B); a.db(0x04); a.db(0x25);
        a.dd(tlsOff);                                  // mov rax, gs:[TlsSlots + g_tlsIdx*8]
        a.test(asmjit::x86::rax, asmjit::x86::rax);
        a.jz(slow);

        a.db(0x65); a.db(0x8B); a.db(0x14); a.db(0x25);
        a.dd(0x48);                                    // mov edx, gs:[TEB.ClientId.UniqueThread]
        a.shr(asmjit::x86::edx, asmjit::Imm(2));
        a.and_(asmjit::x86::edx, asmjit::Imm(kYmmThreadSlots - 1u));
        a.cmp(asmjit::x86::dword_ptr(asmjit::x86::rax), asmjit::x86::edx);
        a.jne(slow);
        a.mov(asmjit::x86::dword_ptr(asmjit::x86::rax, 4), asmjit::Imm(0));

        a.pop(asmjit::x86::rdx);
        a.pop(asmjit::x86::rax);
        a.popfq();
        a.jmp(done);

        a.bind(slow);
        a.pop(asmjit::x86::rdx);
        a.pop(asmjit::x86::rax);
        a.popfq();
        emitBlockEnter(a);                            // initializes/caches a block on this thread if TLS is empty
        a.mov(blockDwordMem(4), asmjit::Imm(0));
        emitBlockLeave(a);

        a.bind(done);
        return true;
    }

    bool operandUsesXmm(const ZydisDecodedOperand& op, uint16_t xmmId) {
        if (op.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            uint16_t reg = op.reg.value;
            if (reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15) return reg == xmmId;
            if (reg >= ZYDIS_REGISTER_YMM0 && reg <= ZYDIS_REGISTER_YMM15)
                return (ZYDIS_REGISTER_XMM0 + (reg - ZYDIS_REGISTER_YMM0)) == xmmId;
        }
        return false;
    }

    asmjit::x86::Xmm FindFreeXmmScratch(const std::vector<ZydisDecodedOperand>& ops) {
        for (int xmmId = ZYDIS_REGISTER_XMM15; xmmId >= ZYDIS_REGISTER_XMM0; --xmmId) {
            bool used = false;
            for (const auto& op : ops) if (operandUsesXmm(op, (uint16_t)xmmId)) { used = true; break; }
            if (!used) return asmjit::x86::xmm(xmmId - ZYDIS_REGISTER_XMM0);
        }
        return asmjit::x86::Xmm();
    }

    void SaveXmmToStack(asmjit::x86::Assembler& a, asmjit::x86::Xmm scratch) {
        a.push(asmjit::x86::rax);
        a.sub(asmjit::x86::rsp, 16);
        a.movups(asmjit::x86::ptr(asmjit::x86::rsp), scratch);
    }

    void RestoreXmmFromStack(asmjit::x86::Assembler& a, asmjit::x86::Xmm scratch) {
        a.movups(scratch, asmjit::x86::ptr(asmjit::x86::rsp));
        a.add(asmjit::x86::rsp, 16);
        a.pop(asmjit::x86::rax);
    }

    bool EmulateXGETBV(asmjit::x86::Assembler& a) {
        // The guest exposes XCR0 only. CPUID.0D.1:EAX[2] is cleared, so every
        // nonzero ECX must raise #GP(0), including XGETBV(1).
        // The UD2 marker is translated to the native Windows #GP mapping (EXCEPTION_ACCESS_VIOLATION) by VehHandler.
        // Keep RFLAGS unchanged on both the valid and faulting paths.
        using namespace asmjit::x86;
        asmjit::Label validXcr = a.newLabel();
        a.pushfq();
        a.test(ecx, ecx);
        a.jz(validXcr);
        a.popfq();
        a.ud2();
        a.dd(kSyntheticXgetbvGpMarker);
        a.bind(validXcr);
        a.mov(eax, asmjit::Imm(7));
        a.xor_(edx, edx);
        a.popfq();
        return true;
    }

    // FIX: the old version used dst as a temp for the high lane AFTER writing the low lane
    // (destroying it) and, for imm=1, overwrote dst before reading src2 when dst==src2.
    bool EmulateVINSERTF128(const ZydisDecodedInstruction& inst, asmjit::x86::Assembler& a,
        const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3) {
        // vinsertf128/vinserti128 dest, src1, src2, imm8 (both are lane copies).
        if (!op0.isReg() || ops.size() < 3) return false;
        int yd = ymmIndexFromOperand(ops[0]);
        int y1 = ymmIndexFromOperand(ops[1]);
        if (yd < 0 || y1 < 0) return false;

        asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
        int imm = 0;
        if (op3.isImm()) imm = static_cast<int>(op3.as<asmjit::Imm>().value()) & 1;

        const uint32_t dReg = ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER ? ops[0].reg.value : 0xFFFFu;
        const uint32_t s1Reg = ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER ? ops[1].reg.value : 0xFFFFu;
        const uint32_t s2Reg = ops[2].type == ZYDIS_OPERAND_TYPE_REGISTER ? ops[2].reg.value : 0xFFFFu;
        const int s2Index = ymmIndexFromOperand(ops[2]);
        const uint32_t s2Base = ops[2].type == ZYDIS_OPERAND_TYPE_MEMORY ? ops[2].mem.base : 0xFFFFu;
        const uint32_t s2IndexReg = ops[2].type == ZYDIS_OPERAND_TYPE_MEMORY ? ops[2].mem.index : 0xFFFFu;
        const int64_t s2Disp = ops[2].type == ZYDIS_OPERAND_TYPE_MEMORY ? ops[2].mem.disp.value : 0;
        if (!g_quiet && !m_dryRun) {
            Log("VINSERT-DECODE rva=0x%llX mnemonic=%s imm=%d dstType=%u dstSize=%u dstReg=%u src1Type=%u src1Size=%u src1Reg=%u src2Type=%u src2Size=%u src2Reg=%u src2Index=%d src2Base=%u src2IndexReg=%u src2Scale=%u src2Disp=%lld\r\n",
                static_cast<unsigned long long>(m_traceRva), ZydisMnemonicGetString(inst.mnemonic), imm,
                static_cast<unsigned>(ops[0].type), ops[0].size, dReg,
                static_cast<unsigned>(ops[1].type), ops[1].size, s1Reg,
                static_cast<unsigned>(ops[2].type), ops[2].size, s2Reg, s2Index,
                s2Base, s2IndexReg,
                ops[2].type == ZYDIS_OPERAND_TYPE_MEMORY ? static_cast<unsigned>(ops[2].mem.scale) : 0u,
                static_cast<long long>(s2Disp));
        }

        if (imm == 0) {
            // high(dest) = high(src1). Preserve dst's low lane only when src2 aliases dst.
            const bool preserveDstLow = op2.isReg() && s2Index == yd;
            if (y1 != yd) {
                if (preserveDstLow) emitSaveXmmToScratch(a, dst, 1);
                emitLoadYmmHigh(a, y1, dst);
                emitStoreYmmHigh(a, yd, dst);
                if (preserveDstLow) emitLoadXmmFromScratch(a, dst, 1);
            }
            // low(dest) = src2
            if (op2.isReg()) {
                int s2_id = s2Index;
                asmjit::x86::Xmm src2 = asmjit::x86::xmm(s2_id >= 0 ? s2_id : op2.as<asmjit::x86::Reg>().id());
                if (dst.id() != src2.id()) a.movaps(dst, src2);
            }
            else if (op2.isMem()) {
                asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>();
                m.setSize(16);
                a.movups(dst, m);
            }
        }
        else {
            // high(dest) = src2  -- done first, while src2 (possibly == dst) is still intact
            if (op2.isReg()) {
                int s2_id = ymmIndexFromOperand(ops[2]);
                asmjit::x86::Xmm src2 = asmjit::x86::xmm(s2_id >= 0 ? s2_id : op2.as<asmjit::x86::Reg>().id());
                m_traceAux = s2_id;
                emitStoreYmmHigh(a, yd, src2);
                m_traceAux = -1;
            }
            else if (op2.isMem()) {
                asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>();
                m.setSize(16);
                if (g_ymmRuntimeTrace && ops[2].type == ZYDIS_OPERAND_TYPE_MEMORY &&
                    ops[2].mem.base == ZYDIS_REGISTER_RBP &&
                    ops[2].mem.index == ZYDIS_REGISTER_NONE) {
                    a.push(asmjit::x86::rax);
                    a.push(asmjit::x86::r11);
                    a.mov(asmjit::x86::r11, asmjit::x86::rbp);
                    a.mov(asmjit::x86::rax, asmjit::Imm(static_cast<int64_t>(reinterpret_cast<uintptr_t>(&g_vinsertMemBase))));
                    a.mov(asmjit::x86::qword_ptr(asmjit::x86::rax), asmjit::x86::r11);
                    a.lea(asmjit::x86::r11, m);
                    a.mov(asmjit::x86::qword_ptr(asmjit::x86::rax, 8), asmjit::x86::r11);
                    a.pop(asmjit::x86::r11);
                    a.pop(asmjit::x86::rax);
                }
                const bool preserveDstLow = (y1 == yd);
                if (preserveDstLow) emitSaveXmmToScratch(a, dst, 1);
                a.movups(dst, m);
                m_traceAux = -2;
                emitStoreYmmHigh(a, yd, dst);
                m_traceAux = -1;
                if (preserveDstLow) emitLoadXmmFromScratch(a, dst, 1);
            }
            // low(dest) = low(src1)
            if (y1 != yd) a.movaps(dst, asmjit::x86::xmm(y1));
        }
        return true;
    }

    bool EmulateVEXTRACTF128(asmjit::x86::Assembler& a,
        const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op1.isReg() || !op2.isImm()) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0 || !isYmmOp(ops[1])) return false;
        const int lane = static_cast<int>(op2.as<asmjit::Imm>().value()) & 1;
        asmjit::x86::Xmm temp = FindFreeXmmScratch(ops);
        if (temp.isNone()) return false;
        emitSaveXmmToScratch(a, temp, 3);
        if (lane == 0) {
            if (op0.isReg()) a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(ys));
            else if (op0.isMem()) { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(m, asmjit::x86::xmm(ys)); }
            else { emitLoadXmmFromScratch(a, temp, 3); return false; }
        } else {
            emitLoadYmmHigh(a, ys, temp);
            if (op0.isReg()) a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), temp);
            else if (op0.isMem()) { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(m, temp); }
            else { emitLoadXmmFromScratch(a, temp, 3); return false; }
        }
        emitLoadXmmFromScratch(a, temp, 3);
        return true;
    }

    bool EmulateVZEROUPPER(asmjit::x86::Assembler& a) {
        // A zero valid-mask makes every virtual YMM high lane read as zero without touching 256 bytes.
        emitBlockEnter(a);
        a.mov(blockDwordMem(4), asmjit::Imm(0));
        if (g_hostAvx) a.vzeroupper();
        emitBlockLeave(a);
        return true;
    }

    bool EmulateVZEROALL(asmjit::x86::Assembler& a) {
        // Clear all virtual YMM high lanes with one mask write and clear all XMM low lanes.
        emitBlockEnter(a);
        a.mov(blockDwordMem(4), asmjit::Imm(0));
        if (g_hostAvx) a.vzeroall();
        emitBlockLeave(a);
        for (int i = 0; i < 16; ++i)
            a.pxor(asmjit::x86::xmm(i), asmjit::x86::xmm(i));
        return true;
    }

    bool EmitClearUpperForVex128(asmjit::x86::Assembler& a,
        const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops) {
        if (inst.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || ops.empty()) return true;
        if (inst.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER || inst.mnemonic == ZYDIS_MNEMONIC_VZEROALL ||
            inst.mnemonic == ZYDIS_MNEMONIC_VPTEST) return true;
        if (ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
            ops[0].reg.value < ZYDIS_REGISTER_XMM0 || ops[0].reg.value > ZYDIS_REGISTER_XMM15)
            return true;
        const int dst = static_cast<int>(ops[0].reg.value - ZYDIS_REGISTER_XMM0);
        const auto z = asmjit::x86::xmm15;
        emitSaveXmmToScratch(a, z, 11);
        a.pxor(z, z);
        emitStoreYmmHigh(a, dst, z);
        emitLoadXmmFromScratch(a, z, 11);
        return true;
    }

    bool EmulateVMOVUPS(asmjit::x86::Assembler& a, const ZydisDecodedInstruction&,
        const std::vector<ZydisDecodedOperand>&, asmjit::Operand& op0, asmjit::Operand& op1) {
        // YMM (32-byte) → operate on low 128 only. On 32-byte store duplicate low to high
        // (matches HellRaiser pattern where both lanes are identical after broadcast+insert).
        if (op0.isReg() && op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movups(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), m);
            return true;
        }
        else if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            size_t origSize = m.size();
            m.setSize(16);
            a.movups(m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            if (origSize == 32) {
                asmjit::x86::Mem m2 = m;
                m2.addOffset(16);
                a.movups(m2, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            }
            return true;
        }
        else if (op0.isReg() && op1.isReg()) {
            a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        return false;
    }

    bool EmulateVMOVAPS(asmjit::x86::Assembler& a, const ZydisDecodedInstruction&,
        const std::vector<ZydisDecodedOperand>&, asmjit::Operand& op0, asmjit::Operand& op1) {
        if (op0.isReg() && op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), m);
            return true;
        }
        else if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            size_t origSize = m.size();
            m.setSize(16);
            a.movaps(m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            if (origSize == 32) {
                asmjit::x86::Mem m2 = m;
                m2.addOffset(16);
                a.movaps(m2, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            }
            return true;
        }
        else if (op0.isReg() && op1.isReg()) {
            a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        return false;
    }

    // FIX: vmovsd used to be emulated with movss (32-bit) -> doubles were truncated/corrupted.
    bool EmulateVMOVSS(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
        const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        const bool sd = (inst.mnemonic == ZYDIS_MNEMONIC_VMOVSD);
        const asmjit::InstId movId = sd ? asmjit::x86::Inst::kIdMovsd : asmjit::x86::Inst::kIdMovss;
        const uint32_t memSize = sd ? 8 : 4;

        if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            m.setSize(memSize);
            a.emit(movId, m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        if (!op0.isReg()) return false;
        asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());

        if (ops.size() >= 3 && op1.isReg() && op2.isReg()) {
            asmjit::x86::Xmm s1 = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            asmjit::x86::Xmm s2 = asmjit::x86::xmm(op2.as<asmjit::x86::Reg>().id());
            if (dstXmm.id() == s2.id() && dstXmm.id() != s1.id()) {
                // result = { low(src2), upper(src1) }, but dst already holds src2
                auto scratch = FindFreeXmmScratch(ops);
                if (scratch.isNone()) return false;
                emitSaveXmmToScratch(a, scratch, 3);
                a.movaps(scratch, s1);
                a.emit(movId, scratch, dstXmm);
                a.movaps(dstXmm, scratch);
                emitLoadXmmFromScratch(a, scratch, 3);
                return true;
            }
            if (dstXmm.id() != s1.id()) a.movaps(dstXmm, s1);
            if (dstXmm.id() != s2.id()) a.emit(movId, dstXmm, s2);
            return true;
        }
        if (op1.isReg()) {
            a.emit(movId, dstXmm, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        else if (op1.isMem()) {
            // SSE movss/movsd xmm,mem zero the upper bits, exactly like the AVX form
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(memSize);
            a.emit(movId, dstXmm, m);
            return true;
        }
        return false;
    }

    bool EmulateVMOVDQU(asmjit::x86::Assembler& a, const ZydisDecodedInstruction&,
        const std::vector<ZydisDecodedOperand>&, asmjit::Operand& op0, asmjit::Operand& op1) {
        // Dual-lane when possible; EmitInstr path is preferred for YMM
        if (op0.isReg() && op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movdqu(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), m);
            return true;
        }
        else if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            size_t origSize = m.size();
            m.setSize(16);
            a.movdqu(m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            if (origSize == 32) {
                asmjit::x86::Mem m2 = m;
                m2.addOffset(16);
                a.movdqu(m2, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            }
            return true;
        }
        else if (op0.isReg() && op1.isReg()) {
            a.movdqa(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        return false;
    }

    // vcvtsi2ss / vcvtsi2sd (AVX form preserves other lanes from src1 XMM)
    // FIX: 64-bit integer sources were truncated to 32 bit.
    bool EmulateVCVTSI2S(asmjit::x86::Assembler& a, bool dbl, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (!op0.isReg() || ops.size() < 3) return false;
        asmjit::x86::Xmm dst = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());
        if (op1.isReg()) {
            asmjit::x86::Xmm src1 = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            if (dst.id() != src1.id()) a.movaps(dst, src1);
        }
        const asmjit::InstId cvtId = dbl ? asmjit::x86::Inst::kIdCvtsi2sd : asmjit::x86::Inst::kIdCvtsi2ss;
        const bool is64 = (ops[2].size == 64);
        if (ops[2].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            int idx = ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value);
            if (idx < 0) return false;
            if (is64) a.emit(cvtId, dst, asmjit::x86::gpq(idx));
            else      a.emit(cvtId, dst, asmjit::x86::gpd(idx));
            return true;
        }
        if (op2.isMem()) {
            asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>();
            m.setSize(is64 ? 8 : 4);
            a.emit(cvtId, dst, m);
            return true;
        }
        return false;
    }

   // FIX: the temp register is now ALWAYS saved/restored (xmm6-xmm15 are callee-saved:
// clobbering a "free" xmm corrupted live program state -> garbage in audio).
// FIX: memSize lets scalar vcmpss/vcmpsd load only 4/8 bytes from memory instead of 16.
bool EmulateAVX_FP_Imm(asmjit::x86::Assembler& a, asmjit::InstId sseInstId,
    const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3,
    int memSize = 16) {
    if (!op0.isReg() || op2.isNone()) return false;
    asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());
    asmjit::Operand src2 = op2;
    if (src2.isMem()) { asmjit::x86::Mem m = src2.as<asmjit::x86::Mem>(); m.setSize(memSize); src2 = m; }
    const bool src1IsDst = op1.isReg() && op1.as<asmjit::x86::Reg>().id() == dstXmm.id();
    const bool collide = op2.isReg() && (dstXmm.id() == op2.as<asmjit::x86::Reg>().id()) && !src1IsDst;
    if (collide) {
        auto scratch = FindFreeXmmScratch(ops);
        if (scratch.isNone()) return false;
        emitSaveXmmToScratch(a, scratch, 3);
        if (op1.isReg()) a.movups(scratch, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
        else if (op1.isMem()) { asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(scratch, m); }
        if (op3.isImm()) a.emit(sseInstId, scratch, src2, op3);
        else a.emit(sseInstId, scratch, src2);
        a.movups(dstXmm, scratch);
        emitLoadXmmFromScratch(a, scratch, 3);
        return true;
    }
    if (op1.isReg()) {
        asmjit::x86::Xmm src1Xmm = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
        if (dstXmm.id() != src1Xmm.id()) a.movups(dstXmm, src1Xmm);
    }
    else if (op1.isMem()) {
        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
        a.movups(dstXmm, m);
    }
    if (src2.isMem() && ops.size() > 2 && ops[2].size == 128) {
        // Packed 128-bit memory source: legacy SSE faults on a misaligned operand, VEX does not.
        auto tmp = FindFreeXmmScratch(ops);
        if (tmp.isNone()) return false;
        emitSaveXmmToScratch(a, tmp, 3);
        a.movups(tmp, src2.as<asmjit::x86::Mem>());
        if (op3.isImm()) a.emit(sseInstId, dstXmm, tmp, op3);
        else a.emit(sseInstId, dstXmm, tmp);
        emitLoadXmmFromScratch(a, tmp, 3);
        return true;
    }
    if (op3.isImm()) a.emit(sseInstId, dstXmm, src2, op3);
    else a.emit(sseInstId, dstXmm, src2);
    return true;
}

    bool EmulateAVX_FP(asmjit::x86::Assembler& a, asmjit::InstId sseInstId,
        const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (!op0.isReg() || op2.isNone()) return false;
        asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());

        asmjit::Operand src2 = op2;
        if (src2.isMem()) {
            asmjit::x86::Mem m = src2.as<asmjit::x86::Mem>();
            m.setSize(16);
            src2 = m;
        }

        // dst==src1 (incl. dst==src1==src2, e.g. "vxorps x,x,x") needs no temp at all
        const bool src1IsDst = op1.isReg() && op1.as<asmjit::x86::Reg>().id() == dstXmm.id();
        const bool collide = op2.isReg() && (dstXmm.id() == op2.as<asmjit::x86::Reg>().id()) && !src1IsDst;
        if (collide) {
            asmjit::x86::Xmm scratch = FindFreeXmmScratch(ops);
            if (scratch.isNone()) return false;
            emitSaveXmmToScratch(a, scratch, 3);
            if (op1.isReg())
                a.movups(scratch, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
                m.setSize(16);
                a.movups(scratch, m);
            }
            a.emit(sseInstId, scratch, src2);
            a.movups(dstXmm, scratch);
            emitLoadXmmFromScratch(a, scratch, 3);
            return true;
        }

        if (op1.isReg()) {
            asmjit::x86::Xmm src1Xmm = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            if (dstXmm.id() != src1Xmm.id()) a.movups(dstXmm, src1Xmm);
        }
        else if (op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movups(dstXmm, m);
        }

        if (src2.isMem() && ops.size() > 2 && ops[2].size == 128) {
            auto tmp = FindFreeXmmScratch(ops);
            if (tmp.isNone()) return false;
            emitSaveXmmToScratch(a, tmp, 3);
            a.movups(tmp, src2.as<asmjit::x86::Mem>());
            a.emit(sseInstId, dstXmm, tmp);
            emitLoadXmmFromScratch(a, tmp, 3);
            return true;
        }
        a.emit(sseInstId, dstXmm, src2);
        return true;
    }

    bool EmulateAVX_FP_Unary(asmjit::x86::Assembler& a, asmjit::InstId sseInstId,
        const std::vector<ZydisDecodedOperand>& zops, asmjit::Operand& op0, asmjit::Operand& op1) {
        if (!op0.isReg()) return false;
        const int ops1Size = zops.size() > 1 ? static_cast<int>(zops[1].size) : 0;
        asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());

        if (op1.isReg()) {
            asmjit::x86::Xmm src1Xmm = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            a.emit(sseInstId, dstXmm, src1Xmm);
        }
        else if (op1.isMem()) {
            if (ops1Size == 128) {            // packed: legacy SSE faults on misaligned memory, VEX does not
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                a.movups(dstXmm, m);
                a.emit(sseInstId, dstXmm, dstXmm);
            } else a.emit(sseInstId, dstXmm, op1.as<asmjit::x86::Mem>());
        }
        else return false;

        return true;
    }

    std::string GetFirstWordLower(const std::string& text) {
        std::string word;
        for (char c : text) {
            if (std::isspace((unsigned char)c) || c == '\0') break;
            word += (char)std::tolower((unsigned char)c);
        }
        return word;
    }

    // ===== F16C software emulation cores (SSE2 only, integer + one addps/subps with normal operands) =====
    // F16C conversion helpers use integer/SSE2 operations and synthesize architectural FP status.
    // Load a 32-bit constant replicated into all 4 lanes of xmm C (RAX is saved/restored, flags untouched).
    // CT = 32-bit GPR used as the constant carrier; CS = true -> save/restore it around the load.
    static void h16c_const(asmjit::x86::Assembler& a, asmjit::x86::Xmm c, uint32_t v, asmjit::x86::Gp CT, bool CS) {
        asmjit::x86::Gp CT64 = asmjit::x86::gpq(CT.id());
        if (CS) a.push(CT64);
        a.mov(CT, asmjit::Imm((int64_t)v));
        a.movd(c, CT);
        a.pshufd(c, c, asmjit::Imm(0));
        if (CS) a.pop(CT64);
    }

    // W: four half-floats in the low 64 bits (upper bits ignored)  ->  four floats. T1..T4, C: temps.
    static void emitHalfToFloat4(asmjit::x86::Assembler& a, asmjit::x86::Xmm W,
        asmjit::x86::Xmm T1, asmjit::x86::Xmm T2, asmjit::x86::Xmm T3, asmjit::x86::Xmm T4, asmjit::x86::Xmm C,
        asmjit::x86::Gp CT, bool CS) {
        a.pxor(T1, T1);
        a.punpcklwd(W, T1);                                   // 4 x u32 (h)
        a.movaps(T1, W);
        h16c_const(a, C, 0x8000, CT, CS);     a.pand(T1, C);  a.pslld(T1, 16);   // T1 = sign << 16
        h16c_const(a, C, 0x7FFF, CT, CS);     a.pand(W, C);   a.pslld(W, 13);    // W = (h & 0x7FFF) << 13
        a.movaps(T2, W);
        h16c_const(a, C, 0x0F800000, CT, CS); a.pand(T2, C);                     // T2 = shifted exponent
        // payload-nonzero test (for quieting sNaN): T4 = (W & 0x007FFFFF) == 0  (zero payload mask)
        a.movaps(T4, W);
        h16c_const(a, C, 0x007FFFFF, CT, CS); a.pand(T4, C);
        a.pxor(T3, T3);
        a.pcmpeqd(T4, T3);                                               // T4 = payload==0 mask
        h16c_const(a, C, 0x38000000, CT, CS); a.paddd(W, C);                     // rebias
        // inf/nan lanes: exponent field all ones -> extra rebias
        a.movaps(T3, T2);
        h16c_const(a, C, 0x0F800000, CT, CS); a.pcmpeqd(T3, C);                  // T3 = isInfNan
        a.movaps(C, T3);                                                 // C = isInfNan
        a.pandn(T4, C);                                                  // T4 = isInfNan & payload!=0  (= NaN)
        h16c_const(a, C, 0x00400000, CT, CS); a.pand(T4, C);                     // quiet bit for NaN lanes
        h16c_const(a, C, 0x38000000, CT, CS); a.pand(T3, C); a.paddd(W, T3);
        a.por(W, T4);
        // zero/denormal lanes: add 1<<23 as integer, then subtract 2^-14 as float
        a.pxor(T3, T3); a.pcmpeqd(T2, T3);                               // T2 = isZeroOrDenorm
        a.movaps(T3, W);
        h16c_const(a, C, 0x00800000, CT, CS); a.paddd(T3, C);
        a.pand(T3, T2);                                      // only zero/denormal lanes enter the FP subtraction
        h16c_const(a, C, 0x38800000, CT, CS); a.subps(T3, C);
        a.pand(T3, T2); a.pandn(T2, W); a.por(T3, T2);
        a.movaps(W, T3);
        a.por(W, T1);                                                    // sign
    }

    // S: four floats (preserved). R: receives 4 x u32 halves (each <= 0xFFFF), T1..T4, C: temps.
    // imm8[2]=1 samples MXCSR.RC at runtime; otherwise imm8[1:0] selects fixed rounding.
    void emitFloatToHalf4(asmjit::x86::Assembler& a, asmjit::x86::Xmm R, asmjit::x86::Xmm S,
        asmjit::x86::Xmm T1, asmjit::x86::Xmm T2, asmjit::x86::Xmm T3, asmjit::x86::Xmm T4, asmjit::x86::Xmm C,
        asmjit::x86::Gp CT, bool CS, bool useMxcsr, uint32_t fixedRc) {
        emitF16CInvalidIfAny(a, S, T4, CT, CS);

        // Copy the rounding mode to T4, then immediately restore the GPR scratch register.
        // Do not keep an extra stack frame across the deliberate exception-synthesis helpers below.
        if (CS) a.push(asmjit::x86::gpq(CT.id()));
        if (useMxcsr) {
            a.sub(asmjit::x86::rsp, asmjit::Imm(8));
            a.stmxcsr(asmjit::x86::dword_ptr(asmjit::x86::rsp));
            a.mov(CT, asmjit::x86::dword_ptr(asmjit::x86::rsp));
            a.add(asmjit::x86::rsp, asmjit::Imm(8));
            a.shr(CT, asmjit::Imm(13));
            a.and_(CT, asmjit::Imm(3));
        }
        else {
            a.mov(CT, asmjit::Imm(fixedRc & 3u));
        }
        a.movd(T4, CT);
        a.pshufd(T4, T4, asmjit::Imm(0));
        if (CS) a.pop(asmjit::x86::gpq(CT.id()));

        a.movaps(T1, S);
        a.movaps(T2, T1);
        h16c_const(a, C, 0x80000000, CT, CS); a.pand(T2, C);                     // T2 = sign
        a.pxor(T1, T2);                                                          // T1 = |f| bits

        // Truncated binary16 candidate for the normal range.
        a.movaps(R, T1);
        a.psrld(R, asmjit::Imm(13));
        h16c_const(a, C, 0x1C000, CT, CS); a.psubd(R, C);

        // Rounding increment follows the effective instruction mode:
        // imm8[2]=1 uses MXCSR.RC; otherwise imm8[1:0] selects RN/RD/RU/RZ.
        asmjit::Label nearest = a.newLabel();
        asmjit::Label down = a.newLabel();
        asmjit::Label up = a.newLabel();
        asmjit::Label roundingDone = a.newLabel();

        a.movd(CT, T4);
        a.cmp(CT, asmjit::Imm(0)); a.je(nearest);
        a.cmp(CT, asmjit::Imm(1)); a.je(down);
        a.cmp(CT, asmjit::Imm(2)); a.je(up);
        a.jmp(roundingDone);       // toward zero: keep the truncated candidate

        a.bind(nearest);
        a.movaps(T3, T1);
        h16c_const(a, C, 0x1FFF, CT, CS); a.pand(T3, C);                          // discarded 13 bits
        a.movaps(T4, T3);
        h16c_const(a, C, 0x1000, CT, CS); a.pcmpgtd(T4, C);                       // remainder > halfway
        a.pcmpeqd(T3, C);                                                         // remainder == halfway
        a.movaps(C, R); a.pslld(C, asmjit::Imm(31)); a.psrad(C, asmjit::Imm(31)); // candidate is odd
        a.pand(T3, C); a.por(T4, T3);
        a.psrld(T4, asmjit::Imm(31)); a.paddd(R, T4);
        a.jmp(roundingDone);

        a.bind(down);
        a.movaps(T3, T1);
        h16c_const(a, C, 0x1FFF, CT, CS); a.pand(T3, C);
        a.pxor(T4, T4); a.pcmpeqd(T3, T4);                                      // zero remainder
        a.pcmpeqd(T4, T4); a.pandn(T3, T4);                                     // nonzero remainder
        a.movaps(T4, T2); a.psrad(T4, asmjit::Imm(31));                          // negative input
        a.pand(T3, T4); a.psrld(T3, asmjit::Imm(31)); a.paddd(R, T3);
        a.jmp(roundingDone);

        a.bind(up);
        a.movaps(T3, T1);
        h16c_const(a, C, 0x1FFF, CT, CS); a.pand(T3, C);
        a.pxor(T4, T4); a.pcmpeqd(T3, T4);                                      // zero remainder
        a.pcmpeqd(T4, T4); a.pandn(T3, T4);                                     // nonzero remainder
        a.movaps(C, T2); a.pxor(T4, T4); a.pcmpeqd(C, T4);                      // positive input
        a.pand(T3, C); a.psrld(T3, asmjit::Imm(31)); a.paddd(R, T3);
        a.bind(roundingDone);

        // Subnormal results are converted through scaled binary32 -> signed integer.
        // This lets each lane use the correct effective RC, including sign-dependent
        // inversion for round-down / round-up, without relying on packed magic-bias FP.
        emitF16CSubnormalConvert(a, R, S, T1, T3, C, CT, CS, useMxcsr, fixedRc);

        a.movaps(T3, T1); a.psrld(T3, asmjit::Imm(13));
        h16c_const(a, C, 0x3FF, CT, CS);      a.pand(T3, C);
        h16c_const(a, C, 0x7E00, CT, CS);     a.por(T3, C);
        h16c_const(a, C, 0x7F800000, CT, CS); a.pcmpgtd(T1, C);                  // T1 = isNaN
        a.pand(T3, T1); a.pandn(T1, R); a.por(T1, T3); a.movaps(R, T1);

        // Infinity is not a NaN and must be encoded as binary16 infinity explicitly.
        // The normal-range candidate above would otherwise alias +/-1.0 in the low word.
        a.movaps(T3, S);
        h16c_const(a, C, 0x7FFFFFFF, CT, CS); a.pand(T3, C);
        h16c_const(a, C, 0x7F800000, CT, CS); a.pcmpeqd(T3, C);
        a.movaps(T4, T3);
        h16c_const(a, C, 0x00007C00, CT, CS); a.pand(T3, C);
        a.pandn(T4, R); a.por(T3, T4); a.movaps(R, T3);

        // Clamp finite inputs beyond 65536 according to the active rounding direction.
        // Inputs in (65504, 65536) are already handled by the normal mantissa rounding.
        emitF16COverflowClamp(a, R, S, T3, useMxcsr, fixedRc);

        a.psrld(T2, asmjit::Imm(16)); a.por(R, T2);                              // sign

        emitF16COverflowIfAny(a, S, T4, C, CT, CS, useMxcsr, fixedRc);
        emitF16CUnderflowIfAny(a, R, S, T4, C, CT, CS);
        emitF16CPrecisionIfAny(a, R, S, T4, C, CT, CS);
    }

    // ---------- F16C floating-point exception synthesis ----------
    // Temporary MXCSR helpers preserve caller controls and pre-existing sticky flags.
    // The subnormal path masks its synthetic PE, retains DE from a denormal source,
    // and the precise OE/UE/PE conditions are generated by the dedicated helpers.
    void emitPrepareF16CRounding(asmjit::x86::Assembler& a) {
        using namespace asmjit::x86;
        emitBlockBeginRegs(a, 8, 2, 1);
        a.stmxcsr(dword_ptr(r8, scratchOff(19)));
        a.mov(eax, dword_ptr(r8, scratchOff(19)));
        a.or_(eax, asmjit::Imm(0x1000));              // mask precision during the emulated conversion
        a.mov(dword_ptr(r8, scratchOff(18)), eax);
        a.ldmxcsr(dword_ptr(r8, scratchOff(18)));
        emitBlockEndRegs(a, 8, 2, 1, false);
    }

    void emitClearSyntheticPrecision(asmjit::x86::Assembler& a) {
        using namespace asmjit::x86;
        emitBlockBeginRegs(a, 8, 2, 1);
        a.stmxcsr(dword_ptr(r8, scratchOff(18)));
        a.mov(eax, dword_ptr(r8, scratchOff(18)));
        a.and_(eax, asmjit::Imm(0x1F));               // retain current IE/DE/ZE/OE/UE flags, discard synthetic PE
        a.mov(edx, dword_ptr(r8, scratchOff(19)));
        a.and_(edx, asmjit::Imm(0x20));               // restore caller's pre-existing PE sticky bit
        a.or_(eax, edx);
        a.mov(edx, dword_ptr(r8, scratchOff(19)));
        a.and_(edx, asmjit::Imm(-64));                // restore original masks, RC, DAZ and FTZ
        a.or_(eax, edx);
        a.mov(dword_ptr(r8, scratchOff(18)), eax);
        a.ldmxcsr(dword_ptr(r8, scratchOff(18)));
        emitBlockEndRegs(a, 8, 2, 1, false);
    }

    void emitF16CSetStickyFlag(asmjit::x86::Assembler& a, uint32_t flag) {
        using namespace asmjit::x86;
        emitBlockBeginRegs(a, 8, 2, 1);
        a.stmxcsr(dword_ptr(r8, scratchOff(18)));
        a.mov(eax, dword_ptr(r8, scratchOff(18)));
        a.or_(eax, asmjit::Imm(flag));
        a.mov(dword_ptr(r8, scratchOff(18)), eax);
        a.ldmxcsr(dword_ptr(r8, scratchOff(18)));
        emitBlockEndRegs(a, 8, 2, 1, false);
    }

    void emitF16CSubnormalConvert(asmjit::x86::Assembler& a, asmjit::x86::Xmm R,
        asmjit::x86::Xmm S, asmjit::x86::Xmm Abs, asmjit::x86::Xmm T,
        asmjit::x86::Xmm C, asmjit::x86::Gp CT, bool CS, bool useMxcsr, uint32_t fixedRc) {
        using namespace asmjit::x86;
        emitBlockBeginRegs(a, 8, 2, 1);
        a.stmxcsr(dword_ptr(r8, scratchOff(19)));
        h16c_const(a, C, 0x4B800000, CT, CS); // 2^24: binary16-subnormal units

        for (int lane = 0; lane < 4; ++lane) {
            asmjit::Label next = a.newLabel();
            asmjit::Label positive = a.newLabel();
            asmjit::Label rcReady = a.newLabel();
            asmjit::Label swapUp = a.newLabel();

            a.pshufd(T, Abs, asmjit::Imm(lane * 0x55));
            a.movd(edx, T);
            a.cmp(edx, asmjit::Imm(0x38800000));
            a.jae(next); // normal, infinity or NaN: retain the normal-range candidate

            // Each lane begins from the original MXCSR controls. The scaling multiply
            // is exact and is deliberately done before any sign-dependent RC adjustment,
            // so a binary32 denormal operand raises DE with the architectural RC visible.
            a.mov(eax, dword_ptr(r8, scratchOff(19)));
            a.or_(eax, asmjit::Imm(0x1000)); // mask PE generated by CVTSS2SI
            a.mov(dword_ptr(r8, scratchOff(18)), eax);
            a.ldmxcsr(dword_ptr(r8, scratchOff(18)));

            a.pshufd(T, S, asmjit::Imm(lane * 0x55));
            a.movd(edx, T); // signed binary32 bits

            // Effective rounding for |x|: negative inputs swap RD and RU.
            if (useMxcsr) {
                a.mov(eax, dword_ptr(r8, scratchOff(19)));
                a.mov(ecx, eax);
                a.and_(ecx, asmjit::Imm(0x6000));
            }
            else {
                a.mov(ecx, asmjit::Imm((fixedRc & 3u) << 13));
            }
            a.test(edx, asmjit::Imm((int64_t)(int32_t)0x80000000));
            a.jz(positive);
            a.cmp(ecx, asmjit::Imm(0x2000));
            a.jne(swapUp);
            a.mov(ecx, asmjit::Imm(0x4000));
            a.jmp(rcReady);
            a.bind(swapUp);
            a.cmp(ecx, asmjit::Imm(0x4000));
            a.jne(rcReady);
            a.mov(ecx, asmjit::Imm(0x2000));
            a.jmp(rcReady);
            a.bind(positive);
            a.bind(rcReady);
            a.mov(dword_ptr(r8, scratchOff(19) + 4), ecx);

            a.and_(edx, asmjit::Imm(0x7FFFFFFF));
            a.movd(T, edx);
            a.mulss(T, C); // |binary32| * 2^24 is exact and remains normal in binary32

            // Preserve DE and the possibly updated DM mask. If the MULSS above
            // trapped on an unmasked denormal operand, the VEH changed MXCSR.DM
            // in CONTEXT before retrying this instruction. Carry that change into
            // the saved controls so emitClearSyntheticPrecision does not undo it.
            a.stmxcsr(dword_ptr(r8, scratchOff(18)));
            a.mov(eax, dword_ptr(r8, scratchOff(18)));
            a.and_(eax, asmjit::Imm(0x102)); // DE sticky flag + DM exception mask
            a.or_(eax, dword_ptr(r8, scratchOff(19)));
            a.mov(dword_ptr(r8, scratchOff(19)), eax);

            // CVTSS2SI obeys the effective MXCSR.RC and supplies the subnormal half integer.
            a.mov(eax, dword_ptr(r8, scratchOff(19)));
            a.and_(eax, asmjit::Imm((int64_t)(int32_t)~0x6000));
            a.or_(eax, dword_ptr(r8, scratchOff(19) + 4));
            a.or_(eax, asmjit::Imm(0x1000));
            a.mov(dword_ptr(r8, scratchOff(18)), eax);
            a.ldmxcsr(dword_ptr(r8, scratchOff(18)));
            a.cvtss2si(eax, T);
            a.pinsrw(R, eax, asmjit::Imm(lane * 2));
            a.bind(next);
        }

        emitBlockEndRegs(a, 8, 2, 1, false);
        emitClearSyntheticPrecision(a);
    }

    void emitF16COverflowClamp(asmjit::x86::Assembler& a, asmjit::x86::Xmm R,
        asmjit::x86::Xmm S, asmjit::x86::Xmm T, bool useMxcsr, uint32_t fixedRc) {
        using namespace asmjit::x86;
        emitBlockBeginRegs(a, 8, 2, 1);
        a.stmxcsr(dword_ptr(r8, scratchOff(18)));

        for (int lane = 0; lane < 4; ++lane) {
            asmjit::Label next = a.newLabel();
            asmjit::Label checkUp = a.newLabel();
            asmjit::Label finite = a.newLabel();
            asmjit::Label store = a.newLabel();
            asmjit::Label infinity = a.newLabel();

            a.pshufd(T, S, asmjit::Imm(lane * 0x55));
            a.movd(edx, T); // signed source bits
            a.mov(eax, edx);
            a.and_(eax, asmjit::Imm(0x7FFFFFFF));
            a.cmp(eax, asmjit::Imm(0x47800000)); // 65536.0f
            a.jb(next);
            a.cmp(eax, asmjit::Imm(0x7F800000));
            a.jae(next); // infinity and NaN are handled by the special-value path

            if (useMxcsr) {
                a.mov(ecx, dword_ptr(r8, scratchOff(18)));
                a.shr(ecx, asmjit::Imm(13));
                a.and_(ecx, asmjit::Imm(3));
            }
            else {
                a.mov(ecx, asmjit::Imm(fixedRc & 3u));
            }
            a.cmp(ecx, asmjit::Imm(0));
            a.je(infinity); // nearest-even: all |x| >= 65536 overflow to infinity
            a.cmp(ecx, asmjit::Imm(1));
            a.jne(checkUp); // round-down: infinity only for negative inputs
            a.test(edx, asmjit::Imm((int64_t)(int32_t)0x80000000));
            a.jnz(infinity);
            a.jmp(finite);
            a.bind(checkUp);
            a.cmp(ecx, asmjit::Imm(2));
            a.jne(finite); // round-toward-zero: saturate to max finite
            a.test(edx, asmjit::Imm((int64_t)(int32_t)0x80000000));
            a.jz(infinity); // round-up: infinity only for positive inputs
            a.bind(finite);
            a.mov(eax, asmjit::Imm(0x7BFF));
            a.jmp(store);
            a.bind(infinity);
            a.mov(eax, asmjit::Imm(0x7C00));
            a.bind(store);
            a.pinsrw(R, eax, asmjit::Imm(lane * 2));
            a.bind(next);
        }

        emitBlockEndRegs(a, 8, 2, 1, false);
    }

    void emitF16CInvalidIfAny(asmjit::x86::Assembler& a, asmjit::x86::Xmm S,
        asmjit::x86::Xmm T, asmjit::x86::Gp CT, bool CS) {
        using namespace asmjit::x86;
        asmjit::Label noRaise = a.newLabel();
        asmjit::Label raise = a.newLabel();
        asmjit::Label done = a.newLabel();
        emitBlockBeginRegs(a, 0, 2, 1);
        for (int lane = 0; lane < 4; ++lane) {
            asmjit::Label next = a.newLabel();
            a.pshufd(T, S, asmjit::Imm(lane * 0x55));
            a.movd(eax, T);
            a.and_(eax, asmjit::Imm(0x7FFFFFFF));
            a.cmp(eax, asmjit::Imm(0x7F800000));
            a.jbe(next);                         // finite values and infinity are not NaNs
            a.test(eax, asmjit::Imm(0x00400000));
            a.jnz(next);                         // quiet NaN: no invalid operation
            a.jmp(raise);                        // signaling NaN: synthesize IE
            a.bind(next);
        }
        a.jmp(noRaise);
        a.bind(raise);
        emitBlockEndRegs(a, 0, 2, 1, false);
        h16c_const(a, T, 0x7F800001, CT, CS);     // canonical binary32 signaling NaN
        a.addss(T, T);                           // raises MXCSR.IE; traps if invalid is unmasked
        a.jmp(done);
        a.bind(noRaise);
        emitBlockEndRegs(a, 0, 2, 1, false);
        a.bind(done);
    }

    void emitF16COverflowIfAny(asmjit::x86::Assembler& a, asmjit::x86::Xmm S,
        asmjit::x86::Xmm T, asmjit::x86::Xmm C, asmjit::x86::Gp CT, bool CS,
        bool useMxcsr, uint32_t fixedRc) {
        using namespace asmjit::x86;
        asmjit::Label noRaise = a.newLabel();
        asmjit::Label raise = a.newLabel();
        asmjit::Label done = a.newLabel();
        emitBlockBeginRegs(a, 8, 2, 1);
        a.stmxcsr(dword_ptr(r8, scratchOff(18)));

        for (int lane = 0; lane < 4; ++lane) {
            asmjit::Label next = a.newLabel();
            asmjit::Label nearest = a.newLabel();
            asmjit::Label down = a.newLabel();
            asmjit::Label up = a.newLabel();
            asmjit::Label outward = a.newLabel();
            asmjit::Label inward = a.newLabel();

            a.pshufd(T, S, asmjit::Imm(lane * 0x55));
            a.movd(edx, T); // signed source bits
            a.mov(eax, edx);
            a.and_(eax, asmjit::Imm(0x7FFFFFFF));
            a.cmp(eax, asmjit::Imm(0x7F800000));
            a.jae(next); // infinity and NaNs do not raise overflow

            if (useMxcsr) {
                a.mov(ecx, dword_ptr(r8, scratchOff(18)));
                a.shr(ecx, asmjit::Imm(13));
                a.and_(ecx, asmjit::Imm(3));
            }
            else {
                a.mov(ecx, asmjit::Imm(fixedRc & 3u));
            }
            a.cmp(ecx, asmjit::Imm(0));
            a.je(nearest);
            a.cmp(ecx, asmjit::Imm(1));
            a.je(down);
            a.cmp(ecx, asmjit::Imm(2));
            a.je(up);
            a.jmp(inward); // toward zero

            a.bind(nearest);
            a.cmp(eax, asmjit::Imm(0x477FF000)); // 65520: RN overflow midpoint, inclusive
            a.jae(raise);
            a.jmp(next);

            a.bind(down);
            a.test(edx, asmjit::Imm((int64_t)(int32_t)0x80000000));
            a.jnz(outward); // negative round-down moves away from zero
            a.jmp(inward);

            a.bind(up);
            a.test(edx, asmjit::Imm((int64_t)(int32_t)0x80000000));
            a.jz(outward); // positive round-up moves away from zero
            a.jmp(inward);

            a.bind(outward);
            a.cmp(eax, asmjit::Imm(0x477FE000)); // strictly greater than 65504
            a.ja(raise);
            a.jmp(next);

            a.bind(inward);
            a.cmp(eax, asmjit::Imm(0x47800000)); // 65536: directed finite result still overflows
            a.jae(raise);
            a.bind(next);
        }
        a.jmp(noRaise);
        a.bind(raise);
        emitBlockEndRegs(a, 8, 2, 1, false);
        h16c_const(a, T, 0x7F7FFFFF, CT, CS);
        h16c_const(a, C, 0x7F7FFFFF, CT, CS);
        a.addss(T, C); // deliberately overflows; MXCSR selects trap vs sticky flags
        // VCVTPS2PH does not expose PE in the first unmasked-OE trap context.
        // Set the synthetic PE only after ADDSS returns: for unmasked OE this is
        // reached after the exception handler masks OE and the instruction retries.
        emitF16CSetStickyFlag(a, 0x20);
        a.jmp(done);
        a.bind(noRaise);
        emitBlockEndRegs(a, 8, 2, 1, false);
        a.bind(done);
    }

    void emitF16CUnderflowIfAny(asmjit::x86::Assembler& a, asmjit::x86::Xmm R,
        asmjit::x86::Xmm S, asmjit::x86::Xmm T, asmjit::x86::Xmm C, asmjit::x86::Gp CT, bool CS) {
        using namespace asmjit::x86;
        asmjit::Label noRaise = a.newLabel();
        asmjit::Label raise = a.newLabel();
        asmjit::Label done = a.newLabel();
        emitBlockBeginRegs(a, 8, 2, 1);
        a.stmxcsr(dword_ptr(r8, scratchOff(19)));
        a.mov(edx, dword_ptr(r8, scratchOff(19)));
        a.and_(edx, asmjit::Imm(0x40));                 // MXCSR.DAZ
        a.mov(dword_ptr(r8, scratchOff(19) + 4), edx);
        (void)R;
        for (int lane = 0; lane < 4; ++lane) {
            asmjit::Label next = a.newLabel();
            asmjit::Label nonzeroExponent = a.newLabel();
            a.pshufd(T, S, asmjit::Imm(lane * 0x55));
            a.movd(eax, T);
            a.and_(eax, asmjit::Imm(0x7FFFFFFF));
            a.test(eax, eax);
            a.jz(next);                         // zero is exact
            a.cmp(eax, asmjit::Imm(0x38800000));
            a.jae(next);                        // 2^-14 and larger are not tiny for binary16
            a.mov(edx, eax);
            a.shr(edx, asmjit::Imm(23));
            a.and_(edx, asmjit::Imm(0xFF));             // binary32 exponent
            a.test(edx, edx);
            a.jnz(nonzeroExponent);
            a.mov(ecx, dword_ptr(r8, scratchOff(19) + 4));
            a.test(ecx, ecx);
            a.jnz(next);                        // DAZ treats binary32 denormals as zero
            a.jmp(raise);
            a.bind(nonzeroExponent);
            a.cmp(edx, asmjit::Imm(103));
            a.jb(raise);                        // below 2^-24, no nonzero half-subnormal is exact
            a.mov(ecx, asmjit::Imm(126));
            a.sub(ecx, edx);                    // discarded significand bits = 126 - exponent
            a.mov(edx, eax);
            a.and_(edx, asmjit::Imm(0x007FFFFF));
            a.or_(edx, asmjit::Imm(0x00800000));        // restore the implicit leading bit
            a.mov(eax, asmjit::Imm(1));
            a.shl(eax, cl);
            a.dec(eax);                         // mask of bits discarded by binary16 subnormal conversion
            a.test(edx, eax);
            a.jnz(raise);
            a.bind(next);
        }
        a.jmp(noRaise);
        a.bind(raise);
        emitBlockEndRegs(a, 8, 2, 1, false);
        emitF16CSetStickyFlag(a, 0x20); // architectural underflow also reports PE, including on an unmasked UE trap
        h16c_const(a, T, 0x00800000, CT, CS);   // smallest normal binary32
        h16c_const(a, C, 0x3E99999A, CT, CS);   // 0.3f: tiny and inexact product
        a.mulss(T, C);
        a.jmp(done);
        a.bind(noRaise);
        emitBlockEndRegs(a, 8, 2, 1, false);
        a.bind(done);
    }

    void emitF16CPrecisionIfAny(asmjit::x86::Assembler& a, asmjit::x86::Xmm R,
        asmjit::x86::Xmm S, asmjit::x86::Xmm T, asmjit::x86::Xmm C, asmjit::x86::Gp CT, bool CS) {
        using namespace asmjit::x86;
        asmjit::Label noRaise = a.newLabel();
        asmjit::Label raise = a.newLabel();
        asmjit::Label done = a.newLabel();
        emitBlockBeginRegs(a, 0, 2, 1);
        for (int lane = 0; lane < 4; ++lane) {
            asmjit::Label next = a.newLabel();
            asmjit::Label nextNormal = a.newLabel();
            a.pshufd(T, S, asmjit::Imm(lane * 0x55));
            a.movd(eax, T);
            a.and_(eax, asmjit::Imm(0x7FFFFFFF));
            a.cmp(eax, asmjit::Imm(0x38800000));
            a.jae(nextNormal);
            a.pshufd(T, R, asmjit::Imm(lane * 0x55));
            a.movd(edx, T);
            a.and_(edx, asmjit::Imm(0x7FFF));            // absolute half result
            a.cmp(edx, asmjit::Imm(0x0400));
            a.jae(raise);                        // tiny-before-rounding input: precision is tracked independently of the UE path
            a.jmp(next);
            a.bind(nextNormal);
            a.cmp(eax, asmjit::Imm(0x7F800000));
            a.jae(next);                        // infinity and NaN are exact special encodings
            a.mov(edx, eax);
            a.and_(edx, asmjit::Imm(0x1FFF));            // low 13 significand bits are discarded
            a.test(edx, edx);
            a.jnz(raise);
            a.bind(next);
        }
        a.jmp(noRaise);
        a.bind(raise);
        emitBlockEndRegs(a, 0, 2, 1, false);
        h16c_const(a, T, 0x3F800000, CT, CS);   // 1.0f
        h16c_const(a, C, 0x33800000, CT, CS);   // exactly half an ulp at 1.0f
        a.addss(T, C);                          // deliberately inexact
        a.jmp(done);
        a.bind(noRaise);
        emitBlockEndRegs(a, 0, 2, 1, false);
        a.bind(done);
    }

    // ---------- temp-register helpers (temps are always saved/restored in the per-thread block) ----------
    bool FindFreeXmms(const std::vector<ZydisDecodedOperand>& ops, int n, asmjit::x86::Xmm* out) {
        int cnt = 0;
        for (int id = 15; id >= 0 && cnt < n; --id) {
            bool used = false;
            for (const auto& op : ops)
                if (operandUsesXmm(op, (uint16_t)(ZYDIS_REGISTER_XMM0 + id))) { used = true; break; }
            if (!used) out[cnt++] = asmjit::x86::xmm(id);
        }
        return cnt == n;
    }
    void saveTemps(asmjit::x86::Assembler& a, const asmjit::x86::Xmm* t, int n, int firstSlot) {
        for (int i = 0; i < n; ++i) emitSaveXmmToScratch(a, t[i], firstSlot + i);
    }
    void restoreTemps(asmjit::x86::Assembler& a, const asmjit::x86::Xmm* t, int n, int firstSlot) {
        for (int i = 0; i < n; ++i) emitLoadXmmFromScratch(a, t[i], firstSlot + i);
    }

    // ---------- F16C: vcvtph2ps ----------
    bool EmulateVCVTPH2PS(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int ys = -1;
        if (op1.isReg()) { ys = ymmIndexFromOperand(ops[1]); if (ys < 0) return false; }
        else if (!op1.isMem()) return false;

        asmjit::x86::Xmm t[8];                       // 0=S(mem copy) 1=W 2=W2(high) 3..6=T1..T4 7=C
        if (!FindFreeXmms(ops, 8, t)) return false;
        saveTemps(a, t, 8, 3);

        asmjit::x86::Xmm S;
        if (op1.isMem()) {
            S = t[0];
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            if (dstY) { m.setSize(16); a.movups(S, m); }
            else { m.setSize(8);  a.movq(S, m); }
        }
        else {
            S = asmjit::x86::xmm(ys);
        }
        a.movaps(t[1], S);
        emitHalfToFloat4(a, t[1], t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess);
        if (dstY) {
            a.pshufd(t[2], S, asmjit::Imm(0xEE));    // halves 4..7 -> low 64 bits
            emitHalfToFloat4(a, t[2], t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess);
            emitStoreYmmHigh(a, yd, t[2]);
        }
        else {
            a.pxor(t[2], t[2]);
            emitStoreYmmHigh(a, yd, t[2]);           // VEX.128 zeroes the upper half
        }
        a.movaps(asmjit::x86::xmm(yd), t[1]);        // dst written last (dst may alias src)
        restoreTemps(a, t, 8, 3);
        return true;
    }

    // ---------- F16C: vcvtps2ph (MXCSR rounding control when imm8[2] is set) ----------
    bool EmulateVCVTPS2PH(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op1.isReg() || !op2.isImm()) return false;
        const uint8_t r = (uint8_t)(op2.as<asmjit::Imm>().value() & 7);
        const bool useMxcsr = (r & 4) != 0;
        const uint32_t fixedRc = r & 3u;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const bool srcY = isYmmOp(ops[1]);
        int yd = -1;
        if (op0.isReg()) { yd = ymmIndexFromOperand(ops[0]); if (yd < 0) return false; }
        else if (!op0.isMem()) return false;

        asmjit::x86::Xmm t[8];                       // 0=H(high src) 1=R 2=R2 3..6=T1..T4 7=C
        if (!FindFreeXmms(ops, 8, t)) return false;
        saveTemps(a, t, 8, 3);

        emitFloatToHalf4(a, t[1], asmjit::x86::xmm(ys), t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess, useMxcsr, fixedRc);
        a.pslld(t[1], asmjit::Imm(16)); a.psrad(t[1], asmjit::Imm(16));   // sign-extend 16->32 for packssdw
        if (srcY) {
            emitLoadYmmHigh(a, ys, t[0]);
            emitFloatToHalf4(a, t[2], t[0], t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess, useMxcsr, fixedRc);
            a.pslld(t[2], asmjit::Imm(16)); a.psrad(t[2], asmjit::Imm(16));
            a.packssdw(t[1], t[2]);                  // 8 halves
        }
        else {
            a.packssdw(t[1], t[1]);
            a.movq(t[1], t[1]);                      // 4 halves, upper 64 bits zero
        }
        if (op0.isMem()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            if (srcY) { m.setSize(16); a.movups(m, t[1]); }
            else { m.setSize(8);  a.movq(m, t[1]); }
        }
        else {
            a.movaps(asmjit::x86::xmm(yd), t[1]);
            a.pxor(t[0], t[0]);
            emitStoreYmmHigh(a, yd, t[0]);
        }
        restoreTemps(a, t, 8, 3);
        return true;
    }

    // ---------- vptest (flags: ZF = (a&b)==0, CF = (~a&b)==0; OF/AF/PF/SF = 0) ----------
    bool EmulateVPTEST(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int y0 = ymmIndexFromOperand(ops[0]);
        if (y0 < 0) return false;
        int y1 = -1;
        if (op1.isReg()) { y1 = ymmIndexFromOperand(ops[1]); if (y1 < 0) return false; }
        else if (!op1.isMem()) return false;
        const bool is256 = isYmmOp(ops[0]);

        if (!is256) {
            if (y1 >= 0) { a.ptest(asmjit::x86::xmm(y0), asmjit::x86::xmm(y1)); return true; }
            // legacy ptest needs 16-byte aligned memory, VEX form does not -> go through a temp
            asmjit::x86::Xmm t[1];
            if (!FindFreeXmms(ops, 1, t)) return false;
            emitSaveXmmToScratch(a, t[0], 3);
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(t[0], m);
            a.ptest(asmjit::x86::xmm(y0), t[0]);
            emitLoadXmmFromScratch(a, t[0], 3);      // block helper restores flags (pushfq/popfq)
            return true;
        }

        // 256-bit: ZF = ZF_lo & ZF_hi, CF = CF_lo & CF_hi
        asmjit::x86::Xmm t[3];                       // 0 = high(src1), 1 = high(src2), 2 = low(src2) if memory
        if (!FindFreeXmms(ops, 3, t)) return false;
        saveTemps(a, t, 3, 3);
        emitLoadYmmHigh(a, y0, t[0]);
        asmjit::x86::Xmm lowB;
        if (y1 >= 0) {
            emitLoadYmmHigh(a, y1, t[1]);
            lowB = asmjit::x86::xmm(y1);
        }
        else {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(t[2], m);
            m.addOffset(16);
            a.movups(t[1], m);
            lowB = t[2];
        }
        using namespace asmjit::x86;
        a.push(rax); a.push(rcx); a.push(rdx);
        a.ptest(asmjit::x86::xmm(y0), lowB);
        a.setz(al); a.setb(cl);
        a.ptest(t[0], t[1]);
        a.setz(dl); a.setb(dh);
        a.and_(al, dl); a.and_(cl, dh);
        a.movzx(eax, al); a.shl(eax, asmjit::Imm(6));      // ZF -> bit 6
        a.movzx(ecx, cl); a.or_(eax, ecx);                 // CF -> bit 0
        a.pushfq(); a.pop(rdx);
        a.and_(edx, asmjit::Imm(-2262));                   // clear CF|PF|AF|ZF|SF|OF (~0x8D5)
        a.or_(edx, eax);
        a.push(rdx); a.popfq();
        a.pop(rdx); a.pop(rcx); a.pop(rax);
        restoreTemps(a, t, 3, 3);                          // flags preserved by the block helpers
        return true;
    }

    // ---------- vpslld/vpsrld/vpsrad/vpsllq/vpsrlq/vpsllw/vpsrlw/vpsraw/vpslldq/vpsrldq ----------

    // VPSLLV/VPSRLV/VPSRAV (AVX2 per-element shifts): no SSE equivalent. Stage both operands in the
    // thread block and shift element by element with scalar code. kind: 0 = shl, 1 = shr, 2 = sar.
    bool EmulateVarShift(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int kind, bool q) {
        if (ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        if (!op2.isReg() && !op2.isMem()) return false;
        const bool ymm = isYmmOp(ops[0]);
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs(); m_extraUsedMask |= (1u << 1);                 // rcx carries the shift count
        saveTemps(a, t, 1, 3);
        const int vSlot = 12, cSlot = 14;
        spillOperand(a, ops[1], op1, vSlot, t[0], ymm);
        spillOperand(a, ops[2], op2, cSlot, t[0], ymm);
        const int eb = q ? 8 : 4;
        const int n = (ymm ? 32 : 16) / eb;
        const asmjit::x86::Gp g = q ? g1q() : (asmjit::x86::Gp)g1d();
        a.push(asmjit::x86::rcx);
        for (int k = 0; k < n; ++k) {
            asmjit::Label inRange = a.newLabel(), done = a.newLabel();
            a.mov(g, asmjit::x86::ptr(gbq(), scratchOff(vSlot) + k * eb, eb));
            if (q) a.mov(asmjit::x86::rcx, asmjit::x86::ptr(gbq(), scratchOff(cSlot) + k * eb, 8));
            else   a.mov(asmjit::x86::ecx, asmjit::x86::ptr(gbq(), scratchOff(cSlot) + k * eb, 4));
            if (q) a.cmp(asmjit::x86::rcx, asmjit::Imm(64)); else a.cmp(asmjit::x86::ecx, asmjit::Imm(32));
            a.jb(inRange);
            if (kind == 2) a.sar(g, asmjit::Imm(q ? 63 : 31)); else a.xor_(g, g);
            a.jmp(done);
            a.bind(inRange);
            if (kind == 0) a.shl(g, asmjit::x86::cl); else if (kind == 1) a.shr(g, asmjit::x86::cl); else a.sar(g, asmjit::x86::cl);
            a.bind(done);
            a.mov(asmjit::x86::ptr(gbq(), scratchOff(vSlot) + k * eb, eb), g);
        }
        a.pop(asmjit::x86::rcx);
        if (ymm) { a.movups(t[0], wideMem(vSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
        a.movups(t[0], wideMem(vSlot));
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!ymm) zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateVShift(asmjit::x86::Assembler& a, asmjit::InstId sseId,
        const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        const int y1 = ymmIndexFromOperand(ops[1]);
        if (yd < 0 || y1 < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int yc = -1;
        if (op2.isReg()) { yc = ymmIndexFromOperand(ops[2]); if (yc < 0) return false; }
        else if (!op2.isImm() && !op2.isMem()) return false;

        const int nT = op2.isMem() ? 2 : 1;
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, nT, t)) return false;
        saveTemps(a, t, nT, 3);

        asmjit::Operand countOp;
        if (op2.isImm()) countOp = asmjit::Imm((int64_t)((uint8_t)op2.as<asmjit::Imm>().value()));
        else if (yc >= 0) countOp = asmjit::x86::xmm(yc);
        else {
            asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(t[1], m);                       // count in memory: avoid 16-byte alignment requirement
            countOp = t[1];
        }
        if (dstY) {
            emitLoadYmmHigh(a, y1, t[0]);
            a.emit(sseId, t[0], countOp);
            emitStoreYmmHigh(a, yd, t[0]);
        }
        a.movaps(t[0], asmjit::x86::xmm(y1));
        a.emit(sseId, t[0], countOp);
        a.movaps(asmjit::x86::xmm(yd), t[0]);        // dst written last (dst may alias the count register)
        restoreTemps(a, t, nT, 3);
        return true;
    }

    void emitPtestFlags256(asmjit::x86::Assembler& a, asmjit::x86::Xmm aLo, asmjit::x86::Xmm bLo,
        asmjit::x86::Xmm aHi, asmjit::x86::Xmm bHi) {
        using namespace asmjit::x86;
        a.push(rax); a.push(rcx); a.push(rdx);
        a.ptest(aLo, bLo);
        a.setz(al); a.setb(cl);
        a.ptest(aHi, bHi);
        a.setz(dl); a.setb(dh);
        a.and_(al, dl); a.and_(cl, dh);
        a.movzx(eax, al); a.shl(eax, asmjit::Imm(6));      // ZF -> bit 6
        a.movzx(ecx, cl); a.or_(eax, ecx);                 // CF -> bit 0
        a.pushfq(); a.pop(rdx);
        a.and_(edx, asmjit::Imm(-2262));                   // clear CF|PF|AF|ZF|SF|OF (~0x8D5)
        a.or_(edx, eax);
        a.push(rdx); a.popfq();
        a.pop(rdx); a.pop(rcx); a.pop(rax);
    }

    void needGprs() { m_forceSession = true; }

    asmjit::x86::Gp g1q() const { return asmjit::x86::gpq(m_sess ? m_tmpId : 10); }

    asmjit::x86::Gp g1d() const { return asmjit::x86::gpd(m_sess ? m_tmpId : 10); }

    asmjit::x86::Gp g2q() const { return asmjit::x86::gpq((m_sess && m_tmp2Id >= 0) ? m_tmp2Id : 11); }

    asmjit::x86::Gp g2d() const { return asmjit::x86::gpd((m_sess && m_tmp2Id >= 0) ? m_tmp2Id : 11); }

    asmjit::x86::Gp gbq() const { return asmjit::x86::gpq(m_sess ? m_blkId : 9); }

    asmjit::x86::Mem wideMem(int slot, int off = 0) const { return asmjit::x86::ptr(gbq(), scratchOff(slot) + off); }

    void loadLane(asmjit::x86::Assembler& a, int lane, const ZydisDecodedOperand& zo, const asmjit::Operand& op, asmjit::x86::Xmm out) {
        if (op.isReg()) {
            const int y = ymmIndexFromOperand(zo);
            if (lane == 0) a.movaps(out, asmjit::x86::xmm(y)); else emitLoadYmmHigh(a, y, out);
        }
        else {
            asmjit::x86::Mem m = op.as<asmjit::x86::Mem>(); m.setSize(16);
            if (lane) m.addOffset(16);
            a.movups(out, m);
        }
    }

    void storeLane(asmjit::x86::Assembler& a, int lane, int yd, asmjit::x86::Xmm in) {
        if (lane == 0) a.movaps(asmjit::x86::xmm(yd), in); else emitStoreYmmHigh(a, yd, in);
    }

    void zeroUpper(asmjit::x86::Assembler& a, int yd, asmjit::x86::Xmm tmp) {   // VEX.128 writes clear bits 255:128
        a.pxor(tmp, tmp); emitStoreYmmHigh(a, yd, tmp);
    }

    bool EmulateUnaryLane(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::InstId sseId, int immKind) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        if (!op1.isReg() && !op1.isMem()) return false;
        const bool dstY = isYmmOp(ops[0]);
        uint8_t imm = 0;
        if (immKind) { if (!op2.isImm()) return false; imm = (uint8_t)op2.as<asmjit::Imm>().value(); }
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        saveTemps(a, t, 1, 3);
        auto doOp = [&](int lane) {
            if (!immKind) { a.emit(sseId, t[0], t[0]); return; }
            uint8_t i = imm;
            if (immKind == 2) i = (uint8_t)(dstY ? ((imm >> (2 * lane)) & 3) : (imm & 3));
            a.emit(sseId, t[0], t[0], asmjit::Imm(i));
            };
        if (dstY) { loadLane(a, 1, ops[1], op1, t[0]); doOp(1); emitStoreYmmHigh(a, yd, t[0]); }
        loadLane(a, 0, ops[1], op1, t[0]); doOp(0);
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!dstY) zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateWiden(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::InstId sseId, int srcElem, int dstElem) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        const int perLane = (16 / dstElem) * srcElem;           // source bytes consumed per destination lane
        int ys = -1;
        if (op1.isReg()) { ys = ymmIndexFromOperand(ops[1]); if (ys < 0) return false; }
        else if (!op1.isMem()) return false;
        const int memBytes = dstY ? 2 * perLane : perLane;
        if (op1.isMem() && memBytes != 4 && memBytes != 8 && memBytes != 16) return false;
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        asmjit::x86::Xmm S;
        if (op1.isMem()) {
            S = t[0];
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(memBytes);
            if (memBytes == 4) a.movd(S, m); else if (memBytes == 8) a.movq(S, m); else a.movups(S, m);
        }
        else S = asmjit::x86::xmm(ys);
        if (dstY) {
            a.movaps(t[1], S); a.psrldq(t[1], asmjit::Imm(perLane));
            a.emit(sseId, t[1], t[1]);
            emitStoreYmmHigh(a, yd, t[1]);
        }
        a.emit(sseId, asmjit::x86::xmm(yd), S);
        if (!dstY) zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateNarrow(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::InstId sseId) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || isYmmOp(ops[0])) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        if (!op1.isReg() && !op1.isMem()) return false;
        const bool srcY = (ops[1].size == 256);
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        loadLane(a, 0, ops[1], op1, t[0]);
        a.emit(sseId, t[0], t[0]);
        if (srcY) {
            loadLane(a, 1, ops[1], op1, t[1]);
            a.emit(sseId, t[1], t[1]);
            a.movlhps(t[0], t[1]);
        }
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateCompareScalar(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, bool dbl, bool ordered) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int y0 = ymmIndexFromOperand(ops[0]);
        if (y0 < 0) return false;
        asmjit::Operand src;
        if (op1.isReg()) { const int y1 = ymmIndexFromOperand(ops[1]); if (y1 < 0) return false; src = asmjit::x86::xmm(y1); }
        else if (op1.isMem()) { asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(dbl ? 8 : 4); src = m; }
        else return false;
        const asmjit::InstId id = dbl ? (ordered ? asmjit::x86::Inst::kIdComisd : asmjit::x86::Inst::kIdUcomisd)
                                      : (ordered ? asmjit::x86::Inst::kIdComiss : asmjit::x86::Inst::kIdUcomiss);
        a.emit(id, asmjit::x86::xmm(y0), src);
        m_keepFlagsAtEnd = true;
        return true;
    }

    bool EmulateVEXTRACT128(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op1.isReg() || !op2.isImm()) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const int lane = (int)(op2.as<asmjit::Imm>().value() & 1);
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        int yd = -1;
        if (op0.isReg()) { yd = ymmIndexFromOperand(ops[0]); if (yd < 0) return false; }
        else if (!op0.isMem()) return false;
        saveTemps(a, t, 1, 3);
        if (lane == 0) a.movaps(t[0], asmjit::x86::xmm(ys)); else emitLoadYmmHigh(a, ys, t[0]);
        if (yd >= 0) {
            a.movaps(asmjit::x86::xmm(yd), t[0]);
            zeroUpper(a, yd, t[0]);
        }
        else {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(m, t[0]);
        }
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateVMOVDQ(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2) return false;
        const bool isQ = (inst.mnemonic == ZYDIS_MNEMONIC_VMOVQ);
        auto gp = [&](const ZydisDecodedOperand& zo, bool q) -> asmjit::x86::Gp {
            int i = ZydisToAsmJitMapper::gpArchIndex(zo.reg.value);
            if (i < 0) i = 0;
            if (q) return asmjit::x86::gpq(i);
            return asmjit::x86::gpd(i);
            };
        const bool dstIsXmm = (ymmIndexFromOperand(ops[0]) >= 0);
        if (dstIsXmm) {
            const int yd = ymmIndexFromOperand(ops[0]);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
            if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
                if (ymmIndexFromOperand(ops[1]) >= 0) { if (!isQ) return false; a.movq(dst, asmjit::x86::xmm(ymmIndexFromOperand(ops[1]))); }
                else if (ZydisToAsmJitMapper::gpArchIndex(ops[1].reg.value) >= 0) {
                    if (isQ) a.movq(dst, gp(ops[1], true)); else a.movd(dst, gp(ops[1], false));
                }
                else return false;
            }
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(isQ ? 8 : 4);
                if (isQ) a.movq(dst, m); else a.movd(dst, m);
            }
            else return false;
            asmjit::x86::Xmm t[1];
            if (!FindFreeXmms(ops, 1, t)) return false;
            saveTemps(a, t, 1, 3);
            zeroUpper(a, yd, t[0]);
            restoreTemps(a, t, 1, 3);
            return true;
        }
        // destination = GPR / memory, source = xmm
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        asmjit::x86::Xmm src = asmjit::x86::xmm(ys);
        if (ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            if (ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value) < 0) return false;
            if (isQ) a.movq(gp(ops[0], true), src); else a.movd(gp(ops[0], false), src);
            return true;
        }
        if (op0.isMem()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>(); m.setSize(isQ ? 8 : 4);
            if (isQ) a.movq(m, src); else a.movd(m, src);
            return true;
        }
        return false;
    }

    bool EmulateVMOVLH(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        using namespace asmjit::x86;
        const auto m = inst.mnemonic;
        const bool low = (m == ZYDIS_MNEMONIC_VMOVLPS || m == ZYDIS_MNEMONIC_VMOVLPD);
        const bool pd = (m == ZYDIS_MNEMONIC_VMOVLPD || m == ZYDIS_MNEMONIC_VMOVHPD);
        if (ops.size() == 2 && op0.isMem() && ymmIndexFromOperand(ops[1]) >= 0) {          // store
            asmjit::x86::Mem mm = op0.as<asmjit::x86::Mem>(); mm.setSize(8);
            const asmjit::x86::Xmm src = asmjit::x86::xmm(ymmIndexFromOperand(ops[1]));
            if (low) { if (pd) a.movlpd(mm, src); else a.movlps(mm, src); }
            else { if (pd) a.movhpd(mm, src); else a.movhps(mm, src); }
            return true;
        }
        if (ops.size() < 3 || ymmIndexFromOperand(ops[0]) < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        const int yd = ymmIndexFromOperand(ops[0]), y1 = ymmIndexFromOperand(ops[1]);
        asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
        asmjit::x86::Xmm s1 = asmjit::x86::xmm(y1);
        if (m == ZYDIS_MNEMONIC_VMOVLHPS || m == ZYDIS_MNEMONIC_VMOVHLPS) {
            if (ymmIndexFromOperand(ops[2]) < 0) return false;
            const asmjit::x86::Xmm s2 = asmjit::x86::xmm(ymmIndexFromOperand(ops[2]));
            const bool lh = (m == ZYDIS_MNEMONIC_VMOVLHPS);
            if (yd == ymmIndexFromOperand(ops[2]) && yd != y1) {                 // dst aliases src2: go through a temp
                asmjit::x86::Xmm t[1]; if (!FindFreeXmms(ops, 1, t)) return false;
                saveTemps(a, t, 1, 3);
                a.movaps(t[0], s1); if (lh) a.movlhps(t[0], s2); else a.movhlps(t[0], s2);
                a.movaps(dst, t[0]);
                zeroUpper(a, yd, t[0]); restoreTemps(a, t, 1, 3); return true;
            }
            if (yd != y1) a.movaps(dst, s1);
            if (lh) a.movlhps(dst, s2); else a.movhlps(dst, s2);
        }
        else {
            if (!op2.isMem()) return false;
            asmjit::x86::Mem mm = op2.as<asmjit::x86::Mem>(); mm.setSize(8);
            if (yd != y1) a.movaps(dst, s1);
            if (low) { if (pd) a.movlpd(dst, mm); else a.movlps(dst, mm); }
            else { if (pd) a.movhpd(dst, mm); else a.movhps(dst, mm); }
        }
        asmjit::x86::Xmm t[1]; if (!FindFreeXmms(ops, 1, t)) return false;
        saveTemps(a, t, 1, 3); zeroUpper(a, yd, t[0]); restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateMovmsk(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::InstId sseId, int shiftBits) {
        if (ops.size() < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER || ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value) < 0) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const asmjit::x86::Gp dst = asmjit::x86::gpd(ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value));
        if (!isYmmOp(ops[1])) { a.emit(sseId, dst, asmjit::x86::xmm(ys)); return true; }
        asmjit::x86::Xmm t[1]; if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        a.emit(sseId, g1d(), asmjit::x86::xmm(ys));
        emitLoadYmmHigh(a, ys, t[0]);
        a.emit(sseId, g2d(), t[0]);
        a.shl(g2d(), asmjit::Imm(shiftBits));
        a.or_(g1d(), g2d());
        a.mov(dst, g1d());
        restoreTemps(a, t, 1, 3);
        return true;
    }

    void spillOperand(asmjit::x86::Assembler& a, const ZydisDecodedOperand& zo, const asmjit::Operand& op, int slot, asmjit::x86::Xmm tmp, bool ymm) {
        for (int lane = 0; lane < (ymm ? 2 : 1); ++lane) {
            loadLane(a, lane, zo, op, tmp);
            a.movups(wideMem(slot + lane), tmp);
        }
    }

    bool EmulateBroadcast(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, int elem /*1,2,4,8, 16=128-bit*/) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int ys = -1;
        if (op1.isReg()) { ys = ymmIndexFromOperand(ops[1]); if (ys < 0) return false; }
        else if (!op1.isMem()) return false;
        if (elem == 16 && (!op1.isMem() || !dstY)) return false;
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        const asmjit::x86::Xmm T = t[0];
        asmjit::x86::Mem m; if (op1.isMem()) { m = op1.as<asmjit::x86::Mem>(); m.setSize(elem); }
        if (elem == 16) { a.movups(T, m); }
        else if (elem == 1) {
            a.pxor(T, T);
            if (op1.isMem()) a.pinsrb(T, m, asmjit::Imm(0)); else { a.movaps(T, asmjit::x86::xmm(ys)); }
            a.pxor(t[1], t[1]); a.pshufb(T, t[1]);
        }
        else if (elem == 2) {
            a.pxor(T, T);
            if (op1.isMem()) a.pinsrw(T, m, asmjit::Imm(0)); else a.movaps(T, asmjit::x86::xmm(ys));
            a.pshuflw(T, T, asmjit::Imm(0)); a.pshufd(T, T, asmjit::Imm(0));
        }
        else if (elem == 4) {
            if (op1.isMem()) a.movd(T, m); else a.movaps(T, asmjit::x86::xmm(ys));
            a.pshufd(T, T, asmjit::Imm(0));
        }
        else if (elem == 8) {
            if (op1.isMem()) a.movq(T, m); else a.movaps(T, asmjit::x86::xmm(ys));
            a.pshufd(T, T, asmjit::Imm(0x44));
        }
        else { restoreTemps(a, t, 2, 3); return false; }
        if (dstY) emitStoreYmmHigh(a, yd, T);
        a.movaps(asmjit::x86::xmm(yd), T);
        if (!dstY) zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateVPERM2128(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3) {
        if (ops.size() < 4 || !op0.isReg() || !op1.isReg() || !op3.isImm()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        const int imm = (int)(op3.as<asmjit::Imm>().value() & 0xFF);
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        auto pick = [&](int sel, asmjit::x86::Xmm out) {          // 0 = src1.lo 1 = src1.hi 2 = src2.lo 3 = src2.hi
            if (sel < 2) loadLane(a, sel, ops[1], op1, out); else loadLane(a, sel - 2, ops[2], op2, out);
            };
        if (imm & 0x08) a.pxor(t[0], t[0]); else pick(imm & 3, t[0]);
        if (imm & 0x80) a.pxor(t[1], t[1]); else pick((imm >> 4) & 3, t[1]);
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        emitStoreYmmHigh(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateVPERMQ(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op0.isReg() || !op2.isImm() || !isYmmOp(ops[0])) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        const int imm = (int)(op2.as<asmjit::Imm>().value() & 0xFF);
        asmjit::x86::Xmm t[4];
        if (!FindFreeXmms(ops, 4, t)) return false;
        saveTemps(a, t, 4, 3);
        loadLane(a, 0, ops[1], op1, t[0]);                          // S0 = q0,q1
        loadLane(a, 1, ops[1], op1, t[1]);                          // S1 = q2,q3
        asmjit::x86::Xmm S[2] = { t[0], t[1] };
        const int qa = imm & 3, qb = (imm >> 2) & 3, qc = (imm >> 4) & 3, qd = (imm >> 6) & 3;
        a.movaps(t[2], S[qa >> 1]); a.shufpd(t[2], S[qb >> 1], asmjit::Imm((qa & 1) | ((qb & 1) << 1)));
        a.movaps(t[3], S[qc >> 1]); a.shufpd(t[3], S[qd >> 1], asmjit::Imm((qc & 1) | ((qd & 1) << 1)));
        a.movaps(asmjit::x86::xmm(yd), t[2]);
        emitStoreYmmHigh(a, yd, t[3]);
        restoreTemps(a, t, 4, 3);
        return true;
    }

    bool EmulatePermVar(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int kind) {
        if (ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        if (!op2.isReg() && !op2.isMem()) return false;
        const bool dstY = isYmmOp(ops[0]);
        if (kind == 0 && !dstY) return false;
        // roles: vpermd/ps: index = op1, data = op2 ; vpermilps/pd: data = op1, control = op2
        const int dataSlot = 12, ctlSlot = 14, outSlot = 16;
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        const ZydisDecodedOperand& zData = (kind == 0) ? ops[2] : ops[1];
        const asmjit::Operand&     oData = (kind == 0) ? op2 : op1;
        const ZydisDecodedOperand& zCtl  = (kind == 0) ? ops[1] : ops[2];
        const asmjit::Operand&     oCtl  = (kind == 0) ? op1 : op2;
        spillOperand(a, zData, oData, dataSlot, t[0], dstY);
        spillOperand(a, zCtl, oCtl, ctlSlot, t[0], dstY);
        const int n = (kind == 2) ? (dstY ? 4 : 2) : (dstY ? 8 : 4);
        for (int i = 0; i < n; ++i) {
            if (kind == 2) {
                a.mov(g1q(), wideMem(ctlSlot, 8 * i));
                a.shr(g1q(), asmjit::Imm(1)); a.and_(g1d(), asmjit::Imm(1));
                const int laneBase = (i & ~1) * 8;
                a.mov(g1q(), asmjit::x86::ptr(gbq(), g1q(), 3, scratchOff(dataSlot) + laneBase));
                a.mov(wideMem(outSlot, 8 * i), g1q());
            }
            else {
                a.mov(g1d(), wideMem(ctlSlot, 4 * i));
                if (kind == 0) { a.and_(g1d(), asmjit::Imm(7)); a.mov(g1d(), asmjit::x86::ptr(gbq(), g1q(), 2, scratchOff(dataSlot))); }
                else { a.and_(g1d(), asmjit::Imm(3)); a.mov(g1d(), asmjit::x86::ptr(gbq(), g1q(), 2, scratchOff(dataSlot) + (i & ~3) * 4)); }
                a.mov(wideMem(outSlot, 4 * i), g1d());
            }
        }
        if (dstY) { a.movups(t[0], wideMem(outSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
        a.movups(t[0], wideMem(outSlot));
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!dstY) zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateBlendV(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3, int kind /*0 ps,1 pd,2 b*/) {
        if (ops.size() < 4 || !op0.isReg() || !op1.isReg() || !op3.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0 || ymmIndexFromOperand(ops[3]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        asmjit::x86::Xmm t[4];
        if (!FindFreeXmms(ops, 4, t)) return false;
        saveTemps(a, t, 4, 3);
        auto lane = [&](int L) {                                  // result lane -> t[0]
            loadLane(a, L, ops[3], op3, t[0]);                    // mask
            if (kind == 0) a.psrad(t[0], asmjit::Imm(31));
            else if (kind == 1) { a.psrad(t[0], asmjit::Imm(31)); a.pshufd(t[0], t[0], asmjit::Imm(0xF5)); }
            else { a.pxor(t[3], t[3]); a.pcmpgtb(t[3], t[0]); a.movaps(t[0], t[3]); }
            loadLane(a, L, ops[1], op1, t[1]);                    // src1
            loadLane(a, L, ops[2], op2, t[2]);                    // src2
            a.pand(t[2], t[0]); a.pandn(t[0], t[1]); a.por(t[0], t[2]);
            };
        if (dstY) { lane(1); emitStoreYmmHigh(a, yd, t[0]); }
        lane(0);
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!dstY) zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 4, 3);
        return true;
    }

    bool EmulatePextr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int elem, bool extractps) {
        if (ops.size() < 3 || !op2.isImm() || !op1.isReg()) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const asmjit::x86::Xmm src = asmjit::x86::xmm(ys);
        const asmjit::Imm imm((int64_t)(op2.as<asmjit::Imm>().value() & 0xFF));
        if (ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            const int gi = ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value);
            if (gi < 0) return false;
            const bool q = (ops[0].size == 64);
            const asmjit::x86::Gp g = q ? (asmjit::x86::Gp)asmjit::x86::gpq(gi) : (asmjit::x86::Gp)asmjit::x86::gpd(gi);
            if (extractps) a.extractps(asmjit::x86::gpd(gi), src, imm);
            else if (elem == 1) a.pextrb(asmjit::x86::gpd(gi), src, imm);
            else if (elem == 2) a.pextrw(asmjit::x86::gpd(gi), src, imm);
            else if (elem == 4) a.pextrd(asmjit::x86::gpd(gi), src, imm);
            else a.pextrq(asmjit::x86::gpq(gi), src, imm);
            (void)g;
            return true;
        }
        if (!op0.isMem()) return false;
        asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>(); m.setSize(elem);
        if (extractps) a.extractps(m, src, imm);
        else if (elem == 1) a.pextrb(m, src, imm);
        else if (elem == 2) a.pextrw(m, src, imm);
        else if (elem == 4) a.pextrd(m, src, imm);
        else a.pextrq(m, src, imm);
        return true;
    }

    bool EmulatePinsr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3, int elem, bool insertps) {
        if (ops.size() < 4 || !op0.isReg() || !op1.isReg() || !op3.isImm()) return false;
        const int yd = ymmIndexFromOperand(ops[0]), y1 = ymmIndexFromOperand(ops[1]);
        if (yd < 0 || y1 < 0) return false;
        const asmjit::Imm imm((int64_t)(op3.as<asmjit::Imm>().value() & 0xFF));
        asmjit::Operand src2;
        if (op2.isMem()) { asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(insertps ? 4 : elem); src2 = m; }
        else if (insertps) { if (ymmIndexFromOperand(ops[2]) < 0) return false; src2 = asmjit::x86::xmm(ymmIndexFromOperand(ops[2])); }
        else {
            const int gi = ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value);
            if (gi < 0) return false;
            src2 = (elem == 8) ? (asmjit::Operand)asmjit::x86::gpq(gi) : (asmjit::Operand)asmjit::x86::gpd(gi);
        }
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        const asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
        // dst aliasing src2 (insertps xmm,xmm,xmm): copy through a temp
        const bool aliasSrc2 = (insertps && op2.isReg() && ymmIndexFromOperand(ops[2]) == yd && yd != y1);
        saveTemps(a, t, 1, 3);
        if (aliasSrc2) {
            a.movaps(t[0], asmjit::x86::xmm(y1));
            a.insertps(t[0], dst, imm);
            a.movaps(dst, t[0]);
        }
        else {
            if (yd != y1) a.movaps(dst, asmjit::x86::xmm(y1));
            if (insertps) a.emit(asmjit::x86::Inst::kIdInsertps, dst, src2, imm);
            else if (elem == 1) a.emit(asmjit::x86::Inst::kIdPinsrb, dst, src2, imm);
            else if (elem == 2) a.emit(asmjit::x86::Inst::kIdPinsrw, dst, src2, imm);
            else if (elem == 4) a.emit(asmjit::x86::Inst::kIdPinsrd, dst, src2, imm);
            else a.emit(asmjit::x86::Inst::kIdPinsrq, dst, src2, imm);
        }
        zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateMaskMov(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int elem) {
        if (ops.size() < 3) return false;
        const bool isStore = op0.isMem();
        const ZydisDecodedOperand& zMask = isStore ? ops[1] : ops[1];
        if (isStore) { if (!op1.isReg() || !op2.isReg() || ymmIndexFromOperand(ops[1]) < 0 || ymmIndexFromOperand(ops[2]) < 0) return false; }
        else { if (!op0.isReg() || !op1.isReg() || !op2.isMem() || ymmIndexFromOperand(ops[0]) < 0 || ymmIndexFromOperand(ops[1]) < 0) return false; }
        (void)zMask;
        const bool ymm = isStore ? isYmmOp(ops[2]) : isYmmOp(ops[0]);
        const int n = (ymm ? 32 : 16) / elem;
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        const int maskSlot = 12, dataSlot = 14, outSlot = 16;
        asmjit::x86::Mem mem = (isStore ? op0 : op2).as<asmjit::x86::Mem>();
        spillOperand(a, ops[1], op1, maskSlot, t[0], ymm);
        if (isStore) {
            spillOperand(a, ops[2], op2, dataSlot, t[0], ymm);
            for (int i = 0; i < n; ++i) {
                asmjit::Label skip = a.newLabel();
                a.test(asmjit::x86::dword_ptr(gbq(), scratchOff(maskSlot) + elem * i + (elem == 8 ? 4 : 0)), asmjit::Imm((int64_t)(int32_t)0x80000000));
                a.jz(skip);
                asmjit::x86::Mem mi = mem; mi.setSize(elem); mi.addOffset(elem * i);
                if (elem == 4) { a.mov(g1d(), wideMem(dataSlot, 4 * i)); a.mov(mi, g1d()); }
                else { a.mov(g1q(), wideMem(dataSlot, 8 * i)); a.mov(mi, g1q()); }
                a.bind(skip);
            }
        }
        else {
            a.pxor(t[0], t[0]); a.movups(wideMem(outSlot), t[0]); a.movups(wideMem(outSlot + 1), t[0]);
            for (int i = 0; i < n; ++i) {
                asmjit::Label skip = a.newLabel();
                a.test(asmjit::x86::dword_ptr(gbq(), scratchOff(maskSlot) + elem * i + (elem == 8 ? 4 : 0)), asmjit::Imm((int64_t)(int32_t)0x80000000));
                a.jz(skip);
                asmjit::x86::Mem mi = mem; mi.setSize(elem); mi.addOffset(elem * i);
                if (elem == 4) { a.mov(g1d(), mi); a.mov(wideMem(outSlot, 4 * i), g1d()); }
                else { a.mov(g1q(), mi); a.mov(wideMem(outSlot, 8 * i), g1q()); }
                a.bind(skip);
            }
            const int yd = ymmIndexFromOperand(ops[0]);
            if (ymm) { a.movups(t[0], wideMem(outSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
            a.movups(t[0], wideMem(outSlot)); a.movaps(asmjit::x86::xmm(yd), t[0]);
            if (!ymm) zeroUpper(a, yd, t[0]);
        }
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateVTESTP(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, bool pd) {
        if (ops.size() < 2 || !op0.isReg() || ymmIndexFromOperand(ops[0]) < 0) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        if (!op1.isReg() && !op1.isMem()) return false;
        const bool y = isYmmOp(ops[0]);
        asmjit::x86::Xmm t[4];
        if (!FindFreeXmms(ops, 4, t)) return false;
        saveTemps(a, t, 4, 3);
        auto sgn = [&](asmjit::x86::Xmm x) { a.psrad(x, asmjit::Imm(31)); if (pd) a.pshufd(x, x, asmjit::Imm(0xF5)); };
        loadLane(a, 0, ops[0], op0, t[0]); sgn(t[0]);
        loadLane(a, 0, ops[1], op1, t[1]); sgn(t[1]);
        if (y) {
            loadLane(a, 1, ops[0], op0, t[2]); sgn(t[2]);
            loadLane(a, 1, ops[1], op1, t[3]); sgn(t[3]);
            emitPtestFlags256(a, t[0], t[1], t[2], t[3]);
        }
        else a.ptest(t[0], t[1]);
        restoreTemps(a, t, 4, 3);
        m_keepFlagsAtEnd = true;
        return true;
    }

    asmjit::x86::Gp gpSized(const ZydisDecodedOperand& zo) const {
        int i = ZydisToAsmJitMapper::gpArchIndex(zo.reg.value);
        if (i < 0) i = 0;
        return (zo.size == 64) ? (asmjit::x86::Gp)asmjit::x86::gpq(i) : (asmjit::x86::Gp)asmjit::x86::gpd(i);
    }

    bool isGprOp(const ZydisDecodedOperand& zo) const {
        return zo.type == ZYDIS_OPERAND_TYPE_REGISTER && ZydisToAsmJitMapper::gpArchIndex(zo.reg.value) >= 0;
    }

    bool loadGpSrc(asmjit::x86::Assembler& a, const ZydisDecodedOperand& zo, const asmjit::Operand& op, bool q) {
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (isGprOp(zo)) { a.mov(g, gpSized(zo)); return true; }
        if (op.isMem()) { asmjit::x86::Mem m = op.as<asmjit::x86::Mem>(); m.setSize(q ? 8 : 4); a.mov(g, m); return true; }
        return false;
    }

    bool EmulateBmiShift(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, asmjit::Operand& op2, int kind) {
        if (ops.size() < 3 || !isGprOp(ops[0])) return false;
        const bool q = (ops[0].size == 64);
        if (kind == 3) { if (!op2.isImm()) return false; }
        else if (!isGprOp(ops[2])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        needGprs(); m_extraUsedMask |= (1u << 1);                 // rcx is needed for the variable shift count
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;
        if (kind == 3) {
            a.ror(g, asmjit::Imm((int64_t)(op2.as<asmjit::Imm>().value() & (q ? 63 : 31))));
        }
        else {
            a.mov(g2q(), asmjit::x86::rcx);                       // save rcx
            a.mov(asmjit::x86::ecx, asmjit::x86::gpd(ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value)));
            if (kind == 0) a.shl(g, asmjit::x86::cl); else if (kind == 1) a.shr(g, asmjit::x86::cl); else a.sar(g, asmjit::x86::cl);
            a.mov(asmjit::x86::rcx, g2q());                       // restore rcx (dst may be rcx: written below)
        }
        a.mov(gpSized(ops[0]), g);
        return true;
    }
	
	//=============================================================================================	    // movbe r, m  /  movbe m, r  (flags are not touched)
    bool EmulateMovbe(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2) return false;
        const bool load = (ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER && ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY);
        const bool store = (ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER);
        if (!load && !store) return false;
        const int bits = (int)(load ? ops[0].size : ops[1].size);
        if (bits != 16 && bits != 32 && bits != 64) return false;
        const ZydisDecodedOperand& zr = load ? ops[0] : ops[1];
        const ZydisDecodedOperand& zm = load ? ops[1] : ops[0];
        const int rid = (int)ZydisRegisterGetId(zr.reg.value);
        if (rid < 0 || rid > 15) return false;
        asmjit::x86::Mem m = (load ? op1 : op0).as<asmjit::x86::Mem>();
        m.setSize(bits / 8);
        if (zm.mem.segment == ZYDIS_REGISTER_FS) m.setSegment(asmjit::x86::fs);
        else if (zm.mem.segment == ZYDIS_REGISTER_GS) m.setSegment(asmjit::x86::gs);
        if (load) {
            // address is computed before the destination is written, so dst may alias base/index
            if (bits == 64)      { a.mov(asmjit::x86::gpq(rid), m); a.bswap(asmjit::x86::gpq(rid)); }
            else if (bits == 32) { a.mov(asmjit::x86::gpd(rid), m); a.bswap(asmjit::x86::gpd(rid)); }
            else {               // rol changes CF/OF -> keep RFLAGS
                a.mov(asmjit::x86::gpw(rid), m);
                a.pushfq(); a.rol(asmjit::x86::gpw(rid), asmjit::Imm(8)); a.popfq();
            }
            return true;
        }
        // store: a spare register keeps the source intact even if the store faults
        const uint32_t used = UsedGprMask(ops);
        static const int cand[] = { 0, 1, 2, 3, 6, 7, 8, 9, 10, 11 };
        int sc = -1;
        for (int c : cand) if (!(used & (1u << c))) { sc = c; break; }
        if (sc < 0) return false;
        const int extra = (bits == 16) ? 16 : 8;                 // bytes pushed before the memory access
        if (m.baseId() == asmjit::x86::Gp::kIdSp) m.addOffset(extra);
        a.push(asmjit::x86::gpq(sc));
        if (bits == 16) a.pushfq();
        if (bits == 64) {
            a.mov(asmjit::x86::gpq(sc), asmjit::x86::gpq(rid));
            a.bswap(asmjit::x86::gpq(sc));
            a.mov(m, asmjit::x86::gpq(sc));
        } else if (bits == 32) {
            a.mov(asmjit::x86::gpd(sc), asmjit::x86::gpd(rid));
            a.bswap(asmjit::x86::gpd(sc));
            a.mov(m, asmjit::x86::gpd(sc));
        } else {
            a.mov(asmjit::x86::gpd(sc), asmjit::x86::gpd(rid));
            a.rol(asmjit::x86::gpw(sc), asmjit::Imm(8));
            a.mov(m, asmjit::x86::gpw(sc));
        }
        if (bits == 16) a.popfq();
        a.pop(asmjit::x86::gpq(sc));
        return true;
    }

    bool EmulateBitCount(asmjit::x86::Assembler& a,
        const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& sourceOperand, bool trailing) {
        if (ops.size() < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER)
            return false;

        const unsigned bits = ops[0].size;
        if ((bits != 16 && bits != 32 && bits != 64) || ops[1].size != bits)
            return false;

        const ZydisRegister dstLargest = ZydisRegisterGetLargestEnclosing(
            ZYDIS_MACHINE_MODE_LONG_64, static_cast<ZydisRegister>(ops[0].reg.value));
        const int dstIndex = ZydisToAsmJitMapper::gpArchIndex(static_cast<uint16_t>(dstLargest));
        if (dstIndex < 0 || dstIndex > 15)
            return false;

        asmjit::x86::Gp dst = bits == 16 ? static_cast<asmjit::x86::Gp>(asmjit::x86::gpw(dstIndex))
            : bits == 32 ? static_cast<asmjit::x86::Gp>(asmjit::x86::gpd(dstIndex))
                         : static_cast<asmjit::x86::Gp>(asmjit::x86::gpq(dstIndex));

        if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            const ZydisRegister srcLargest = ZydisRegisterGetLargestEnclosing(
                ZYDIS_MACHINE_MODE_LONG_64, static_cast<ZydisRegister>(ops[1].reg.value));
            const int srcIndex = ZydisToAsmJitMapper::gpArchIndex(static_cast<uint16_t>(srcLargest));
            if (srcIndex < 0 || srcIndex > 15)
                return false;
            asmjit::x86::Gp source = bits == 16 ? static_cast<asmjit::x86::Gp>(asmjit::x86::gpw(srcIndex))
                : bits == 32 ? static_cast<asmjit::x86::Gp>(asmjit::x86::gpd(srcIndex))
                             : static_cast<asmjit::x86::Gp>(asmjit::x86::gpq(srcIndex));
            if (trailing) a.bsf(dst, source);
            else a.bsr(dst, source);
        }
        else if (ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY && sourceOperand.isMem()) {
            asmjit::x86::Mem mem = sourceOperand.as<asmjit::x86::Mem>();
            mem.setSize(bits / 8);
            if (ops[1].mem.segment == ZYDIS_REGISTER_FS) mem.setSegment(asmjit::x86::fs);
            else if (ops[1].mem.segment == ZYDIS_REGISTER_GS) mem.setSegment(asmjit::x86::gs);
            if (trailing) a.bsf(dst, mem);
            else a.bsr(dst, mem);
        }
        else {
            return false;
        }

        asmjit::Label zero = a.newLabel();
        asmjit::Label done = a.newLabel();
        a.jz(zero);

        if (!trailing) {
            a.neg(dst);
            a.add(dst, asmjit::Imm(bits - 1));
        }
        a.test(dst, dst);
        a.jmp(done);

        a.bind(zero);
        a.mov(dst, asmjit::Imm(bits));
        a.test(dst, dst);
        a.stc();
        a.bind(done);
        m_keepFlagsAtEnd = true;
        return true;
    }

    // vcvttsd2si / vcvttss2si / vcvtsd2si / vcvtss2si  (GPR destination, flags untouched,
    // MXCSR rounding and "integer indefinite" behaviour come from the real SSE2 instruction)
    bool EmulateVCvtToInt(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, asmjit::InstId sseId, bool srcDouble) {
        if (ops.size() < 2 || !isGprOp(ops[0])) return false;
        const asmjit::x86::Gp dst = gpSized(ops[0]);              // 32 or 64 bit
        if (op1.isReg()) {
            const int y = ymmIndexFromOperand(ops[1]);
            if (y < 0) return false;
            a.emit(sseId, dst, asmjit::x86::xmm(y));
        } else if (op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(srcDouble ? 8 : 4);
            a.emit(sseId, dst, m);
        } else return false;
        return true;
    }
	
//==============================================================================================	
	
	

    bool EmulateBzhi(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[2])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs(); m_extraUsedMask |= (1u << 1);
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        const asmjit::x86::Gp t = q ? g2q() : g2d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;
        a.push(asmjit::x86::rcx);
        a.mov(asmjit::x86::ecx, asmjit::x86::gpd(ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value)));
        a.movzx(asmjit::x86::ecx, asmjit::x86::cl);
        asmjit::Label all = a.newLabel(), done = a.newLabel();
        a.cmp(asmjit::x86::ecx, asmjit::Imm(q ? 64 : 32));
        a.jae(all);
        a.mov(t, asmjit::Imm(1)); a.shl(t, asmjit::x86::cl); a.dec(t); a.and_(g, t);
        a.pop(asmjit::x86::rcx);
        a.test(g, g);                                             // CF = OF = 0
        a.jmp(done);
        a.bind(all);
        a.pop(asmjit::x86::rcx);
        a.test(g, g);
        a.stc();                                                  // CF = 1
        a.bind(done);
        a.mov(gpSized(ops[0]), g);                                // mov does not touch flags
        m_keepFlagsAtEnd = true;
        return true;
    }

    bool EmulateMulx(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (!loadGpSrc(a, ops[2], op2, q)) return false;
        a.push(asmjit::x86::rax); a.push(asmjit::x86::rdx);
        if (q) a.mov(asmjit::x86::rax, asmjit::x86::rdx); else a.mov(asmjit::x86::eax, asmjit::x86::edx);
        a.mul(g);                                                 // rdx:rax = rax * g
        if (q) { a.mov(g1q(), asmjit::x86::rdx); a.mov(g2q(), asmjit::x86::rax); }
        else   { a.mov(g1d(), asmjit::x86::edx); a.mov(g2d(), asmjit::x86::eax); }
        a.pop(asmjit::x86::rdx); a.pop(asmjit::x86::rax);
        a.mov(gpSized(ops[1]), q ? g2q() : (asmjit::x86::Gp)g2d());   // lo first,
        a.mov(gpSized(ops[0]), q ? g1q() : (asmjit::x86::Gp)g1d());   // then hi (wins when both are the same register)
        return true;
    }

    bool EmulatePdep(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        // g1 = mask first (it may be a memory operand), then source into g2
        if (!loadGpSrc(a, ops[2], op2, q)) return false;
        a.mov(g2q(), asmjit::x86::gpq(ZydisToAsmJitMapper::gpArchIndex(ops[1].reg.value)));
        if (!q) a.mov(g2d(), g2d());                              // zero-extend the 32-bit source
                a.push(asmjit::x86::rax); a.push(asmjit::x86::rdx);
        a.xor_(asmjit::x86::eax, asmjit::x86::eax);               // result = 0
        asmjit::Label loop = a.newLabel(), skip = a.newLabel(), done = a.newLabel();

        // FAST PATH: если значение источника 0, результат всегда 0
        a.test(g2q(), g2q());
        a.jz(done);

        a.bind(loop);
        a.test(g1q(), g1q()); 
        a.jz(done);                                               // Маска исчерпана -> выход
        a.mov(asmjit::x86::rdx, g1q()); 
        a.neg(asmjit::x86::rdx); 
        a.and_(asmjit::x86::rdx, g1q());                          // Выделяем младший единичный бит

        a.test(g2d(), asmjit::Imm(1)); 
        a.jz(skip);
        a.or_(asmjit::x86::rax, asmjit::x86::rdx);

        a.bind(skip);
        a.shr(g2q(), asmjit::Imm(1));
        a.jz(done);                                               // FAST PATH: если в источнике больше нет бит -> выход!
        a.mov(asmjit::x86::rdx, g1q()); 
        a.dec(asmjit::x86::rdx); 
        a.and_(g1q(), asmjit::x86::rdx);                          // mask &= mask - 1 (сброс младшего бита)
        a.jmp(loop);

        a.bind(done);
        a.mov(g1q(), asmjit::x86::rax);
        a.pop(asmjit::x86::rdx); a.pop(asmjit::x86::rax);
		a.mov(gpSized(ops[0]), q ? g1q() : (asmjit::x86::Gp)g1d());
        return true;
    }


    // ---- BMI1: ANDN / BLSI / BLSR / BLSMSK / BEXTR, BMI2: PEXT ----
    bool EmulateAndn(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (!loadGpSrc(a, ops[2], op2, q)) return false;
        const asmjit::x86::Gp t = q ? g2q() : (asmjit::x86::Gp)g2d();
        a.mov(t, gpSized(ops[1])); a.not_(t);
        a.and_(g, t);                                             // sets SF/ZF, clears CF/OF
        a.mov(gpSized(ops[0]), g);
        m_keepFlagsAtEnd = true;
        return true;
    }

    // kind: 0 = BLSI (x & -x), 1 = BLSR (x & (x-1)), 2 = BLSMSK (x ^ (x-1))
    // Flags: ZF/SF from result, OF = 0, CF = (src != 0) for BLSI and (src == 0) for BLSR/BLSMSK.
    bool EmulateBls(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, int kind) {
        if (ops.size() < 2 || !isGprOp(ops[0])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        const asmjit::x86::Gp t = q ? g2q() : (asmjit::x86::Gp)g2d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;          // g = src
        a.mov(t, g);
        if (kind == 0) { a.neg(t); a.and_(t, g); }
        else { a.dec(t); if (kind == 1) a.and_(t, g); else a.xor_(t, g); }
        asmjit::Label srcZero = a.newLabel(), done = a.newLabel();
        a.test(g, g); a.jz(srcZero);
        a.test(t, t); if (kind == 0) a.stc();
        a.jmp(done);
        a.bind(srcZero);
        a.test(t, t); if (kind != 0) a.stc();
        a.bind(done);
        a.mov(gpSized(ops[0]), t);                                // mov leaves flags intact
        m_keepFlagsAtEnd = true;
        return true;
    }

    // BEXTR dst, src, ctrl: start = ctrl[7:0], len = ctrl[15:8]. ZF = (result == 0), CF = OF = 0.
    bool EmulateBextr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[2])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs(); m_extraUsedMask |= (1u << 1);
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        const asmjit::x86::Gp t = q ? g2q() : (asmjit::x86::Gp)g2d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;          // g = src
        a.mov(g2q(), asmjit::x86::gpq(ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value)));  // t = ctrl (copy first)
        a.push(asmjit::x86::rcx);
        asmjit::Label zero = a.newLabel(), noMask = a.newLabel(), done = a.newLabel();
        a.mov(asmjit::x86::ecx, g2d()); a.movzx(asmjit::x86::ecx, asmjit::x86::cl);          // start
        a.cmp(asmjit::x86::ecx, asmjit::Imm(q ? 64 : 32)); a.jae(zero);
        a.shr(g, asmjit::x86::cl);
        a.mov(asmjit::x86::ecx, g2d()); a.shr(asmjit::x86::ecx, asmjit::Imm(8));
        a.movzx(asmjit::x86::ecx, asmjit::x86::cl);                                          // len
        a.cmp(asmjit::x86::ecx, asmjit::Imm(q ? 64 : 32)); a.jae(noMask);
        a.mov(t, asmjit::Imm(1)); a.shl(t, asmjit::x86::cl); a.dec(t); a.and_(g, t);
        a.bind(noMask);
        a.jmp(done);
        a.bind(zero);
        a.xor_(g1d(), g1d());
        a.bind(done);
        a.pop(asmjit::x86::rcx);                                  // pop does not touch flags
        a.test(g, g);                                             // ZF from result, CF = OF = 0
        a.mov(gpSized(ops[0]), g);
        m_keepFlagsAtEnd = true;
        return true;
    }

    bool EmulatePext(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs(); m_extraUsedMask |= (1u << 0) | (1u << 1) | (1u << 2);
        if (!loadGpSrc(a, ops[2], op2, q)) return false;          // g1 = mask
        a.mov(g2q(), asmjit::x86::gpq(ZydisToAsmJitMapper::gpArchIndex(ops[1].reg.value)));
        if (!q) a.mov(g2d(), g2d());                              // g2 = source
                a.push(asmjit::x86::rax); a.push(asmjit::x86::rdx); a.push(asmjit::x86::rcx);
        a.xor_(asmjit::x86::eax, asmjit::x86::eax);               // result = 0
        a.xor_(asmjit::x86::ecx, asmjit::x86::ecx);               // bit pos = 0
        asmjit::Label loop = a.newLabel(), skip = a.newLabel(), done = a.newLabel();

        // FAST PATH: если источник 0, результат всегда 0
        a.test(g2q(), g2q());
        a.jz(done);

        a.bind(loop);
        a.test(g1q(), g1q()); 
        a.jz(done);
        a.mov(asmjit::x86::rdx, g1q()); 
        a.neg(asmjit::x86::rdx); 
        a.and_(asmjit::x86::rdx, g1q());                          // Младший бит маски

        a.test(g2q(), asmjit::x86::rdx); 
        a.jz(skip);
        a.mov(asmjit::x86::edx, asmjit::Imm(1)); 
        a.shl(asmjit::x86::rdx, asmjit::x86::cl);
        a.or_(asmjit::x86::rax, asmjit::x86::rdx);

        a.bind(skip);
        a.inc(asmjit::x86::ecx);
        a.mov(asmjit::x86::rdx, g1q()); 
        a.dec(asmjit::x86::rdx); 
        a.and_(g1q(), asmjit::x86::rdx);                          // mask &= mask - 1
        a.jmp(loop);

        a.bind(done);
        a.mov(g1q(), asmjit::x86::rax);
        a.pop(asmjit::x86::rcx); a.pop(asmjit::x86::rdx); a.pop(asmjit::x86::rax);
		a.mov(gpSized(ops[0]), q ? g1q() : (asmjit::x86::Gp)g1d()); 
        return true;
    }

    static int vecRegIndex(ZydisRegister r, bool& is256) {
        if (r >= ZYDIS_REGISTER_XMM0 && r <= ZYDIS_REGISTER_XMM15) { is256 = false; return (int)(r - ZYDIS_REGISTER_XMM0); }
        if (r >= ZYDIS_REGISTER_YMM0 && r <= ZYDIS_REGISTER_YMM15) { is256 = true;  return (int)(r - ZYDIS_REGISTER_YMM0); }
        return -1;
    }

    bool EmulateGather(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops, int elemB, int idxB) {
        if (ops.size() < 3) return false;
        const int yd = ymmIndexFromOperand(ops[0]), ym = ymmIndexFromOperand(ops[2]);
        if (yd < 0 || ym < 0 || ops[1].type != ZYDIS_OPERAND_TYPE_MEMORY) return false;
        const auto& mem = ops[1].mem;
        bool idxY = false;
        const int yi = vecRegIndex(mem.index, idxY);
        if (yi < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int baseIdx = -1;
        if (mem.base != ZYDIS_REGISTER_NONE) { baseIdx = ZydisToAsmJitMapper::gpArchIndex(mem.base); if (baseIdx < 0) return false; }
        const int scale = mem.scale ? (int)mem.scale : 1;
        int shift = 0; while ((1 << shift) < scale) ++shift;
        if ((1 << shift) != scale || shift > 3) return false;
        const int destElems = (dstY ? 32 : 16) / elemB;
        const int idxElems = (idxY ? 32 : 16) / idxB;
        const int n = destElems < idxElems ? destElems : idxElems;
        const int idxSlot = 12, dstSlot = 14, mskSlot = 16;
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        // address base -> g1 (an [rsp+x] base is shifted by the bytes the session pushed)
        const int64_t disp = mem.disp.value;
        if (baseIdx >= 0) {
            const int adj = (baseIdx == 4 ? (int)m_stackShadowBytes + (m_sess ? 32 : 0) : 0);
            a.lea(g1q(), asmjit::x86::ptr(asmjit::x86::gpq(baseIdx), (int32_t)(disp + adj)));
        }
        else a.mov(g1q(), asmjit::Imm(disp));
        // spill index / destination / mask
        a.movups(wideMem(idxSlot), asmjit::x86::xmm(yi));
        if (idxY) { emitLoadYmmHigh(a, yi, t[0]); a.movups(wideMem(idxSlot + 1), t[0]); }
        a.movups(wideMem(dstSlot), asmjit::x86::xmm(yd));
        a.movups(wideMem(mskSlot), asmjit::x86::xmm(ym));
        if (dstY) {
            emitLoadYmmHigh(a, yd, t[0]); a.movups(wideMem(dstSlot + 1), t[0]);
            emitLoadYmmHigh(a, ym, t[0]); a.movups(wideMem(mskSlot + 1), t[0]);
        }
                for (int i = 0; i < n; ++i) {
            asmjit::Label skip = a.newLabel();
            // Проверяем старший бит соответствующего элемента маски (знаковый бит)
            a.test(asmjit::x86::dword_ptr(gbq(), scratchOff(mskSlot) + elemB * i + (elemB == 8 ? 4 : 0)), asmjit::Imm((int64_t)(int32_t)0x80000000));
            a.jz(skip);

            // Вычисляем адрес: Base + Index * Scale
            if (idxB == 4) a.movsxd(g2q(), wideMem(idxSlot, 4 * i)); 
            else           a.mov(g2q(), wideMem(idxSlot, 8 * i));
            a.lea(g2q(), asmjit::x86::ptr(g1q(), g2q(), shift));

            // Загружаем элемент
            if (elemB == 4) { a.mov(g2d(), asmjit::x86::dword_ptr(g2q())); a.mov(wideMem(dstSlot, 4 * i), g2d()); }
            else            { a.mov(g2q(), asmjit::x86::qword_ptr(g2q())); a.mov(wideMem(dstSlot, 8 * i), g2q()); }

            // По спецификации AVX2: бит маски сбрасывается сразу после успешного чтения элемента
            if (elemB == 4) a.mov(asmjit::x86::dword_ptr(gbq(), scratchOff(mskSlot) + 4 * i), asmjit::Imm(0));
            else           a.mov(asmjit::x86::qword_ptr(gbq(), scratchOff(mskSlot) + 8 * i), asmjit::Imm(0));

            a.bind(skip);
        }
        for (int i = n; i < destElems; ++i) {                      // elements that were not gathered are zeroed (dest and mask)
            if (elemB == 4) { a.mov(asmjit::x86::dword_ptr(gbq(), scratchOff(dstSlot) + 4 * i), asmjit::Imm(0)); a.mov(asmjit::x86::dword_ptr(gbq(), scratchOff(mskSlot) + 4 * i), asmjit::Imm(0)); }
            else { a.mov(asmjit::x86::qword_ptr(gbq(), scratchOff(dstSlot) + 8 * i), asmjit::Imm(0)); a.mov(asmjit::x86::qword_ptr(gbq(), scratchOff(mskSlot) + 8 * i), asmjit::Imm(0)); }
        }
        if (dstY) {
            a.movups(t[0], wideMem(dstSlot + 1)); emitStoreYmmHigh(a, yd, t[0]);
            a.movups(t[0], wideMem(mskSlot + 1)); emitStoreYmmHigh(a, ym, t[0]);
        }
        a.movups(asmjit::x86::xmm(yd), wideMem(dstSlot));
        a.movups(asmjit::x86::xmm(ym), wideMem(mskSlot));
        if (!dstY) { zeroUpper(a, yd, t[0]); zeroUpper(a, ym, t[0]); }
        restoreTemps(a, t, 1, 3);
        return true;
    }

    void emitHelperCall(asmjit::x86::Assembler& a, uint32_t fnOff, int slotBase, uint32_t n, uint32_t form, uint32_t neg) {
        using namespace asmjit::x86;
        a.push(rax); a.push(rcx); a.push(rdx); a.push(r8); a.push(r9); a.push(r10); a.push(r11);
        a.push(rbx);
        a.lea(rcx, ptr(gbq(), scratchOff(slotBase)));            // io pointer (computed before rbx/rsp are touched)
        a.mov(rbx, rsp);
        a.and_(rsp, asmjit::Imm(-16));
        a.sub(rsp, asmjit::Imm(32));                              // Win64 shadow space
        a.mov(edx, asmjit::Imm((int64_t)n));
        a.mov(r8d, asmjit::Imm((int64_t)form));
        a.mov(r9d, asmjit::Imm((int64_t)neg));
        a.mov(rax, asmjit::Imm((int64_t)(m_helperVA + fnOff)));
        a.call(rax);
        a.mov(rsp, rbx);
        a.pop(rbx);
        a.pop(r11); a.pop(r10); a.pop(r9); a.pop(r8); a.pop(rdx); a.pop(rcx); a.pop(rax);
    }

    bool EmulateFma(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
    asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int form, int neg, bool dbl, bool scalar) {
    if (m_helperVA == 0 || ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
    const int yd = ymmIndexFromOperand(ops[0]);
    if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
    if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
    if (!op2.isReg() && !op2.isMem()) return false;

    // ===== FAST PATH: vfmadd{132,213,231}ps, xmm or ymm =====
    // result = A * B + C computed as mulps + addps (two roundings, within ~1 ulp of a true FMA) instead of the
    // exact software blob (~7x slower). Roles per form: 231: A=op1 B=op2 C=dst | 213: A=op1 B=dst C=op2 | 132: A=dst B=op2 C=op1.
    if (g_fmaMode == 2 && !dbl && !scalar && form >= 0 && form <= 2 && neg <= 2) {
        const int y2p = op2.isReg() ? ymmIndexFromOperand(ops[2]) : -1;
        if (EmulateFmaPrecisePs(a, ops, op2, form, neg, yd, ymmIndexFromOperand(ops[1]), y2p)) return true;
    }
    if (g_fmaMode == 1 && neg == 0 && !dbl && !scalar && form >= 0 && form <= 2) {
        asmjit::x86::Xmm t[2];
        if (FindFreeXmms(ops, 2, t)) {
            saveTemps(a, t, 2, 3);
            const asmjit::x86::Xmm T0 = t[0], T1 = t[1];
            const bool ymmF = isYmmOp(ops[0]);
            const int y1 = ymmIndexFromOperand(ops[1]);
            const int y2 = op2.isReg() ? ymmIndexFromOperand(ops[2]) : -1;
            enum Role { kDst, kOp1, kOp2 };
            const Role A = (form == 0) ? kDst : kOp1;
            const Role B = (form == 1) ? kDst : kOp2;
            const Role C = (form == 2) ? kDst : (form == 1 ? kOp2 : kOp1);
            auto regOf = [&](Role r) { return r == kDst ? yd : (r == kOp1 ? y1 : y2); };
            auto loadHalf = [&](asmjit::x86::Xmm x, Role r, int half) {
                const int reg = regOf(r);
                if (reg >= 0) { if (half) emitLoadYmmHigh(a, reg, x); else a.movaps(x, asmjit::x86::xmm(reg)); }
                else { asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16); if (half) m.addOffset(16); a.movups(x, m); }
            };
            auto doHalf = [&](int half) {
                loadHalf(T0, A, half);
                if (!half && regOf(B) >= 0) a.emit(asmjit::x86::Inst::kIdMulps, T0, asmjit::x86::xmm(regOf(B)));
                else { loadHalf(T1, B, half); a.emit(asmjit::x86::Inst::kIdMulps, T0, T1); }
                if (!half && regOf(C) >= 0) a.emit(asmjit::x86::Inst::kIdAddps, T0, asmjit::x86::xmm(regOf(C)));
                else { loadHalf(T1, C, half); a.emit(asmjit::x86::Inst::kIdAddps, T0, T1); }
            };
            if (ymmF) { doHalf(1); emitStoreYmmHigh(a, yd, T0); }
            doHalf(0);
            a.movaps(asmjit::x86::xmm(yd), T0);
            if (!ymmF) zeroUpper(a, yd, T0);
            restoreTemps(a, t, 2, 3);
            return true;
        }
    }
    if (g_fastFmaDouble && dbl && !scalar && form >= 0 && form <= 2 && neg >= 0 && neg <= 2) {
        asmjit::x86::Xmm t[2];
        if (FindFreeXmms(ops, 2, t)) {
            saveTemps(a, t, 2, 3);
            const asmjit::x86::Xmm T0 = t[0], T1 = t[1];
            const bool ymmF = isYmmOp(ops[0]);
            const int y1 = ymmIndexFromOperand(ops[1]);
            const int y2 = op2.isReg() ? ymmIndexFromOperand(ops[2]) : -1;
            enum Role { kDst, kOp1, kOp2 };
            const Role A = (form == 0) ? kDst : kOp1;
            const Role B = (form == 1) ? kDst : kOp2;
            const Role C = (form == 2) ? kDst : (form == 1 ? kOp2 : kOp1);
            auto regOf = [&](Role r) { return r == kDst ? yd : (r == kOp1 ? y1 : y2); };
            auto loadHalf = [&](asmjit::x86::Xmm x, Role r, int half) {
                const int reg = regOf(r);
                if (reg >= 0) {
                    if (half) emitLoadYmmHigh(a, reg, x);
                    else a.movaps(x, asmjit::x86::xmm(reg));
                } else {
                    asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>();
                    m.setSize(16);
                    if (half) m.addOffset(16);
                    a.movups(x, m);
                }
            };
            auto doHalf = [&](int half) {
                loadHalf(T0, A, half);
                loadHalf(T1, B, half);
                a.mulpd(T0, T1);
                loadHalf(T1, C, half);
                if (neg == 0) a.addpd(T0, T1);
                else if (neg == 1) {
                    a.subpd(T1, T0);
                    a.movaps(T0, T1);
                } else {
                    a.subpd(T0, T1);
                }
            };
            if (ymmF) {
                doHalf(1);
                emitStoreYmmHigh(a, yd, T0);
            }
            doHalf(0);
            a.movaps(asmjit::x86::xmm(yd), T0);
            if (!ymmF) zeroUpper(a, yd, T0);
            restoreTemps(a, t, 2, 3);
            return true;
        }
    }
    // ===== END FAST PATH =====

    // Original blob fallback (everything else: neg != 0, form != 2, scalar, double, XMM-only, or no free regs)
    const bool ymm = !scalar && isYmmOp(ops[0]);
    const int elemB = dbl ? 8 : 4;
    const int n = scalar ? 1 : ((ymm ? 32 : 16) / elemB);
    asmjit::x86::Xmm t[2];
    if (!FindFreeXmms(ops, 2, t)) return false;
    needGprs();
    saveTemps(a, t, 2, 3);
    const int aSlot = 12, bSlot = 14, cSlot = 16;
    spillOperand(a, ops[0], op0, aSlot, t[0], ymm);
    spillOperand(a, ops[1], op1, bSlot, t[0], ymm);
    if (scalar && op2.isMem()) {
        asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(elemB);
        if (dbl) a.movq(t[0], m); else a.movd(t[0], m);
        a.movups(wideMem(cSlot), t[0]);
    }
    else spillOperand(a, ops[2], op2, cSlot, t[0], ymm);
    emitHelperCall(a, dbl ? kFma64Off : kFma32Off, aSlot, (uint32_t)n, (uint32_t)form, (uint32_t)neg);
    // Scalar FMA3: DEST[127:32] (or [127:64]) keeps the ORIGINAL DESTINATION bits, not operand 1.
    // aSlot was spilled from the destination and the helper only rewrites element 0, so nothing to merge.
    if (ymm) { a.movups(t[0], wideMem(aSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
    a.movups(t[0], wideMem(aSlot));
    a.movaps(asmjit::x86::xmm(yd), t[0]);
    if (!ymm) zeroUpper(a, yd, t[0]);
    restoreTemps(a, t, 2, 3);
    return true;
}


     // ---- FMA "precise" (FmaMode=2): packed single precision through double. The product of two floats is exact
    // in double, so the only difference from a real FMA is a (very rare) double rounding. ~10x faster than the blob.
    bool EmulateFmaPrecisePs(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op2, int form, int neg, int yd, int y1, int y2) {
        using asmjit::x86::Xmm;
        Xmm t[5];
        if (!FindFreeXmms(ops, 5, t)) return false;
        saveTemps(a, t, 5, 3);
        const Xmm X0 = t[0], X1 = t[1], X2 = t[2], P = t[3], Q = t[4];
        const bool ymmF = isYmmOp(ops[0]);
        enum Role { kDst, kOp1, kOp2 };
        const Role A = (form == 0) ? kDst : kOp1;
        const Role B = (form == 1) ? kDst : kOp2;
        const Role C = (form == 2) ? kDst : (form == 1 ? kOp2 : kOp1);
        auto regOf = [&](Role r) { return r == kDst ? yd : (r == kOp1 ? y1 : y2); };
        auto loadHalf = [&](Xmm x, Role r, int half) {
            const int reg = regOf(r);
            if (reg >= 0) { if (half) emitLoadYmmHigh(a, reg, x); else a.movaps(x, asmjit::x86::xmm(reg)); }
            else { asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16); if (half) m.addOffset(16); a.movups(x, m); }
        };
        auto combine = [&](Xmm prod, Xmm c) {          // neg: 0 = a*b+c   1 = c-a*b   2 = a*b-c
            if (neg == 0) a.addpd(prod, c);
            else if (neg == 1) { a.subpd(c, prod); a.movaps(prod, c); }
            else a.subpd(prod, c);
        };
        auto doHalf = [&](int half) {
            loadHalf(X0, A, half); loadHalf(X1, B, half); loadHalf(X2, C, half);
            a.cvtps2pd(P, X0); a.cvtps2pd(Q, X1); a.mulpd(P, Q);      // low pair
            a.cvtps2pd(Q, X2); combine(P, Q); a.cvtpd2ps(P, P);
            a.movhlps(X0, X0); a.movhlps(X1, X1); a.movhlps(X2, X2);  // high pair
            a.cvtps2pd(X0, X0); a.cvtps2pd(X1, X1); a.mulpd(X0, X1);
            a.cvtps2pd(X2, X2); combine(X0, X2); a.cvtpd2ps(X0, X0);
            a.movlhps(P, X0);
        };
        if (ymmF) { doHalf(1); emitStoreYmmHigh(a, yd, P); }
        doHalf(0);
        a.movaps(asmjit::x86::xmm(yd), P);
        if (!ymmF) zeroUpper(a, yd, P);
        restoreTemps(a, t, 5, 3);
        return true;
    }

    // ---- vfmaddsub / vfmsubadd: exact per-lane FMA through the shared software helper.
    // The sign alternates by element: VFMADDSUB subtracts even/adds odd;
    // VFMSUBADD adds even/subtracts odd. Each element uses one fused rounding.
    bool EmulateFmaAddSub(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int form, bool fmsubadd, bool dbl) {
        using asmjit::x86::Xmm;
        if (m_helperVA == 0 || ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        if (!op2.isReg() && !op2.isMem()) return false;

        const bool ymmF = isYmmOp(ops[0]);
        const int elemBytes = dbl ? 8 : 4;
        const int laneCount = (ymmF ? 32 : 16) / elemBytes;
        const int halves = ymmF ? 2 : 1;
        Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;

        needGprs();
        saveTemps(a, t, 1, 3);

        // Keep the three original architectural operands and the result in a
        // private 128-byte stack frame. The helper's input/output ABI uses the
        // existing per-thread slots 12/14/16; slot 12 is overwritten by result.
        constexpr int aSlot = 12;
        constexpr int bSlot = 14;
        constexpr int cSlot = 16;
        spillOperand(a, ops[0], op0, aSlot, t[0], ymmF);
        spillOperand(a, ops[1], op1, bSlot, t[0], ymmF);
        spillOperand(a, ops[2], op2, cSlot, t[0], ymmF);

        a.sub(asmjit::x86::rsp, asmjit::Imm(128));
        for (int h = 0; h < halves; ++h) {
            a.movups(t[0], wideMem(aSlot + h));
            a.movups(asmjit::x86::ptr(asmjit::x86::rsp, h * 16), t[0]);
            a.movups(t[0], wideMem(bSlot + h));
            a.movups(asmjit::x86::ptr(asmjit::x86::rsp, 32 + h * 16), t[0]);
            a.movups(t[0], wideMem(cSlot + h));
            a.movups(asmjit::x86::ptr(asmjit::x86::rsp, 64 + h * 16), t[0]);
        }

        for (int lane = 0; lane < laneCount; ++lane) {
            const int byteOffset = lane * elemBytes;
            if (dbl) {
                a.mov(g1q(), asmjit::x86::qword_ptr(asmjit::x86::rsp, byteOffset));
                a.mov(wideMem(aSlot), g1q());
                a.mov(g1q(), asmjit::x86::qword_ptr(asmjit::x86::rsp, 32 + byteOffset));
                a.mov(wideMem(bSlot), g1q());
                a.mov(g1q(), asmjit::x86::qword_ptr(asmjit::x86::rsp, 64 + byteOffset));
                a.mov(wideMem(cSlot), g1q());
            } else {
                a.mov(g1d(), asmjit::x86::dword_ptr(asmjit::x86::rsp, byteOffset));
                a.mov(wideMem(aSlot), g1d());
                a.mov(g1d(), asmjit::x86::dword_ptr(asmjit::x86::rsp, 32 + byteOffset));
                a.mov(wideMem(bSlot), g1d());
                a.mov(g1d(), asmjit::x86::dword_ptr(asmjit::x86::rsp, 64 + byteOffset));
                a.mov(wideMem(cSlot), g1d());
            }

            const bool subtract = fmsubadd ? ((lane & 1) != 0) : ((lane & 1) == 0);
            emitHelperCall(a, dbl ? kFma64Off : kFma32Off, aSlot, 1,
                static_cast<uint32_t>(form), subtract ? 2u : 0u);

            if (dbl) {
                a.mov(g1q(), wideMem(aSlot));
                a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, 96 + byteOffset), g1q());
            } else {
                a.mov(g1d(), wideMem(aSlot));
                a.mov(asmjit::x86::dword_ptr(asmjit::x86::rsp, 96 + byteOffset), g1d());
            }
        }

        if (ymmF) {
            a.movups(t[0], asmjit::x86::ptr(asmjit::x86::rsp, 112));
            emitStoreYmmHigh(a, yd, t[0]);
        }
        a.movups(t[0], asmjit::x86::ptr(asmjit::x86::rsp, 96));
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        a.add(asmjit::x86::rsp, asmjit::Imm(128));
        if (!ymmF) zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    // ---- vpcmpistri / vpcmpestri / vpcmpistrm / vpcmpestrm (128-bit only) ----
    // ECX / XMM0 / EFLAGS are written by the real SSE4.2 instruction itself.
    bool EmulatePcmpStr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::InstId sseId, bool toXmm0) {
        if (ops.size() < 3 || !op0.isReg() || !op2.isImm()) return false;
        const int y0 = ymmIndexFromOperand(ops[0]);
        if (y0 < 0 || isYmmOp(ops[0])) return false;
        const asmjit::Imm imm((int64_t)(op2.as<asmjit::Imm>().value() & 0xFF));
        m_extraUsedMask |= (1u << 0) | (1u << 1) | (1u << 2);   // rax/rcx/rdx are implicit operands: never use them as session temps
        if (op1.isReg()) {
            const int y1 = ymmIndexFromOperand(ops[1]);
            if (y1 < 0) return false;
            a.emit(sseId, asmjit::x86::xmm(y0), asmjit::x86::xmm(y1), imm);
        } else if (op1.isMem()) {
            asmjit::x86::Xmm tmp; bool found = false;
            for (int id = 15; id >= 1 && !found; --id) {          // never xmm0 (it may receive the result)
                bool used = false;
                for (const auto& o : ops) if (operandUsesXmm(o, (uint16_t)(ZYDIS_REGISTER_XMM0 + id))) used = true;
                if (!used) { tmp = asmjit::x86::xmm(id); found = true; }
            }
            if (!found) return false;
            saveTemps(a, &tmp, 1, 3);
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(tmp, m);                                     // VEX allows unaligned memory, legacy SSE does not
            a.emit(sseId, asmjit::x86::xmm(y0), tmp, imm);
            restoreTemps(a, &tmp, 1, 3);                          // block helpers preserve the flags
        } else return false;
        if (toXmm0) {                                             // VEX.128 clears the upper half of ymm0
            emitBlockEnter(a);
            asmjit::x86::Mem lo = blockMem(shadowOff(0));     lo.setSize(8);
            asmjit::x86::Mem hi = blockMem(shadowOff(0) + 8); hi.setSize(8);
            a.mov(lo, asmjit::Imm(0)); a.mov(hi, asmjit::Imm(0));
            emitInsertYmmHighFromShadow(a, 0);
            emitBlockLeave(a);
        }
        m_keepFlagsAtEnd = true;
        return true;
    }


    bool WritesXmmDest(const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops, int& yd) const {
        if (inst.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || ops.empty()) return false;
        const auto& o = ops[0];
        if (o.type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        if (o.reg.value < ZYDIS_REGISTER_XMM0 || o.reg.value > ZYDIS_REGISTER_XMM15) return false;
        if (!(o.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE)) return false;
        yd = (int)(o.reg.value - ZYDIS_REGISTER_XMM0);
        return true;
    }

    bool EmitInstrSess(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
    const std::vector<ZydisDecodedOperand>& ops, uint64_t origRIP) {
        InterlockedIncrement(&g_emuCount);
        InterlockedIncrement(&g_mnemStats[inst.mnemonic].count);
        bool ok = false;

        {
            asmjit::CodeHolder dc;
            asmjit::Environment env = asmjit::Environment::host();
            if (dc.init(env, a.code()->baseAddress()) == asmjit::kErrorOk) {
                asmjit::x86::Assembler da(&dc);
                m_sess = false;
                m_blkUses = 0;
                m_forceSession = false;
                m_keepFlagsAtEnd = false;
                m_extraUsedMask = 0;
                m_dryRun = true;
                try {
                    ok = EmitInstrCore(da, inst, ops, origRIP);
                }
                catch (...) {
                    m_dryRun = false;
                    throw;
                }
                m_dryRun = false;
            }
            else {
                m_sess = false;
                m_blkUses = 0;
                m_keepFlagsAtEnd = false;
                const bool r = EmitInstrCore(a, inst, ops, origRIP);
                m_forceSession = false;
                m_extraUsedMask = 0;
                m_keepFlagsAtEnd = false;
                return r;
            }
        }

        if (!ok) {
            m_forceSession = false;
            m_extraUsedMask = 0;
            m_keepFlagsAtEnd = false;
            return false;
        }

        m_keepFlagsAtEnd = false;
        const bool force = m_forceSession;
        const bool needSession = force || m_blkUses > 1;
        m_forceSession = false;
        const uint32_t extraUsed = m_extraUsedMask;
        m_extraUsedMask = 0;

        int blk = -1;
        int tmp = -1;
        int tmp2 = -1;

        if (needSession) {
            const uint32_t reservedGprMask = UsedGprMask(ops) | extraUsed;
            static const int cand[] = { 10, 11, 9, 8, 15, 14, 13, 12, 7, 6, 3, 1 };

            for (int c : cand) {
                if (reservedGprMask & (1u << c)) continue;
                if (blk < 0) blk = c;
                else if (tmp < 0) tmp = c;
                else {
                    tmp2 = c;
                    break;
                }
            }
        }

        if (blk < 0 || tmp < 0 || tmp2 < 0) {
            if (force) {
                m_forceSession = false;
                m_keepFlagsAtEnd = false;
                return false;
            }

            m_sess = false;
            m_blkUses = 0;
            m_keepFlagsAtEnd = false;
            const bool r = EmitInstrCore(a, inst, ops, origRIP);
            m_forceSession = false;
            m_extraUsedMask = 0;
            m_keepFlagsAtEnd = false;
            return r;
        }

        InterlockedIncrement(&g_emuSessCount);
        m_blkId = blk;
        m_tmpId = tmp;
        m_tmp2Id = tmp2;
        m_blkUses = 0;
        emitBlockBeginRegs(a, blk, tmp, tmp2);
        m_sess = true;

        const bool hasMemoryOperand = std::any_of(ops.begin(), ops.end(),
            [](const ZydisDecodedOperand& op) noexcept {
                return op.type == ZYDIS_OPERAND_TYPE_MEMORY;
            });
        const bool isBmiMemorySource = hasMemoryOperand && (
            inst.mnemonic == ZYDIS_MNEMONIC_ANDN ||
            inst.mnemonic == ZYDIS_MNEMONIC_BLSI ||
            inst.mnemonic == ZYDIS_MNEMONIC_BLSR ||
            inst.mnemonic == ZYDIS_MNEMONIC_BLSMSK ||
            inst.mnemonic == ZYDIS_MNEMONIC_BEXTR ||
            inst.mnemonic == ZYDIS_MNEMONIC_TZCNT ||
            inst.mnemonic == ZYDIS_MNEMONIC_LZCNT ||
            inst.mnemonic == ZYDIS_MNEMONIC_BZHI ||
            inst.mnemonic == ZYDIS_MNEMONIC_MULX ||
            inst.mnemonic == ZYDIS_MNEMONIC_PDEP ||
            inst.mnemonic == ZYDIS_MNEMONIC_PEXT ||
            inst.mnemonic == ZYDIS_MNEMONIC_SHLX ||
            inst.mnemonic == ZYDIS_MNEMONIC_SHRX ||
            inst.mnemonic == ZYDIS_MNEMONIC_SARX ||
            inst.mnemonic == ZYDIS_MNEMONIC_RORX);
        if (isBmiMemorySource) {
            m_lastBmiFaultStackBytes = 32;
            m_lastBmiFaultSavedGpr[0] = static_cast<uint8_t>(blk);
            m_lastBmiFaultSavedGpr[1] = static_cast<uint8_t>(tmp);
            m_lastBmiFaultSavedGpr[2] = static_cast<uint8_t>(tmp2);
        }

        m_keepFlagsAtEnd = false;
        const bool ok2 = EmitInstrCore(a, inst, ops, origRIP);
        if (ok2 && m_pendingZeroYd >= 0) {
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::gpq(blk), shadowOff(m_pendingZeroYd) + 0), asmjit::Imm(0));
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::gpq(blk), shadowOff(m_pendingZeroYd) + 8), asmjit::Imm(0));
            emitInsertYmmHighFromShadow(a, m_pendingZeroYd);
            m_zeroDone = true;
        }

        m_sess = false;
        emitBlockEndRegs(a, blk, tmp, tmp2,
            inst.mnemonic == ZYDIS_MNEMONIC_VPTEST || m_keepFlagsAtEnd);
        m_keepFlagsAtEnd = false;
        m_forceSession = false;
        m_extraUsedMask = 0;
        return ok2;
    }
    bool EmulateExtra(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3) {
        switch (inst.mnemonic) {
        
		
		//AVX1,AVX2
		// unary lane-wise
        case ZYDIS_MNEMONIC_VSQRTPS:   return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdSqrtps, 0);
        case ZYDIS_MNEMONIC_VSQRTPD:   return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdSqrtpd, 0);
        case ZYDIS_MNEMONIC_VRSQRTPS:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdRsqrtps, 0);
        case ZYDIS_MNEMONIC_VMOVDDUP:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdMovddup, 0);
        case ZYDIS_MNEMONIC_VMOVSHDUP: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdMovshdup, 0);
        case ZYDIS_MNEMONIC_VMOVSLDUP: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdMovsldup, 0);
        case ZYDIS_MNEMONIC_VCVTDQ2PS: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdCvtdq2ps, 0);
        case ZYDIS_MNEMONIC_VCVTTPS2DQ: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdCvttps2dq, 0);
        case ZYDIS_MNEMONIC_VROUNDPD:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdRoundpd, 1);
        case ZYDIS_MNEMONIC_VPSHUFD:   return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshufd, 1);
        case ZYDIS_MNEMONIC_VPSHUFHW:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshufhw, 1);
        case ZYDIS_MNEMONIC_VPSHUFLW:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshuflw, 1);
        case ZYDIS_MNEMONIC_VPABSB:    return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPabsb, 0);
        case ZYDIS_MNEMONIC_VPABSW:    return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPabsw, 0);
        case ZYDIS_MNEMONIC_VPABSD:    return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPabsd, 0);
        // vpermilps/pd with an immediate are in-lane shuffles
        case ZYDIS_MNEMONIC_VPERMILPS: if (op2.isImm()) return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshufd, 1); return EmulatePermVar(a, ops, op0, op1, op2, 1);
        case ZYDIS_MNEMONIC_VPERMILPD: if (op2.isImm()) return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdShufpd, 2); return EmulatePermVar(a, ops, op0, op1, op2, 2);
        // widening / narrowing conversions
        case ZYDIS_MNEMONIC_VCVTPS2PD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtps2pd, 4, 8);
        case ZYDIS_MNEMONIC_VCVTDQ2PD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtdq2pd, 4, 8);
        case ZYDIS_MNEMONIC_VPMOVZXBW: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxbw, 1, 2);
        case ZYDIS_MNEMONIC_VPMOVZXBD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxbd, 1, 4);
        case ZYDIS_MNEMONIC_VPMOVZXWD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxwd, 2, 4);
        case ZYDIS_MNEMONIC_VPMOVZXWQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxwq, 2, 8);
        case ZYDIS_MNEMONIC_VPMOVZXDQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxdq, 4, 8);
        case ZYDIS_MNEMONIC_VPMOVSXBW: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxbw, 1, 2);
        case ZYDIS_MNEMONIC_VPMOVSXBD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxbd, 1, 4);
        case ZYDIS_MNEMONIC_VPMOVSXWD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxwd, 2, 4);
        case ZYDIS_MNEMONIC_VPMOVSXWQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxwq, 2, 8);
        case ZYDIS_MNEMONIC_VPMOVSXDQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxdq, 4, 8);
        case ZYDIS_MNEMONIC_VCVTPD2PS: return EmulateNarrow(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtpd2ps);
        case ZYDIS_MNEMONIC_VCVTPD2DQ: return EmulateNarrow(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtpd2dq);
        case ZYDIS_MNEMONIC_VCVTTPD2DQ: return EmulateNarrow(a, ops, op0, op1, asmjit::x86::Inst::kIdCvttpd2dq);
        // scalar compares -> EFLAGS
        case ZYDIS_MNEMONIC_VUCOMISS:  return EmulateCompareScalar(a, ops, op0, op1, false, false);
        case ZYDIS_MNEMONIC_VUCOMISD:  return EmulateCompareScalar(a, ops, op0, op1, true, false);
        case ZYDIS_MNEMONIC_VCOMISS:   return EmulateCompareScalar(a, ops, op0, op1, false, true);
        case ZYDIS_MNEMONIC_VCOMISD:   return EmulateCompareScalar(a, ops, op0, op1, true, true);
        // lane extract / moves
        case ZYDIS_MNEMONIC_VEXTRACTF128:
        case ZYDIS_MNEMONIC_VEXTRACTI128: return EmulateVEXTRACT128(a, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMOVD:
        case ZYDIS_MNEMONIC_VMOVQ:     return EmulateVMOVDQ(a, inst, ops, op0, op1);
        case ZYDIS_MNEMONIC_VMOVLPS: case ZYDIS_MNEMONIC_VMOVHPS: case ZYDIS_MNEMONIC_VMOVLPD: case ZYDIS_MNEMONIC_VMOVHPD:
        case ZYDIS_MNEMONIC_VMOVLHPS: case ZYDIS_MNEMONIC_VMOVHLPS:
            return EmulateVMOVLH(a, inst, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMOVMSKPS: return EmulateMovmsk(a, ops, asmjit::x86::Inst::kIdMovmskps, 4);
        case ZYDIS_MNEMONIC_VMOVMSKPD: return EmulateMovmsk(a, ops, asmjit::x86::Inst::kIdMovmskpd, 2);
        case ZYDIS_MNEMONIC_VPMOVMSKB: return EmulateMovmsk(a, ops, asmjit::x86::Inst::kIdPmovmskb, 16);
        case ZYDIS_MNEMONIC_VBROADCASTSS:  return EmulateBroadcast(a, ops, op0, op1, 4);
        case ZYDIS_MNEMONIC_VBROADCASTSD:  return EmulateBroadcast(a, ops, op0, op1, 8);
        case ZYDIS_MNEMONIC_VBROADCASTF128:
        case ZYDIS_MNEMONIC_VBROADCASTI128: return EmulateBroadcast(a, ops, op0, op1, 16);
        case ZYDIS_MNEMONIC_VPBROADCASTB:  return EmulateBroadcast(a, ops, op0, op1, 1);
        case ZYDIS_MNEMONIC_VPBROADCASTW:  return EmulateBroadcast(a, ops, op0, op1, 2);
        case ZYDIS_MNEMONIC_VPBROADCASTD:  return EmulateBroadcast(a, ops, op0, op1, 4);
        case ZYDIS_MNEMONIC_VPBROADCASTQ:  return EmulateBroadcast(a, ops, op0, op1, 8);
        case ZYDIS_MNEMONIC_VPERM2F128:
        case ZYDIS_MNEMONIC_VPERM2I128:    return EmulateVPERM2128(a, ops, op0, op1, op2, op3);
        case ZYDIS_MNEMONIC_VPERMQ:
        case ZYDIS_MNEMONIC_VPERMPD:       return EmulateVPERMQ(a, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPERMD:
        case ZYDIS_MNEMONIC_VPERMPS:       return EmulatePermVar(a, ops, op0, op1, op2, 0);
        case ZYDIS_MNEMONIC_VBLENDVPS:     return EmulateBlendV(a, ops, op0, op1, op2, op3, 0);
        case ZYDIS_MNEMONIC_VBLENDVPD:     return EmulateBlendV(a, ops, op0, op1, op2, op3, 1);
        case ZYDIS_MNEMONIC_VPBLENDVB:     return EmulateBlendV(a, ops, op0, op1, op2, op3, 2);
        case ZYDIS_MNEMONIC_VPEXTRB:       return EmulatePextr(a, ops, op0, op1, op2, 1, false);
        case ZYDIS_MNEMONIC_VPEXTRW:       return EmulatePextr(a, ops, op0, op1, op2, 2, false);
        case ZYDIS_MNEMONIC_VPEXTRD:       return EmulatePextr(a, ops, op0, op1, op2, 4, false);
        case ZYDIS_MNEMONIC_VPEXTRQ:       return EmulatePextr(a, ops, op0, op1, op2, 8, false);
        case ZYDIS_MNEMONIC_VEXTRACTPS:    return EmulatePextr(a, ops, op0, op1, op2, 4, true);
        case ZYDIS_MNEMONIC_VPINSRB:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 1, false);
        case ZYDIS_MNEMONIC_VPINSRW:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 2, false);
        case ZYDIS_MNEMONIC_VPINSRD:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 4, false);
        case ZYDIS_MNEMONIC_VPINSRQ:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 8, false);
        case ZYDIS_MNEMONIC_VINSERTPS:     return EmulatePinsr(a, ops, op0, op1, op2, op3, 4, true);
        case ZYDIS_MNEMONIC_VMASKMOVPS:
        case ZYDIS_MNEMONIC_VPMASKMOVD:    return EmulateMaskMov(a, ops, op0, op1, op2, 4);
        case ZYDIS_MNEMONIC_VMASKMOVPD:
        case ZYDIS_MNEMONIC_VPMASKMOVQ:    return EmulateMaskMov(a, ops, op0, op1, op2, 8);
        case ZYDIS_MNEMONIC_VTESTPS:       return EmulateVTESTP(a, ops, op0, op1, false);
        case ZYDIS_MNEMONIC_VTESTPD:       return EmulateVTESTP(a, ops, op0, op1, true);
        case ZYDIS_MNEMONIC_VGATHERDPS: return EmulateGather(a, ops, 4, 4);
        case ZYDIS_MNEMONIC_VGATHERQPS: return EmulateGather(a, ops, 4, 8);
        case ZYDIS_MNEMONIC_VGATHERDPD: return EmulateGather(a, ops, 8, 4);
        case ZYDIS_MNEMONIC_VGATHERQPD: return EmulateGather(a, ops, 8, 8);
        case ZYDIS_MNEMONIC_VPGATHERDD: return EmulateGather(a, ops, 4, 4);
        case ZYDIS_MNEMONIC_VPGATHERQD: return EmulateGather(a, ops, 4, 8);
        case ZYDIS_MNEMONIC_VPGATHERDQ: return EmulateGather(a, ops, 8, 4);
        case ZYDIS_MNEMONIC_VPGATHERQQ: return EmulateGather(a, ops, 8, 8);
        
		
		//FMA
		case ZYDIS_MNEMONIC_VFMADD132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADD132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 0, true, false);
        case ZYDIS_MNEMONIC_VFMADD132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADD132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 0, true, true);
        case ZYDIS_MNEMONIC_VFMADD213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADD213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 0, true, false);
        case ZYDIS_MNEMONIC_VFMADD213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADD213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 0, true, true);
        case ZYDIS_MNEMONIC_VFMADD231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADD231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 0, true, false);
        case ZYDIS_MNEMONIC_VFMADD231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADD231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 0, true, true);
        case ZYDIS_MNEMONIC_VFNMADD132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 1, false, false);
        case ZYDIS_MNEMONIC_VFNMADD132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 1, true, false);
        case ZYDIS_MNEMONIC_VFNMADD132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 1, false, true);
        case ZYDIS_MNEMONIC_VFNMADD132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 1, true, true);
        case ZYDIS_MNEMONIC_VFNMADD213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 1, false, false);
        case ZYDIS_MNEMONIC_VFNMADD213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 1, true, false);
        case ZYDIS_MNEMONIC_VFNMADD213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 1, false, true);
        case ZYDIS_MNEMONIC_VFNMADD213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 1, true, true);
        case ZYDIS_MNEMONIC_VFNMADD231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 1, false, false);
        case ZYDIS_MNEMONIC_VFNMADD231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 1, true, false);
        case ZYDIS_MNEMONIC_VFNMADD231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 1, false, true);
        case ZYDIS_MNEMONIC_VFNMADD231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 1, true, true);
        case ZYDIS_MNEMONIC_VFMSUB132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 2, false, false);
        case ZYDIS_MNEMONIC_VFMSUB132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUB132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUB132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 2, true, true);
        case ZYDIS_MNEMONIC_VFMSUB213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 2, false, false);
        case ZYDIS_MNEMONIC_VFMSUB213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUB213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUB213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 2, true, true);
        case ZYDIS_MNEMONIC_VFMSUB231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 2, false, false);
        case ZYDIS_MNEMONIC_VFMSUB231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUB231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUB231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 2, true, true);
        case ZYDIS_MNEMONIC_VFNMSUB132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 3, false, false);
        case ZYDIS_MNEMONIC_VFNMSUB132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 3, true, false);
        case ZYDIS_MNEMONIC_VFNMSUB132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 3, false, true);
        case ZYDIS_MNEMONIC_VFNMSUB132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 3, true, true);
        case ZYDIS_MNEMONIC_VFNMSUB213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 3, false, false);
        case ZYDIS_MNEMONIC_VFNMSUB213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 3, true, false);
        case ZYDIS_MNEMONIC_VFNMSUB213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 3, false, true);
        case ZYDIS_MNEMONIC_VFNMSUB213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 3, true, true);
        case ZYDIS_MNEMONIC_VFNMSUB231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 3, false, false);
        case ZYDIS_MNEMONIC_VFNMSUB231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 3, true, false);
        case ZYDIS_MNEMONIC_VFNMSUB231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 3, false, true);
        case ZYDIS_MNEMONIC_VFNMSUB231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 3, true, true);
		
		//BMI1,2
        case ZYDIS_MNEMONIC_SHLX:  return EmulateBmiShift(a, ops, op1, op2, 0);
        case ZYDIS_MNEMONIC_SHRX:  return EmulateBmiShift(a, ops, op1, op2, 1);
        case ZYDIS_MNEMONIC_SARX:  return EmulateBmiShift(a, ops, op1, op2, 2);
        case ZYDIS_MNEMONIC_RORX:  return EmulateBmiShift(a, ops, op1, op2, 3);
        case ZYDIS_MNEMONIC_BZHI:  return EmulateBzhi(a, ops, op1);
        case ZYDIS_MNEMONIC_MULX:  return EmulateMulx(a, ops, op2);
        case ZYDIS_MNEMONIC_PDEP:  return EmulatePdep(a, ops, op1, op2);
        case ZYDIS_MNEMONIC_PEXT:  return EmulatePext(a, ops, op2);
        case ZYDIS_MNEMONIC_ANDN:  return EmulateAndn(a, ops, op2);
        case ZYDIS_MNEMONIC_BLSI:  return EmulateBls(a, ops, op1, 0);
        case ZYDIS_MNEMONIC_BLSR:  return EmulateBls(a, ops, op1, 1);
        case ZYDIS_MNEMONIC_BLSMSK:return EmulateBls(a, ops, op1, 2);
        case ZYDIS_MNEMONIC_BEXTR: return EmulateBextr(a, ops, op1);
		
		        // float -> int
        case ZYDIS_MNEMONIC_VCVTTSD2SI: return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvttsd2si, true);
        case ZYDIS_MNEMONIC_VCVTTSS2SI: return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvttss2si, false);
        case ZYDIS_MNEMONIC_VCVTSD2SI:  return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvtsd2si,  true);
        case ZYDIS_MNEMONIC_VCVTSS2SI:  return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvtss2si,  false);
        // scalar round (low from src2, upper from src1: matches EmulateAVX_FP_Imm)
        case ZYDIS_MNEMONIC_VROUNDSS: return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdRoundss, ops, op0, op1, op2, op3, 4);
        case ZYDIS_MNEMONIC_VROUNDSD: return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdRoundsd, ops, op0, op1, op2, op3, 8);
        // extra widening / misc
        case ZYDIS_MNEMONIC_VPMOVZXBQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxbq, 1, 8);
        case ZYDIS_MNEMONIC_VPMOVSXBQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxbq, 1, 8);
        case ZYDIS_MNEMONIC_VPHMINPOSUW: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPhminposuw, 0);
        case ZYDIS_MNEMONIC_VHSUBPD:   return EmulateAVX_FP(a, asmjit::x86::Inst::kIdHsubpd, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VADDSUBPD: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdAddsubpd, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VLDMXCSR:
            if (!op0.isMem()) return false;
            { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(4); a.ldmxcsr(m); } return true;
        case ZYDIS_MNEMONIC_VSTMXCSR:
            if (!op0.isMem()) return false;
            { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(4); a.stmxcsr(m); } return true;
		
		
        // FMA addsub family. These variants are lowered through the integer/software
        // FMA helper, so they do not require host FMA, SSE4.1, or SSE4.2 support.
        case ZYDIS_MNEMONIC_VFMADDSUB132PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADDSUB213PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, false, false);
        case ZYDIS_MNEMONIC_VFMADDSUB231PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, false, false);
        case ZYDIS_MNEMONIC_VFMADDSUB132PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADDSUB213PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, false, true);
        case ZYDIS_MNEMONIC_VFMADDSUB231PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUBADD132PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, true, false);
        case ZYDIS_MNEMONIC_VFMSUBADD213PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, true, false);
        case ZYDIS_MNEMONIC_VFMSUBADD231PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUBADD132PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, true, true);
        case ZYDIS_MNEMONIC_VFMSUBADD213PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, true, true);
        case ZYDIS_MNEMONIC_VFMSUBADD231PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, true, true);
        // string compares (SSE4.2)
        case ZYDIS_MNEMONIC_VPCMPISTRI: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpistri, false);
        case ZYDIS_MNEMONIC_VPCMPESTRI: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpestri, false);
        case ZYDIS_MNEMONIC_VPCMPISTRM: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpistrm, true);
        case ZYDIS_MNEMONIC_VPCMPESTRM: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpestrm, true);
        // AES unary
        case ZYDIS_MNEMONIC_VAESIMC:          return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdAesimc, 0);
        case ZYDIS_MNEMONIC_VAESKEYGENASSIST: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdAeskeygenassist, 1);
		
		default: break;
        }
        return false;
    }

    bool IsTargetInstruction(const ZydisDecodedInstruction& inst) {
        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_XGETBV:
        case ZYDIS_MNEMONIC_TZCNT:
        case ZYDIS_MNEMONIC_LZCNT:
        case ZYDIS_MNEMONIC_PEXT:
        case ZYDIS_MNEMONIC_PDEP:
        case ZYDIS_MNEMONIC_ANDN:
        case ZYDIS_MNEMONIC_BLSI:
        case ZYDIS_MNEMONIC_BLSR:
        case ZYDIS_MNEMONIC_BLSMSK:
        case ZYDIS_MNEMONIC_BEXTR:
        case ZYDIS_MNEMONIC_BZHI:
        case ZYDIS_MNEMONIC_MULX:
        case ZYDIS_MNEMONIC_RORX:
        case ZYDIS_MNEMONIC_SARX:
        case ZYDIS_MNEMONIC_SHLX:
        case ZYDIS_MNEMONIC_SHRX:
        case ZYDIS_MNEMONIC_VPMULUDQ:
        case ZYDIS_MNEMONIC_VPMULDQ:
        case ZYDIS_MNEMONIC_VPMINSD:
        case ZYDIS_MNEMONIC_VPMAXSD:
        case ZYDIS_MNEMONIC_VPMINUD:
        case ZYDIS_MNEMONIC_VPMAXUD:
        case ZYDIS_MNEMONIC_VPMINSW:
        case ZYDIS_MNEMONIC_VPMAXSW:
        case ZYDIS_MNEMONIC_VPMINUW:
        case ZYDIS_MNEMONIC_VPMAXUW:
        case ZYDIS_MNEMONIC_VPMINUB:
        case ZYDIS_MNEMONIC_VPMAXUB:
        case ZYDIS_MNEMONIC_VPMINSB:
        case ZYDIS_MNEMONIC_VPMAXSB:
        case ZYDIS_MNEMONIC_VPMADDWD:
        case ZYDIS_MNEMONIC_VPCMPEQQ:
        case ZYDIS_MNEMONIC_VPCMPGTQ:
        case ZYDIS_MNEMONIC_VPSADBW:
        case ZYDIS_MNEMONIC_VPAVGB:
        case ZYDIS_MNEMONIC_VPAVGW:
        case ZYDIS_MNEMONIC_VPMULHW:
        case ZYDIS_MNEMONIC_VPMULHUW:
        case ZYDIS_MNEMONIC_VPADDSB:
        case ZYDIS_MNEMONIC_VPADDSW:
        case ZYDIS_MNEMONIC_VPADDUSB:
        case ZYDIS_MNEMONIC_VPADDUSW:
        case ZYDIS_MNEMONIC_VPSUBSB:
        case ZYDIS_MNEMONIC_VPSUBSW:
        case ZYDIS_MNEMONIC_VPSUBUSB:
        case ZYDIS_MNEMONIC_VPSUBUSW:
        case ZYDIS_MNEMONIC_VZEROUPPER:
        case ZYDIS_MNEMONIC_VZEROALL:
        case ZYDIS_MNEMONIC_VINSERTF128:
        case ZYDIS_MNEMONIC_VEXTRACTF128:
        case ZYDIS_MNEMONIC_VMOVAPS:
        case ZYDIS_MNEMONIC_VMOVUPS:
        case ZYDIS_MNEMONIC_VMOVSS:
        case ZYDIS_MNEMONIC_VMOVSD:
        case ZYDIS_MNEMONIC_VMOVDQU:
        case ZYDIS_MNEMONIC_VSHUFPS:
        case ZYDIS_MNEMONIC_VCVTPS2PH:
        case ZYDIS_MNEMONIC_VCVTPH2PS:
        case ZYDIS_MNEMONIC_VANDNPS:
        case ZYDIS_MNEMONIC_VCMPPS:
		case ZYDIS_MNEMONIC_VCMPPD:
		case ZYDIS_MNEMONIC_VCMPSS:
		case ZYDIS_MNEMONIC_VCMPSD:
        case ZYDIS_MNEMONIC_VORPS:
        case ZYDIS_MNEMONIC_VPTEST:
        case ZYDIS_MNEMONIC_VPSLLD:
        case ZYDIS_MNEMONIC_VRCPPS:
        case ZYDIS_MNEMONIC_VRCPSS:
        case ZYDIS_MNEMONIC_VROUNDPS:
        case ZYDIS_MNEMONIC_VCVTPS2DQ:
        case ZYDIS_MNEMONIC_VXORPS: case ZYDIS_MNEMONIC_VXORPD:
        case ZYDIS_MNEMONIC_VCVTSI2SS: case ZYDIS_MNEMONIC_VCVTSI2SD:
        case ZYDIS_MNEMONIC_VADDPS: case ZYDIS_MNEMONIC_VADDPD:
        case ZYDIS_MNEMONIC_VADDSS: case ZYDIS_MNEMONIC_VADDSD:
        case ZYDIS_MNEMONIC_VSUBPS: case ZYDIS_MNEMONIC_VSUBPD:
        case ZYDIS_MNEMONIC_VSUBSS: case ZYDIS_MNEMONIC_VSUBSD:
        case ZYDIS_MNEMONIC_VMULPS: case ZYDIS_MNEMONIC_VMULPD:
        case ZYDIS_MNEMONIC_VMULSS: case ZYDIS_MNEMONIC_VMULSD:
        case ZYDIS_MNEMONIC_VDIVPS: case ZYDIS_MNEMONIC_VDIVPD:
        case ZYDIS_MNEMONIC_VDIVSS: case ZYDIS_MNEMONIC_VDIVSD:
		case ZYDIS_MNEMONIC_MOVBE:
		case ZYDIS_MNEMONIC_VGATHERDPS: case ZYDIS_MNEMONIC_VGATHERQPS:
        case ZYDIS_MNEMONIC_VGATHERDPD: case ZYDIS_MNEMONIC_VGATHERQPD:
        case ZYDIS_MNEMONIC_VPGATHERDD: case ZYDIS_MNEMONIC_VPGATHERQD:
        case ZYDIS_MNEMONIC_VPGATHERDQ: case ZYDIS_MNEMONIC_VPGATHERQQ:
            return true;
        // VEX instructions explicitly implemented by EmitInstrCore/EmulateExtra.
        case ZYDIS_MNEMONIC_VADDSUBPD: case ZYDIS_MNEMONIC_VADDSUBPS: case ZYDIS_MNEMONIC_VAESDEC: case ZYDIS_MNEMONIC_VAESDECLAST: 
        case ZYDIS_MNEMONIC_VAESENC: case ZYDIS_MNEMONIC_VAESENCLAST: case ZYDIS_MNEMONIC_VAESIMC: case ZYDIS_MNEMONIC_VAESKEYGENASSIST: 
        case ZYDIS_MNEMONIC_VANDNPD: case ZYDIS_MNEMONIC_VANDPD: case ZYDIS_MNEMONIC_VANDPS: case ZYDIS_MNEMONIC_VBLENDPD: 
        case ZYDIS_MNEMONIC_VBLENDPS: case ZYDIS_MNEMONIC_VBLENDVPD: case ZYDIS_MNEMONIC_VBLENDVPS: case ZYDIS_MNEMONIC_VBROADCASTF128: 
        case ZYDIS_MNEMONIC_VBROADCASTI128: case ZYDIS_MNEMONIC_VBROADCASTSD: case ZYDIS_MNEMONIC_VBROADCASTSS: case ZYDIS_MNEMONIC_VCOMISD: 
        case ZYDIS_MNEMONIC_VCOMISS: case ZYDIS_MNEMONIC_VCVTDQ2PD: case ZYDIS_MNEMONIC_VCVTDQ2PS: case ZYDIS_MNEMONIC_VCVTPD2DQ: 
        case ZYDIS_MNEMONIC_VCVTPD2PS: case ZYDIS_MNEMONIC_VCVTPS2PD: case ZYDIS_MNEMONIC_VCVTSD2SI: case ZYDIS_MNEMONIC_VCVTSD2SS: 
        case ZYDIS_MNEMONIC_VCVTSS2SD: case ZYDIS_MNEMONIC_VCVTSS2SI: case ZYDIS_MNEMONIC_VCVTTPD2DQ: case ZYDIS_MNEMONIC_VCVTTPS2DQ: 
        case ZYDIS_MNEMONIC_VCVTTSD2SI: case ZYDIS_MNEMONIC_VCVTTSS2SI: case ZYDIS_MNEMONIC_VDPPD: case ZYDIS_MNEMONIC_VDPPS: 
        case ZYDIS_MNEMONIC_VEXTRACTI128: case ZYDIS_MNEMONIC_VEXTRACTPS: case ZYDIS_MNEMONIC_VFMADD132PD: case ZYDIS_MNEMONIC_VFMADD132PS: 
        case ZYDIS_MNEMONIC_VFMADD132SD: case ZYDIS_MNEMONIC_VFMADD132SS: case ZYDIS_MNEMONIC_VFMADD213PD: case ZYDIS_MNEMONIC_VFMADD213PS: 
        case ZYDIS_MNEMONIC_VFMADD213SD: case ZYDIS_MNEMONIC_VFMADD213SS: case ZYDIS_MNEMONIC_VFMADD231PD: case ZYDIS_MNEMONIC_VFMADD231PS: 
        case ZYDIS_MNEMONIC_VFMADD231SD: case ZYDIS_MNEMONIC_VFMADD231SS: case ZYDIS_MNEMONIC_VFMADDSUB132PD: case ZYDIS_MNEMONIC_VFMADDSUB132PS: 
        case ZYDIS_MNEMONIC_VFMADDSUB213PD: case ZYDIS_MNEMONIC_VFMADDSUB213PS: case ZYDIS_MNEMONIC_VFMADDSUB231PD: case ZYDIS_MNEMONIC_VFMADDSUB231PS: 
        case ZYDIS_MNEMONIC_VFMSUB132PD: case ZYDIS_MNEMONIC_VFMSUB132PS: case ZYDIS_MNEMONIC_VFMSUB132SD: case ZYDIS_MNEMONIC_VFMSUB132SS: 
        case ZYDIS_MNEMONIC_VFMSUB213PD: case ZYDIS_MNEMONIC_VFMSUB213PS: case ZYDIS_MNEMONIC_VFMSUB213SD: case ZYDIS_MNEMONIC_VFMSUB213SS: 
        case ZYDIS_MNEMONIC_VFMSUB231PD: case ZYDIS_MNEMONIC_VFMSUB231PS: case ZYDIS_MNEMONIC_VFMSUB231SD: case ZYDIS_MNEMONIC_VFMSUB231SS: 
        case ZYDIS_MNEMONIC_VFMSUBADD132PD: case ZYDIS_MNEMONIC_VFMSUBADD132PS: case ZYDIS_MNEMONIC_VFMSUBADD213PD: case ZYDIS_MNEMONIC_VFMSUBADD213PS: 
        case ZYDIS_MNEMONIC_VFMSUBADD231PD: case ZYDIS_MNEMONIC_VFMSUBADD231PS: case ZYDIS_MNEMONIC_VFNMADD132PD: case ZYDIS_MNEMONIC_VFNMADD132PS: 
        case ZYDIS_MNEMONIC_VFNMADD132SD: case ZYDIS_MNEMONIC_VFNMADD132SS: case ZYDIS_MNEMONIC_VFNMADD213PD: case ZYDIS_MNEMONIC_VFNMADD213PS: 
        case ZYDIS_MNEMONIC_VFNMADD213SD: case ZYDIS_MNEMONIC_VFNMADD213SS: case ZYDIS_MNEMONIC_VFNMADD231PD: case ZYDIS_MNEMONIC_VFNMADD231PS: 
        case ZYDIS_MNEMONIC_VFNMADD231SD: case ZYDIS_MNEMONIC_VFNMADD231SS: case ZYDIS_MNEMONIC_VFNMSUB132PD: case ZYDIS_MNEMONIC_VFNMSUB132PS: 
        case ZYDIS_MNEMONIC_VFNMSUB132SD: case ZYDIS_MNEMONIC_VFNMSUB132SS: case ZYDIS_MNEMONIC_VFNMSUB213PD: case ZYDIS_MNEMONIC_VFNMSUB213PS: 
        case ZYDIS_MNEMONIC_VFNMSUB213SD: case ZYDIS_MNEMONIC_VFNMSUB213SS: case ZYDIS_MNEMONIC_VFNMSUB231PD: case ZYDIS_MNEMONIC_VFNMSUB231PS: 
        case ZYDIS_MNEMONIC_VFNMSUB231SD: case ZYDIS_MNEMONIC_VFNMSUB231SS: case ZYDIS_MNEMONIC_VHADDPD: case ZYDIS_MNEMONIC_VHADDPS: 
        case ZYDIS_MNEMONIC_VHSUBPD: case ZYDIS_MNEMONIC_VHSUBPS: case ZYDIS_MNEMONIC_VINSERTI128: case ZYDIS_MNEMONIC_VINSERTPS: 
        case ZYDIS_MNEMONIC_VLDDQU: case ZYDIS_MNEMONIC_VLDMXCSR: case ZYDIS_MNEMONIC_VMASKMOVPD: case ZYDIS_MNEMONIC_VMASKMOVPS: 
        case ZYDIS_MNEMONIC_VMAXPD: case ZYDIS_MNEMONIC_VMAXPS: case ZYDIS_MNEMONIC_VMAXSD: case ZYDIS_MNEMONIC_VMAXSS: 
        case ZYDIS_MNEMONIC_VMINPD: case ZYDIS_MNEMONIC_VMINPS: case ZYDIS_MNEMONIC_VMINSD: case ZYDIS_MNEMONIC_VMINSS: 
        case ZYDIS_MNEMONIC_VMOVAPD: case ZYDIS_MNEMONIC_VMOVD: case ZYDIS_MNEMONIC_VMOVDDUP: case ZYDIS_MNEMONIC_VMOVDQA: 
        case ZYDIS_MNEMONIC_VMOVHLPS: case ZYDIS_MNEMONIC_VMOVHPD: case ZYDIS_MNEMONIC_VMOVHPS: case ZYDIS_MNEMONIC_VMOVLHPS: 
        case ZYDIS_MNEMONIC_VMOVLPD: case ZYDIS_MNEMONIC_VMOVLPS: case ZYDIS_MNEMONIC_VMOVMSKPD: case ZYDIS_MNEMONIC_VMOVMSKPS: 
        case ZYDIS_MNEMONIC_VMOVNTDQ: case ZYDIS_MNEMONIC_VMOVNTDQA: case ZYDIS_MNEMONIC_VMOVNTPD: case ZYDIS_MNEMONIC_VMOVNTPS: 
        case ZYDIS_MNEMONIC_VMOVQ: case ZYDIS_MNEMONIC_VMOVSHDUP: case ZYDIS_MNEMONIC_VMOVSLDUP: case ZYDIS_MNEMONIC_VMOVUPD: 
        case ZYDIS_MNEMONIC_VMPSADBW: case ZYDIS_MNEMONIC_VORPD: case ZYDIS_MNEMONIC_VPABSB: case ZYDIS_MNEMONIC_VPABSD: 
        case ZYDIS_MNEMONIC_VPABSW: case ZYDIS_MNEMONIC_VPACKSSDW: case ZYDIS_MNEMONIC_VPACKSSWB: case ZYDIS_MNEMONIC_VPACKUSDW: 
        case ZYDIS_MNEMONIC_VPACKUSWB: case ZYDIS_MNEMONIC_VPADDB: case ZYDIS_MNEMONIC_VPADDD: case ZYDIS_MNEMONIC_VPADDQ: 
        case ZYDIS_MNEMONIC_VPADDW: case ZYDIS_MNEMONIC_VPALIGNR: case ZYDIS_MNEMONIC_VPAND: case ZYDIS_MNEMONIC_VPANDN: 
        case ZYDIS_MNEMONIC_VPBLENDD: case ZYDIS_MNEMONIC_VPBLENDVB: case ZYDIS_MNEMONIC_VPBLENDW: case ZYDIS_MNEMONIC_VPBROADCASTB: 
        case ZYDIS_MNEMONIC_VPBROADCASTD: case ZYDIS_MNEMONIC_VPBROADCASTQ: case ZYDIS_MNEMONIC_VPBROADCASTW: case ZYDIS_MNEMONIC_VPCLMULQDQ: 
        case ZYDIS_MNEMONIC_VPCMPEQB: case ZYDIS_MNEMONIC_VPCMPEQD: case ZYDIS_MNEMONIC_VPCMPEQW: case ZYDIS_MNEMONIC_VPCMPESTRI: 
        case ZYDIS_MNEMONIC_VPCMPESTRM: case ZYDIS_MNEMONIC_VPCMPGTB: case ZYDIS_MNEMONIC_VPCMPGTD: case ZYDIS_MNEMONIC_VPCMPGTW: 
        case ZYDIS_MNEMONIC_VPCMPISTRI: case ZYDIS_MNEMONIC_VPCMPISTRM: case ZYDIS_MNEMONIC_VPERM2F128: case ZYDIS_MNEMONIC_VPERM2I128: 
        case ZYDIS_MNEMONIC_VPERMD: case ZYDIS_MNEMONIC_VPERMILPD: case ZYDIS_MNEMONIC_VPERMILPS: case ZYDIS_MNEMONIC_VPERMPD: 
        case ZYDIS_MNEMONIC_VPERMPS: case ZYDIS_MNEMONIC_VPERMQ: case ZYDIS_MNEMONIC_VPEXTRB: case ZYDIS_MNEMONIC_VPEXTRD: 
        case ZYDIS_MNEMONIC_VPEXTRQ: case ZYDIS_MNEMONIC_VPEXTRW: case ZYDIS_MNEMONIC_VPHADDD: case ZYDIS_MNEMONIC_VPHADDSW: 
        case ZYDIS_MNEMONIC_VPHADDW: case ZYDIS_MNEMONIC_VPHMINPOSUW: case ZYDIS_MNEMONIC_VPHSUBD: case ZYDIS_MNEMONIC_VPHSUBSW: 
        case ZYDIS_MNEMONIC_VPHSUBW: case ZYDIS_MNEMONIC_VPINSRB: case ZYDIS_MNEMONIC_VPINSRD: case ZYDIS_MNEMONIC_VPINSRQ: 
        case ZYDIS_MNEMONIC_VPINSRW: case ZYDIS_MNEMONIC_VPMADDUBSW: case ZYDIS_MNEMONIC_VPMASKMOVD: case ZYDIS_MNEMONIC_VPMASKMOVQ: 
        case ZYDIS_MNEMONIC_VPMOVMSKB: case ZYDIS_MNEMONIC_VPMOVSXBD: case ZYDIS_MNEMONIC_VPMOVSXBQ: case ZYDIS_MNEMONIC_VPMOVSXBW: 
        case ZYDIS_MNEMONIC_VPMOVSXDQ: case ZYDIS_MNEMONIC_VPMOVSXWD: case ZYDIS_MNEMONIC_VPMOVSXWQ: case ZYDIS_MNEMONIC_VPMOVZXBD: 
        case ZYDIS_MNEMONIC_VPMOVZXBQ: case ZYDIS_MNEMONIC_VPMOVZXBW: case ZYDIS_MNEMONIC_VPMOVZXDQ: case ZYDIS_MNEMONIC_VPMOVZXWD: 
        case ZYDIS_MNEMONIC_VPMOVZXWQ: case ZYDIS_MNEMONIC_VPMULHRSW: case ZYDIS_MNEMONIC_VPMULLD: case ZYDIS_MNEMONIC_VPMULLW: 
        case ZYDIS_MNEMONIC_VPOR: case ZYDIS_MNEMONIC_VPSHUFB: case ZYDIS_MNEMONIC_VPSHUFD: case ZYDIS_MNEMONIC_VPSHUFHW: 
        case ZYDIS_MNEMONIC_VPSHUFLW: case ZYDIS_MNEMONIC_VPSIGNB: case ZYDIS_MNEMONIC_VPSIGND: case ZYDIS_MNEMONIC_VPSIGNW: 
        case ZYDIS_MNEMONIC_VPSLLDQ: case ZYDIS_MNEMONIC_VPSLLQ: case ZYDIS_MNEMONIC_VPSLLVD: case ZYDIS_MNEMONIC_VPSLLVQ: 
        case ZYDIS_MNEMONIC_VPSLLW: case ZYDIS_MNEMONIC_VPSRAD: case ZYDIS_MNEMONIC_VPSRAVD: case ZYDIS_MNEMONIC_VPSRAW: 
        case ZYDIS_MNEMONIC_VPSRLD: case ZYDIS_MNEMONIC_VPSRLDQ: case ZYDIS_MNEMONIC_VPSRLQ: case ZYDIS_MNEMONIC_VPSRLVD: 
        case ZYDIS_MNEMONIC_VPSRLVQ: case ZYDIS_MNEMONIC_VPSRLW: case ZYDIS_MNEMONIC_VPSUBB: case ZYDIS_MNEMONIC_VPSUBD: 
        case ZYDIS_MNEMONIC_VPSUBQ: case ZYDIS_MNEMONIC_VPSUBW: case ZYDIS_MNEMONIC_VPUNPCKHBW: case ZYDIS_MNEMONIC_VPUNPCKHDQ: 
        case ZYDIS_MNEMONIC_VPUNPCKHQDQ: case ZYDIS_MNEMONIC_VPUNPCKHWD: case ZYDIS_MNEMONIC_VPUNPCKLBW: case ZYDIS_MNEMONIC_VPUNPCKLDQ: 
        case ZYDIS_MNEMONIC_VPUNPCKLQDQ: case ZYDIS_MNEMONIC_VPUNPCKLWD: case ZYDIS_MNEMONIC_VPXOR: case ZYDIS_MNEMONIC_VROUNDPD: 
        case ZYDIS_MNEMONIC_VROUNDSD: case ZYDIS_MNEMONIC_VROUNDSS: case ZYDIS_MNEMONIC_VRSQRTPS: case ZYDIS_MNEMONIC_VRSQRTSS: 
        case ZYDIS_MNEMONIC_VSHUFPD: case ZYDIS_MNEMONIC_VSQRTPD: case ZYDIS_MNEMONIC_VSQRTPS: case ZYDIS_MNEMONIC_VSQRTSD: 
        case ZYDIS_MNEMONIC_VSQRTSS: case ZYDIS_MNEMONIC_VSTMXCSR: case ZYDIS_MNEMONIC_VTESTPD: case ZYDIS_MNEMONIC_VTESTPS: 
        case ZYDIS_MNEMONIC_VUCOMISD: case ZYDIS_MNEMONIC_VUCOMISS: case ZYDIS_MNEMONIC_VUNPCKHPD: case ZYDIS_MNEMONIC_VUNPCKHPS: 
        case ZYDIS_MNEMONIC_VUNPCKLPD: case ZYDIS_MNEMONIC_VUNPCKLPS: 
            return true;
        default: break;
        }
        // Do not blanket-accept every VEX opcode: unhandled extensions (VNNI,
        // IFMA, AVX-512, XOP, etc.) must remain unsupported until implemented.
        return false;
    }

    // Emulate one instruction; dual-lane for YMM. Never touches RSP.
    // Scratch: .emu slots 0/1 via emitSave/LoadXmmToScratch. Uses xmm0 only as last-resort
    // after saving it — prefer operating through destination/source regs directly.
    // GPRs referenced by the instruction (register operands, memory base/index)
    static uint32_t UsedGprMask(const std::vector<ZydisDecodedOperand>& ops) {
        uint32_t m = 0;
        auto add = [&](uint16_t r) {
            if (r == ZYDIS_REGISTER_NONE) return;
            ZydisRegister big = ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, (ZydisRegister)r);
            int i = ZydisToAsmJitMapper::gpArchIndex((uint16_t)big);
            if (i >= 0) m |= (1u << i);
            };
        for (const auto& op : ops) {
            if (op.type == ZYDIS_OPERAND_TYPE_REGISTER) add(op.reg.value);
            else if (op.type == ZYDIS_OPERAND_TYPE_MEMORY) { add(op.mem.base); add(op.mem.index); }
        }
        return m;
    }

    // Emits one instruction. A dry run first counts how many per-thread block accesses the emulation needs;
    // if it needs several, ONE block (pushfq + pointer computation) is opened for the whole instruction instead of
    // one per access. This is what keeps hot audio/DSP loops fast enough.
   bool EmitInstr(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
        const std::vector<ZydisDecodedOperand>& ops, uint64_t origRIP) {
        m_lastBmiFaultStackBytes = 0;
        m_lastBmiFaultSavedGpr[0] = 0xFF;
        m_lastBmiFaultSavedGpr[1] = 0xFF;
        m_lastBmiFaultSavedGpr[2] = 0xFF;
        m_traceRva = origRIP;
        m_traceAux = -1;
        int yd = -1;
        m_pendingZeroYd = (m_zeroUpper && WritesXmmDest(inst, ops, yd)) ? yd : -1;
        m_zeroDone = false;
        const bool ok = EmitInstrSess(a, inst, ops, origRIP);
        const int pend = m_pendingZeroYd;
        m_pendingZeroYd = -1;
        if (!ok) return false;
        if (pend >= 0 && !m_zeroDone) {                         // no session was opened: standalone block (flags/rax/rdx preserved)
            emitBlockBegin(a);
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::rax, shadowOff(pend) + 0), asmjit::Imm(0));
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::rax, shadowOff(pend) + 8), asmjit::Imm(0));
            emitInsertYmmHighFromShadow(a, pend);
            emitBlockEnd(a);
        }
        return true;
    }

    void GetLastBmiFaultUnwind(uint8_t& stackBytes, uint8_t savedGprs[3]) const noexcept {
        stackBytes = m_lastBmiFaultStackBytes;
        if (savedGprs) {
            savedGprs[0] = m_lastBmiFaultSavedGpr[0];
            savedGprs[1] = m_lastBmiFaultSavedGpr[1];
            savedGprs[2] = m_lastBmiFaultSavedGpr[2];
        }
    }

    bool EmitInstrCore(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
        const std::vector<ZydisDecodedOperand>& ops, uint64_t origRIP) {
        asmjit::Operand op0 = ops.size() > 0 ? ZydisToAsmJitMapper::mapOperand(inst, ops[0], origRIP) : asmjit::Operand();
        asmjit::Operand op1 = ops.size() > 1 ? ZydisToAsmJitMapper::mapOperand(inst, ops[1], origRIP) : asmjit::Operand();
        asmjit::Operand op2 = ops.size() > 2 ? ZydisToAsmJitMapper::mapOperand(inst, ops[2], origRIP) : asmjit::Operand();
        asmjit::Operand op3 = ops.size() > 3 ? ZydisToAsmJitMapper::mapOperand(inst, ops[3], origRIP) : asmjit::Operand();
        // If we allocated stack shadow, original [rsp+X] must be shifted by that amount
        const int rspAdj = (int)m_stackShadowBytes + (m_sess ? 32 : 0);
        if (rspAdj > 0) {
            AdjustOperandRsp(op0, rspAdj);
            AdjustOperandRsp(op1, rspAdj);
            AdjustOperandRsp(op2, rspAdj);
            AdjustOperandRsp(op3, rspAdj);
        }

        if (inst.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX) return false;   // AVX-512: not emulated (would need zmm/k-regs)
		if (inst.mnemonic == ZYDIS_MNEMONIC_MOVBE) return EmulateMovbe(a, ops, op0, op1);
        if (inst.mnemonic == ZYDIS_MNEMONIC_TZCNT) return EmulateBitCount(a, ops, op1, true);
        if (inst.mnemonic == ZYDIS_MNEMONIC_LZCNT) return EmulateBitCount(a, ops, op1, false);	

        // --- legacy ---
        if (inst.mnemonic == ZYDIS_MNEMONIC_MOV) { a.emit(asmjit::x86::Inst::kIdMov, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_ADD) { a.emit(asmjit::x86::Inst::kIdAdd, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_SUB) { a.emit(asmjit::x86::Inst::kIdSub, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_CMP) { a.emit(asmjit::x86::Inst::kIdCmp, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_TEST) { a.emit(asmjit::x86::Inst::kIdTest, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_XOR) { a.emit(asmjit::x86::Inst::kIdXor, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_XGETBV) return EmulateXGETBV(a);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER) return EmulateVZEROUPPER(a);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VZEROALL) return EmulateVZEROALL(a);

        // --- scalar AVX (affects low 32/64 only; upper bits come from src1 like in AVX) ---
        const bool dst256 = ops.size() > 0 && (ops[0].size == 256 || ops[0].size == 32);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VMOVSS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVSD)
            return EmulateVMOVSS(a, inst, ops, op0, op1, op2);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VXORPS && !dst256)
            return EmulateAVX_FP(a, asmjit::x86::Inst::kIdXorps, ops, op0, op1, op2);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VXORPD && !dst256)
            return EmulateAVX_FP(a, asmjit::x86::Inst::kIdXorpd, ops, op0, op1, op2);
        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_VADDSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdAddss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSUBSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSubss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMULSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMulss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VDIVSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdDivss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMAXSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMaxss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMINSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMinss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSQRTSS: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSqrtss, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VRCPSS:   return EmulateAVX_FP(a, asmjit::x86::Inst::kIdRcpss,   ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VRSQRTSS: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdRsqrtss, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSS2SD:return EmulateAVX_FP(a, asmjit::x86::Inst::kIdCvtss2sd,ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSD2SS:return EmulateAVX_FP(a, asmjit::x86::Inst::kIdCvtsd2ss,ops, op0, op1, op2);
        // FIX: double-precision scalar ops were listed as targets but never emulated
        case ZYDIS_MNEMONIC_VADDSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdAddsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSUBSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSubsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMULSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMulsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VDIVSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdDivsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMAXSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMaxsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMINSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMinsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSQRTSD: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSqrtsd, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSI2SS: return EmulateVCVTSI2S(a, false, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSI2SD: return EmulateVCVTSI2S(a, true,  ops, op0, op1, op2);
        default: break;
        }
        if (inst.mnemonic == ZYDIS_MNEMONIC_VSHUFPS && !dst256)
            return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdShufps, ops, op0, op1, op2, op3);
		if (inst.mnemonic == ZYDIS_MNEMONIC_VCMPSS)
            return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdCmpss, ops, op0, op1, op2, op3, 4);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VCMPSD)
            return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdCmpsd, ops, op0, op1, op2, op3, 8);

        // --- F16C, vptest, integer shifts ---
        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_VCVTPH2PS: return EmulateVCVTPH2PS(a, ops, op0, op1);
        case ZYDIS_MNEMONIC_VCVTPS2PH: return EmulateVCVTPS2PH(a, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPTEST:    return EmulateVPTEST(a, ops, op0, op1);
        case ZYDIS_MNEMONIC_VPSLLD:    return EmulateVShift(a, asmjit::x86::Inst::kIdPslld,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRLD:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrld,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRAD:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrad,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLQ:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsllq,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRLQ:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrlq,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLW:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsllw,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRLW:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrlw,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRAW:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsraw,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLDQ:   return EmulateVShift(a, asmjit::x86::Inst::kIdPslldq, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLVD:   return EmulateVarShift(a, ops, op0, op1, op2, 0, false);
        case ZYDIS_MNEMONIC_VPSRLVD:   return EmulateVarShift(a, ops, op0, op1, op2, 1, false);
        case ZYDIS_MNEMONIC_VPSRAVD:   return EmulateVarShift(a, ops, op0, op1, op2, 2, false);
        case ZYDIS_MNEMONIC_VPSLLVQ:   return EmulateVarShift(a, ops, op0, op1, op2, 0, true);
        case ZYDIS_MNEMONIC_VPSRLVQ:   return EmulateVarShift(a, ops, op0, op1, op2, 1, true);
        case ZYDIS_MNEMONIC_VPSRLDQ:   return EmulateVShift(a, asmjit::x86::Inst::kIdPsrldq, ops, op0, op1, op2);
        default: break;
        }

        // helper: get xmm index for operand
        auto xmmId = [&](int opIdx) -> int {
            if (opIdx >= (int)ops.size()) return -1;
            return ymmIndexFromOperand(ops[opIdx]);
            };

        // --- VMOVAPS / VMOVUPS / VMOVDQU ---
                if (inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVUPS ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVDQU || inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPD ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVUPD || inst.mnemonic == ZYDIS_MNEMONIC_VMOVDQA ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPD ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQ || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQA ||
            inst.mnemonic == ZYDIS_MNEMONIC_VLDDQU) {
    bool aln = (inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPD ||
        inst.mnemonic == ZYDIS_MNEMONIC_VMOVDQA || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPS ||
        inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPD || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQ ||
        inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQA);
    const bool dst256 = ops.size() > 0 && is256BitOp(ops[0]);
    const bool src256 = ops.size() > 1 && is256BitOp(ops[1]);
	const uintptr_t vmovBase =
    reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));

const uintptr_t vmovRva =
    origRIP >= vmovBase ? origRIP - vmovBase : 0;

const bool vmovTrace =
    inst.mnemonic == ZYDIS_MNEMONIC_VMOVDQU &&
    vmovRva >= 0x1000 && vmovRva < 0x1600;

if (vmovTrace) {
    const unsigned r0 = ops.size() > 0 &&
        ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER
        ? static_cast<unsigned>(ops[0].reg.value) : 0xFFFFu;

    const unsigned r1 = ops.size() > 1 &&
        ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER
        ? static_cast<unsigned>(ops[1].reg.value) : 0xFFFFu;

    Log(
        "VMOVDQU DIAG RVA=0x%llX "
        "op0.type=%u size=%u reg=%u ymm=%u dst256=%u "
        "op1.type=%u size=%u reg=%u ymm=%u src256=%u "
        "op0Reg=%u op1Mem=%u\r\n",
        static_cast<unsigned long long>(vmovRva),
        static_cast<unsigned>(ops[0].type),
        ops[0].size,
        r0,
        isYmmOp(ops[0]) ? 1u : 0u,
        dst256 ? 1u : 0u,
        static_cast<unsigned>(ops[1].type),
        ops[1].size,
        r1,
        isYmmOp(ops[1]) ? 1u : 0u,
        src256 ? 1u : 0u,
        op0.isReg() ? 1u : 0u,
        op1.isMem() ? 1u : 0u
    );
}

    // reg <- mem
    if (op0.isReg() && op1.isMem()) {
        int yi = xmmId(0);
        asmjit::x86::Xmm dst = asmjit::x86::xmm(yi >= 0 ? yi : op0.as<asmjit::x86::Reg>().id());
        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
        m.setSize(16);
        if (yi >= 0 && dst256) {
            // HIGH first (through dst as a temp), then LOW: 3 movaps total
            asmjit::x86::Mem m2 = m; m2.addOffset(16);
            if (aln) a.movaps(dst, m2); else a.movups(dst, m2);
			if (vmovTrace)
           Log("VMOVDQU LOAD-HIGH TAKEN RVA=0x%llX ymm=%d\r\n",
           static_cast<unsigned long long>(vmovRva), yi);
            emitStoreYmmHigh(a, yi, dst);
            if (aln) a.movaps(dst, m); else a.movups(dst, m);
        }
        else {
            if (vmovTrace) {
                Log("VMOVDQU LOAD-HIGH SKIPPED RVA=0x%llX yi=%d dst256=%u\r\n",
                    static_cast<unsigned long long>(vmovRva),
                    yi, dst256 ? 1u : 0u);
            }
            if (aln) a.movaps(dst, m); else a.movups(dst, m);
        }
        return true;
    }
    // mem <- reg
    if (op0.isMem() && op1.isReg()) {
        int yi = xmmId(1);
        asmjit::x86::Xmm src = asmjit::x86::xmm(yi >= 0 ? yi : op1.as<asmjit::x86::Reg>().id());
        asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
        m.setSize(16);
        if (yi >= 0 && src256) {
            // LOW first
            if (aln) a.movaps(m, src); else a.movups(m, src);
            // HIGH: load from shadow into a temp, then store
            asmjit::x86::Xmm t[1];
            if (FindFreeXmms(ops, 1, t)) {
                saveTemps(a, t, 1, 3);
                emitLoadYmmHigh(a, yi, t[0]);
                asmjit::x86::Mem m2 = m; m2.addOffset(16);
                if (aln) a.movaps(m2, t[0]); else a.movups(m2, t[0]);
                restoreTemps(a, t, 1, 3);
            }
            else {
                // no free temp: fall back to duplicating LOW (safe but wrong for real ymm)
                asmjit::x86::Mem m2 = m; m2.addOffset(16);
                a.movups(m2, src);
            }
        }
        else {
            if (aln) a.movaps(m, src); else a.movups(m, src);
        }
        return true;
    }
    // reg <- reg
    if (op0.isReg() && op1.isReg()) {
        int yd = xmmId(0), ys = xmmId(1);
        asmjit::x86::Xmm d = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());
        asmjit::x86::Xmm s = asmjit::x86::xmm(ys >= 0 ? ys : op1.as<asmjit::x86::Reg>().id());
        a.movaps(d, s);
        if (yd >= 0 && ys >= 0 && dst256) {
            asmjit::x86::Xmm t[1];
            if (FindFreeXmms(ops, 1, t)) {
                saveTemps(a, t, 1, 3);
                emitLoadYmmHigh(a, ys, t[0]);
                emitStoreYmmHigh(a, yd, t[0]);
                restoreTemps(a, t, 1, 3);
            }
        }
        return true;
    }
    return false;
}

        // --- vinsertf128 dest, src1, src2, imm ---
        if (inst.mnemonic == ZYDIS_MNEMONIC_VINSERTF128 || inst.mnemonic == ZYDIS_MNEMONIC_VINSERTI128) {
            return EmulateVINSERTF128(inst, a, ops, op0, op1, op2, op3);
        }


        // --- packed binary YMM/XMM (PS/PD/logic/min/max/shufps/cmpps + integer lane-wise ops) ---
        // Memory sources are loaded with movups into a temp: legacy SSE ops require 16-byte aligned
        // memory operands, VEX encodings do not.
        auto emitPackedBin = [&](asmjit::InstId sseId, bool hasImm = false, int immShift = 0, int immMask = 0xFF) -> bool {
            if (!op0.isReg() || op2.isNone()) return false;
            int yd = xmmId(0), y1 = xmmId(1), y2 = xmmId(2);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());
            bool destYmm = !ops.empty() && is256BitOp(ops[0]);

            uint8_t immVal = 0;
            bool cmpCompound = false; int cmpP = 0;
            if (hasImm) {
                if (!op3.isImm()) return false;
                immVal = (uint8_t)op3.as<asmjit::Imm>().value();
                if (sseId == asmjit::x86::Inst::kIdCmpps || sseId == asmjit::x86::Inst::kIdCmppd) {
                    cmpP = immVal & 15;                 // bit 4 only changes signaling behaviour
                    if (cmpP > 7) cmpCompound = true; else immVal = (uint8_t)cmpP;
                }
            }

            // temps: [mem source] [cmp: copy, scratch-source]
            const bool memSrc2 = op2.isMem();
            const int nTmp = (memSrc2 ? 1 : 0) + (cmpCompound ? 2 : 0);
            asmjit::x86::Xmm tmp[3];
            if (nTmp > 0 && !FindFreeXmms(ops, nTmp, tmp)) return false;
            int ti = 0;
            asmjit::x86::Xmm mt, cT1, cS;
            if (memSrc2) mt = tmp[ti++];
            if (cmpCompound) { cT1 = tmp[ti++]; cS = tmp[ti++]; }
            if (nTmp > 0) saveTemps(a, tmp, nTmp, 3);

            // AVX compare predicates 8..15 (and 24..31) expressed through the 8 SSE predicates
            uint8_t curImm = immVal;      // lane-specific immediate (blendps/shufpd ...)
            auto laneImm = [&](bool high) { if (!immShift) return immVal; return (uint8_t)(high ? ((immVal >> immShift) & immMask) : (immVal & immMask)); };
            auto doCmpCompound = [&](const asmjit::Operand& s) {
                if (cmpP == 11) { a.xorps(dst, dst); return; }          // FALSE
                if (cmpP == 15) { a.pcmpeqd(dst, dst); return; }        // TRUE
                int p1 = 0, p2 = 0; bool isOr = true;
                switch (cmpP) {
                case 8:  p1 = 0; p2 = 3; isOr = true;  break;   // EQ_UQ  = eq | unord
                case 9:  p1 = 1; p2 = 3; isOr = true;  break;   // NGE    = lt | unord
                case 10: p1 = 2; p2 = 3; isOr = true;  break;   // NGT    = le | unord
                case 12: p1 = 4; p2 = 7; isOr = false; break;   // NEQ_OQ = neq & ord
                case 13: p1 = 5; p2 = 7; isOr = false; break;   // GE     = nlt & ord
                case 14: p1 = 6; p2 = 7; isOr = false; break;   // GT     = nle & ord
                default: break;
                }
                a.movaps(cT1, dst);
                a.emit(sseId, dst, s, asmjit::Imm(p1));
                a.emit(sseId, cT1, s, asmjit::Imm(p2));
                if (isOr) a.orps(dst, cT1); else a.andps(dst, cT1);
                };
            auto doOp = [&](const asmjit::Operand& s) {
                if (cmpCompound) { doCmpCompound(s); return; }
                if (hasImm) a.emit(sseId, dst, s, asmjit::Imm(curImm));
                else a.emit(sseId, dst, s);
                };
            auto doOpScratch = [&](int slot) {
                if (cmpCompound) { emitLoadXmmFromScratch(a, cS, slot); doCmpCompound(cS); return; }
                emitBlockEnter(a);
                doOp(blockMem(scratchOff(slot)));
                emitBlockLeave(a);
                };
            auto memSrcToTemp = [&](int extraOff) -> asmjit::x86::Xmm {
                asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16);
                if (extraOff) m.addOffset(extraOff);
                a.movups(mt, m);
                return mt;
                };

            int id2 = -1;
            if (op2.isReg()) id2 = (y2 >= 0) ? y2 : (int)op2.as<asmjit::x86::Reg>().id();
            const bool src1IsDst = (y1 >= 0 && y1 == (int)dst.id());
            const bool src2IsDst = (id2 >= 0 && id2 == (int)dst.id());

            if (destYmm && yd >= 0) {
                // slot2 = original low(dst) — needed because HIGH uses dst as a temp
                if (src1IsDst || src2IsDst)
                    emitSaveXmmToScratch(a, dst, 2);

                // ---- HIGH ----
                curImm = laneImm(true);
                if (y1 >= 0)
                    emitLoadYmmHigh(a, y1, dst);
                else if (op1.isMem()) {
                    asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); m.addOffset(16);
                    a.movups(dst, m);
                }
                else {
                    a.xorps(dst, dst);
                }
                emitSaveXmmToScratch(a, dst, 0); // slot0 = high(src1)

                if (y2 >= 0) {
                    emitLoadYmmHigh(a, y2, dst);
                    emitSaveXmmToScratch(a, dst, 1); // slot1 = high(src2)
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOpScratch(1);
                }
                else if (memSrc2) {
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOp(memSrcToTemp(16));
                }
                else {
                    emitLoadXmmFromScratch(a, dst, 0);
                }
                emitStoreYmmHigh(a, yd, dst);

                // ---- LOW ----
                curImm = laneImm(false);
                if (src1IsDst)
                    emitLoadXmmFromScratch(a, dst, 2);       // original low(src1==dst)
                else if (y1 >= 0)
                    a.movups(dst, asmjit::x86::xmm(y1));
                else if (op1.isMem()) {
                    asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(dst, m);
                }

                if (id2 >= 0) {
                    if (src2IsDst) doOpScratch(2);            // original low(src2==dst)
                    else doOp(asmjit::x86::xmm(id2));
                }
                else if (memSrc2) {
                    doOp(memSrcToTemp(0));
                }
            }
            else {
                // 128-bit path
                curImm = laneImm(false);
                if (src2IsDst && !src1IsDst) {
                    // dst currently holds src2: preserve it before loading src1 into dst
                    emitSaveXmmToScratch(a, dst, 2);
                    if (y1 >= 0) a.movups(dst, asmjit::x86::xmm(y1));
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(dst, m);
                    }
                    doOpScratch(2);
                }
                else {
                    if (y1 >= 0) {
                        if (!src1IsDst) a.movups(dst, asmjit::x86::xmm(y1));
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(dst, m);
                    }
                    if (src2IsDst) {
                        emitSaveXmmToScratch(a, dst, 0);
                        doOpScratch(0);
                    }
                    else if (id2 >= 0) {
                        doOp(asmjit::x86::xmm(id2));
                    }
                    else if (memSrc2) {
                        doOp(memSrcToTemp(0));
                    }
                }
            }
            if (nTmp > 0) restoreTemps(a, tmp, nTmp, 3);
            return true;
            };

        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_VADDPS:  return emitPackedBin(asmjit::x86::Inst::kIdAddps);
        case ZYDIS_MNEMONIC_VSUBPS:  return emitPackedBin(asmjit::x86::Inst::kIdSubps);
        case ZYDIS_MNEMONIC_VMULPS:  return emitPackedBin(asmjit::x86::Inst::kIdMulps);
        case ZYDIS_MNEMONIC_VDIVPS:  return emitPackedBin(asmjit::x86::Inst::kIdDivps);
        case ZYDIS_MNEMONIC_VADDPD:  return emitPackedBin(asmjit::x86::Inst::kIdAddpd);
        case ZYDIS_MNEMONIC_VSUBPD:  return emitPackedBin(asmjit::x86::Inst::kIdSubpd);
        case ZYDIS_MNEMONIC_VMULPD:  return emitPackedBin(asmjit::x86::Inst::kIdMulpd);
        case ZYDIS_MNEMONIC_VDIVPD:  return emitPackedBin(asmjit::x86::Inst::kIdDivpd);
        case ZYDIS_MNEMONIC_VXORPS:  return emitPackedBin(asmjit::x86::Inst::kIdXorps);
        case ZYDIS_MNEMONIC_VXORPD:  return emitPackedBin(asmjit::x86::Inst::kIdXorpd);
        case ZYDIS_MNEMONIC_VANDPS:  return emitPackedBin(asmjit::x86::Inst::kIdAndps);
        case ZYDIS_MNEMONIC_VANDNPS: return emitPackedBin(asmjit::x86::Inst::kIdAndnps);
        case ZYDIS_MNEMONIC_VORPS:   return emitPackedBin(asmjit::x86::Inst::kIdOrps);
        case ZYDIS_MNEMONIC_VMAXPS:  return emitPackedBin(asmjit::x86::Inst::kIdMaxps);
        case ZYDIS_MNEMONIC_VMINPS:  return emitPackedBin(asmjit::x86::Inst::kIdMinps);
        case ZYDIS_MNEMONIC_VSHUFPS: return emitPackedBin(asmjit::x86::Inst::kIdShufps, true); // 256-bit (128 handled above)
        case ZYDIS_MNEMONIC_VCMPPS:  return emitPackedBin(asmjit::x86::Inst::kIdCmpps, true);
        // integer lane-wise ops (128-bit = AVX1, 256-bit = AVX2: both halves are processed)
        case ZYDIS_MNEMONIC_VPAND:   return emitPackedBin(asmjit::x86::Inst::kIdPand);
        case ZYDIS_MNEMONIC_VPANDN:  return emitPackedBin(asmjit::x86::Inst::kIdPandn);
        case ZYDIS_MNEMONIC_VPOR:    return emitPackedBin(asmjit::x86::Inst::kIdPor);
        case ZYDIS_MNEMONIC_VPXOR:   return emitPackedBin(asmjit::x86::Inst::kIdPxor);
        case ZYDIS_MNEMONIC_VPADDB:  return emitPackedBin(asmjit::x86::Inst::kIdPaddb);
        case ZYDIS_MNEMONIC_VPADDW:  return emitPackedBin(asmjit::x86::Inst::kIdPaddw);
        case ZYDIS_MNEMONIC_VPADDD:  return emitPackedBin(asmjit::x86::Inst::kIdPaddd);
        case ZYDIS_MNEMONIC_VPADDQ:  return emitPackedBin(asmjit::x86::Inst::kIdPaddq);
        case ZYDIS_MNEMONIC_VPSUBB:  return emitPackedBin(asmjit::x86::Inst::kIdPsubb);
        case ZYDIS_MNEMONIC_VPSUBW:  return emitPackedBin(asmjit::x86::Inst::kIdPsubw);
        case ZYDIS_MNEMONIC_VPSUBD:  return emitPackedBin(asmjit::x86::Inst::kIdPsubd);
        case ZYDIS_MNEMONIC_VPSUBQ:  return emitPackedBin(asmjit::x86::Inst::kIdPsubq);
        case ZYDIS_MNEMONIC_VPMULHRSW: return emitPackedBin(asmjit::x86::Inst::kIdPmulhrsw);
        case ZYDIS_MNEMONIC_VPMADDUBSW: return emitPackedBin(asmjit::x86::Inst::kIdPmaddubsw);
        case ZYDIS_MNEMONIC_VPSIGNB: return emitPackedBin(asmjit::x86::Inst::kIdPsignb);
        case ZYDIS_MNEMONIC_VPSIGNW: return emitPackedBin(asmjit::x86::Inst::kIdPsignw);
        case ZYDIS_MNEMONIC_VPSIGND: return emitPackedBin(asmjit::x86::Inst::kIdPsignd);
        case ZYDIS_MNEMONIC_VPHADDW: return emitPackedBin(asmjit::x86::Inst::kIdPhaddw);
        case ZYDIS_MNEMONIC_VPHADDD: return emitPackedBin(asmjit::x86::Inst::kIdPhaddd);
        case ZYDIS_MNEMONIC_VPHADDSW: return emitPackedBin(asmjit::x86::Inst::kIdPhaddsw);
        case ZYDIS_MNEMONIC_VPHSUBW: return emitPackedBin(asmjit::x86::Inst::kIdPhsubw);
        case ZYDIS_MNEMONIC_VPHSUBD: return emitPackedBin(asmjit::x86::Inst::kIdPhsubd);
        case ZYDIS_MNEMONIC_VPHSUBSW: return emitPackedBin(asmjit::x86::Inst::kIdPhsubsw);
        case ZYDIS_MNEMONIC_VHSUBPS: return emitPackedBin(asmjit::x86::Inst::kIdHsubps);
        case ZYDIS_MNEMONIC_VADDSUBPS: return emitPackedBin(asmjit::x86::Inst::kIdAddsubps);
        case ZYDIS_MNEMONIC_VPALIGNR: return emitPackedBin(asmjit::x86::Inst::kIdPalignr, true);
        case ZYDIS_MNEMONIC_VPMULUDQ: return emitPackedBin(asmjit::x86::Inst::kIdPmuludq);
        case ZYDIS_MNEMONIC_VPMULDQ: return emitPackedBin(asmjit::x86::Inst::kIdPmuldq);
        case ZYDIS_MNEMONIC_VPMINSD: return emitPackedBin(asmjit::x86::Inst::kIdPminsd);
        case ZYDIS_MNEMONIC_VPMAXSD: return emitPackedBin(asmjit::x86::Inst::kIdPmaxsd);
        case ZYDIS_MNEMONIC_VPMINUD: return emitPackedBin(asmjit::x86::Inst::kIdPminud);
        case ZYDIS_MNEMONIC_VPMAXUD: return emitPackedBin(asmjit::x86::Inst::kIdPmaxud);
        case ZYDIS_MNEMONIC_VPMINSW: return emitPackedBin(asmjit::x86::Inst::kIdPminsw);
        case ZYDIS_MNEMONIC_VPMAXSW: return emitPackedBin(asmjit::x86::Inst::kIdPmaxsw);
        case ZYDIS_MNEMONIC_VPMINUW: return emitPackedBin(asmjit::x86::Inst::kIdPminuw);
        case ZYDIS_MNEMONIC_VPMAXUW: return emitPackedBin(asmjit::x86::Inst::kIdPmaxuw);
        case ZYDIS_MNEMONIC_VPMINUB: return emitPackedBin(asmjit::x86::Inst::kIdPminub);
        case ZYDIS_MNEMONIC_VPMAXUB: return emitPackedBin(asmjit::x86::Inst::kIdPmaxub);
        case ZYDIS_MNEMONIC_VPMINSB: return emitPackedBin(asmjit::x86::Inst::kIdPminsb);
        case ZYDIS_MNEMONIC_VPMAXSB: return emitPackedBin(asmjit::x86::Inst::kIdPmaxsb);
        case ZYDIS_MNEMONIC_VPMADDWD: return emitPackedBin(asmjit::x86::Inst::kIdPmaddwd);
        case ZYDIS_MNEMONIC_VPCMPEQQ: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqq);
        case ZYDIS_MNEMONIC_VPCMPGTQ: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtq);
        case ZYDIS_MNEMONIC_VPSADBW: return emitPackedBin(asmjit::x86::Inst::kIdPsadbw);
        case ZYDIS_MNEMONIC_VPAVGB: return emitPackedBin(asmjit::x86::Inst::kIdPavgb);
        case ZYDIS_MNEMONIC_VPAVGW: return emitPackedBin(asmjit::x86::Inst::kIdPavgw);
        case ZYDIS_MNEMONIC_VPMULHW: return emitPackedBin(asmjit::x86::Inst::kIdPmulhw);
        case ZYDIS_MNEMONIC_VPMULHUW: return emitPackedBin(asmjit::x86::Inst::kIdPmulhuw);
        case ZYDIS_MNEMONIC_VPADDSB: return emitPackedBin(asmjit::x86::Inst::kIdPaddsb);
        case ZYDIS_MNEMONIC_VPADDSW: return emitPackedBin(asmjit::x86::Inst::kIdPaddsw);
        case ZYDIS_MNEMONIC_VPADDUSB: return emitPackedBin(asmjit::x86::Inst::kIdPaddusb);
        case ZYDIS_MNEMONIC_VPADDUSW: return emitPackedBin(asmjit::x86::Inst::kIdPaddusw);
        case ZYDIS_MNEMONIC_VPSUBSB: return emitPackedBin(asmjit::x86::Inst::kIdPsubsb);
        case ZYDIS_MNEMONIC_VPSUBSW: return emitPackedBin(asmjit::x86::Inst::kIdPsubsw);
        case ZYDIS_MNEMONIC_VPSUBUSB: return emitPackedBin(asmjit::x86::Inst::kIdPsubusb);
        case ZYDIS_MNEMONIC_VPSUBUSW: return emitPackedBin(asmjit::x86::Inst::kIdPsubusw);
        case ZYDIS_MNEMONIC_VPCMPEQB: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqb);
        case ZYDIS_MNEMONIC_VPCMPEQW: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqw);
        case ZYDIS_MNEMONIC_VPCMPEQD: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqd);
        case ZYDIS_MNEMONIC_VPCMPGTB: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtb);
        case ZYDIS_MNEMONIC_VPCMPGTW: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtw);
        case ZYDIS_MNEMONIC_VPCMPGTD: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtd);
        // in-lane unpack / pack / misc binary ops (identical per 128-bit lane in AVX/AVX2)
        case ZYDIS_MNEMONIC_VUNPCKLPS: return emitPackedBin(asmjit::x86::Inst::kIdUnpcklps);
        case ZYDIS_MNEMONIC_VUNPCKHPS: return emitPackedBin(asmjit::x86::Inst::kIdUnpckhps);
        case ZYDIS_MNEMONIC_VUNPCKLPD: return emitPackedBin(asmjit::x86::Inst::kIdUnpcklpd);
        case ZYDIS_MNEMONIC_VUNPCKHPD: return emitPackedBin(asmjit::x86::Inst::kIdUnpckhpd);
        case ZYDIS_MNEMONIC_VPUNPCKLBW: return emitPackedBin(asmjit::x86::Inst::kIdPunpcklbw);
        case ZYDIS_MNEMONIC_VPUNPCKLWD: return emitPackedBin(asmjit::x86::Inst::kIdPunpcklwd);
        case ZYDIS_MNEMONIC_VPUNPCKLDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpckldq);
        case ZYDIS_MNEMONIC_VPUNPCKLQDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpcklqdq);
        case ZYDIS_MNEMONIC_VPUNPCKHBW: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhbw);
        case ZYDIS_MNEMONIC_VPUNPCKHWD: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhwd);
        case ZYDIS_MNEMONIC_VPUNPCKHDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhdq);
        case ZYDIS_MNEMONIC_VPUNPCKHQDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhqdq);
        case ZYDIS_MNEMONIC_VPACKSSDW: return emitPackedBin(asmjit::x86::Inst::kIdPackssdw);
        case ZYDIS_MNEMONIC_VPACKUSDW: return emitPackedBin(asmjit::x86::Inst::kIdPackusdw);
        case ZYDIS_MNEMONIC_VPACKSSWB: return emitPackedBin(asmjit::x86::Inst::kIdPacksswb);
        case ZYDIS_MNEMONIC_VPACKUSWB: return emitPackedBin(asmjit::x86::Inst::kIdPackuswb);
        case ZYDIS_MNEMONIC_VPMULLD:  return emitPackedBin(asmjit::x86::Inst::kIdPmulld);
        case ZYDIS_MNEMONIC_VPMULLW:  return emitPackedBin(asmjit::x86::Inst::kIdPmullw);
        case ZYDIS_MNEMONIC_VPSHUFB:  return emitPackedBin(asmjit::x86::Inst::kIdPshufb);
        case ZYDIS_MNEMONIC_VANDPD:   return emitPackedBin(asmjit::x86::Inst::kIdAndpd);
        case ZYDIS_MNEMONIC_VANDNPD:  return emitPackedBin(asmjit::x86::Inst::kIdAndnpd);
        case ZYDIS_MNEMONIC_VORPD:    return emitPackedBin(asmjit::x86::Inst::kIdOrpd);
        case ZYDIS_MNEMONIC_VMAXPD:   return emitPackedBin(asmjit::x86::Inst::kIdMaxpd);
        case ZYDIS_MNEMONIC_VMINPD:   return emitPackedBin(asmjit::x86::Inst::kIdMinpd);
        case ZYDIS_MNEMONIC_VHADDPD:  return emitPackedBin(asmjit::x86::Inst::kIdHaddpd);
        case ZYDIS_MNEMONIC_VHADDPS:  return emitPackedBin(asmjit::x86::Inst::kIdHaddps);
        case ZYDIS_MNEMONIC_VCMPPD:   return emitPackedBin(asmjit::x86::Inst::kIdCmppd, true);
        case ZYDIS_MNEMONIC_VSHUFPD:  return emitPackedBin(asmjit::x86::Inst::kIdShufpd, true, 2, 3);
        case ZYDIS_MNEMONIC_VBLENDPS: return emitPackedBin(asmjit::x86::Inst::kIdBlendps, true, 4, 15);
        case ZYDIS_MNEMONIC_VBLENDPD: return emitPackedBin(asmjit::x86::Inst::kIdBlendpd, true, 2, 3);
        case ZYDIS_MNEMONIC_VPBLENDD: return emitPackedBin(asmjit::x86::Inst::kIdBlendps, true, 4, 15);
        case ZYDIS_MNEMONIC_VPBLENDW: return emitPackedBin(asmjit::x86::Inst::kIdPblendw, true);
		
		case ZYDIS_MNEMONIC_VDPPS:      return emitPackedBin(asmjit::x86::Inst::kIdDpps, true);
        case ZYDIS_MNEMONIC_VDPPD:      return emitPackedBin(asmjit::x86::Inst::kIdDppd, true);
        case ZYDIS_MNEMONIC_VMPSADBW:   return emitPackedBin(asmjit::x86::Inst::kIdMpsadbw, true, 3, 7);
        case ZYDIS_MNEMONIC_VPCLMULQDQ: return emitPackedBin(asmjit::x86::Inst::kIdPclmulqdq, true);
        case ZYDIS_MNEMONIC_VAESENC:     return emitPackedBin(asmjit::x86::Inst::kIdAesenc);
        case ZYDIS_MNEMONIC_VAESENCLAST: return emitPackedBin(asmjit::x86::Inst::kIdAesenclast);
        case ZYDIS_MNEMONIC_VAESDEC:     return emitPackedBin(asmjit::x86::Inst::kIdAesdec);
        case ZYDIS_MNEMONIC_VAESDECLAST: return emitPackedBin(asmjit::x86::Inst::kIdAesdeclast);
		
        default: break;
        }


        // --- unary packed: HIGH first, then LOW (ИСПРАВЛЕННАЯ ВЕРСИЯ) ---
        auto emitPackedUnary = [&](asmjit::InstId sseId, bool hasImm) -> bool {
            if (!op0.isReg()) return false;
            int yd = xmmId(0), y1 = xmmId(1);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());
            bool destYmm = !ops.empty() && is256BitOp(ops[0]);
            bool inPlace = (y1 == yd && y1 >= 0);

            uint8_t immVal = 0;
            if (hasImm) {
                if (op2.isImm()) immVal = (uint8_t)op2.as<asmjit::Imm>().value();
                else if (op3.isImm()) immVal = (uint8_t)op3.as<asmjit::Imm>().value();
            }

            auto doOp = [&](asmjit::x86::Xmm d, asmjit::Operand s) {
                if (hasImm) a.emit(sseId, d, s, asmjit::Imm(immVal));
                else a.emit(sseId, d, s);
                };

            if (destYmm && yd >= 0) {
                if (inPlace) {
                    // 1. Безопасно сохраняем low в скретч ПЕРЕД тем, как затронуть dst
                    emitSaveXmmToScratch(a, dst, 0);

                    // 2. HIGH: читаем верх из тени, обрабатываем, пишем в тень
                    emitLoadYmmHigh(a, yd, dst);
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);

                    // 3. LOW: восстанавливаем low из скретча, обрабатываем, пишем в dst
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOp(dst, dst);
                }
                else {
                    // HIGH: обработка старшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        emitLoadYmmHigh(a, y1, dst);
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); m.addOffset(16);
                        a.movups(dst, m);
                    }
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);

                    // LOW: обработка младшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        doOp(dst, asmjit::x86::xmm(y1));
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                        a.movups(dst, m);                    // SSE memory operands must be 16-byte aligned; VEX ones need not be
                        doOp(dst, dst);
                    }
                }
                return true;
            }

            // 128-bit only
            asmjit::Operand srcOp = op1;
            if (y1 >= 0) srcOp = asmjit::x86::xmm(y1);
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                a.movups(dst, m);
                doOp(dst, dst);
                return true;
            }
            doOp(dst, srcOp);
            return true;
            };



        // Unary packed: rcpps / cvtps2dq / roundps (YMM = dual 128) - ИСПРАВЛЕННАЯ ВЕРСИЯ
        auto emitPackedUnaryInPlace = [&](asmjit::InstId sseId, bool hasImm) -> bool {
            if (!op0.isReg()) return false;
            int yd = xmmId(0), y1 = xmmId(1);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());

            // Надежное извлечение immediate-значения (например, для roundps)
            uint8_t immVal = 0;
            if (hasImm) {
                if (op2.isImm()) immVal = (uint8_t)op2.as<asmjit::Imm>().value();
                else if (op3.isImm()) immVal = (uint8_t)op3.as<asmjit::Imm>().value();
            }

            bool destYmm = !ops.empty() && is256BitOp(ops[0]);
            bool inPlace = (y1 == yd);

            auto doOp = [&](asmjit::x86::Xmm d, asmjit::Operand s) {
                if (hasImm) a.emit(sseId, d, s, asmjit::Imm(immVal));
                else a.emit(sseId, d, s);
                };

            if (destYmm && yd >= 0) {
                if (inPlace) {
                    // Безопасное сохранение низкого регистра, расчет верха через тень, затем расчет низа
                    emitSaveXmmToScratch(a, dst, 0);
                    emitLoadYmmHigh(a, yd, dst);
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOp(dst, dst);
                }
                else {
                    // HIGH: обработка старшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        emitLoadYmmHigh(a, y1, dst);
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); m.addOffset(16);
                        a.movups(dst, m);
                    }
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);

                    // LOW: обработка младшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        doOp(dst, asmjit::x86::xmm(y1));
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                        a.movups(dst, m);                    // misaligned memory is legal for VEX, fatal for legacy SSE
                        doOp(dst, dst);
                    }
                }
                return true;
            }

            // 128-bit only (обычные XMM инструкции без YMM тени)
            asmjit::Operand srcOp = op1;
            if (y1 >= 0) srcOp = asmjit::x86::xmm(y1);
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                a.movups(dst, m);
                doOp(dst, dst);
                return true;
            }
            doOp(dst, srcOp);
            return true;
            };

        if (inst.mnemonic == ZYDIS_MNEMONIC_VRCPPS) return emitPackedUnaryInPlace(asmjit::x86::Inst::kIdRcpps, false);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VCVTPS2DQ) return emitPackedUnaryInPlace(asmjit::x86::Inst::kIdCvtps2dq, false);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VROUNDPS) return emitPackedUnaryInPlace(asmjit::x86::Inst::kIdRoundps, true);

        return EmulateExtra(a, inst, ops, op0, op1, op2, op3);
    }








};

static RuntimeEmitter* g_emitter = nullptr;
static void* g_ymmShadowAllocation = nullptr;

static void ClearCurrentThreadYmmValidMask() noexcept;

static void ClearCurrentThreadYmmValidMaskFast() noexcept {
    if (g_tlsIdx < 64) {
        const DWORD tid = static_cast<DWORD>(__readgsqword(0x48));
        const DWORD ownerTag = (tid >> 2) & (kYmmThreadSlots - 1u);
        const uintptr_t tlsAddress = 0x1480u + static_cast<uintptr_t>(g_tlsIdx) * sizeof(void*);
        auto* block = reinterpret_cast<uint8_t*>(__readgsqword(static_cast<unsigned long>(tlsAddress)));
        if (block && *reinterpret_cast<volatile DWORD*>(block) == ownerTag) {
            auto* validMask = reinterpret_cast<volatile DWORD*>(block + 4);
            if (*validMask != 0)
                *validMask = 0;
            return;
        }
    }
    ClearCurrentThreadYmmValidMask();
}

static void CountFastInt3Dispatch(bool zeroUpper) noexcept {
    static thread_local uint32_t localDispatchHits = 0;
    static thread_local uint32_t localZeroUpperHits = 0;
    if (((++localDispatchHits) & 0xFFu) == 0)
        InterlockedExchangeAdd(&g_int3JitDispatchHits, 256);
    if (zeroUpper && (((++localZeroUpperHits) & 0xFFu) == 0))
        InterlockedExchangeAdd(&g_zeroUpperFastHits, 256);
}

static void CountSuccessfulUdJitDispatch() noexcept {
    if (!g_audioProfile) return;
    static thread_local uint32_t localHits = 0;
    if (((++localHits) & 0x1Fu) == 0)
        InterlockedExchangeAdd(&g_udJitDispatchHits, 32);
}

static void ClearCurrentThreadYmmValidMask() noexcept {
    const DWORD tid = static_cast<DWORD>(__readgsqword(0x48));
    const DWORD ownerTag = (tid >> 2) & (kYmmThreadSlots - 1u);
    uint8_t* block = nullptr;

    if (g_tlsIdx < 64) {
        const uintptr_t tlsAddress = 0x1480u + static_cast<uintptr_t>(g_tlsIdx) * sizeof(void*);
        block = reinterpret_cast<uint8_t*>(__readgsqword(static_cast<unsigned long>(tlsAddress)));
        if (block && *reinterpret_cast<volatile DWORD*>(block) != ownerTag)
            block = nullptr;
    }

    if (!block && g_ymmShadowAllocation) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(g_ymmShadowAllocation);
        uintptr_t index = ownerTag & (kYmmThreadSlots - 1u);
        for (DWORD probe = 0; probe < 4; ++probe, ++index) {
            uint8_t* candidate = reinterpret_cast<uint8_t*>(base + index * kYmmBlockBytes);
            const DWORD currentOwner = static_cast<DWORD>(InterlockedCompareExchange(
                reinterpret_cast<volatile LONG*>(candidate), 0, 0));
            if (currentOwner == ownerTag) {
                block = candidate;
                break;
            }
            if (currentOwner == 0)
                break;
        }
    }

    if (block)
        InterlockedExchange(reinterpret_cast<volatile LONG*>(block + 4), 0);
}
static constexpr DWORD kYmmShadowBytes = kYmmBlockBytes * (kYmmThreadSlots + 4u);
static constexpr DWORD kRuntimeHelperOffset = (kYmmShadowBytes + 4095u) & ~4095u;
static constexpr DWORD kRuntimeHelperBytes = 4096;
static constexpr DWORD kRuntimeAllocationBytes = kRuntimeHelperOffset + kRuntimeHelperBytes;

static bool IsHostIsaLoweringSupported(const ZydisDecodedInstruction& in) noexcept {
    // Gate every VEX-to-legacy lowering whose emitted instruction requires
    // an ISA extension newer than the Windows x64 SSE2 baseline.
    switch (in.mnemonic) {
    // SSE3 lowerings.
    case ZYDIS_MNEMONIC_VADDSUBPS:
    case ZYDIS_MNEMONIC_VADDSUBPD:
    case ZYDIS_MNEMONIC_VHADDPS:
    case ZYDIS_MNEMONIC_VHADDPD:
    case ZYDIS_MNEMONIC_VHSUBPS:
    case ZYDIS_MNEMONIC_VHSUBPD:
    case ZYDIS_MNEMONIC_VMOVDDUP:
    case ZYDIS_MNEMONIC_VMOVSHDUP:
    case ZYDIS_MNEMONIC_VMOVSLDUP:
        return !g_forceSse2Baseline && g_hostSse3 && !g_forceSse3Fallback;

    // SSSE3 lowerings.
    case ZYDIS_MNEMONIC_VPABSB:
    case ZYDIS_MNEMONIC_VPABSW:
    case ZYDIS_MNEMONIC_VPABSD:
    case ZYDIS_MNEMONIC_VPSHUFB:
    case ZYDIS_MNEMONIC_VPALIGNR:
    case ZYDIS_MNEMONIC_VPHADDW:
    case ZYDIS_MNEMONIC_VPHADDD:
    case ZYDIS_MNEMONIC_VPHADDSW:
    case ZYDIS_MNEMONIC_VPHSUBW:
    case ZYDIS_MNEMONIC_VPHSUBD:
    case ZYDIS_MNEMONIC_VPHSUBSW:
    case ZYDIS_MNEMONIC_VPMADDUBSW:
    case ZYDIS_MNEMONIC_VPMULHRSW:
    case ZYDIS_MNEMONIC_VPSIGNB:
    case ZYDIS_MNEMONIC_VPSIGNW:
    case ZYDIS_MNEMONIC_VPSIGND:
        return !g_forceSse2Baseline && g_hostSsse3 && !g_forceSsse3Fallback;

    // SSE4.2 packed compare. This is not a string-compare instruction, so
    // ForceSse42Fallback (which targets PCMPxSTRx only) must not affect it.
    case ZYDIS_MNEMONIC_VPCMPGTQ:
        return !g_forceSse2Baseline && g_hostSse42;

    // SSE4.2 string-compare instructions.
    case ZYDIS_MNEMONIC_VPCMPISTRI:
    case ZYDIS_MNEMONIC_VPCMPESTRI:
    case ZYDIS_MNEMONIC_VPCMPISTRM:
    case ZYDIS_MNEMONIC_VPCMPESTRM:
        return !g_forceSse2Baseline && g_hostSse42 && !g_forceSse42Fallback;

    // SSE4.1 lowerings. Keep this list aligned with the corresponding
    // legacy SSE instructions emitted by EmitInstrCore/EmulateExtra.
    case ZYDIS_MNEMONIC_VPTEST:
    case ZYDIS_MNEMONIC_VTESTPS:
    case ZYDIS_MNEMONIC_VTESTPD:
    case ZYDIS_MNEMONIC_VROUNDPS:
    case ZYDIS_MNEMONIC_VROUNDPD:
    case ZYDIS_MNEMONIC_VROUNDSS:
    case ZYDIS_MNEMONIC_VROUNDSD:
    case ZYDIS_MNEMONIC_VPBLENDD:
    case ZYDIS_MNEMONIC_VPBLENDW:
    case ZYDIS_MNEMONIC_VBLENDPS:
    case ZYDIS_MNEMONIC_VBLENDPD:
    case ZYDIS_MNEMONIC_VBLENDVPS:
    case ZYDIS_MNEMONIC_VBLENDVPD:
    case ZYDIS_MNEMONIC_VPBLENDVB:
    case ZYDIS_MNEMONIC_VPACKUSDW:
    case ZYDIS_MNEMONIC_VPMULLD:
    case ZYDIS_MNEMONIC_VPMULDQ:
    case ZYDIS_MNEMONIC_VPMINSD:
    case ZYDIS_MNEMONIC_VPMAXSD:
    case ZYDIS_MNEMONIC_VPMINUD:
    case ZYDIS_MNEMONIC_VPMAXUD:
    case ZYDIS_MNEMONIC_VPMINUW:
    case ZYDIS_MNEMONIC_VPMAXUW:
    case ZYDIS_MNEMONIC_VPMINSB:
    case ZYDIS_MNEMONIC_VPMAXSB:
    case ZYDIS_MNEMONIC_VPCMPEQQ:
    case ZYDIS_MNEMONIC_VPMOVZXBW:
    case ZYDIS_MNEMONIC_VPMOVZXBD:
    case ZYDIS_MNEMONIC_VPMOVZXWD:
    case ZYDIS_MNEMONIC_VPMOVZXWQ:
    case ZYDIS_MNEMONIC_VPMOVZXDQ:
    case ZYDIS_MNEMONIC_VPMOVSXBW:
    case ZYDIS_MNEMONIC_VPMOVSXBD:
    case ZYDIS_MNEMONIC_VPMOVSXWD:
    case ZYDIS_MNEMONIC_VPMOVSXWQ:
    case ZYDIS_MNEMONIC_VPMOVSXDQ:
    case ZYDIS_MNEMONIC_VPEXTRB:
    case ZYDIS_MNEMONIC_VPEXTRD:
    case ZYDIS_MNEMONIC_VPEXTRQ:
    case ZYDIS_MNEMONIC_VEXTRACTPS:
    case ZYDIS_MNEMONIC_VPINSRB:
    case ZYDIS_MNEMONIC_VPINSRD:
    case ZYDIS_MNEMONIC_VPINSRQ:
    case ZYDIS_MNEMONIC_VINSERTPS:
    case ZYDIS_MNEMONIC_VPMOVZXBQ:
    case ZYDIS_MNEMONIC_VPMOVSXBQ:
    case ZYDIS_MNEMONIC_VPHMINPOSUW:
    case ZYDIS_MNEMONIC_VDPPS:
    case ZYDIS_MNEMONIC_VDPPD:
    case ZYDIS_MNEMONIC_VMPSADBW:
        return !g_forceSse2Baseline && g_hostSse41;

    // AES-NI and PCLMULQDQ are independent extensions. They are also
    // checked in IsSupportedRuntimeTarget; keep the ISA gate self-contained
    // so the native-lowering decision cannot accidentally bypass them.
    case ZYDIS_MNEMONIC_VAESENC:
    case ZYDIS_MNEMONIC_VAESENCLAST:
    case ZYDIS_MNEMONIC_VAESDEC:
    case ZYDIS_MNEMONIC_VAESDECLAST:
    case ZYDIS_MNEMONIC_VAESIMC:
    case ZYDIS_MNEMONIC_VAESKEYGENASSIST:
        return !g_forceSse2Baseline && g_hostAes;
    case ZYDIS_MNEMONIC_VPCLMULQDQ:
        return !g_forceSse2Baseline && g_hostClmul;

    default:
        // The remaining implemented AVX/AVX2 operations are lowered by the
        // software emitter to SSE2 operations (or scalar/GPR sequences).
        // New extension-specific mnemonics must be added to an explicit gate
        // above before being added to the emitter.
        return true;
    }
}


static bool IsEmulatedLegacy(const ZydisDecodedInstruction& in) noexcept {
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_LEGACY) return false;
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_MOVBE:
    case ZYDIS_MNEMONIC_TZCNT:
    case ZYDIS_MNEMONIC_LZCNT:
    case ZYDIS_MNEMONIC_PEXT:
    case ZYDIS_MNEMONIC_ANDN:
    case ZYDIS_MNEMONIC_BLSI:
    case ZYDIS_MNEMONIC_BLSR:
    case ZYDIS_MNEMONIC_BLSMSK:
    case ZYDIS_MNEMONIC_BEXTR:
        return true;
    default:
        return false;
    }
}


static bool HasYmmOperand(const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops) noexcept {
    if (!ops) return false;
    for (size_t i = 0; i < in.operand_count_visible; ++i) {
        const ZydisDecodedOperand& op = ops[i];
        if (op.type == ZYDIS_OPERAND_TYPE_REGISTER &&
            op.reg.value >= ZYDIS_REGISTER_YMM0 && op.reg.value <= ZYDIS_REGISTER_YMM15)
            return true;
        if (op.type == ZYDIS_OPERAND_TYPE_MEMORY && (op.size == 256 || op.size == 32))
            return true;
    }
    return false;
}

static bool IsFmaInstruction(ZydisMnemonic mnemonic) noexcept {
    const char* name = ZydisMnemonicGetString(mnemonic);
    if (!name) return false;
    return (name[0] == 'V' || name[0] == 'v') &&
        (((name[1] == 'F' || name[1] == 'f') && (name[2] == 'M' || name[2] == 'm')) ||
         ((name[1] == 'F' || name[1] == 'f') && (name[2] == 'N' || name[2] == 'n') &&
          (name[3] == 'M' || name[3] == 'm')));
}

static bool IsAvx2OnlyInstruction(ZydisMnemonic m) noexcept {
    switch (m) {
    case ZYDIS_MNEMONIC_VPERMD:
    case ZYDIS_MNEMONIC_VPERMPS:
    case ZYDIS_MNEMONIC_VPERMQ:
    case ZYDIS_MNEMONIC_VPERMPD:
    case ZYDIS_MNEMONIC_VPSLLVD:
    case ZYDIS_MNEMONIC_VPSLLVQ:
    case ZYDIS_MNEMONIC_VPSRLVD:
    case ZYDIS_MNEMONIC_VPSRLVQ:
    case ZYDIS_MNEMONIC_VPSRAVD:
    case ZYDIS_MNEMONIC_VPMASKMOVD:
    case ZYDIS_MNEMONIC_VPMASKMOVQ:
    case ZYDIS_MNEMONIC_VPGATHERDD:
    case ZYDIS_MNEMONIC_VPGATHERQD:
    case ZYDIS_MNEMONIC_VPGATHERDQ:
    case ZYDIS_MNEMONIC_VPGATHERQQ:
    case ZYDIS_MNEMONIC_VGATHERDPS:
    case ZYDIS_MNEMONIC_VGATHERQPS:
    case ZYDIS_MNEMONIC_VGATHERDPD:
    case ZYDIS_MNEMONIC_VGATHERQPD:
    case ZYDIS_MNEMONIC_VPBROADCASTB:
    case ZYDIS_MNEMONIC_VPBROADCASTW:
    case ZYDIS_MNEMONIC_VPBROADCASTD:
    case ZYDIS_MNEMONIC_VPBROADCASTQ:
    case ZYDIS_MNEMONIC_VINSERTI128:
    case ZYDIS_MNEMONIC_VEXTRACTI128:
    case ZYDIS_MNEMONIC_VPERM2I128:
        return true;
    default:
        return false;
    }
}

static bool IsHostNativeInstruction(const ZydisDecodedInstruction& in,
    const ZydisDecodedOperand* ops) noexcept {
    // BMI instructions use VEX encodings, but their execution does not require
    // AVX state management (OSXSAVE/XCR0). Gate them by their own CPUID bits
    // before applying the generic AVX/OS-state check below.
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_MOVBE:
        return g_hostMovbe && !g_forceSse2Baseline;

    // BMI1. TZCNT is encoded as legacy; the remaining instructions use VEX.
    case ZYDIS_MNEMONIC_TZCNT:
    case ZYDIS_MNEMONIC_ANDN:
    case ZYDIS_MNEMONIC_BLSI:
    case ZYDIS_MNEMONIC_BLSR:
    case ZYDIS_MNEMONIC_BLSMSK:
    case ZYDIS_MNEMONIC_BEXTR:
        return g_hostBmi1 && !g_forceSse2Baseline;

    // BMI2. These are VEX-encoded but independent of AVX OS-state support.
    case ZYDIS_MNEMONIC_BZHI:
    case ZYDIS_MNEMONIC_MULX:
    case ZYDIS_MNEMONIC_PDEP:
    case ZYDIS_MNEMONIC_PEXT:
    case ZYDIS_MNEMONIC_RORX:
    case ZYDIS_MNEMONIC_SARX:
    case ZYDIS_MNEMONIC_SHLX:
    case ZYDIS_MNEMONIC_SHRX:
        return g_hostBmi2 && !g_forceSse2Baseline;

    // LZCNT (ABM on AMD) has its own extended-CPUID feature bit.
    case ZYDIS_MNEMONIC_LZCNT:
        return g_hostLzcnt && !g_forceSse2Baseline;
    default:
        break;
    }

    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || !g_hostAvx)
        return false;
    if (g_forceSse2Baseline)
        return false;

    if (IsFmaInstruction(in.mnemonic)) return g_hostFma;
    if (in.mnemonic == ZYDIS_MNEMONIC_VCVTPH2PS ||
        in.mnemonic == ZYDIS_MNEMONIC_VCVTPS2PH) return g_hostF16c;

    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_VAESENC:
    case ZYDIS_MNEMONIC_VAESENCLAST:
    case ZYDIS_MNEMONIC_VAESDEC:
    case ZYDIS_MNEMONIC_VAESDECLAST:
    case ZYDIS_MNEMONIC_VAESIMC:
    case ZYDIS_MNEMONIC_VAESKEYGENASSIST:
        return g_hostAes;
    case ZYDIS_MNEMONIC_VPCLMULQDQ:
        return g_hostClmul;
    default:
        break;
    }

    if (IsAvx2OnlyInstruction(in.mnemonic)) return g_hostAvx2;
    if (in.mnemonic == ZYDIS_MNEMONIC_VMPSADBW && HasYmmOperand(in, ops))
        return g_hostAvx2;

    const char* name = ZydisMnemonicGetString(in.mnemonic);
    const bool packedIntegerYmm = HasYmmOperand(in, ops) && name &&
        (name[0] == 'V' || name[0] == 'v') && (name[1] == 'P' || name[1] == 'p');
    if (packedIntegerYmm && in.mnemonic != ZYDIS_MNEMONIC_VPCLMULQDQ)
        return g_hostAvx2 && IsHostIsaLoweringSupported(in);

    return IsHostIsaLoweringSupported(in);
}

static bool IsSupportedRuntimeTarget(const ZydisDecodedInstruction& in) {
    if (in.mnemonic == ZYDIS_MNEMONIC_XGETBV) return true;

    // Legacy-encoded instructions that old CPUs lack and that we emulate (MOVBE).
    if (IsEmulatedLegacy(in)) return g_emitter && g_emitter->IsTargetInstruction(in);

    // Gather uses a dedicated CONTEXT fallback. Do not send it through the old
    // generated scalar loop: that loop cannot commit each completed lane before a fault.
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_VGATHERDPS: case ZYDIS_MNEMONIC_VGATHERQPS:
    case ZYDIS_MNEMONIC_VGATHERDPD: case ZYDIS_MNEMONIC_VGATHERQPD:
    case ZYDIS_MNEMONIC_VPGATHERDD: case ZYDIS_MNEMONIC_VPGATHERQD:
    case ZYDIS_MNEMONIC_VPGATHERDQ: case ZYDIS_MNEMONIC_VPGATHERQQ:
        return false;
    default:
        break;
    }

    // Windows x64 requires SSE2. EVEX/XOP are deliberately excluded.
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX) return false;
    // Crypto opcodes use native SSE instructions when available. If absent, the
    // target gate leaves them for the software VEH fallback below.
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_VAESENC: case ZYDIS_MNEMONIC_VAESENCLAST: case ZYDIS_MNEMONIC_VAESDEC:
    case ZYDIS_MNEMONIC_VAESDECLAST: case ZYDIS_MNEMONIC_VAESIMC: case ZYDIS_MNEMONIC_VAESKEYGENASSIST:
        if (g_forceSse2Baseline || !g_hostAes) return false; break;
    case ZYDIS_MNEMONIC_VPCLMULQDQ:
        if (g_forceSse2Baseline || !g_hostClmul) return false; break;
    default: break;
    }
    if (!IsHostIsaLoweringSupported(in)) return false;
    return g_emitter && g_emitter->IsTargetInstruction(in);
}

static bool DecodeAt(const uint8_t* p, size_t available,
                     ZydisDecodedInstruction& inst,
                     ZydisDecodedOperand* ops) noexcept {
    ZydisDecoder decoder;
    ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    return ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, p, available, &inst, ops));
}

static bool IsBaselinePaddingMnemonic(ZydisMnemonic m) noexcept {
    // Padding is copied byte-for-byte into the trampoline. Keep this whitelist
    // deliberately narrow: it must never smuggle a non-SSE2 instruction into
    // an SSE2-only host while extending a short detour span to five bytes.
    switch (m) {
    case ZYDIS_MNEMONIC_NOP:
    case ZYDIS_MNEMONIC_MOV: case ZYDIS_MNEMONIC_MOVZX: case ZYDIS_MNEMONIC_MOVSX:
    case ZYDIS_MNEMONIC_LEA:
    case ZYDIS_MNEMONIC_ADD: case ZYDIS_MNEMONIC_SUB:
    case ZYDIS_MNEMONIC_CMP: case ZYDIS_MNEMONIC_TEST:
    case ZYDIS_MNEMONIC_AND: case ZYDIS_MNEMONIC_OR: case ZYDIS_MNEMONIC_XOR:
    case ZYDIS_MNEMONIC_PUSH: case ZYDIS_MNEMONIC_POP:
    case ZYDIS_MNEMONIC_MOVAPS: case ZYDIS_MNEMONIC_MOVUPS:
    case ZYDIS_MNEMONIC_MOVDQA: case ZYDIS_MNEMONIC_MOVDQU:
    case ZYDIS_MNEMONIC_MOVSS: case ZYDIS_MNEMONIC_MOVSD:
    case ZYDIS_MNEMONIC_MOVD: case ZYDIS_MNEMONIC_MOVQ:
    case ZYDIS_MNEMONIC_ADDPS: case ZYDIS_MNEMONIC_ADDPD:
    case ZYDIS_MNEMONIC_ADDSS: case ZYDIS_MNEMONIC_ADDSD:
    case ZYDIS_MNEMONIC_SUBPS: case ZYDIS_MNEMONIC_SUBPD:
    case ZYDIS_MNEMONIC_SUBSS: case ZYDIS_MNEMONIC_SUBSD:
    case ZYDIS_MNEMONIC_MULPS: case ZYDIS_MNEMONIC_MULPD:
    case ZYDIS_MNEMONIC_MULSS: case ZYDIS_MNEMONIC_MULSD:
    case ZYDIS_MNEMONIC_DIVPS: case ZYDIS_MNEMONIC_DIVPD:
    case ZYDIS_MNEMONIC_DIVSS: case ZYDIS_MNEMONIC_DIVSD:
    case ZYDIS_MNEMONIC_XORPS: case ZYDIS_MNEMONIC_XORPD:
    case ZYDIS_MNEMONIC_ANDPS: case ZYDIS_MNEMONIC_ANDPD:
    case ZYDIS_MNEMONIC_ORPS: case ZYDIS_MNEMONIC_ORPD:
    case ZYDIS_MNEMONIC_PAND: case ZYDIS_MNEMONIC_POR: case ZYDIS_MNEMONIC_PXOR:
    case ZYDIS_MNEMONIC_PADDD: case ZYDIS_MNEMONIC_PADDQ:
    case ZYDIS_MNEMONIC_PSUBD: case ZYDIS_MNEMONIC_PSUBQ:
    case ZYDIS_MNEMONIC_SHUFPS: case ZYDIS_MNEMONIC_SHUFPD:
    case ZYDIS_MNEMONIC_PSHUFD:
        return true;
    default:
        return false;
    }
}

static bool IsRipRelative(const ZydisDecodedOperand* ops, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i)
        if (ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[i].mem.base == ZYDIS_REGISTER_RIP) return true;
    return false;
}

static bool IsSafePadding(const ZydisDecodedInstruction& in,
                          const ZydisDecodedOperand* ops) noexcept {
    if (in.meta.branch_type != ZYDIS_BRANCH_TYPE_NONE) return false;
    if (IsRipRelative(ops, in.operand_count_visible)) return false;
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_LEGACY) return false;
    return IsBaselinePaddingMnemonic(in.mnemonic);
}

static void* AllocateNear(uintptr_t target, size_t bytes, DWORD protect = PAGE_READWRITE) noexcept {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uintptr_t gran = si.dwAllocationGranularity;
    const uintptr_t base = target & ~(gran - 1);
    constexpr uintptr_t kMaxDistance = 0x70000000ull;
    for (uintptr_t delta = 0; delta < kMaxDistance; delta += gran) {
        const uintptr_t candidates[2] = { base + delta, base > delta ? base - delta : 0 };
        for (uintptr_t candidate : candidates) {
            if (!candidate) continue;
            if (candidate > target + kMaxDistance || candidate + bytes < candidate) continue;
            void* p = VirtualAlloc(reinterpret_cast<void*>(candidate), bytes,
                                   MEM_RESERVE | MEM_COMMIT, protect);
            if (p) {
                const intptr_t distance = reinterpret_cast<intptr_t>(p) - static_cast<intptr_t>(target);
                if (distance >= INT32_MIN && distance <= INT32_MAX) return p;
                VirtualFree(p, 0, MEM_RELEASE);
            }
        }
    }
    return nullptr;
}
////////////////////////////////////////////////////////////////////////////////////////////////////////

// ---------------------------------------------------------------------------------------------
// SEH unwind info for JIT slabs: tells Windows that slab code consists of leaf trampolines.
// Without this, any C++ exception or __try/__except in game code crashes the process on unwind.
// ---------------------------------------------------------------------------------------------
#pragma pack(push, 1)
struct SlabUnwindHeader {
    uint8_t versionAndFlags;       // 1 = UNWIND_VERSION 1, no flags
    uint8_t sizeOfProlog;          // 0
    uint8_t countOfCodes;          // 0 (leaf function)
    uint8_t frameRegisterAndOffset;// 0
    RUNTIME_FUNCTION rf;
};
#pragma pack(pop)

static void RegisterSlabUnwind(Slab* slab) noexcept {
    if (!slab || slab->size < sizeof(SlabUnwindHeader)) return;

    auto* hdr = reinterpret_cast<SlabUnwindHeader*>(slab->base);
    hdr->versionAndFlags = 1;
    hdr->sizeOfProlog = 0;
    hdr->countOfCodes = 0;
    hdr->frameRegisterAndOffset = 0;

    // Описываем весь остаток слэба как одну leaf-функцию (RSP восстанавливается симметрично)
    hdr->rf.BeginAddress = static_cast<DWORD>(sizeof(SlabUnwindHeader));
    hdr->rf.EndAddress   = static_cast<DWORD>(slab->size);
    hdr->rf.UnwindData   = 0; // Смещение на 4-байтный UNWIND_INFO в начале слэба

    RtlAddFunctionTable(&hdr->rf, 1, reinterpret_cast<DWORD64>(slab->base));
}

static bool InitializeBmiAvRelayReadStub() noexcept {
    if (g_bmiAvRelayReadStub) return true;

    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const size_t bytes = si.dwPageSize ? static_cast<size_t>(si.dwPageSize) : 4096u;
    uintptr_t anchor = reinterpret_cast<uintptr_t>(g_self);
    if (!anchor) anchor = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    if (!anchor) return false;

    void* allocation = AllocateNear(anchor, bytes, PAGE_EXECUTE_READWRITE);
    if (!allocation) return false;

    // The bridge now unwinds the original wrapper with RtlVirtualUnwind and
    // positions RSP at the caller's return slot. The relay must therefore be
    // a true leaf: do not assume a fixed 40-byte MASM frame, because wrappers
    // may also push RBP/R12/R13 or reserve a larger local frame.
    // MOV AL,[RAX]; INT3 (fail-safe if the inaccessible byte is readable).
    auto* code = static_cast<uint8_t*>(allocation) + 32;
    code[0] = 0x8A;
    code[1] = 0x00;
    code[2] = 0xCC;
    FlushInstructionCache(GetCurrentProcess(), code, 3);

    g_bmiAvRelayAllocation = allocation;
    g_bmiAvRelayReadStub = code;
    return true;
}






////////////////////////////////////////////////////////////////////////////////////////////////////////
constexpr size_t kSlabBytes = 8u << 20;
static Slab* FindSlab(uintptr_t site, size_t need) {
    constexpr intptr_t kLimit = 0x7FF00000;
    for (auto& sl : g_slabs) {
        if (sl.size - sl.used < need) continue;
        const intptr_t d1 = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(sl.base)) - static_cast<intptr_t>(site);
        const intptr_t d2 = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(sl.base + sl.size)) - static_cast<intptr_t>(site);
        if (d1 > -kLimit && d1 < kLimit && d2 > -kLimit && d2 < kLimit) return &sl;
    }
    void* p = AllocateNear(site, kSlabBytes, PAGE_EXECUTE_READWRITE);
    if (!p) return nullptr;
    // Резервируем первые байты слэба под заголовок UNWIND_INFO
    g_slabs.push_back(Slab{ static_cast<uint8_t*>(p), kSlabBytes, sizeof(SlabUnwindHeader) });
    Slab* newSlab = &g_slabs.back();
    RegisterSlabUnwind(newSlab);
    return newSlab;
}

struct SuspendedThreads {
    std::vector<HANDLE> handles;
    bool ok{ true };
    ~SuspendedThreads() { ResumeAll(); }
    void ResumeAll() noexcept {
        for (HANDLE h : handles) {
            ResumeThread(h);
            CloseHandle(h);
        }
        handles.clear();
    }
};

static bool SuspendPeerThreads(uint8_t* patchSite, size_t patchLength,
                               SuspendedThreads& suspended,
                               const void* secondRegion = nullptr,
                               size_t secondLength = 0) {
    const DWORD pid = GetCurrentProcessId();
    const DWORD selfTid = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    if (!Thread32First(snap, &te)) {
        CloseHandle(snap);
        return false;
    }

    // Count first and reserve before suspending anybody. A vector reallocation while
    // another thread is suspended could deadlock if that thread owns the CRT heap lock.
    size_t peerCount = 0;
    do {
        if (te.th32OwnerProcessID == pid && te.th32ThreadID != selfTid) ++peerCount;
    } while (Thread32Next(snap, &te));
    try {
        suspended.handles.reserve(peerCount);
    }
    catch (...) {
        CloseHandle(snap);
        return false;
    }

    te = {};
    te.dwSize = sizeof(te);
    bool ok = Thread32First(snap, &te) != FALSE;
    if (ok) {
        do {
            if (te.th32OwnerProcessID != pid || te.th32ThreadID == selfTid) continue;
            HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                                   THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
            if (!th) { ok = false; break; }
            if (SuspendThread(th) == static_cast<DWORD>(-1)) {
                CloseHandle(th); ok = false; break;
            }
            // Capacity was reserved from this immutable thread snapshot above.
            suspended.handles.push_back(th);
            CONTEXT c{};
            c.ContextFlags = CONTEXT_CONTROL;
            if (!GetThreadContext(th, &c)) { ok = false; break; }
            const uintptr_t ip = static_cast<uintptr_t>(c.Rip);
            const uintptr_t lo = reinterpret_cast<uintptr_t>(patchSite);
            if (ip >= lo && ip - lo < patchLength) { ok = false; break; }
            if (secondRegion && secondLength) {
                const uintptr_t secondLo = reinterpret_cast<uintptr_t>(secondRegion);
                if (ip >= secondLo && ip - secondLo < secondLength) { ok = false; break; }
            }
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    return ok;
}

static size_t ReadableSpan(const uint8_t* p, size_t maxBytes) noexcept {
    size_t total = 0;
    const uint8_t* cur = p;
    while (total < maxBytes) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(cur, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) break;
        const uint8_t* regionEnd = static_cast<const uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;
        total += static_cast<size_t>(regionEnd - cur);
        cur = regionEnd;
    }
    return std::min(total, maxBytes);
}




struct JitErr : asmjit::ErrorHandler {
    bool failed = false;
    void handleError(asmjit::Error, const char*, asmjit::BaseEmitter*) override { failed = true; }
};



static bool PatchOne(uint8_t* site, size_t& patchedLength, void*& trampoline,
                     size_t& trampolineAllocation, const uint8_t* decodeBytes = nullptr,
                     size_t decodeSize = 0) {
    ZydisDecodedInstruction first{};
    ZydisDecodedOperand firstOps[ZYDIS_MAX_OPERAND_COUNT]{};
    // Readable bytes from the faulting address. This MUST span several memory regions: every VirtualProtect we do
    // (patched pages become RWX, neighbours stay RX) splits the address space, and an AVX instruction that
    // straddles such a boundary was cut off and then "could not be decoded".
    const uint8_t* source = decodeBytes ? decodeBytes : site;
    const size_t available = decodeBytes ? std::min<size_t>(decodeSize, kMaxStolen)
                                         : ReadableSpan(site, kMaxStolen);
    if (available == 0) {
        SetStatus(ERROR_INVALID_ADDRESS, "faulting instruction is not readable committed memory");
        return false;
    }
    if (!DecodeAt(source, available, first, firstOps)) {
        char hex[64]{};
        for (int i = 0; i < 16 && i < static_cast<int>(available); ++i) sprintf_s(hex + i * 3, 4, "%02X ", source[i]);
        Log("UNDECODABLE #UD at RVA 0x%llX, bytes: %s\r\n",
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(site) - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))), hex);
        for (int k = 1; k < 16; ++k) {            // did execution land inside the bytes we overwrote with a JMP?
            auto it = g_sites.find(reinterpret_cast<uintptr_t>(site) - k);
            if (it != g_sites.end() && it->second.length > static_cast<uint32_t>(k))
                Log("  -> %d bytes INSIDE translated site RVA 0x%llX (stolen len %u, padded=%d, patched=%d): a branch jumped into the middle of a patched region\r\n",
                    k, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(site) - k - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))),
                    it->second.length, it->second.padded, it->second.patched);
        }
        SetStatus(ERROR_BAD_FORMAT, "Zydis could not decode the faulting instruction");
        return false;
    }
    if (!IsSupportedRuntimeTarget(first)) {
        InterlockedIncrement(&g_unsupported);
        const char* name = ZydisMnemonicGetString(first.mnemonic);
        char msg[256]{};
        sprintf_s(msg, "unsupported instruction at %p: %s (encoding=%u, visible_operands=%u)",
                  site, name ? name : "?", static_cast<unsigned>(first.encoding),
                  static_cast<unsigned>(first.operand_count_visible));
        SetStatus(ERROR_NOT_SUPPORTED, msg);
        return false;
    }

    // CHANGED: instructions that must go through the emitter (VEX + emulated legacy such as MOVBE)
    auto Translatable = [](const ZydisDecodedInstruction& in) noexcept {
        return in.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX || IsEmulatedLegacy(in);
    };

    std::vector<uint8_t> stolen;
    std::vector<std::pair<ZydisDecodedInstruction, std::vector<ZydisDecodedOperand>>> padding;
    stolen.insert(stolen.end(), source, source + first.length);
    size_t cursor = first.length;
    bool canPatch = true;
    bool vzeroLoopTail = false;
    bool vzeroRetTail = false;
    bool vzeroRetBoundaryElide = false;
    uintptr_t vzeroLoopTarget = 0;

    // The hot DSP/compiler pattern in the current Wwise build is:
    //   VZEROUPPER (3 bytes); CLC (1 byte); JA rel8 (2 bytes)
    // Steal all six bytes and re-emit the conditional branch with a relocated target.
    // This converts a per-iteration INT3/VEH into a normal rel32 JMP to the fast TLS trampoline.
    if (!g_hostAvx && first.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER && first.length == 3 &&
        cursor < available) {
        ZydisDecodedInstruction clcInst{};
        ZydisDecodedOperand clcOps[ZYDIS_MAX_OPERAND_COUNT]{};
        if (DecodeAt(source + cursor, available - cursor, clcInst, clcOps) &&
            clcInst.mnemonic == ZYDIS_MNEMONIC_CLC && clcInst.length == 1 &&
            cursor + clcInst.length < available) {
            ZydisDecodedInstruction branchInst{};
            ZydisDecodedOperand branchOps[ZYDIS_MAX_OPERAND_COUNT]{};
            if (DecodeAt(source + cursor + clcInst.length,
                available - cursor - clcInst.length, branchInst, branchOps) &&
                branchInst.mnemonic == ZYDIS_MNEMONIC_JNBE && branchInst.length == 2 &&
                branchInst.operand_count_visible > 0 &&
                branchOps[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE && branchOps[0].imm.is_relative) {
                ZyanU64 absoluteTarget = 0;
                const uintptr_t branchAddress = reinterpret_cast<uintptr_t>(site) + cursor + clcInst.length;
                const size_t totalTail = static_cast<size_t>(first.length) + clcInst.length + branchInst.length;
                if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&branchInst, &branchOps[0], branchAddress, &absoluteTarget)) &&
                    absoluteTarget <= UINTPTR_MAX &&
                    (absoluteTarget < reinterpret_cast<uintptr_t>(site) ||
                        absoluteTarget >= reinterpret_cast<uintptr_t>(site) + totalTail)) {
                    std::vector<ZydisDecodedOperand> clcVector(clcOps, clcOps + clcInst.operand_count_visible);
                    std::vector<ZydisDecodedOperand> branchVector(branchOps, branchOps + branchInst.operand_count_visible);
                    padding.emplace_back(clcInst, std::move(clcVector));
                    padding.emplace_back(branchInst, std::move(branchVector));
                    stolen.insert(stolen.end(), source + cursor,
                        source + cursor + clcInst.length + branchInst.length);
                    cursor += clcInst.length + branchInst.length;
                    vzeroLoopTarget = static_cast<uintptr_t>(absoluteTarget);
                    vzeroLoopTail = true;
                }
            }
        }
    }

    // Win64 ABI fast path: the upper halves of YMM0-YMM15 are volatile across calls.
    // If VZEROUPPER is immediately followed by a plain one-byte RET, clearing the
    // virtual upper lanes at this return boundary is not required for caller correctness.
    // Replace only the exact 3-byte VZEROUPPER with NOPs; leave RET and following bytes intact.
    // This avoids a permanent INT3/VEH at frequently executed DSP leaf-function returns.
    if (!vzeroLoopTail && g_elideVZeroUpperAtRet && !g_hostAvx &&
        first.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER && first.length == 3 && cursor < available) {
        ZydisDecodedInstruction retInst{};
        ZydisDecodedOperand retOps[ZYDIS_MAX_OPERAND_COUNT]{};
        if (DecodeAt(source + cursor, available - cursor, retInst, retOps) &&
            retInst.mnemonic == ZYDIS_MNEMONIC_RET && retInst.length == 1) {
            vzeroRetBoundaryElide = true;
            canPatch = false;
        }
    }

    // Legacy Wwise leaf-function epilogue path retained as a fallback when
    // ElideVZeroUpperAtRet=0: VZEROUPPER; RET; alignment NOP.
    if (!vzeroLoopTail && !vzeroRetBoundaryElide && !g_hostAvx &&
        first.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER && first.length == 3 && cursor < available) {
        ZydisDecodedInstruction retInst{};
        ZydisDecodedOperand retOps[ZYDIS_MAX_OPERAND_COUNT]{};
        if (DecodeAt(source + cursor, available - cursor, retInst, retOps) &&
            retInst.mnemonic == ZYDIS_MNEMONIC_RET && retInst.length == 1 &&
            cursor + retInst.length < available) {
            const size_t padOffset = cursor + retInst.length;
            ZydisDecodedInstruction padInst{};
            ZydisDecodedOperand padOps[ZYDIS_MAX_OPERAND_COUNT]{};
            if (DecodeAt(source + padOffset, available - padOffset, padInst, padOps) &&
                padInst.mnemonic == ZYDIS_MNEMONIC_NOP && IsSafePadding(padInst, padOps)) {
                stolen.insert(stolen.end(), source + cursor, source + cursor + retInst.length);
                stolen.insert(stolen.end(), source + padOffset, source + padOffset + padInst.length);
                cursor = padOffset + padInst.length;
                vzeroRetTail = stolen.size() >= kPatchMin;
            }
        }
    }

    while (stolen.size() < kPatchMin && !vzeroLoopTail && !vzeroRetTail && !vzeroRetBoundaryElide) {
        if (cursor + kMaxInstruction > available) { canPatch = false; break; }
        ZydisDecodedInstruction pi{};
        ZydisDecodedOperand po[ZYDIS_MAX_OPERAND_COUNT]{};
        if (!DecodeAt(source + cursor, available - cursor, pi, po)) { canPatch = false; break; }
        std::vector<ZydisDecodedOperand> v(po, po + pi.operand_count_visible);
        if (!IsSafePadding(pi, po)) {
            // A neighbouring AVX (or MOVBE) instruction can be translated inside the same trampoline. Without this,
            // chains of such instructions could never get a JMP and stayed on the slow exception path every time.
            bool ok = false;
            // CHANGED: Translatable(pi) instead of "encoding == VEX"
            if (Translatable(pi) && IsSupportedRuntimeTarget(pi) && padding.size() < 3) {
                asmjit::CodeHolder tc; asmjit::Environment tenv = asmjit::Environment::host();
                if (tc.init(tenv, 0x10000) == asmjit::kErrorOk) {
                    asmjit::x86::Assembler ta(&tc);
                    ok = g_emitter && g_emitter->EmitInstr(ta, pi, v, reinterpret_cast<uint64_t>(site + cursor));
                }
            }
            if (!ok) { canPatch = false; break; }
        }
        padding.emplace_back(pi, std::move(v));
        stolen.insert(stolen.end(), source + cursor, source + cursor + pi.length);
        cursor += pi.length;
        if (stolen.size() > kMaxStolen) { canPatch = false; break; }
    }
    const uintptr_t probeBase = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    const uintptr_t probeRva = reinterpret_cast<uintptr_t>(site) - probeBase;
    const bool probeSite = probeRva >= 0x1B00 && probeRva < 0x1D50;
    if (probeSite) {
        const char* firstName = ZydisMnemonicGetString(first.mnemonic);
        Log("AVX2-PATCH-BUILD rva=0x%llX first=%s firstLen=%u canPatch=%u stolen=%zu padding=%zu\r\n",
            static_cast<unsigned long long>(probeRva),
            firstName ? firstName : "?",
            static_cast<unsigned>(first.length), canPatch ? 1u : 0u,
            stolen.size(), padding.size());
        size_t padOff = first.length;
        for (const auto& item : padding) {
            const char* padName = ZydisMnemonicGetString(item.first.mnemonic);
            Log("AVX2-PATCH-PAD rva=0x%llX off=0x%zX mnemonic=%s len=%u encoding=%u\r\n",
                static_cast<unsigned long long>(probeRva), padOff,
                padName ? padName : "?", static_cast<unsigned>(item.first.length),
                static_cast<unsigned>(item.first.encoding));
            padOff += item.first.length;
        }
    }

    Slab* slab = FindSlab(reinterpret_cast<uintptr_t>(site), kCodePageSize);
    if (!slab) {
        SetStatus(ERROR_NOT_ENOUGH_MEMORY, "could not allocate a near executable code-cache slab");
        return false;
    }
    trampoline = slab->base + slab->used;
    asmjit::CodeHolder code;
    asmjit::Environment env = asmjit::Environment::host();
    if (code.init(env, reinterpret_cast<uint64_t>(trampoline)) != asmjit::kErrorOk) {
        trampoline = nullptr;
        SetStatus(ERROR_INVALID_DATA, "AsmJit CodeHolder initialization failed");
        return false;
    }
    JitErr eh; code.setErrorHandler(&eh);   // must be set after init() and live until the end of the function
    asmjit::x86::Assembler a(&code);
    std::vector<ZydisDecodedOperand> firstOperands(firstOps, firstOps + first.operand_count_visible);
    const bool emittedFirst = g_emitter && ((vzeroLoopTail || vzeroRetTail || vzeroRetBoundaryElide)
        ? g_emitter->EmitVZeroUpperFast(a)
        : g_emitter->EmitInstr(a, first, firstOperands, reinterpret_cast<uint64_t>(site)));
    uint8_t bmiFaultStackBytes = 0;
    uint8_t bmiFaultSavedGpr[3] = { 0xFF, 0xFF, 0xFF };
    if (emittedFirst && g_emitter &&
        !vzeroLoopTail && !vzeroRetTail && !vzeroRetBoundaryElide) {
        g_emitter->GetLastBmiFaultUnwind(bmiFaultStackBytes, bmiFaultSavedGpr);
    }
    if (!emittedFirst) {
        InterlockedIncrement(&g_unsupported);
        const char* name = ZydisMnemonicGetString(first.mnemonic);
        char msg[256]{};
        sprintf_s(msg, "translator has no implementation for %s at %p (RVA %p)",
                  name ? name : "?", site,
                  reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(site) - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))));
        trampoline = nullptr;
        SetStatus(ERROR_NOT_SUPPORTED, msg);
        return false;
    }
    if (canPatch) {
        if (vzeroLoopTail) {
            asmjit::Label loopTaken = a.newLabel();
            a.clc();
            a.ja(loopTaken);
            a.jmp(reinterpret_cast<uint64_t>(site + stolen.size()));
            a.bind(loopTaken);
            a.jmp(static_cast<uint64_t>(vzeroLoopTarget));
        } else if (vzeroRetTail) {
            a.ret();
        } else {
            size_t off = first.length;
            for (const auto& item : padding) {
                // CHANGED: emulated legacy instructions (MOVBE) must be re-emitted, not copied byte-for-byte
                if (Translatable(item.first)) {
                    if (!g_emitter->EmitInstr(a, item.first, item.second, reinterpret_cast<uint64_t>(site + off))) {
                        trampoline = nullptr;
                        SetStatus(ERROR_NOT_SUPPORTED, "padding instruction translation failed");
                        return false;
                    }
                } else {
                    for (uint8_t j = 0; j < item.first.length; ++j) a.db(source[off + j]);
                }
                off += item.first.length;
            }
            a.jmp(reinterpret_cast<uint64_t>(site + stolen.size()));
        }
    }
    else {
        // Cannot steal 5 bytes for a permanent JMP: emit a lazy trampoline that only runs
        // the translated instruction and returns to the byte right after it. Every fault will go
        // through the VEH, but execution stays correct.
        a.jmp(reinterpret_cast<uint64_t>(site + first.length));
    }
	
	    if (eh.failed) { trampoline = nullptr; SetStatus(ERROR_INVALID_DATA, "AsmJit reported an encoding error"); return false; }
	
    if (code.flatten() != asmjit::kErrorOk || code.resolveUnresolvedLinks() != asmjit::kErrorOk) {
        trampoline = nullptr;
        SetStatus(ERROR_INVALID_DATA, "AsmJit could not resolve trampoline branches");
        return false;
    }
    asmjit::CodeBuffer& buffer = code.sectionById(0)->buffer();
    if (buffer.size() == 0) {
        trampoline = nullptr;
        SetStatus(ERROR_INVALID_DATA, "AsmJit generated an empty trampoline");
        return false;
    }
    if (buffer.size() > kCodePageSize) {
        const char* mnemonic = ZydisMnemonicGetString(first.mnemonic);
        Log("TRAMPOLINE OVERSIZE: mnemonic=%s site=%p bytes=%zu limit=%zu\r\n",
            mnemonic ? mnemonic : "?", site, buffer.size(), kCodePageSize);
        trampoline = nullptr;
        SetStatus(ERROR_BUFFER_OVERFLOW, "generated trampoline exceeds the 64 KiB code-cache limit");
        return false;
    }
    std::memcpy(trampoline, buffer.data(), buffer.size());
    FlushInstructionCache(GetCurrentProcess(), trampoline, buffer.size());
    slab->used += (buffer.size() + 15) & ~static_cast<size_t>(15);
    SiteInfo si{};
    si.trampoline = trampoline;
    si.instructionLength = first.length;
    si.zeroUpperFast = (!g_hostAvx && first.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER) ? 1 : 0;
    si.vzeroLoopTail = vzeroLoopTail ? 1 : 0;
    si.vzeroRetTail = vzeroRetTail ? 1 : 0;
    si.vzeroRetBoundaryElide = vzeroRetBoundaryElide ? 1 : 0;
    si.bmiFaultStackBytes = bmiFaultStackBytes;
    si.bmiFaultSavedGpr[0] = bmiFaultSavedGpr[0];
    si.bmiFaultSavedGpr[1] = bmiFaultSavedGpr[1];
    si.bmiFaultSavedGpr[2] = bmiFaultSavedGpr[2];
    if (vzeroRetBoundaryElide) {
        si.length = first.length;
        si.padded = 0;
        std::memcpy(si.orig, source, first.length);
    }
    else if (canPatch) {
        si.length = static_cast<uint32_t>(stolen.size());
        si.padded = (stolen.size() > first.length) ? 1 : 0;
        std::memcpy(si.orig, stolen.data(), stolen.size());
    }
    else {
        si.length = 0;      // no safe 5-byte JMP window; a one-byte INT3 can still redirect this instruction
        si.int3Eligible = 1;
        si.orig[0] = source[0];
    }
    g_sites[reinterpret_cast<uintptr_t>(site)] = si;
    if (si.int3Eligible) {
        const char* firstName = ZydisMnemonicGetString(first.mnemonic);
        Log("PATCH LAZY INT3-ELIGIBLE: addr=%p mnemonic=%s instructionLen=%u bytes=%02X %02X %02X %02X %02X %02X %02X %02X\r\n",
            site, firstName ? firstName : "?", static_cast<unsigned>(first.length),
            available > 0 ? source[0] : 0, available > 1 ? source[1] : 0,
            available > 2 ? source[2] : 0, available > 3 ? source[3] : 0,
            available > 4 ? source[4] : 0, available > 5 ? source[5] : 0,
            available > 6 ? source[6] : 0, available > 7 ? source[7] : 0);
    }
    if (vzeroLoopTail) {
        Log("PATCH VZEROUPPER LOOP-TAIL: addr=%p stolen=%zu target=%p fastTls=%u\r\n",
            site, stolen.size(), reinterpret_cast<void*>(vzeroLoopTarget), g_tlsIdx < 64 ? 1u : 0u);
    } else if (vzeroRetBoundaryElide) {
        Log("PATCH VZEROUPPER RET-BOUNDARY: addr=%p patchLen=%u abi=win64-upper-yMM-volatile\r\n",
            site, static_cast<unsigned>(first.length));
    } else if (vzeroRetTail) {
        Log("PATCH VZEROUPPER RET-TAIL: addr=%p stolen=%zu ret=1 safeNop=1\r\n",
            site, stolen.size());
    }
    if (probeSite) {
        Log("AVX2-PATCH-READY rva=0x%llX siteLen=%u lazy=%u trampoline=%p codeBytes=%zu\r\n",
            static_cast<unsigned long long>(probeRva), si.length,
            si.tries == 255 ? 1u : 0u, trampoline, buffer.size());
    }
    patchedLength = vzeroRetBoundaryElide ? first.length : (canPatch ? stolen.size() : 0);
    trampolineAllocation = buffer.size();
    SetStatus(ERROR_SUCCESS, "runtime translation installed");
    return true;
}

static void QueueHot(uintptr_t a) noexcept;

static bool InstallFastBmiSite(HMODULE module, uintptr_t addr, uint8_t kind,
    const ZydisDecodedInstruction& instruction, const ZydisDecodedOperand* operands,
    size_t& patchedLength) noexcept;


// ---------------------------------------------------------------------------------------------
// Peer-thread suspension for batched patching (one suspension for many sites).
// ---------------------------------------------------------------------------------------------
struct ThreadSet {
    std::vector<HANDLE> h;
    std::vector<uintptr_t> ip;
    ~ThreadSet() { Resume(); }
    void Resume() noexcept {
        for (HANDLE x : h) { ResumeThread(x); CloseHandle(x); }
        h.clear();
    }
};

static bool SuspendAll(ThreadSet& ts) noexcept {
    const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    std::vector<DWORD> tids;
    try {
        THREADENTRY32 te{}; te.dwSize = sizeof(te);
        if (Thread32First(snap, &te)) {
            do { if (te.th32OwnerProcessID == pid && te.th32ThreadID != self) tids.push_back(te.th32ThreadID); }
            while (Thread32Next(snap, &te));
        }
        ts.h.reserve(tids.size());      // no allocation once threads are suspended
        ts.ip.reserve(tids.size());
    } catch (...) { CloseHandle(snap); return false; }
    CloseHandle(snap);
    for (DWORD tid : tids) {
        HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, tid);
        if (!th) { if (GetLastError() == ERROR_INVALID_PARAMETER) continue; ts.Resume(); return false; }
        if (SuspendThread(th) == static_cast<DWORD>(-1)) { CloseHandle(th); continue; }
        ts.h.push_back(th);
        CONTEXT c{}; c.ContextFlags = CONTEXT_CONTROL;
        if (!GetThreadContext(th, &c)) { ts.Resume(); return false; }
        ts.ip.push_back(static_cast<uintptr_t>(c.Rip));
    }
    return true;
}

static bool IpInside(const ThreadSet& ts, uintptr_t lo, size_t len) noexcept {
    for (uintptr_t ip : ts.ip) if (ip >= lo && ip - lo < len) return true;
    return false;
}


// ---------------------------------------------------------------------------------------------
// A JMP that overwrites more than one instruction is only safe if nothing can jump into the overwritten
// bytes. We scan the whole function (from the PE exception table) for direct branch targets and
// RIP-relative code addresses; functions with indirect jumps (switch tables) are treated as unsafe.
// ---------------------------------------------------------------------------------------------
struct FuncInfo { bool ok = false; bool indirectJmp = false; std::vector<uintptr_t> targets; };
static std::unordered_map<uintptr_t, FuncInfo> g_funcCache;
static SRWLOCK g_funcCacheLock = SRWLOCK_INIT;

static const FuncInfo& GetFuncInfo(uintptr_t addr) {
    static FuncInfo bad;
    DWORD64 base = 0;
    PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(addr, &base, nullptr);
    if (!rf) return bad;
    const uintptr_t begin = static_cast<uintptr_t>(base) + rf->BeginAddress, end = static_cast<uintptr_t>(base) + rf->EndAddress;
    auto it = g_funcCache.find(begin);
    if (it != g_funcCache.end()) return it->second;
    FuncInfo fi;
    if (end > begin && end - begin <= (512u << 10)) {
        fi.ok = true;
        uintptr_t cur = begin;
        while (cur < end) {
            ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
            if (!DecodeAt(reinterpret_cast<const uint8_t*>(cur), std::min<size_t>(kMaxInstruction, end - cur), in, ops)) { ++cur; continue; }
            for (uint8_t i = 0; i < in.operand_count_visible; ++i) {
                ZyanU64 abs = 0;
                const bool rel = (ops[i].type == ZYDIS_OPERAND_TYPE_IMMEDIATE && ops[i].imm.is_relative) ||
                                 (ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[i].mem.base == ZYDIS_REGISTER_RIP);
                if (rel && ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&in, &ops[i], cur, &abs)) && abs >= begin && abs < end)
                    try { fi.targets.push_back(static_cast<uintptr_t>(abs)); } catch (...) { fi.ok = false; }
            }
            if (in.mnemonic == ZYDIS_MNEMONIC_JMP && in.operand_count_visible > 0 && ops[0].type != ZYDIS_OPERAND_TYPE_IMMEDIATE)
                fi.indirectJmp = true;
            cur += in.length;
        }
        std::sort(fi.targets.begin(), fi.targets.end());
    }
    return g_funcCache.emplace(begin, std::move(fi)).first->second;
}

static bool PaddedPatchSafe(uintptr_t addr, size_t len) {
    ScopedSrwExclusive cacheGuard(g_funcCacheLock);
    const FuncInfo& fi = GetFuncInfo(addr);
    if (!fi.ok || fi.indirectJmp) return false;
    auto lo = std::upper_bound(fi.targets.begin(), fi.targets.end(), addr);       // first target > addr
    return !(lo != fi.targets.end() && *lo < addr + len);
}

static void QueueHot(uintptr_t a) noexcept {
    AcquireSRWLockExclusive(&g_hotLock);
    const bool wasEmpty = g_hot.empty();
    try { g_hot.push_back(a); } catch (...) {}
    ReleaseSRWLockExclusive(&g_hotLock);
    if (wasEmpty && g_hotEvent) SetEvent(g_hotEvent);
}

static bool EnsureWritable(uintptr_t addr, size_t len) noexcept {
    if (!addr || !len || addr > UINTPTR_MAX - (len - 1)) return false;

    SYSTEM_INFO systemInfo{};
    GetSystemInfo(&systemInfo);
    const uintptr_t pageSize = systemInfo.dwPageSize ? systemInfo.dwPageSize : 0x1000u;
    if ((pageSize & (pageSize - 1)) != 0) return false;
    const uintptr_t pageMask = pageSize - 1;
    const uintptr_t first = addr & ~pageMask;
    const uintptr_t last = (addr + len - 1) & ~pageMask;

    for (uintptr_t page = first;; page += pageSize) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<const void*>(page), &mbi, sizeof(mbi)) ||
            mbi.State != MEM_COMMIT ||
            (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 ||
            (mbi.Protect & 0xF0u) == 0) {
            return false;
        }

        DWORD oldProtection{};
        if (!SetMemoryProtection(reinterpret_cast<void*>(page), pageSize,
            PAGE_EXECUTE_READWRITE, &oldProtection)) {
            return false;
        }

        if (page == last) break;
        if (page > UINTPTR_MAX - pageSize) return false;
    }
    return true;
}

// Converts hot sites to permanent JMPs or one-byte INT3 fallbacks WITHOUT stopping any game thread (a stop-the-world pause here
// is exactly what makes the audio thread miss its deadline). Cross-modifying-code protocol:
//   1) write INT3 over the first byte  -> any thread arriving meanwhile traps into the VEH and is sent to the trampoline
//   2) FlushProcessWriteBuffers        -> every CPU has observed the INT3
//   3) write the rel32 + NOP padding for full JMP patches; INT3-only sites keep following bytes intact
//   4) FlushProcessWriteBuffers, then write the final 0xE9 for full JMP patches
static void PromoteHotSites() noexcept {
    ScopedSrwExclusive promoteGuard(g_promoteLock);
    struct Item { uint8_t* site; SiteInfo* si; int32_t rel; bool int3Only; bool retBoundaryElide; HMODULE modulePin{}; };
    std::vector<Item> items;
    {
        std::vector<uintptr_t> batch;
        AcquireSRWLockExclusive(&g_hotLock);
        try {
            const size_t n = std::min<size_t>(g_hot.size(), 1024);
            batch.assign(g_hot.begin(), g_hot.begin() + n);
            g_hot.erase(g_hot.begin(), g_hot.begin() + n);
        } catch (...) { ReleaseSRWLockExclusive(&g_hotLock); return; }
        const bool more = !g_hot.empty();
        ReleaseSRWLockExclusive(&g_hotLock);
        if (more && g_hotEvent) SetEvent(g_hotEvent);
        if (batch.empty()) return;
        Log("PROMOTE QUEUE: dequeued=%zu\r\n", batch.size());
        try { items.reserve(batch.size()); } catch (...) { return; }

        AcquireSRWLockShared(&g_lock);
        for (uintptr_t addr : batch) {
            auto it = g_sites.find(addr);
            if (it == g_sites.end() || it->second.patched) continue;
            const bool retBoundaryElide = (g_elideVZeroUpperAtRet != 0 &&
                it->second.vzeroRetBoundaryElide != 0 && it->second.length == it->second.instructionLength &&
                it->second.instructionLength == 3);
            const bool shortInt3 = (it->second.length < kPatchMin && it->second.int3Eligible != 0);
            if (!shortInt3 && !retBoundaryElide &&
                (it->second.tries == 255 || it->second.length < kPatchMin)) continue;

            bool coveredByExistingJmp = false;
            for (uint32_t back = 1; back <= kMaxStolen && !coveredByExistingJmp; ++back) {
                if (addr < back) break;
                auto prev = g_sites.find(addr - back);
                if (prev != g_sites.end() && prev->second.patched && !prev->second.int3Only && prev->second.length > back)
                    coveredByExistingJmp = true;
            }
            if (coveredByExistingJmp) {
                it->second.tries = 255;
                Log("PROMOTE SKIP COVERED RVA=0x%llX\r\n",
                    static_cast<unsigned long long>(addr - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))));
                continue;
            }

            int32_t rel32 = 0;
            if (!shortInt3 && !retBoundaryElide) {
                const intptr_t rel64 = reinterpret_cast<intptr_t>(it->second.trampoline) -
                    (static_cast<intptr_t>(addr) + static_cast<intptr_t>(kPatchMin));
                if (rel64 < INT32_MIN || rel64 > INT32_MAX) continue;
                rel32 = static_cast<int32_t>(rel64);
            }
            items.push_back(Item{ reinterpret_cast<uint8_t*>(addr), &it->second, rel32,
                shortInt3, retBoundaryElide, nullptr });
        }
        ReleaseSRWLockShared(&g_lock);
    }

    if (items.empty()) return;

    // Hold a loader reference to every image containing a patch target until all
    // writes in this batch are complete. A queued unload notification is not enough:
    // the loader can unmap the image before the worker gets around to purging g_sites.
    size_t pinnedCount = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        HMODULE owner = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            reinterpret_cast<LPCWSTR>(items[i].site), &owner)) {
            const DWORD error = GetLastError();
            items[i].si->tries = 255;
            Log("PROMOTE SKIP UNMAPPED addr=%p error=%lu\r\n", items[i].site,
                static_cast<unsigned long>(error));
            continue;
        }
        items[i].modulePin = owner;
        items[pinnedCount++] = items[i];
    }
    items.resize(pinnedCount);

    struct ReleaseModulePins {
        std::vector<Item>& items;
        ~ReleaseModulePins() noexcept {
            for (auto& item : items) {
                if (item.modulePin) {
                    FreeLibrary(item.modulePin);
                    item.modulePin = nullptr;
                }
            }
        }
    } releaseModulePins{ items };

    if (items.empty()) return;
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return reinterpret_cast<uintptr_t>(a.site) < reinterpret_cast<uintptr_t>(b.site);
    });

    // A module scan may install an INT3 on another address in the same 4-KiB page.
    // Keep this lock through PaddedPatchSafe, VirtualProtect, and every byte write so
    // InstallTrap cannot restore the page to RX between our protection change and write.
    ScopedSrwExclusive codePatchGuard(g_codePatchLock);

    // Keep earliest safe JMP sites. A padded site that cannot be proven safe is
    // installed as a persistent one-byte INT3, so its following instructions remain addressable.
    size_t kept = 0;
    uintptr_t coveredUntil = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        Item item = items[i];
        const uintptr_t addr = reinterpret_cast<uintptr_t>(item.site);
        if (addr < coveredUntil) {
            item.si->tries = 255;
            Log("PROMOTE SKIP OVERLAP RVA=0x%llX covered_until=0x%llX\r\n",
                static_cast<unsigned long long>(addr - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))),
                static_cast<unsigned long long>(coveredUntil - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))));
            continue;
        }

        if (!item.int3Only && !item.retBoundaryElide && item.si->padded &&
            !PaddedPatchSafe(addr, item.si->length)) {
            item.int3Only = true;
            Log("PROMOTE INT3 FALLBACK RVA=0x%llX len=%u (padded range cannot be proven safe)\r\n",
                static_cast<unsigned long long>(addr - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))),
                item.si->length);
        } else if (!item.int3Only && item.si->vzeroLoopTail) {
            Log("PROMOTE VZEROUPPER LOOP-TAIL JMP addr=%p stolen=%u\r\n",
                item.site, item.si->length);
        } else if (item.retBoundaryElide) {
            Log("PROMOTE VZEROUPPER RET-BOUNDARY ELIDE addr=%p len=%u (3-byte NOP rewrite; RET preserved)\r\n",
                item.site, item.si->instructionLength);
        } else if (!item.int3Only && item.si->vzeroRetTail) {
            Log("PROMOTE VZEROUPPER RET-TAIL JMP addr=%p stolen=%u\r\n",
                item.site, item.si->length);
        } else if (item.int3Only) {
            Log("PROMOTE INT3 SHORT addr=%p len=%u instructionLen=%u zeroUpperFast=%u\r\n",
                item.site, item.si->length, item.si->instructionLength,
                static_cast<unsigned>(item.si->zeroUpperFast));
        }

        const size_t patchBytes = item.int3Only ? 1 :
            (item.retBoundaryElide ? item.si->instructionLength : item.si->length);
        if (!EnsureWritable(addr, patchBytes)) {
            Log("PROMOTE SKIP PROTECT RVA=0x%llX\r\n",
                static_cast<unsigned long long>(addr - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))));
            item.si->tries = 255;
            continue;
        }

        items[kept++] = item;
        if (!item.int3Only)
            coveredUntil = addr + (item.retBoundaryElide ? item.si->instructionLength : item.si->length);
    }
    items.resize(kept);
    if (items.empty()) return;

    // First publish INT3 at each site. Breakpoint VEH redirects execution to the
    // already-built trampoline; INT3-only sites leave every following byte intact.
    Log("PROMOTE PATCH STAGE=INT3 count=%zu first=%p\r\n", items.size(), items.front().site);
    for (auto& it : items) *reinterpret_cast<volatile uint8_t*>(it.site) = 0xCC;
    FlushProcessWriteBuffers();

    // Prepare displacement and NOP padding only for full JMP patches.
    Log("PROMOTE PATCH STAGE=REL32 count=%zu first=%p\r\n", items.size(), items.front().site);
    for (auto& it : items) {
        if (it.int3Only) continue;
        volatile uint8_t* p = it.site;
        if (it.retBoundaryElide) {
            for (uint32_t b = 1; b < it.si->instructionLength; ++b) p[b] = 0x90;
            continue;
        }
        const uint8_t* r = reinterpret_cast<const uint8_t*>(&it.rel);
        p[1] = r[0]; p[2] = r[1]; p[3] = r[2]; p[4] = r[3];
        for (uint32_t b = kPatchMin; b < it.si->length; ++b) p[b] = 0x90;
    }
    FlushProcessWriteBuffers();

    Log("PROMOTE PATCH STAGE=FINAL count=%zu first=%p\r\n", items.size(), items.front().site);
    size_t promotedCount = 0;
    for (auto& it : items) {
        if (!it.int3Only) {
            *reinterpret_cast<volatile uint8_t*>(it.site) = it.retBoundaryElide ? 0x90 : 0xE9;
        }
        const size_t flushedBytes = it.int3Only ? 1 :
            (it.retBoundaryElide ? it.si->instructionLength : it.si->length);
        FlushInstructionCache(GetCurrentProcess(), it.site, flushedBytes);
        it.si->int3Only = it.int3Only ? 1 : 0;
        *reinterpret_cast<volatile uint8_t*>(&it.si->patched) = 1;
        it.si->guardedInt3 = 0;
        const uintptr_t siteAddress = reinterpret_cast<uintptr_t>(it.site);
        if (it.int3Only) {
            if (!RegisterFastInt3Site(siteAddress, it.si->trampoline,
                it.si->instructionLength, it.si->zeroUpperFast != 0))
                Log("FAST INT3 TABLE FULL: site=%p\r\n", it.site);
        } else {
            UnregisterFastInt3Site(siteAddress);
        }
        ++promotedCount;

        const uintptr_t rva = reinterpret_cast<uintptr_t>(it.site) -
            reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
        if (it.retBoundaryElide) {
            Log("PROMOTED VZEROUPPER RET-BOUNDARY addr=%p len=%u bytes=%02X %02X %02X\r\n",
                it.site, it.si->instructionLength, it.site[0], it.site[1], it.site[2]);
        }
        if ((rva >= 0x1000 && rva < 0x1600) ||
            (rva >= 0x1B00 && rva < 0x1D50)) {
            if (it.int3Only) {
                Log("PROMOTED INT3 TARGET RVA=0x%llX len=%u patched=%u bytes=%02X %02X %02X %02X %02X trampoline=%p\r\n",
                    static_cast<unsigned long long>(rva), it.si->length,
                    static_cast<unsigned>(it.si->patched), it.site[0], it.site[1], it.site[2], it.site[3], it.site[4], it.si->trampoline);
            } else {
                Log("PROMOTED TARGET RVA=0x%llX len=%u patched=%u bytes=%02X %02X %02X %02X %02X trampoline=%p\r\n",
                    static_cast<unsigned long long>(rva), it.si->length,
                    static_cast<unsigned>(it.si->patched), it.site[0], it.site[1], it.site[2], it.site[3], it.site[4], it.si->trampoline);
            }
        }
    }

    Log("PROMOTE COMPLETE: %zu sites installed\r\n", promotedCount);
}

// Raises the priority of audio threads (matched by thread description). Under emulation the whole game is
// CPU-bound; the audio mixer is the only thread with a hard real-time deadline, so it must win the scheduler.
static void BoostAudioThreads() noexcept {
    if (g_boostPriority == 0 || !g_boostNames[0]) return;
    typedef HRESULT (WINAPI* GetThreadDescription_t)(HANDLE, PWSTR*);
    static GetThreadDescription_t gtd = reinterpret_cast<GetThreadDescription_t>(
        GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "GetThreadDescription"));
    if (!gtd) return;
    static std::unordered_map<DWORD, int> seen;               // tid -> attempts (worker thread only)
    const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{}; te.dwSize = sizeof(te);
    if (Thread32First(snap, &te)) do {
        if (te.th32OwnerProcessID != pid || te.th32ThreadID == self) continue;
        int& attempts = seen[te.th32ThreadID];
        if (attempts < 0 || attempts > 60) continue;           // done, or never got a description
        HANDLE th = OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_INFORMATION, FALSE, te.th32ThreadID);
        if (!th) { attempts = 61; continue; }
        PWSTR name = nullptr;
        if (SUCCEEDED(gtd(th, &name)) && name && name[0]) {
            wchar_t low[128]{}; lstrcpynW(low, name, 128); CharLowerBuffW(low, lstrlenW(low));
            bool hit = false;
            wchar_t tok[256]; lstrcpynW(tok, g_boostNames, 256);
            for (wchar_t* q = tok; *q && !hit; ) {
                wchar_t* e = q; while (*e && *e != L';' && *e != L',') ++e;
                const wchar_t keep = *e; *e = 0;
                if (*q && wcsstr(low, q)) hit = true;
                if (!keep) break; q = e + 1;
            }
            Log("thread %lu '%ls'%s\r\n", static_cast<unsigned long>(te.th32ThreadID), name, hit ? "  -> boosted" : "");
            if (hit) SetThreadPriority(th, g_boostPriority);
            attempts = -1;
        } else ++attempts;
        if (name) LocalFree(name);
        CloseHandle(th);
    } while (Thread32Next(snap, &te));
    CloseHandle(snap);
}

// ---------------------------------------------------------------------------------------------
// CPUID / XGETBV / TZCNT / LZCNT interception (INT3 on the first byte, emulated in the VEH).
// CPUID cannot be trapped by the CPU, and TZCNT/LZCNT silently execute as BSF/BSR on old CPUs,
// so these instructions are found by walking functions from the PE exception table.
// ---------------------------------------------------------------------------------------------
enum TrapKind : uint8_t { kTrapCpuid = 1, kTrapXgetbv, kTrapTzcnt, kTrapLzcnt };
struct TrapInfo {
    uint8_t kind{}, len{}, origByte{}, opSize{};
    int8_t dst{-1}, srcReg{-1}, base{-1}, index{-1};
    uint8_t scale{1};
    uint8_t segment{};       // 0=flat, 1=FS, 2=GS
    int64_t disp{};          // RIP-relative operands are folded into an absolute address here
    uintptr_t modBase{};
};
SRWLOCK g_trapLock = SRWLOCK_INIT;
std::unordered_map<uintptr_t, TrapInfo> g_traps;
std::unordered_set<uintptr_t> g_scannedPages;   // trap-scanned pages (absolute page starts); guarded by g_trapLock
int g_spoofMode = 1;                 // 0 = truthful, 1 = spoof every CPUID site in the exe, 2 = only sites listed in SpoofSites
int g_spoofAvx2 = 1; // 1 = объявлять AVX2; 0 = только SSE4.2 + AVX128 (для игр с быстрым fallback-кодом)
uintptr_t g_exeBase = 0;

uint32_t g_spoofRvas[64]{};
uint32_t g_spoofRvaCount = 0;
volatile LONG g_cpuidLogged = 0;
volatile LONG g_xgetbvGpLogged = 0;

static void SpoofCpuid(int r[4], uint32_t leaf, uint32_t sub) noexcept {
    if (leaf == 0) {
        // Advertise the standard XSAVE leaf as well as AVX/AVX2 leaf 7.
        if (static_cast<uint32_t>(r[0]) < 0x0Du) r[0] = 0x0D;
    }
    else if (leaf == 1) { 
        // Включаем: FMA(12), MOVBE(22), XSAVE(26), OSXSAVE(27), AVX(28), F16C(29)
        r[2] |= (1 << 12) | (1 << 22) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29); 
    }
    else if (leaf == 0x0Du && sub == 0) {
        // Standard XSAVE layout: x87 (0), SSE (1), YMM_Hi128 (2).
        // XCR0=7, legacy area 512 bytes + XSAVE header 64 + YMM_Hi128 256.
        r[0] = 0x7;
        r[1] = 832;
        r[2] = 832;
        r[3] = 0;
    }
    else if (leaf == 0x0Du && sub == 1) {
        // XSAVEOPT is supported by the software fallback. XSAVEC/XSAVES and
        // XGETBV(1) are not exposed because compacted/XINUSE state is not modeled.
        r[0] = 1u;
        r[1] = r[2] = r[3] = 0;
    }
    else if (leaf == 0x0Du && sub == 2) {
        // CPUID leaf 0xD subleaf 2 describes YMM_Hi128: 256 bytes at offset 576.
        r[0] = 256;
        r[1] = 576;
        r[2] = r[3] = 0;
    }
    else if (leaf == 0x0Du && sub > 2) {
        r[0] = r[1] = r[2] = r[3] = 0;
    }
    else if (leaf == 7 && sub == 0) {
        int m[4]; __cpuid(m, 0);
        if (static_cast<uint32_t>(m[0]) < 7) { r[0] = r[1] = r[2] = r[3] = 0; }

        // BMI1 (бит 3), BMI2 (бит 8)
        r[1] |= (1 << 3) | (1 << 8);

        // AVX2 (бит 5) - включаем только если разрешено конфигом
        if (g_spoofAvx2) {
            r[1] |= (1 << 5);
        } else {
            r[1] &= ~(1 << 5);
        }

        // ЖЕСТКО ВЫКЛЮЧАЕМ ВСЕ БИТЫ AVX-512, чтобы игра даже не пыталась генерировать EVEX!
        // EBX: AVX512F (16), AVX512DQ (17), AVX512IFMA (21), AVX512PF (26), AVX512ER (27), AVX512CD (28), AVX512BW (30), AVX512VL (31)
        r[1] &= ~((1u << 16) | (1u << 17) | (1u << 21) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 30) | (1u << 31));
        // ECX: AVX512_VBMI (1), AVX512_VBMI2 (6), AVX512_VNNI (11), AVX512_BITALG (12), AVX512_VPOPCNTDQ (14)
        r[2] &= ~((1u << 1) | (1u << 6) | (1u << 11) | (1u << 12) | (1u << 14));
        // EDX: AVX512_4FMAPS (2), AVX512_4VNNIW (3), AVX512_VP2INTERSECT (8)
        r[3] &= ~((1u << 2) | (1u << 3) | (1u << 8));
    }
    else if (leaf == 0x80000001u) { 
        r[2] |= (1 << 5); // ABM / LZCNT
    }
}


static LONG HandleTrapBreakpoint(EXCEPTION_POINTERS* ep) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress);
    TrapInfo ti;
    AcquireSRWLockShared(&g_trapLock);
    auto it = g_traps.find(addr);
    if (it == g_traps.end()) { ReleaseSRWLockShared(&g_trapLock); return EXCEPTION_CONTINUE_SEARCH; }
    ti = it->second;
    ReleaseSRWLockShared(&g_trapLock);
    CONTEXT* c = ep->ContextRecord;
    DWORD64* gp = &c->Rax;      // Rax,Rcx,Rdx,Rbx,Rsp,Rbp,Rsi,Rdi,R8..R15 are contiguous in CONTEXT
    switch (ti.kind) {
    case kTrapCpuid: {
        InterlockedIncrement(&g_cpuidTrapHits);
        int r[4];
        const uint32_t leaf = static_cast<uint32_t>(c->Rax), sub = static_cast<uint32_t>(c->Rcx);
        __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
        const bool isExe = (ti.modBase == 0 || ti.modBase == g_exeBase);
        const uint32_t rva = static_cast<uint32_t>(addr - (ti.modBase ? ti.modBase : g_exeBase));
        bool spoof = (g_spoofMode == 1) && (isExe || g_spoofDlls);
        if (g_spoofMode == 2 && isExe) for (uint32_t i = 0; i < g_spoofRvaCount; ++i) if (g_spoofRvas[i] == rva) { spoof = true; break; }
        if (spoof) SpoofCpuid(r, leaf, sub);
        if (InterlockedIncrement(&g_cpuidLogged) <= 200)
            Log("cpuid image=%s base=%p rva=0x%X leaf=%08x sub=%u %s -> eax=%08x ebx=%08x ecx=%08x edx=%08x\r\n",
                isExe ? "EXE" : "DLL", reinterpret_cast<void*>(ti.modBase),
                static_cast<unsigned>(rva), leaf, sub, spoof ? "SPOOFED" : "real",
                static_cast<uint32_t>(r[0]), static_cast<uint32_t>(r[1]), static_cast<uint32_t>(r[2]), static_cast<uint32_t>(r[3]));
        c->Rax = static_cast<uint32_t>(r[0]); c->Rbx = static_cast<uint32_t>(r[1]);
        c->Rcx = static_cast<uint32_t>(r[2]); c->Rdx = static_cast<uint32_t>(r[3]);
        break;
    }
    case kTrapXgetbv: {
        InterlockedIncrement(&g_xgetbvTrapHits);
        const uint32_t xcrIndex = static_cast<uint32_t>(c->Rcx); // high 32 bits of RCX are ignored
        if (xcrIndex != 0) {
            // Match the native Windows exception record observed for an invalid XGETBV on this host.
            ep->ExceptionRecord->ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            ep->ExceptionRecord->ExceptionFlags = 0;
            ep->ExceptionRecord->NumberParameters = 2;
            ep->ExceptionRecord->ExceptionInformation[0] = 0;
            ep->ExceptionRecord->ExceptionInformation[1] = ~static_cast<ULONG_PTR>(0);
            ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(addr);
            c->Rip = addr; // a fault reports the address of XGETBV, not the byte after INT3
            if (InterlockedIncrement(&g_xgetbvGpLogged) <= 32)
                Log("XGETBV #GP -> STATUS_ACCESS_VIOLATION: ECX=%08X at %p (params=0,%p)\r\n",
                    xcrIndex, reinterpret_cast<void*>(addr), reinterpret_cast<void*>(~static_cast<ULONG_PTR>(0)));
            return EXCEPTION_CONTINUE_SEARCH;
        }
        c->Rax = 7; // synthetic XCR0 = x87|SSE|AVX
        c->Rdx = 0;
        break;
    }
    case kTrapTzcnt:
    case kTrapLzcnt: {
        InterlockedIncrement(&g_bmiTrapFallbackHits);
        uint64_t v;
        if (ti.srcReg >= 0) v = gp[ti.srcReg];
        else {
            uint64_t ea = static_cast<uint64_t>(ti.disp);
            if (ti.base >= 0) ea += gp[ti.base];
            if (ti.index >= 0) ea += gp[ti.index] * ti.scale;
            if (ti.segment && ea > UINT32_MAX) return EXCEPTION_CONTINUE_SEARCH;
            const unsigned long offset = static_cast<unsigned long>(ea);
            if (ti.segment == 2) {
                if (ti.opSize == 64) v = __readgsqword(offset);
                else if (ti.opSize == 32) v = __readgsdword(offset);
                else v = __readgsword(offset);
            } else {
                if (ti.opSize == 64) v = *reinterpret_cast<const uint64_t*>(ea);
                else if (ti.opSize == 32) v = *reinterpret_cast<const uint32_t*>(ea);
                else v = *reinterpret_cast<const uint16_t*>(ea);
            }
        }
        if (ti.opSize < 64) v &= (1ull << ti.opSize) - 1;
        uint32_t res; bool cf = false;
        if (v == 0) { res = ti.opSize; cf = true; }
        else {
            unsigned long idx;
            if (ti.kind == kTrapTzcnt) { _BitScanForward64(&idx, v); res = idx; }
            else { _BitScanReverse64(&idx, v); res = ti.opSize - 1 - idx; }
        }
        DWORD64& d = gp[ti.dst];
        if (ti.opSize == 64) d = res;
        else if (ti.opSize == 32) d = static_cast<uint32_t>(res);
        else d = (d & ~0xFFFFull) | res;
        c->EFlags = (c->EFlags & ~0x41u) | (cf ? 1u : 0u) | (res == 0 ? 0x40u : 0u);
        break;
    }
    default: return EXCEPTION_CONTINUE_SEARCH;
    }
    c->Rip = addr + ti.len;
    return EXCEPTION_CONTINUE_EXECUTION;
}

static bool InstallTrap(uintptr_t addr, uint8_t kind, const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops, uintptr_t modBase) noexcept {
    ScopedSrwExclusive codePatchGuard(g_codePatchLock);
    TrapInfo ti{};
	ti.modBase = modBase;
    ti.kind = kind; ti.len = in.length; ti.origByte = *reinterpret_cast<const uint8_t*>(addr);
    if (kind == kTrapTzcnt || kind == kTrapLzcnt) {
        if (in.operand_count_visible < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        ti.opSize = static_cast<uint8_t>(ops[0].size);
        ti.dst = static_cast<int8_t>(ZydisRegisterGetId(ops[0].reg.value));
        if (ti.dst < 0 || ti.dst > 15 || (ti.opSize != 16 && ti.opSize != 32 && ti.opSize != 64)) return false;
        if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            ti.srcReg = static_cast<int8_t>(ZydisRegisterGetId(ops[1].reg.value));
            if (ti.srcReg < 0 || ti.srcReg > 15) return false;
        } else if (ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            const auto& m = ops[1].mem;
            if (m.segment == ZYDIS_REGISTER_FS) return false;
            else if (m.segment == ZYDIS_REGISTER_GS) ti.segment = 2;
            if (m.base == ZYDIS_REGISTER_RIP) {
                if (ti.segment) return false;
                ti.disp = static_cast<int64_t>(addr + in.length) + m.disp.value;
            } else {
                ti.disp = m.disp.value;
                if (m.base != ZYDIS_REGISTER_NONE) ti.base = static_cast<int8_t>(ZydisRegisterGetId(m.base));
                if (m.index != ZYDIS_REGISTER_NONE) { ti.index = static_cast<int8_t>(ZydisRegisterGetId(m.index)); ti.scale = m.scale ? m.scale : 1; }
            }
        } else return false;
    }
    AcquireSRWLockExclusive(&g_trapLock);
    try {
        if (g_traps.count(addr)) { ReleaseSRWLockExclusive(&g_trapLock); return true; }
        g_traps[addr] = ti;
    } catch (...) { ReleaseSRWLockExclusive(&g_trapLock); return false; }
    ReleaseSRWLockExclusive(&g_trapLock);
    auto* p = reinterpret_cast<uint8_t*>(addr);
    DWORD oldProt{};
    if (!SetMemoryProtection(p, 1, PAGE_EXECUTE_READWRITE, &oldProt)) {
        AcquireSRWLockExclusive(&g_trapLock); g_traps.erase(addr); ReleaseSRWLockExclusive(&g_trapLock);
        return false;
    }
    *p = 0xCC;
    FlushInstructionCache(GetCurrentProcess(), p, 1);
    DWORD ig{}; SetMemoryProtection(p, 1, oldProt, &ig);
    return true;
}

static bool CaptureCodeSnapshot(uintptr_t addr, uint8_t* dst, size_t capacity, size_t& copied) noexcept {
    copied = 0;
    if (!dst || capacity == 0) return false;
    const auto* source = reinterpret_cast<const uint8_t*>(addr);
    const size_t readable = std::min<size_t>(ReadableSpan(source, capacity), capacity);
    if (readable == 0) return false;
    __try {
        std::memcpy(dst, source, readable);
        copied = readable;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        copied = 0;
        return false;
    }
}

static bool InstallFastBmiSite(HMODULE module, uintptr_t addr, uint8_t kind,
    const ZydisDecodedInstruction& instruction, const ZydisDecodedOperand* operands,
    size_t& patchedLength) noexcept {
    patchedLength = 0;
    auto* site = reinterpret_cast<uint8_t*>(addr);
    uint8_t snapshot[kMaxStolen]{};
    size_t snapshotSize = 0;

    if (!module || !CaptureCodeSnapshot(addr, snapshot, sizeof(snapshot), snapshotSize))
        return false;

    const uintptr_t moduleBase = reinterpret_cast<uintptr_t>(module);
    if (!InstallTrap(addr, kind, instruction, operands, moduleBase))
        return false;

    void* trampoline = nullptr;
    size_t trampolineAllocation = 0;
    bool translated = false;

    AcquireSRWLockExclusive(&g_lock);
    if (g_initialized && g_emitter && g_sites.find(addr) == g_sites.end()) {
        try {
            translated = PatchOne(site, patchedLength, trampoline, trampolineAllocation,
                snapshot, snapshotSize);
        } catch (...) {
            translated = false;
        }
    }

    auto it = g_sites.find(addr);
    if (translated && it != g_sites.end()) {
        it->second.orig[0] = snapshot[0];
        it->second.guardedInt3 = 1;
        if (!RegisterFastInt3Site(addr, it->second.trampoline,
            it->second.instructionLength, it->second.zeroUpperFast != 0))
            Log("FAST INT3 TABLE FULL: guarded site=%p\r\n", site);
    } else {
        translated = false;
        patchedLength = 0;
    }
    ReleaseSRWLockExclusive(&g_lock);

    if (!translated) {
        Log("CPU-BMI VEH fallback: site=%p kind=%s (pretranslation failed; trap guard retained)\r\n",
            site, kind == kTrapTzcnt ? "TZCNT" : "LZCNT");
        return true;
    }

    AcquireSRWLockExclusive(&g_trapLock);
    g_traps.erase(addr);
    ReleaseSRWLockExclusive(&g_trapLock);

    if (patchedLength >= kPatchMin)
        QueueHot(addr);

    wchar_t modulePath[MAX_PATH]{};
    GetModuleFileNameW(module, modulePath, MAX_PATH);
    const wchar_t* moduleName = wcsrchr(modulePath, L'\\');
    moduleName = moduleName ? moduleName + 1 : (modulePath[0] ? modulePath : L"?");
    Log("CPU-BMI JIT READY: module=%ls rva=0x%llX site=%p patchLen=%zu trampoline=%p mode=%s\r\n",
        moduleName, static_cast<unsigned long long>(addr - moduleBase), site, patchedLength, trampoline,
        patchedLength >= kPatchMin ? "JMP_PENDING" : "VEH_LAZY");
    return true;
}

static void RestoreTraps() noexcept {
    ScopedSrwExclusive codePatchGuard(g_codePatchLock);
    AcquireSRWLockExclusive(&g_trapLock);
    for (auto& kv : g_traps) {
        auto* p = reinterpret_cast<uint8_t*>(kv.first);
        DWORD oldProt{};
        if (SetMemoryProtection(p, 1, PAGE_EXECUTE_READWRITE, &oldProt)) {
            *p = kv.second.origByte;
            FlushInstructionCache(GetCurrentProcess(), p, 1);
            DWORD ig{}; SetMemoryProtection(p, 1, oldProt, &ig);
        }
    }
    g_traps.clear();
    ReleaseSRWLockExclusive(&g_trapLock);
}

// Validate the candidate instruction boundary and mnemonic before installing a trap.
static bool TryInstallTrapAt(HMODULE mod, const RUNTIME_FUNCTION* functions, size_t functionCount,
                             uint32_t rva, uint8_t kind, ZydisMnemonic expected,
                             size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) noexcept {
    size_t lo = 0;
    size_t hi = functionCount;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (functions[mid].BeginAddress <= rva) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return false;

    const RUNTIME_FUNCTION& function = functions[lo - 1];
    if (rva >= function.EndAddress) return false;
    if (rva - function.BeginAddress > (1u << 20)) return false;

    const auto* base = reinterpret_cast<const uint8_t*>(mod);
    uintptr_t current = reinterpret_cast<uintptr_t>(base) + function.BeginAddress;
    const uintptr_t target = reinterpret_cast<uintptr_t>(base) + rva;
    const uintptr_t end = reinterpret_cast<uintptr_t>(base) + function.EndAddress;

    ZydisDecodedInstruction instruction{};
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
    while (current < target) {
        if (!DecodeAt(reinterpret_cast<const uint8_t*>(current),
                      std::min<size_t>(kMaxInstruction, end - current),
                      instruction, operands))
            return false;
        current += instruction.length;
    }
    if (current != target) return false;
    if (!DecodeAt(reinterpret_cast<const uint8_t*>(target),
                  std::min<size_t>(kMaxInstruction, end - target),
                  instruction, operands))
        return false;
    if (instruction.mnemonic != expected) return false;
    bool installed = false;
    if (kind == kTrapTzcnt || kind == kTrapLzcnt) {
        size_t fastPatchLength = 0;
        installed = InstallFastBmiSite(mod, target, kind, instruction, operands, fastPatchLength);
    } else {
        installed = InstallTrap(target, kind, instruction, operands, reinterpret_cast<uintptr_t>(mod));
    }
    if (!installed) return false;

    if (kind == kTrapCpuid) ++nCpuid;
    else if (kind == kTrapXgetbv) ++nXgetbv;
    else if (kind == kTrapTzcnt) ++nTz;
    else ++nLz;
    return true;
}


// Fallback for images without a usable exception directory: decode the candidate directly.
static bool TryInstallTrapDecodeOnly(HMODULE mod, uint32_t rva,
                                     uint8_t kind, ZydisMnemonic want,
                                     size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) noexcept {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(mod);
    const uintptr_t target = reinterpret_cast<uintptr_t>(base) + rva;
    const uintptr_t modBase = reinterpret_cast<uintptr_t>(mod);
    // Walk forward from a safe probe point: decode at the target; also verify the bytes just before
    // do not form a partial instruction (pattern may point at the 2nd byte of a 2-byte opcode).
    ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
    if (!DecodeAt(reinterpret_cast<const uint8_t*>(target), kMaxInstruction, in, ops)) return false;
    if (in.mnemonic != want) return false;
    bool installed = false;
    if (kind == kTrapTzcnt || kind == kTrapLzcnt) {
        size_t fastPatchLength = 0;
        installed = InstallFastBmiSite(mod, target, kind, in, ops, fastPatchLength);
    } else {
        installed = InstallTrap(target, kind, in, ops, modBase);
    }
    if (!installed) return false;
    if (kind == kTrapCpuid) ++nCpuid; else if (kind == kTrapXgetbv) ++nXgetbv;
    else if (kind == kTrapTzcnt) ++nTz; else ++nLz;
    return true;
}

// Forward declaration: DetectAndInstallAt is defined later in this file.
static void DetectAndInstallAt(const uint8_t* b, size_t k, size_t secLen, DWORD pageRva, HMODULE mod,
    const IMAGE_RUNTIME_FUNCTION_ENTRY* rf, size_t nrf,
    size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz, bool mainImage) noexcept;

// Byte-pattern detection at b[k] (same patterns as the original whole-module scan). `secLen` bounds the
// lookahead reads, so a pattern straddling the end of the scanned page is still recognised when the rest
// of the section is available; bytes beyond it are never read.
static void DetectAndInstallAt(const uint8_t* b, size_t k, size_t secLen, DWORD pageRva, HMODULE mod,
                               const RUNTIME_FUNCTION* rf, size_t nrf,
                               size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz, bool mainImage) noexcept {
    if (b[k] != 0x0F) return;
    const uint8_t o = (k + 1 < secLen) ? b[k + 1] : 0;
    size_t start = static_cast<size_t>(-1); size_t start2 = static_cast<size_t>(-1); uint8_t kind; ZydisMnemonic want;
    if (o == 0xA2) {
        const bool spoofThisImage = mainImage
            ? (g_spoofMode == 1 || g_spoofMode == 2)
            : (g_spoofMode == 1 && g_spoofDlls != 0);
        if (!spoofThisImage) return;
        start = k; kind = kTrapCpuid; want = ZYDIS_MNEMONIC_CPUID;
    }
    else if (o == 0x01 && k + 2 < secLen && b[k + 2] == 0xD0) {
        const bool spoofThisImage = mainImage
            ? (g_spoofMode != 0)
            : (g_spoofMode == 1 && g_spoofDlls != 0);
        if (g_hostAvx || !spoofThisImage) return;
        start = k; kind = kTrapXgetbv; want = ZYDIS_MNEMONIC_XGETBV;
    }
    else if (o == 0xBC || o == 0xBD) {
        if (o == 0xBC && g_hostBmi1 && !g_forceSse2Baseline) return;
        if (o == 0xBD && g_hostLzcnt && !g_forceSse2Baseline) return;

        // Prefix order matters when locating the instruction start. In
        // particular, MASM emits 66 F3 REX.X 0F BD for a 16-bit LZCNT whose
        // SIB index is R12-R15. Starting at F3 (as the old REX branch did)
        // drops 66, so Zydis decodes a 32-bit LZCNT and the fallback reads a
        // dword instead of a word. Walk back over the optional REX first,
        // then consume the F3 mandatory prefix and optional 66 override.
        size_t prefixEnd = k;
        if (prefixEnd > 0 && (b[prefixEnd - 1] & 0xF0) == 0x40)
            --prefixEnd;

        if (prefixEnd > 0 && b[prefixEnd - 1] == 0xF3) {
            start = prefixEnd - 1;
            if (start > 0 && b[start - 1] == 0x66)
                --start;
        } else if (prefixEnd >= 2 && b[prefixEnd - 1] == 0x66 &&
            b[prefixEnd - 2] == 0xF3) {
            // Alternate legacy prefix order: F3 66 [REX] 0F BC/BD.
            start = prefixEnd - 2;
        } else {
            return;
        }

        kind = (o == 0xBC) ? kTrapTzcnt : kTrapLzcnt;
        want = (o == 0xBC) ? ZYDIS_MNEMONIC_TZCNT : ZYDIS_MNEMONIC_LZCNT;
    } else return;

    bool passDone = false;
    for (int pass = 0; pass < 2 && !passDone; ++pass) {
        const size_t st = pass ? start2 : start;
        if (st == static_cast<size_t>(-1) || (pass && start == st)) continue;
        const DWORD rva = pageRva + static_cast<uint32_t>(st);
        if (kind == kTrapCpuid && mainImage && g_spoofMode == 2) {
            bool listed = false;
            for (uint32_t i = 0; i < g_spoofRvaCount; ++i) {
                if (g_spoofRvas[i] == rva) {
                    listed = true;
                    break;
                }
            }
            if (!listed) continue;
        }
        if (nrf > 0) {
            if (TryInstallTrapAt(mod, rf, nrf, rva, kind, want, nCpuid, nXgetbv, nTz, nLz)) passDone = true;
            else {
                // TryInstallTrapAt requires the pattern to be at an instruction boundary within
                // a RUNTIME_FUNCTION. Many 0F A2 patterns are false positives (bytes inside other
                // instructions). Fallback: if Zydis decodes the bytes at rva as the target
                // instruction, install the trap regardless of RUNTIME_FUNCTION bounds.
                if (TryInstallTrapDecodeOnly(mod, rva, kind, want, nCpuid, nXgetbv, nTz, nLz)) passDone = true;
            }
        } else {
            // No exception directory (.pdata missing): install via decode-only verification.
            if (TryInstallTrapDecodeOnly(mod, rva, kind, want, nCpuid, nXgetbv, nTz, nLz)) passDone = true;
        }
    }
}

// Trap-scan one page: pattern starts are strictly inside the page; the lookahead may reach into the
// following page (always mapped memory), but candidates must pass the decode walk in
// TryInstallTrapAt, so no trap is ever placed on invalid code.
static void ScanPageForTraps(HMODULE mod, const RUNTIME_FUNCTION* rf, size_t nrf,
                             DWORD pageRva, const uint8_t* bytes, size_t pageLength,
                              size_t sectionRemaining, size_t& nCpuid, size_t& nXgetbv,
                              size_t& nTz, size_t& nLz, bool mainImage) noexcept {
    for (size_t k = 3; k < pageLength; ++k)
        DetectAndInstallAt(bytes, k, sectionRemaining, pageRva, mod, rf, nrf,
            nCpuid, nXgetbv, nTz, nLz, mainImage);
}



// Reject pages that still look like packed/encrypted bytes before changing executable memory.
// This is deliberately a coarse gate: the exact candidate instruction is still validated by Zydis.
static bool MainCpuPageLooksDecrypted(const uint8_t* bytes, size_t length) noexcept {
    if (!bytes || length < 256) return false;
    if (length > 65536) length = 65536;
    size_t common = 0;
    for (size_t i = 0; i < length; ++i) {
        const uint8_t v = bytes[i];
        if (v == 0x00 || v == 0xCC || v == 0x48 || v == 0x8B ||
            v == 0x0F || v == 0xFF || v == 0xE8)
            ++common;
    }
    return common * 100 / length >= 18;
}

// Scan executable sections of a normal PE module and install traps for supported CPU instructions.
// requireDecryptedPages is used only for the main EXE: encrypted/packed pages are left unmarked so a
// later incremental pass can revisit them after the packer decrypts them.
static size_t ScanPagesForTraps(HMODULE mod, size_t maxPages,
                                size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz,
                                bool mainImage = false, bool requireDecryptedPages = false) noexcept {
    nCpuid = nXgetbv = nTz = nLz = 0;
    size_t scanned = 0;
    if (!mod) return 0;

    __try {
        const auto* base = reinterpret_cast<const uint8_t*>(mod);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x1000)
            return 0;

        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE ||
            nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
            nt->OptionalHeader.SizeOfImage == 0)
            return 0;

        const RUNTIME_FUNCTION* rf = nullptr;
        size_t nrf = 0;
        const auto& exceptionDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
        if (exceptionDir.VirtualAddress && exceptionDir.Size) {
            rf = reinterpret_cast<const RUNTIME_FUNCTION*>(base + exceptionDir.VirtualAddress);
            nrf = exceptionDir.Size / sizeof(RUNTIME_FUNCTION);
            if (!nrf) rf = nullptr;
        }

        struct Range { DWORD rva; size_t size; };
        Range ranges[96]{};
        size_t rangeCount = 0;
        const auto* sections = IMAGE_FIRST_SECTION(nt);
        const WORD sectionCount = nt->FileHeader.NumberOfSections;

        for (WORD i = 0; i < sectionCount && rangeCount < 96; ++i) {
            if (!(sections[i].Characteristics & IMAGE_SCN_MEM_EXECUTE)) continue;

            const DWORD rva = sections[i].VirtualAddress;
            size_t size = sections[i].Misc.VirtualSize;
            if (!size) size = sections[i].SizeOfRawData;
            if (!size || rva >= nt->OptionalHeader.SizeOfImage) continue;

            const size_t maxSize = static_cast<size_t>(nt->OptionalHeader.SizeOfImage - rva);
            if (size > maxSize) size = maxSize;
            if (size < 2) continue;

            ranges[rangeCount++] = Range{ rva, size };
        }

        for (size_t ri = 0; ri < rangeCount && scanned < maxPages; ++ri) {
            const Range& range = ranges[ri];
            const uint8_t* sectionBase = base + range.rva;

            for (size_t offset = 0; offset < range.size && scanned < maxPages; offset += 0x1000) {
                const size_t pageLength = std::min<size_t>(0x1000, range.size - offset);
                const uint8_t* page = sectionBase + offset;
                const uintptr_t pageAddress = reinterpret_cast<uintptr_t>(page);

                MEMORY_BASIC_INFORMATION mbi{};
                if (VirtualQuery(const_cast<uint8_t*>(page), &mbi, sizeof(mbi)) < sizeof(mbi) ||
                    mbi.State != MEM_COMMIT ||
                    (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
                    continue;

                if (requireDecryptedPages) {
                    const DWORD protection = mbi.Protect & 0xFFu;
                    const bool readable = protection == PAGE_READONLY || protection == PAGE_READWRITE ||
                        protection == PAGE_WRITECOPY || protection == PAGE_EXECUTE_READ ||
                        protection == PAGE_EXECUTE_READWRITE || protection == PAGE_EXECUTE_WRITECOPY;
                    if (!readable || !MainCpuPageLooksDecrypted(page, pageLength))
                        continue;
                }

                AcquireSRWLockExclusive(&g_trapLock);
                const bool alreadyScanned = g_scannedPages.count(pageAddress) != 0;
                if (!alreadyScanned) g_scannedPages.insert(pageAddress);
                ReleaseSRWLockExclusive(&g_trapLock);
                if (alreadyScanned) continue;

                ScanPageForTraps(mod, rf, nrf,
                    range.rva + static_cast<uint32_t>(offset),
                    page, pageLength, range.size - offset,
                    nCpuid, nXgetbv, nTz, nLz, mainImage);
                ++scanned;
            }
        }
    }
    __except (EXCEPTION_EXECUTE_HANDLER) {
        return scanned;
    }

    return scanned;
}


static void ScanModuleForTraps(HMODULE mod) noexcept {
    size_t nCpuid = 0, nXgetbv = 0, nTz = 0, nLz = 0;
    ScanPagesForTraps(mod, static_cast<size_t>(-1), nCpuid, nXgetbv, nTz, nLz, false);
    wchar_t path[MAX_PATH]{};
    GetModuleFileNameW(mod, path, MAX_PATH);
    const wchar_t* moduleName = wcsrchr(path, L'\\');
    moduleName = moduleName ? moduleName + 1 : (path[0] ? path : L"?");
    Log("trap scan: module=%ls base=%p cpuid=%zu xgetbv=%zu tzcnt-jit=%zu lzcnt-jit=%zu\r\n",
        moduleName, mod, nCpuid, nXgetbv, nTz, nLz);
}

static size_t ScanMainModuleCpuTraps(size_t maxPages) noexcept {
    HMODULE exe = GetModuleHandleW(nullptr);
    if (!exe) return 0;
    size_t nCpuid = 0, nXgetbv = 0, nTz = 0, nLz = 0;
    const size_t scanned = ScanPagesForTraps(exe, maxPages, nCpuid, nXgetbv, nTz, nLz, true, true);
    Log("main CPU scan batch: base=%p pages=%zu cpuid=%zu xgetbv=%zu tzcnt-jit=%zu lzcnt-jit=%zu (packed pages skipped)\r\n",
        exe, scanned, nCpuid, nXgetbv, nTz, nLz);
    return scanned;
}


// ---------------------------------------------------------------------------------------------
// Import hook: IsProcessorFeaturePresent reports AVX/AVX2 support.
// ---------------------------------------------------------------------------------------------
typedef BOOL (WINAPI* IPFP_t)(DWORD);
struct IatHook { ULONGLONG* thunk; ULONGLONG orig; ULONGLONG repl; };
static std::vector<IatHook> g_iatHooks;
static SRWLOCK g_iatLock = SRWLOCK_INIT;
static uint8_t* g_ipfpAddr = nullptr;
static uint8_t g_ipfpOrig[12]{};
static LPTOP_LEVEL_EXCEPTION_FILTER g_prevUef = nullptr;
static IPFP_t g_realIpfp = nullptr;
static BOOL WINAPI Hook_IsProcessorFeaturePresent(DWORD feature) {
    if (g_spoofMode != 0 && feature == 39) return TRUE;
    if (g_spoofMode != 0 && feature == 40) return g_spoofAvx2 ? TRUE : FALSE;
    return g_realIpfp ? g_realIpfp(feature) : FALSE;
}




static void HookImports(HMODULE mod) noexcept {
    auto* base = reinterpret_cast<uint8_t*>(mod);
    auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return;
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!g_realIpfp)  g_realIpfp  = reinterpret_cast<IPFP_t>(GetProcAddress(k32, "IsProcessorFeaturePresent"));
    for (auto* d = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); d->Name; ++d) {
        auto* thunk = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + d->FirstThunk);
        auto* orig  = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + (d->OriginalFirstThunk ? d->OriginalFirstThunk : d->FirstThunk));
        for (; orig->u1.AddressOfData; ++orig, ++thunk) {
            if (IMAGE_SNAP_BY_ORDINAL64(orig->u1.Ordinal)) continue;
            auto* name = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + orig->u1.AddressOfData);
            void* repl = nullptr;
            if (!std::strcmp(name->Name, "IsProcessorFeaturePresent")) repl = reinterpret_cast<void*>(&Hook_IsProcessorFeaturePresent);
            if (!repl) continue;
            DWORD oldProt{};
            if (thunk->u1.Function == reinterpret_cast<ULONGLONG>(repl)) continue;       // already hooked
            if (SetMemoryProtection(&thunk->u1.Function, sizeof(ULONGLONG), PAGE_READWRITE, &oldProt)) {
                const ULONGLONG origFn = thunk->u1.Function;
                thunk->u1.Function = reinterpret_cast<ULONGLONG>(repl);
                AcquireSRWLockExclusive(&g_iatLock);
                try { g_iatHooks.push_back(IatHook{ &thunk->u1.Function, origFn, reinterpret_cast<ULONGLONG>(repl) }); } catch (...) {}
                ReleaseSRWLockExclusive(&g_iatLock);
                DWORD ig{}; SetMemoryProtection(&thunk->u1.Function, sizeof(ULONGLONG), oldProt, &ig);
                Log("hooked import %s\r\n", name->Name);
            }
        }
    }
}

static void EarlyInstall() noexcept {
    HMODULE exe = GetModuleHandleW(nullptr);
    if (!exe) return;
    g_exeBase = reinterpret_cast<uintptr_t>(exe);
    HookImports(exe);
    Log("early install: main EXE IAT only; executable code scan is deferred\r\n");
}



// ---------------------------------------------------------------------------------------------
// Module tracking: scan every non-system DLL (traps + optional prescan), purge state on unload.
// ---------------------------------------------------------------------------------------------
struct LdrNotif { ULONG Flags; const void* FullDllName; const void* BaseDllName; PVOID DllBase; ULONG SizeOfImage; };
typedef VOID (CALLBACK* LdrNotifFn)(ULONG, const LdrNotif*, PVOID);
typedef LONG (NTAPI* LdrRegFn)(ULONG, LdrNotifFn, PVOID, PVOID*);
typedef LONG (NTAPI* LdrUnregFn)(PVOID);
struct PurgeReq { uintptr_t lo; size_t size; };
struct PendingSseFileAnalysis { std::wstring path; std::wstring baseName; bool mainExecutable{}; bool executableFile{}; };
static std::vector<HMODULE> g_pendingMods;                      // guarded by g_modLock
static std::vector<PurgeReq> g_unloadedMods;                    // guarded by g_modLock (unload notifications, handled by the worker)
static std::vector<PendingSseFileAnalysis> g_pendingSseFileAnalyses; // guarded by g_modLock
static SRWLOCK g_modLock = SRWLOCK_INIT;
static std::unordered_set<HMODULE> g_doneMods;                 // worker thread only
static PVOID g_ldrCookie = nullptr;

static void QueueModule(HMODULE m) noexcept {
    AcquireSRWLockExclusive(&g_modLock);
    try { g_pendingMods.push_back(m); } catch (...) {}
    ReleaseSRWLockExclusive(&g_modLock);
    if (g_moduleEvent) SetEvent(g_moduleEvent);
}
static void QueueSseFileAnalysis(const std::wstring& path, const std::wstring& baseName,
    bool mainExecutable, bool executableFile) noexcept {
    if (path.empty() || baseName.empty()) return;
    bool added = false;
    AcquireSRWLockExclusive(&g_modLock);
    try {
        bool duplicate = false;
        for (const auto& pending : g_pendingSseFileAnalyses) {
            if (_wcsicmp(pending.path.c_str(), path.c_str()) == 0) { duplicate = true; break; }
        }
        if (!duplicate) {
            g_pendingSseFileAnalyses.push_back(PendingSseFileAnalysis{ path, baseName, mainExecutable, executableFile });
            added = true;
        }
    }
    catch (...) { Log("SSE-ANALYZE queue failed module=%ls reason=allocation failure\r\n", baseName.c_str()); }
    ReleaseSRWLockExclusive(&g_modLock);
    if (added && g_moduleEvent) SetEvent(g_moduleEvent);
    if (!added)
        Log("SSE-ANALYZE queue duplicate/skipped module=%ls path=%ls\r\n", baseName.c_str(), path.c_str());
}
static void PurgeRange(uintptr_t lo, size_t size) noexcept {
    ScopedSrwExclusive promoteGuard(g_promoteLock);
    const uintptr_t hi = lo + size;
    {
        ScopedSrwExclusive akProbeGuard(g_akProbeLock);
        const uintptr_t akProbe = static_cast<uintptr_t>(
            InterlockedCompareExchange64(&g_akSelectorProbeSite, 0, 0));
        if (akProbe >= lo && akProbe < hi) {
            InterlockedExchange64(&g_akSelectorProbeSite, 0);
            InterlockedExchange64(&g_akModuleBase, 0);
            g_akDispatchCounters.store(nullptr, std::memory_order_release);
        }
    }
    UnregisterFastInt3Range(lo, hi);
    AcquireSRWLockExclusive(&g_lock);
    for (auto it = g_sites.begin(); it != g_sites.end(); ) { if (it->first >= lo && it->first < hi) it = g_sites.erase(it); else ++it; }
    for (auto it = g_failedSites.begin(); it != g_failedSites.end(); ) { if (*it >= lo && *it < hi) it = g_failedSites.erase(it); else ++it; }
    ReleaseSRWLockExclusive(&g_lock);
    AcquireSRWLockExclusive(&g_hotLock);
    g_hot.erase(std::remove_if(g_hot.begin(), g_hot.end(), [&](uintptr_t x) { return x >= lo && x < hi; }), g_hot.end());
    ReleaseSRWLockExclusive(&g_hotLock);
    AcquireSRWLockExclusive(&g_trapLock);
    for (auto it = g_traps.begin(); it != g_traps.end(); ) { if (it->first >= lo && it->first < hi) it = g_traps.erase(it); else ++it; }
    for (auto it = g_scannedPages.begin(); it != g_scannedPages.end(); ) { if (*it >= lo && *it < hi) it = g_scannedPages.erase(it); else ++it; }
    ReleaseSRWLockExclusive(&g_trapLock);
    AcquireSRWLockExclusive(&g_iatLock);
    g_iatHooks.erase(std::remove_if(g_iatHooks.begin(), g_iatHooks.end(), [&](const IatHook& h) {
        const uintptr_t t = reinterpret_cast<uintptr_t>(h.thunk); return t >= lo && t < hi; }), g_iatHooks.end());
    ReleaseSRWLockExclusive(&g_iatLock);
}
static void QueuePurge(uintptr_t lo, size_t size) noexcept {
    AcquireSRWLockExclusive(&g_modLock);
    try { g_unloadedMods.push_back(PurgeReq{ lo, size }); } catch (...) {}
    ReleaseSRWLockExclusive(&g_modLock);
    if (g_moduleEvent) SetEvent(g_moduleEvent);
}
// Called with the loader lock held: it may only queue work. Taking g_lock & co. here could deadlock against a
// thread that holds g_lock while it waits for the loader lock; the worker does the real work (DrainModuleQueue).
static VOID CALLBACK OnDllNotify(ULONG reason, const LdrNotif* d, PVOID) {
    if (!d) return;
    if (reason == 1) QueueModule(static_cast<HMODULE>(d->DllBase));                                   // LOADED
    else if (reason == 2) QueuePurge(reinterpret_cast<uintptr_t>(d->DllBase), d->SizeOfImage);       // UNLOADED
}
static void RegisterModuleNotifications() noexcept {
    auto reg = reinterpret_cast<LdrRegFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrRegisterDllNotification"));
    if (reg) reg(0, OnDllNotify, nullptr, &g_ldrCookie);
}
static void UnregisterModuleNotifications() noexcept {
    auto un = reinterpret_cast<LdrUnregFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrUnregisterDllNotification"));
    if (un && g_ldrCookie) un(g_ldrCookie);
    g_ldrCookie = nullptr;
}
static void QueueLoadedModules() noexcept {
    HANDLE snap = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 10 && snap == INVALID_HANDLE_VALUE; ++attempt) {
        snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
        if (snap == INVALID_HANDLE_VALUE) { if (GetLastError() != ERROR_BAD_LENGTH) break; Sleep(5); }
    }
    if (snap == INVALID_HANDLE_VALUE) { Log("module snapshot failed (err %lu)\r\n", static_cast<unsigned long>(GetLastError())); return; }
    MODULEENTRY32W me{}; me.dwSize = sizeof(me);
    if (Module32FirstW(snap, &me)) do { QueueModule(reinterpret_cast<HMODULE>(me.modBaseAddr)); } while (Module32NextW(snap, &me));
    CloseHandle(snap);
}
// true = leave the module alone. A module whose file name cannot be read has already been unloaded
// (short-lived probe DLLs are common at game start), so it counts as "skip", never as "scan".
static bool IsSystemModule(HMODULE m) noexcept {
    wchar_t p[MAX_PATH]{}, w[MAX_PATH]{};
    if (!GetModuleFileNameW(m, p, MAX_PATH)) return true;
    if (!GetWindowsDirectoryW(w, MAX_PATH)) return false;
    return _wcsnicmp(p, w, wcslen(w)) == 0;
}
static bool IsExcludedModule(const wchar_t* baseName) noexcept {
    if (!g_scanExclude[0]) return false;
    wchar_t low[260]{}; lstrcpynW(low, baseName, 260); CharLowerBuffW(low, static_cast<DWORD>(lstrlenW(low)));
    wchar_t tok[512]; lstrcpynW(tok, g_scanExclude, 512);
    for (wchar_t* q = tok; *q; ) {
        wchar_t* e = q; while (*e && *e != L';' && *e != L',') ++e;
        const wchar_t keep = *e; *e = 0;
        if (*q && wcsstr(low, q)) return true;
        if (!keep) break; q = e + 1;
    }
    return false;
}
// The image must still be mapped as an image at exactly this base (modules can be unloaded after being queued).
static bool ImageStillMapped(HMODULE m) noexcept {
    MEMORY_BASIC_INFORMATION mbi{};
    return VirtualQuery(m, &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT && mbi.Type == MEM_IMAGE &&
           mbi.AllocationBase == reinterpret_cast<PVOID>(m);
}
// Everything below reads another module's memory: any of it can fault (module unloaded meanwhile, PE32/.NET
// image, damaged headers). Contains no C++ objects so that __try is legal; a fault means "skip this module".
static bool ScanModuleGuarded(HMODULE m) noexcept {
    __try {
        auto* base = reinterpret_cast<const uint8_t*>(m);
        auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x1000) return false;
        auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return false;
        if (nt->FileHeader.NumberOfSections == 0 || nt->FileHeader.NumberOfSections > 96) return false;
        const bool spoofDlls = (g_spoofMode == 1 && g_spoofDlls != 0);
        if (spoofDlls)
            HookImports(m);
        if (spoofDlls || g_forceSse2Baseline || !g_hostBmi1 || !g_hostLzcnt)
            ScanModuleForTraps(m);
        return true;
    }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

// Background pre-translation: decode every function from the exception directory, translate each VEX/MOVBE site,
// queue it for a permanent JMP. Runs in small batches so game threads are never blocked for long.
static void PrescanModule(HMODULE mod, size_t batchLimit = 32) noexcept {
    wchar_t modulePath[MAX_PATH]{};
    GetModuleFileNameW(mod, modulePath, MAX_PATH);
    const wchar_t* moduleName = wcsrchr(modulePath, L'\\');
    moduleName = moduleName ? moduleName + 1 : (modulePath[0] ? modulePath : L"?");
    auto* base = reinterpret_cast<const uint8_t*>(mod);
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return;
    const auto& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (!dd.VirtualAddress || !dd.Size) return;

    ScopedSrwExclusive prescanPromotionGuard(g_promoteLock);

    auto* rf = reinterpret_cast<const RUNTIME_FUNCTION*>(base + dd.VirtualAddress);
    const size_t nrf = dd.Size / sizeof(RUNTIME_FUNCTION);
    std::vector<uintptr_t> sites;
    size_t unsupportedVexCount = 0;
    size_t unsupportedEvexCount = 0;
    size_t nativeSkippedCount = 0;
    size_t unsupportedLogged = 0;
    const uintptr_t imageBaseForDiag = reinterpret_cast<uintptr_t>(base);
    const uintptr_t probeLo = imageBaseForDiag + 0x1B00;
    const uintptr_t probeHi = imageBaseForDiag + 0x1D50;
    try {
        for (size_t i = 0; i < nrf && !InterlockedCompareExchange(&g_stopWorker, 0, 0); ++i) {
            const uintptr_t begin = reinterpret_cast<uintptr_t>(base) + rf[i].BeginAddress;
            const uintptr_t end = reinterpret_cast<uintptr_t>(base) + rf[i].EndAddress;
            if (end <= begin || end - begin > (256u << 10)) continue;
            const bool probeFunction = begin < probeHi && end > probeLo;
            if (probeFunction) {
                Log("AVX2-PRESCAN-FUNC beginRva=0x%llX endRva=0x%llX bytes=0x%llX\r\n",
                    static_cast<unsigned long long>(begin - imageBaseForDiag),
                    static_cast<unsigned long long>(end - imageBaseForDiag),
                    static_cast<unsigned long long>(end - begin));
            }
            uintptr_t cur = begin;
            while (cur < end) {
                if (*reinterpret_cast<const uint8_t*>(cur) == 0xCC) {       // CPUID/XGETBV/TZCNT trap (or a real int3)
                    if (probeFunction) {
                        Log("AVX2-PRESCAN-INT3 rva=0x%llX\r\n",
                            static_cast<unsigned long long>(cur - imageBaseForDiag));
                    }
                    uint8_t len = 1;
                    AcquireSRWLockShared(&g_trapLock);
                    auto it = g_traps.find(cur);
                    if (it != g_traps.end()) len = it->second.len;
                    ReleaseSRWLockShared(&g_trapLock);
                    cur += len; continue;
                }
                ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
                if (!DecodeAt(reinterpret_cast<const uint8_t*>(cur), std::min<size_t>(kMaxInstruction, end - cur), in, ops)) {
                    if (probeFunction) {
                        const uintptr_t failRva = cur - imageBaseForDiag;
                        Log("AVX2-PRESCAN-DECODE-FAIL funcBegin=0x%llX rva=0x%llX byte0=%02X\r\n",
                            static_cast<unsigned long long>(begin - imageBaseForDiag),
                            static_cast<unsigned long long>(failRva),
                            *reinterpret_cast<const uint8_t*>(cur));
                    }
                    break;
                }
                const bool nativeOnHost = IsHostNativeInstruction(in, ops);
                const bool translatable =
                    (in.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX || IsEmulatedLegacy(in)) &&
                    IsSupportedRuntimeTarget(in);
                const bool candidate = translatable && !nativeOnHost;
                const uintptr_t curRva = cur - imageBaseForDiag;
                if (nativeOnHost) {
                    ++nativeSkippedCount;
                } else if (in.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX && !candidate) {
                    ++unsupportedVexCount;
                    if (unsupportedLogged < 64) {
                        char byteText[3 * kMaxInstruction + 1]{};
                        size_t byteUsed = 0;
                        for (size_t bi = 0; bi < in.length && bi < kMaxInstruction; ++bi) {
                            const int written = sprintf_s(byteText + byteUsed, sizeof(byteText) - byteUsed,
                                bi ? " %02X" : "%02X", reinterpret_cast<const uint8_t*>(cur)[bi]);
                            if (written <= 0) break;
                            byteUsed += static_cast<size_t>(written);
                        }
                        const char* mnemonic = ZydisMnemonicGetString(in.mnemonic);
                        Log("AUTO-SSE UNSUPPORTED module=%ls rva=0x%llX mnemonic=%s encoding=VEX len=%u bytes=%s\r\n",
                            moduleName, static_cast<unsigned long long>(curRva), mnemonic ? mnemonic : "?",
                            static_cast<unsigned>(in.length), byteText);
                        ++unsupportedLogged;
                    }
                } else if (in.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX) {
                    ++unsupportedEvexCount;
                }
                if (cur >= probeLo && cur < probeHi) {
                    const char* mnemonic = ZydisMnemonicGetString(in.mnemonic);
                    Log("AVX2-PRESCAN-INST rva=0x%llX mnemonic=%s encoding=%u len=%u candidate=%u operands=%u\r\n",
                        static_cast<unsigned long long>(curRva),
                        mnemonic ? mnemonic : "?",
                        static_cast<unsigned>(in.encoding),
                        static_cast<unsigned>(in.length),
                        candidate ? 1u : 0u,
                        static_cast<unsigned>(in.operand_count_visible));
                }
                if (candidate) sites.push_back(cur);
                cur += in.length;
            }
        }
    } catch (...) { return; }
    Log("AUTO-SSE inventory module=%ls translateSites=%zu nativeSkipped=%zu unsupportedVEX=%zu unsupportedEVEX=%zu\r\n",
        moduleName, sites.size(), nativeSkippedCount, unsupportedVexCount, unsupportedEvexCount);

size_t patchCalls = 0;
size_t queuedCount = 0;
size_t lazyCount = 0;
size_t failedCount = 0;
size_t skippedCount = 0;
size_t translationFailureLogged = 0;

const uintptr_t imageBase = reinterpret_cast<uintptr_t>(base);
    for (size_t i = 0; i < sites.size() && !InterlockedCompareExchange(&g_stopWorker, 0, 0); ) {
        AcquireSRWLockExclusive(&g_lock);
        InterlockedExchange(&g_quiet, 1);
        for (size_t n = 0; n < batchLimit && i < sites.size(); ++n, ++i) {
            const uintptr_t addr = sites[i];
            if (!g_initialized || !g_emitter) break;
            const uintptr_t rva = addr - imageBase;
            const bool probeSite = rva >= 0x1B00 && rva < 0x1D50;
            const bool alreadyKnown = g_sites.count(addr) != 0;
            const bool alreadyFailed = g_failedSites.count(addr) != 0;
            if (alreadyKnown || alreadyFailed) {
                if (probeSite) {
                    Log("AVX2-PRESCAN-SKIP rva=0x%llX hasSite=%u failedSite=%u\r\n",
                        static_cast<unsigned long long>(rva),
                        alreadyKnown ? 1u : 0u,
                        alreadyFailed ? 1u : 0u);
                }
                ++skippedCount;
                continue;
            }

            size_t pl = 0, ta = 0;
            void* tr = nullptr;
            bool ok = false;

            try {
                ok = PatchOne(reinterpret_cast<uint8_t*>(addr), pl, tr, ta);
            } catch (...) {}

            ++patchCalls;
            if (probeSite) {
                Log("AVX2-PRESCAN-RESULT rva=0x%llX ok=%u patchLen=%zu trampoline=%p alloc=%zu lastError=%ld message=%s\r\n",
                    static_cast<unsigned long long>(rva),
                    ok ? 1u : 0u,
                    pl, tr, ta,
                    static_cast<long>(InterlockedCompareExchange(&g_lastError, 0, 0)),
                    g_lastMessage);
            }

if (rva >= 0x1000 && rva < 0x1600) {
    ZydisDecodedInstruction di{};
    ZydisDecodedOperand dop[ZYDIS_MAX_OPERAND_COUNT]{};
    char mnemonic[64] = "?";

    const size_t available = ReadableSpan(
        reinterpret_cast<const uint8_t*>(addr), kMaxInstruction);

    if (available && DecodeAt(
        reinterpret_cast<const uint8_t*>(addr), available, di, dop)) {
        const char* name = ZydisMnemonicGetString(di.mnemonic);
        if (name) strncpy_s(mnemonic, sizeof(mnemonic), name, _TRUNCATE);
    }

    Log("PRESCAN TARGET RVA=0x%llX %-10s ok=%d patchLen=%zu trampoline=%p alloc=%zu\r\n",
        static_cast<unsigned long long>(rva),
        mnemonic,
        ok ? 1 : 0,
        pl,
        tr,
        ta);
}

const auto patchedSite = g_sites.find(addr);
const bool retBoundaryElide = patchedSite != g_sites.end() &&
    g_elideVZeroUpperAtRet != 0 && patchedSite->second.vzeroRetBoundaryElide != 0;
if (ok && (pl >= kPatchMin || retBoundaryElide)) {
    QueueHot(addr);
    ++queuedCount;
}
else if (ok) {
    ++lazyCount;
}
else {
    ++failedCount;
    if (translationFailureLogged < 64) {
        ZydisDecodedInstruction failedInst{};
        ZydisDecodedOperand failedOps[ZYDIS_MAX_OPERAND_COUNT]{};
        const size_t failedReadable = ReadableSpan(reinterpret_cast<const uint8_t*>(addr), kMaxInstruction);
        if (failedReadable && DecodeAt(reinterpret_cast<const uint8_t*>(addr), failedReadable, failedInst, failedOps)) {
            char byteText[3 * kMaxInstruction + 1]{};
            size_t byteUsed = 0;
            for (size_t bi = 0; bi < failedInst.length && bi < kMaxInstruction; ++bi) {
                const int written = sprintf_s(byteText + byteUsed, sizeof(byteText) - byteUsed,
                    bi ? " %02X" : "%02X", reinterpret_cast<const uint8_t*>(addr)[bi]);
                if (written <= 0) break;
                byteUsed += static_cast<size_t>(written);
            }
            const char* mnemonic = ZydisMnemonicGetString(failedInst.mnemonic);
            Log("AUTO-SSE TRANSLATION-FAILED module=%ls rva=0x%llX mnemonic=%s len=%u bytes=%s lastError=%ld message=%s\r\n",
                moduleName, static_cast<unsigned long long>(rva), mnemonic ? mnemonic : "?",
                static_cast<unsigned>(failedInst.length), byteText,
                static_cast<long>(InterlockedCompareExchange(&g_lastError, 0, 0)), g_lastMessage);
        } else {
            Log("AUTO-SSE TRANSLATION-FAILED module=%ls rva=0x%llX decode=failed lastError=%ld message=%s\r\n",
                moduleName, static_cast<unsigned long long>(rva),
                static_cast<long>(InterlockedCompareExchange(&g_lastError, 0, 0)), g_lastMessage);
        }
        ++translationFailureLogged;
    }
}
        }
        InterlockedExchange(&g_quiet, 0);
        ReleaseSRWLockExclusive(&g_lock);
        Sleep(1);
    }
	Log("AUTO-SSE RESULT module=%ls calls=%zu queued=%zu lazy=%zu failed=%zu skipped=%zu\r\n",
    moduleName, patchCalls, queuedCount, lazyCount, failedCount, skippedCount);

    prescanPromotionGuard.unlock();
    PromoteHotSites();

    Log("AUTO-SSE prescan complete module=%ls\r\n", moduleName);
}

static bool IsTargetModule(const wchar_t* baseName) noexcept {
    if (!baseName || !*baseName) return false;
    for (const std::wstring& name : g_targetModules) {
        if (_wcsicmp(baseName, name.c_str()) == 0) return true;
    }
    return false;
}

static void AddTargetModuleName(const wchar_t* first, size_t length) noexcept {
    if (!first || !length) return;

    const wchar_t* last = first + length;
    while (first < last && (*first == L' ' || *first == L'\t' || *first == L'\r' || *first == L'\n')) ++first;
    while (last > first && (last[-1] == L' ' || last[-1] == L'\t' || last[-1] == L'\r' || last[-1] == L'\n')) --last;
    if (last - first >= 2 && first[0] == L'"' && last[-1] == L'"') {
        ++first;
        --last;
        while (first < last && (*first == L' ' || *first == L'\t')) ++first;
        while (last > first && (last[-1] == L' ' || last[-1] == L'\t')) --last;
    }
    if (first == last || static_cast<size_t>(last - first) >= MAX_PATH) return;

    for (const wchar_t* p = first; p < last; ++p) {
        if (*p == L'\\' || *p == L'/') return;
    }

    try {
        std::wstring name(first, last);
        for (const std::wstring& existing : g_targetModules) {
            if (_wcsicmp(existing.c_str(), name.c_str()) == 0) return;
        }
        g_targetModules.emplace_back(std::move(name));
    }
    catch (...) {
    }
}

static void ParseTargetModules(const wchar_t* list) noexcept {
    g_targetModules.clear();
    if (!list) return;

    const wchar_t* current = list;
    while (*current) {
        const wchar_t* end = current;
        while (*end && *end != L';') ++end;
        AddTargetModuleName(current, static_cast<size_t>(end - current));
        current = *end ? end + 1 : end;
    }
}

static void LoadTargetModules(const wchar_t* ini) noexcept {
    constexpr wchar_t missingValue[] = L"{RCJIT_TARGET_MODULES_NOT_CONFIGURED}";
    wchar_t list[8192]{};
    const DWORD length = GetPrivateProfileStringW(
        L"rcjit", L"TargetModules", missingValue, list,
        static_cast<DWORD>(_countof(list)), ini);

    g_targetModules.clear();
    g_targetModulesExplicit = (wcscmp(list, missingValue) != 0);
    g_targetModulesTruncated = (length >= _countof(list) - 1);

    if (g_targetModulesTruncated) return;

    if (!g_targetModulesExplicit) {
        if (g_prescanAudioPlugins)
            AddTargetModuleName(L"AkConvolutionReverb.dll", sizeof(L"AkConvolutionReverb.dll") / sizeof(wchar_t) - 1);
        return;
    }

    ParseTargetModules(list);
}

static void AddForceSseModuleName(const wchar_t* first, size_t length) noexcept {
    if (!first || !length) return;
    const wchar_t* last = first + length;
    while (first < last && (*first == L' ' || *first == L'\t' || *first == L'\r' || *first == L'\n')) ++first;
    while (last > first && (last[-1] == L' ' || last[-1] == L'\t' || last[-1] == L'\r' || last[-1] == L'\n')) --last;
    if (last - first >= 2 && first[0] == L'"' && last[-1] == L'"') { ++first; --last; }
    if (first == last || static_cast<size_t>(last - first) >= MAX_PATH) return;
    for (const wchar_t* p = first; p < last; ++p) if (*p == L'\\' || *p == L'/') return;
    try {
        std::wstring name(first, last);
        for (const std::wstring& existing : g_forceSseModules)
            if (_wcsicmp(existing.c_str(), name.c_str()) == 0) return;
        g_forceSseModules.emplace_back(std::move(name));
    }
    catch (...) {}
}

static void ParseForceSseModules(const wchar_t* list) noexcept {
    g_forceSseModules.clear();
    if (!list) return;
    const wchar_t* current = list;
    while (*current) {
        const wchar_t* end = current;
        while (*end && *end != L';') ++end;
        AddForceSseModuleName(current, static_cast<size_t>(end - current));
        current = *end ? end + 1 : end;
    }
}

static void LoadForceSseModules(const wchar_t* ini) noexcept {
    constexpr wchar_t missingValue[] = L"{RCJIT_FORCE_SSE_MODULES_NOT_CONFIGURED}";
    wchar_t list[4096]{};
    const DWORD length = GetPrivateProfileStringW(
        L"rcjit", L"ForceSseModules", missingValue, list,
        static_cast<DWORD>(_countof(list)), ini);
    g_forceSseModulesTruncated = (length >= _countof(list) - 1);
    g_forceSseModules.clear();
    if (!g_forceSseModulesTruncated && wcscmp(list, missingValue) != 0)
        ParseForceSseModules(list);
    if (g_akForceSse)
        AddForceSseModuleName(L"AkConvolutionReverb.dll", _countof(L"AkConvolutionReverb.dll") - 1);
}

static constexpr uint32_t kAkSelectorRva = 0x6F53;
static constexpr uint32_t kAkSelectorResumeRva = 0x6F79;
static constexpr uint32_t kAkTargetRvas[7] = {
    0x6B60, 0x7190, 0x73C0, 0xA510, 0xA6C0, 0xA760, 0xA8C0
};
static constexpr uintptr_t kAkFunctionSlots[3] = { 0x98, 0xA0, 0xA8 };

struct ForceSsePatch {
    uint32_t rva;
    uint8_t length;
    uint8_t expected[8];
    uint8_t replacement[8];
};

struct ForceSseProfile {
    const wchar_t* moduleName;
    const char* profileName;
    uint32_t imageSize;
    uint32_t timeDateStamp;
    uint32_t checksum;
    uint32_t verifyRva;
    uint8_t verifyLength;
    uint8_t verifyBytes[16];
    const ForceSsePatch* patches;
    size_t patchCount;
};

static constexpr ForceSsePatch kAkConvolutionForceSsePatches[] = {
    { 0x6F0D, 2, { 0x75, 0x1C }, { 0xEB, 0x1C } },
    { 0x6F35, 2, { 0x75, 0x1C }, { 0xEB, 0x1C } }
};

static constexpr ForceSseProfile kForceSseProfiles[] = {
    {
        L"AkConvolutionReverb.dll",
        "Wwise AkConvolutionReverb x64 build 0x6A4BC924",
        0x3B000u,
        0x6A4BC924u,
        0x0003A891u,
        0x6F53u,
        7u,
        { 0xB8, 0x01, 0x00, 0x00, 0x00, 0xEB, 0x1F },
        kAkConvolutionForceSsePatches,
        _countof(kAkConvolutionForceSsePatches)
    }
};

static const ForceSseProfile* FindForceSseProfile(const wchar_t* baseName) noexcept {
    if (!baseName || !*baseName) return nullptr;
    for (const ForceSseProfile& profile : kForceSseProfiles)
        if (_wcsicmp(baseName, profile.moduleName) == 0) return &profile;
    return nullptr;
}

static bool IsReadableImageRange(uintptr_t address, size_t length) noexcept {
    if (!address || !length || address > UINTPTR_MAX - (length - 1)) return false;
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(reinterpret_cast<const void*>(address), &mbi, sizeof(mbi)) ||
        mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
        return false;
    const uintptr_t regionBase = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
    if (address < regionBase) return false;
    const uintptr_t offset = address - regionBase;
    return offset <= mbi.RegionSize && length <= mbi.RegionSize - offset;
}

static bool IsSafeLeafName(const wchar_t* first, size_t length, bool requireJson) noexcept {
    if (!first || !length || length >= MAX_PATH) return false;
    for (size_t i = 0; i < length; ++i) {
        const wchar_t c = first[i];
        if (c == L'\\' || c == L'/' || c == L':' || c < 0x20) return false;
    }
    if (length >= 2 && first[0] == L'.' && first[1] == L'.') return false;
    if (requireJson) {
        if (length < 6 || _wcsnicmp(first + length - 5, L".json", 5) != 0) return false;
    }
    return true;
}

static void AddNameToList(const wchar_t* first, size_t length, std::vector<std::wstring>& target,
    bool requireJson) noexcept {
    if (!first || !length) return;
    const wchar_t* last = first + length;
    while (first < last && (*first == L' ' || *first == L'\t' || *first == L'\r' || *first == L'\n')) ++first;
    while (last > first && (last[-1] == L' ' || last[-1] == L'\t' || last[-1] == L'\r' || last[-1] == L'\n')) --last;
    if (last - first >= 2 && first[0] == L'"' && last[-1] == L'"') { ++first; --last; }
    const size_t count = static_cast<size_t>(last - first);
    if (!count || !IsSafeLeafName(first, count, requireJson)) return;
    try {
        std::wstring value(first, last);
        for (const auto& existing : target)
            if (_wcsicmp(existing.c_str(), value.c_str()) == 0) return;
        if (target.size() < 128) target.emplace_back(std::move(value));
    }
    catch (...) {}
}

static void ParseNameList(const wchar_t* list, std::vector<std::wstring>& target, bool requireJson) noexcept {
    target.clear();
    if (!list) return;
    const wchar_t* current = list;
    while (*current) {
        const wchar_t* end = current;
        while (*end && *end != L';') ++end;
        AddNameToList(current, static_cast<size_t>(end - current), target, requireJson);
        current = *end ? end + 1 : end;
    }
}

struct JsonNode {
    enum class Kind : uint8_t { Null, Boolean, Number, String, Object, Array } kind{ Kind::Null };
    std::string scalar;
    std::vector<std::string> keys;
    std::vector<JsonNode> members;
    std::vector<JsonNode> elements;
};

class SmallJsonParser {
public:
    SmallJsonParser(const char* data, size_t size) noexcept : m_cur(data), m_end(data ? data + size : nullptr) {}
    bool Parse(JsonNode& root) noexcept {
        if (!m_cur || !m_end) return false;
        try {
            SkipSpace();
            if (!ParseValue(root, 0)) return false;
            SkipSpace();
            return m_cur == m_end;
        }
        catch (...) { return false; }
    }
private:
    const char* m_cur{};
    const char* m_end{};
    void SkipSpace() noexcept { while (m_cur < m_end && (*m_cur == ' ' || *m_cur == '\t' || *m_cur == '\r' || *m_cur == '\n')) ++m_cur; }
    bool ParseString(std::string& out) {
        if (m_cur >= m_end || *m_cur++ != '"') return false;
        out.clear();
        while (m_cur < m_end) {
            const unsigned char c = static_cast<unsigned char>(*m_cur++);
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (m_cur >= m_end) return false;
            const char e = *m_cur++;
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (m_end - m_cur < 4) return false;
                unsigned value = 0;
                for (int i = 0; i < 4; ++i) {
                    const char h = *m_cur++;
                    value <<= 4;
                    if (h >= '0' && h <= '9') value |= static_cast<unsigned>(h - '0');
                    else if (h >= 'a' && h <= 'f') value |= static_cast<unsigned>(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') value |= static_cast<unsigned>(h - 'A' + 10);
                    else return false;
                }
                if (value <= 0x7Fu) out.push_back(static_cast<char>(value));
                else if (value <= 0x7FFu) { out.push_back(static_cast<char>(0xC0u | (value >> 6))); out.push_back(static_cast<char>(0x80u | (value & 0x3Fu))); }
                else { out.push_back(static_cast<char>(0xE0u | (value >> 12))); out.push_back(static_cast<char>(0x80u | ((value >> 6) & 0x3Fu))); out.push_back(static_cast<char>(0x80u | (value & 0x3Fu))); }
                break;
            }
            default: return false;
            }
        }
        return false;
    }
    bool ParseValue(JsonNode& out, unsigned depth) {
        if (depth > 16) return false;
        SkipSpace();
        if (m_cur >= m_end) return false;
        if (*m_cur == '"') { out.kind = JsonNode::Kind::String; return ParseString(out.scalar); }
        if (*m_cur == '{') {
            ++m_cur; out.kind = JsonNode::Kind::Object; SkipSpace();
            if (m_cur < m_end && *m_cur == '}') { ++m_cur; return true; }
            for (size_t count = 0; count < 256; ++count) {
                SkipSpace(); std::string key;
                if (!ParseString(key)) return false;
                SkipSpace(); if (m_cur >= m_end || *m_cur++ != ':') return false;
                JsonNode value; if (!ParseValue(value, depth + 1)) return false;
                out.keys.emplace_back(std::move(key));
                out.members.emplace_back(std::move(value));
                SkipSpace(); if (m_cur >= m_end) return false;
                if (*m_cur == '}') { ++m_cur; return true; }
                if (*m_cur++ != ',') return false;
            }
            return false;
        }
        if (*m_cur == '[') {
            ++m_cur; out.kind = JsonNode::Kind::Array; SkipSpace();
            if (m_cur < m_end && *m_cur == ']') { ++m_cur; return true; }
            for (size_t count = 0; count < 256; ++count) {
                JsonNode value; if (!ParseValue(value, depth + 1)) return false;
                out.elements.emplace_back(std::move(value));
                SkipSpace(); if (m_cur >= m_end) return false;
                if (*m_cur == ']') { ++m_cur; return true; }
                if (*m_cur++ != ',') return false;
            }
            return false;
        }
        const char* start = m_cur;
        while (m_cur < m_end && ((*m_cur >= '0' && *m_cur <= '9') || *m_cur == '-' || *m_cur == '+' || *m_cur == '.' || *m_cur == 'e' || *m_cur == 'E' || (*m_cur >= 'a' && *m_cur <= 'z'))) ++m_cur;
        if (start == m_cur) return false;
        out.scalar.assign(start, m_cur);
        if (out.scalar == "true" || out.scalar == "false") out.kind = JsonNode::Kind::Boolean;
        else if (out.scalar == "null") out.kind = JsonNode::Kind::Null;
        else out.kind = JsonNode::Kind::Number;
        return true;
    }
};

static const JsonNode* JsonMember(const JsonNode& node, const char* key) noexcept {
    if (node.kind != JsonNode::Kind::Object || !key) return nullptr;
    const size_t count = (std::min)(node.keys.size(), node.members.size());
    for (size_t i = 0; i < count; ++i) if (node.keys[i] == key) return &node.members[i];
    return nullptr;
}

static bool JsonString(const JsonNode& node, const char* key, std::string& value) {
    const JsonNode* field = JsonMember(node, key);
    if (!field || field->kind != JsonNode::Kind::String) return false;
    value = field->scalar;
    return true;
}

static bool ParseHexU32(const std::string& text, uint32_t& value) noexcept {
    if (text.empty() || text.size() > 10) return false;
    const char* p = text.c_str();
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p += 2;
    if (!*p) return false;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(p, &end, 16);
    if (!end || *end || parsed > 0xFFFFFFFFul) return false;
    value = static_cast<uint32_t>(parsed);
    return true;
}

static bool ParseHexByteString(const std::string& text, std::vector<uint8_t>& bytes, size_t maxBytes) {
    bytes.clear();
    int high = -1;
    for (char c : text) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' || c == '-') continue;
        int nibble = -1;
        if (c >= '0' && c <= '9') nibble = c - '0';
        else if (c >= 'a' && c <= 'f') nibble = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') nibble = c - 'A' + 10;
        else return false;
        if (high < 0) high = nibble;
        else {
            if (bytes.size() >= maxBytes) return false;
            bytes.push_back(static_cast<uint8_t>((high << 4) | nibble));
            high = -1;
        }
    }
    return high < 0 && !bytes.empty();
}

static bool ReadWholeFile(const wchar_t* path, std::string& data, DWORD maxBytes) noexcept {
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(file, &size) && size.QuadPart > 0 && size.QuadPart <= maxBytes;
    if (ok) {
        try {
            data.resize(static_cast<size_t>(size.QuadPart));
            DWORD read = 0;
            ok = ReadFile(file, data.data(), static_cast<DWORD>(data.size()), &read, nullptr) && read == data.size();
        }
        catch (...) { ok = false; }
    }
    CloseHandle(file);
    if (!ok) data.clear();
    return ok;
}

static bool WriteWholeFile(const wchar_t* path, const std::string& data) noexcept {
    HANDLE file = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const bool ok = WriteFile(file, data.data(), static_cast<DWORD>(data.size()), &written, nullptr) && written == data.size();
    FlushFileBuffers(file);
    CloseHandle(file);
    return ok;
}

static bool EnsureDirectoryTree(const std::wstring& directory) noexcept {
    if (directory.empty()) return false;
    try {
        std::wstring current = directory;
        for (size_t i = 0; i < current.size(); ++i) {
            if (current[i] != L'\\' && current[i] != L'/') continue;
            if (i == 0 || (i == 2 && current.size() > 2 && current[1] == L':')) continue;
            const std::wstring part = current.substr(0, i);
            if (!part.empty()) CreateDirectoryW(part.c_str(), nullptr);
        }
        if (CreateDirectoryW(current.c_str(), nullptr)) return true;
        return GetLastError() == ERROR_ALREADY_EXISTS;
    }
    catch (...) { return false; }
}

static bool AppendPath(std::wstring& out, const std::wstring& base, const std::wstring& leaf) noexcept {
    try {
        out = base;
        if (!out.empty() && out.back() != L'\\' && out.back() != L'/') out.push_back(L'\\');
        out += leaf;
        return out.size() < 32760;
    }
    catch (...) { return false; }
}

static bool LoadJsonForceSseProfile(const std::wstring& fileName, JsonForceSseProfile& out, std::string& reason) {
    std::wstring path;
    if (!AppendPath(path, g_sseProfileDir, fileName)) { reason = "profile path too long"; return false; }
    std::string text;
    if (!ReadWholeFile(path.c_str(), text, 256u * 1024u)) { reason = "cannot read JSON (missing, empty, or larger than 256 KiB)"; return false; }
    JsonNode root;
    SmallJsonParser parser(text.data(), text.size());
    if (!parser.Parse(root) || root.kind != JsonNode::Kind::Object) { reason = "invalid JSON"; return false; }

    std::string format, status, moduleName, architecture, number, target;
    if (!JsonString(root, "format", format) || format != "RuntimeCompatJIT.SSEProfile" ||
        !JsonString(root, "status", status) || status != "verified" ||
        !JsonString(root, "module", moduleName) ||
        !JsonString(root, "architecture", architecture) || architecture != "x64") {
        reason = "format/status/module/architecture invalid; only verified x64 profiles are loadable";
        return false;
    }
    wchar_t moduleWide[MAX_PATH]{};
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, moduleName.c_str(), -1, moduleWide, MAX_PATH) <= 0 ||
        !IsSafeLeafName(moduleWide, wcslen(moduleWide), false)) { reason = "invalid module name"; return false; }
    const JsonNode* version = JsonMember(root, "version");
    if (!version || version->kind != JsonNode::Kind::Number ||
        (version->scalar != "1" && version->scalar != "2")) { reason = "unsupported profile version"; return false; }

    JsonForceSseProfile candidate{};
    candidate.moduleName = moduleWide;
    candidate.fileName = fileName;
    JsonString(root, "profile_name", candidate.profileName);
    if (version->scalar == "1") {
        candidate.mainExecutable = false;
    } else {
        if (!JsonString(root, "target", target) || (target != "module" && target != "main_executable")) {
            reason = "version 2 requires target=module or target=main_executable"; return false;
        }
        candidate.mainExecutable = (target == "main_executable");
    }
    if (candidate.mainExecutable) {
        const JsonNode* aliases = JsonMember(root, "aliases");
        if (aliases) {
            if (aliases->kind != JsonNode::Kind::Array || aliases->elements.size() > 8) {
                reason = "aliases must be an array with at most 8 executable names"; return false;
            }
            try {
                for (const JsonNode& item : aliases->elements) {
                    if (item.kind != JsonNode::Kind::String || item.scalar.empty()) {
                        reason = "invalid executable alias"; return false;
                    }
                    wchar_t alias[MAX_PATH]{};
                    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, item.scalar.c_str(), -1, alias, MAX_PATH) <= 0 ||
                        !IsSafeLeafName(alias, wcslen(alias), false)) {
                        reason = "unsafe executable alias"; return false;
                    }
                    bool duplicateAlias = (_wcsicmp(alias, candidate.moduleName.c_str()) == 0);
                    for (const auto& existingAlias : candidate.aliases)
                        duplicateAlias = duplicateAlias || (_wcsicmp(alias, existingAlias.c_str()) == 0);
                    if (!duplicateAlias) candidate.aliases.emplace_back(alias);
                }
            }
            catch (...) { reason = "alias allocation failed"; return false; }
        }
    }

    if (JsonString(root, "machine", number)) {
        uint32_t machine = 0;
        if (!ParseHexU32(number, machine) || machine > 0xFFFFu) { reason = "invalid PE machine"; return false; }
        candidate.machine = static_cast<uint16_t>(machine);
    }
    if (!JsonString(root, "image_size", number) || !ParseHexU32(number, candidate.imageSize) ||
        !JsonString(root, "timestamp", number) || !ParseHexU32(number, candidate.timeDateStamp) ||
        !JsonString(root, "checksum", number) || !ParseHexU32(number, candidate.checksum) ||
        !JsonString(root, "verify_rva", number) || !ParseHexU32(number, candidate.verifyRva)) {
        reason = "missing or invalid PE fingerprint"; return false;
    }
    if (!candidate.mainExecutable && !candidate.imageSize) {
        reason = "module profiles require a nonzero image_size"; return false;
    }
    if (!JsonString(root, "verify_bytes", number) || !ParseHexByteString(number, candidate.verifyBytes, 32)) {
        reason = "invalid verify_bytes"; return false;
    }
    const JsonNode* patches = JsonMember(root, "patches");
    if (!patches || patches->kind != JsonNode::Kind::Array || patches->elements.empty() || patches->elements.size() > 16) {
        reason = "patches must contain 1..16 entries"; return false;
    }
    try {
        for (const JsonNode& item : patches->elements) {
            JsonForceSsePatch patch{};
            if (item.kind != JsonNode::Kind::Object ||
                !JsonString(item, "rva", number) || !ParseHexU32(number, patch.rva)) { reason = "invalid patch RVA"; return false; }
            std::string expected, replacement;
            if (!JsonString(item, "expected", expected) || !ParseHexByteString(expected, patch.expected, 16) ||
                !JsonString(item, "replacement", replacement) || !ParseHexByteString(replacement, patch.replacement, 16) ||
                patch.expected.size() != patch.replacement.size() || patch.expected.size() > 8) {
                reason = "invalid patch byte arrays"; return false;
            }
            candidate.patches.emplace_back(std::move(patch));
        }
    }
    catch (...) { reason = "allocation failed"; return false; }
    out = std::move(candidate);
    return true;
}

static void LoadSseProfileConfig(const wchar_t* ini, const wchar_t* moduleDirectory) noexcept {
    wchar_t profileDir[MAX_PATH]{};
    GetPrivateProfileStringW(L"rcjit", L"SseProfileDir", L".\\Profiles", profileDir, MAX_PATH, ini);
    const bool absolute = (profileDir[0] == L'\\' && profileDir[1] == L'\\') ||
        (wcslen(profileDir) > 2 && profileDir[1] == L':');
    try {
        if (absolute) g_sseProfileDir = profileDir;
        else {
            g_sseProfileDir = moduleDirectory ? moduleDirectory : L"";
            if (!g_sseProfileDir.empty() && g_sseProfileDir.back() != L'\\') g_sseProfileDir.push_back(L'\\');
            g_sseProfileDir += profileDir;
        }
    }
    catch (...) { g_sseProfileDir.clear(); }

    g_autoTranslateSseModules = static_cast<int>(GetPrivateProfileIntW(
        L"rcjit", L"AutoTranslateSseModules", 1, ini)) != 0;

    wchar_t analyzeList[8192]{};
    const DWORD analyzeLength = GetPrivateProfileStringW(L"rcjit", L"AnalyzeSseModules", L"", analyzeList, _countof(analyzeList), ini);
    g_analyzeSseModulesTruncated = analyzeLength >= _countof(analyzeList) - 1;
    g_analyzeSseModules.clear();
    if (!g_analyzeSseModulesTruncated) ParseNameList(analyzeList, g_analyzeSseModules, false);

    wchar_t profileList[8192]{};
    const DWORD profileLength = GetPrivateProfileStringW(L"rcjit", L"ForceSseProfiles", L"", profileList, _countof(profileList), ini);
    g_forceSseProfilesTruncated = profileLength >= _countof(profileList) - 1;
    g_forceSseProfileFiles.clear();
    g_jsonForceSseProfiles.clear();
    if (!g_forceSseProfilesTruncated) ParseNameList(profileList, g_forceSseProfileFiles, true);

    if (!g_sseProfileDir.empty() && (!g_analyzeSseModules.empty() || !g_forceSseProfileFiles.empty()))
        EnsureDirectoryTree(g_sseProfileDir);
    for (const std::wstring& fileName : g_forceSseProfileFiles) {
        try {
            JsonForceSseProfile profile{};
            std::string reason;
            if (LoadJsonForceSseProfile(fileName, profile, reason)) {
                auto profileHasExeName = [](const JsonForceSseProfile& candidate, const std::wstring& name) noexcept {
                    if (_wcsicmp(candidate.moduleName.c_str(), name.c_str()) == 0) return true;
                    for (const auto& alias : candidate.aliases)
                        if (_wcsicmp(alias.c_str(), name.c_str()) == 0) return true;
                    return false;
                };
                bool duplicate = false;
                for (const auto& existing : g_jsonForceSseProfiles) {
                    if (existing.mainExecutable != profile.mainExecutable) continue;
                    if (!profile.mainExecutable) {
                        duplicate = (_wcsicmp(existing.moduleName.c_str(), profile.moduleName.c_str()) == 0);
                    } else {
                        duplicate = profileHasExeName(existing, profile.moduleName);
                        for (const auto& alias : profile.aliases)
                            duplicate = duplicate || profileHasExeName(existing, alias);
                    }
                    if (duplicate) break;
                }
                if (!duplicate) g_jsonForceSseProfiles.emplace_back(std::move(profile));
                else Log("FORCE-SSE JSON skipped duplicate target profile file=%ls\r\n", fileName.c_str());
            }
            else {
                Log("FORCE-SSE JSON rejected file=%ls reason=%s\r\n", fileName.c_str(), reason.c_str());
            }
        }
        catch (...) {
            Log("FORCE-SSE JSON rejected file=%ls reason=allocation failure\r\n", fileName.c_str());
        }
    }
}

static bool IsAnalyzeSseModule(const wchar_t* baseName) noexcept {
    if (!baseName || !*baseName) return false;
    for (const auto& name : g_analyzeSseModules) if (_wcsicmp(baseName, name.c_str()) == 0) return true;
    return false;
}

static void PrescanConfiguredMainExecutable() noexcept {
    if (!g_autoTranslateSseModules || g_analyzeSseModules.empty()) return;
    HMODULE mainImage = GetModuleHandleW(nullptr);
    if (!mainImage) return;
    wchar_t path[MAX_PATH]{};
    if (!GetModuleFileNameW(mainImage, path, MAX_PATH)) return;
    const wchar_t* baseName = wcsrchr(path, L'\\');
    baseName = baseName ? baseName + 1 : path;
    if (!IsAnalyzeSseModule(baseName)) return;
    if (InterlockedCompareExchange(&g_mainSseAutoPrescanStarted, 1, 0) != 0) return;
    Log("AUTO-SSE main executable selected module=%ls mode=background-prescan batch=%u\r\n",
        baseName, g_prescan ? 32u : 8u);
    PrescanModule(mainImage, g_prescan ? 32u : 8u);
}

static bool ModuleQueueEnabled() noexcept {
    if (g_scanModules != 0 || !g_analyzeSseModules.empty() || !g_forceSseModules.empty()) return true;
    for (const auto& profile : g_jsonForceSseProfiles)
        if (!profile.mainExecutable) return true;
    return false;
}

static bool IsJsonForceSseModule(const wchar_t* baseName) noexcept {
    if (!baseName || !*baseName) return false;
    for (const auto& profile : g_jsonForceSseProfiles)
        if (!profile.mainExecutable && _wcsicmp(baseName, profile.moduleName.c_str()) == 0) return true;
    return false;
}

static bool HasMainExecutableSseProfile() noexcept {
    for (const auto& profile : g_jsonForceSseProfiles)
        if (profile.mainExecutable) return true;
    return false;
}

static bool MatchesMainExecutableProfile(const JsonForceSseProfile& profile, const wchar_t* baseName) noexcept {
    if (!baseName || !*baseName) return false;
    if (_wcsicmp(baseName, profile.moduleName.c_str()) == 0) return true;
    for (const auto& alias : profile.aliases)
        if (_wcsicmp(baseName, alias.c_str()) == 0) return true;
    return false;
}

static bool ApplyJsonForceSseProfile(HMODULE module, const wchar_t* baseName, bool mainExecutable = false) noexcept {
    if (!module || !ImageStillMapped(module)) return false;
    const JsonForceSseProfile* profile = nullptr;
    for (const auto& candidate : g_jsonForceSseProfiles) {
        if (candidate.mainExecutable != mainExecutable) continue;
        if (mainExecutable) {
            if (!MatchesMainExecutableProfile(candidate, baseName)) continue;
        } else if (!baseName || _wcsicmp(baseName, candidate.moduleName.c_str()) != 0) {
            continue;
        }
        profile = &candidate;
        break;
    }
    if (!profile) {
        if (mainExecutable && baseName && *baseName && HasMainExecutableSseProfile())
            Log("FORCE-SSE JSON: no main executable profile matches %ls\r\n", baseName);
        return false;
    }

    const wchar_t* displayName = (baseName && *baseName) ? baseName : profile->moduleName.c_str();
    const uintptr_t base = reinterpret_cast<uintptr_t>(module);
    if (!IsReadableImageRange(base, sizeof(IMAGE_DOS_HEADER))) return false;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || static_cast<uint32_t>(dos->e_lfanew) > 0x100000u ||
        !IsReadableImageRange(base + static_cast<uint32_t>(dos->e_lfanew), sizeof(IMAGE_NT_HEADERS64))) {
        Log("FORCE-SSE JSON skipped: invalid PE headers target=%ls\r\n", displayName); return false;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const uint32_t runtimeImageSize = nt->OptionalHeader.SizeOfImage;
    const bool peFingerprintMismatch = profile->mainExecutable
        ? ((profile->imageSize && runtimeImageSize != profile->imageSize) ||
           (profile->timeDateStamp && nt->FileHeader.TimeDateStamp != profile->timeDateStamp) ||
           (profile->checksum && nt->OptionalHeader.CheckSum != profile->checksum))
        : (runtimeImageSize != profile->imageSize || nt->FileHeader.TimeDateStamp != profile->timeDateStamp ||
           nt->OptionalHeader.CheckSum != profile->checksum);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        nt->FileHeader.Machine != profile->machine || peFingerprintMismatch) {
        Log("FORCE-SSE JSON identity mismatch file=%ls target=%ls machine=%04X size=%X timestamp=%08X checksum=%08X\r\n",
            profile->fileName.c_str(), displayName, nt->FileHeader.Machine, runtimeImageSize,
            nt->FileHeader.TimeDateStamp, nt->OptionalHeader.CheckSum);
        return false;
    }
    if (profile->verifyBytes.empty() || profile->verifyBytes.size() > 32 ||
        profile->verifyRva > runtimeImageSize || profile->verifyBytes.size() > runtimeImageSize - profile->verifyRva ||
        !IsReadableImageRange(base + profile->verifyRva, profile->verifyBytes.size()) ||
        std::memcmp(reinterpret_cast<const void*>(base + profile->verifyRva), profile->verifyBytes.data(), profile->verifyBytes.size()) != 0) {
        Log("FORCE-SSE JSON verify signature mismatch file=%ls rva=0x%X\r\n", profile->fileName.c_str(), profile->verifyRva);
        return false;
    }
    if (profile->patches.empty() || profile->patches.size() > 16) return false;

    bool allApplied = true;
    for (size_t i = 0; i < profile->patches.size(); ++i) {
        const auto& patch = profile->patches[i];
        if (patch.expected.empty() || patch.expected.size() != patch.replacement.size() || patch.expected.size() > 8 ||
            patch.rva > runtimeImageSize || patch.expected.size() > runtimeImageSize - patch.rva ||
            !IsReadableImageRange(base + patch.rva, patch.expected.size())) {
            Log("FORCE-SSE JSON invalid patch range file=%ls index=%zu\r\n", profile->fileName.c_str(), i); return false;
        }
        const auto* bytes = reinterpret_cast<const uint8_t*>(base + patch.rva);
        const bool expected = std::memcmp(bytes, patch.expected.data(), patch.expected.size()) == 0;
        const bool replacement = std::memcmp(bytes, patch.replacement.data(), patch.replacement.size()) == 0;
        if (!expected && !replacement) {
            Log("FORCE-SSE JSON patch bytes mismatch file=%ls index=%zu rva=0x%X\r\n", profile->fileName.c_str(), i, patch.rva); return false;
        }
        allApplied = allApplied && replacement;
    }
    if (allApplied) {
        Log("FORCE-SSE JSON already applied file=%ls target=%ls patches=%zu\r\n",
            profile->fileName.c_str(), displayName, profile->patches.size());
        return true;
    }

    SYSTEM_INFO systemInfo{};
    GetSystemInfo(&systemInfo);
    const uintptr_t pageSize = systemInfo.dwPageSize ? systemInfo.dwPageSize : 0x1000u;
    if ((pageSize & (pageSize - 1u)) != 0) return false;
    const uintptr_t pageMask = pageSize - 1u;
    struct PageProtection { uintptr_t address{}; DWORD oldProtection{}; } pages[16]{};
    size_t pageCount = 0;
    for (const auto& patch : profile->patches) {
        const uintptr_t address = base + patch.rva;
        if (((address + patch.expected.size() - 1u) & ~pageMask) != (address & ~pageMask)) {
            Log("FORCE-SSE JSON rejected: patch crosses page file=%ls rva=0x%X\r\n", profile->fileName.c_str(), patch.rva);
            return false;
        }
        const uintptr_t page = address & ~pageMask;
        bool found = false;
        for (size_t i = 0; i < pageCount; ++i) if (pages[i].address == page) { found = true; break; }
        if (!found) pages[pageCount++].address = page;
    }

    ScopedSrwExclusive patchGuard(g_codePatchLock);
    if (!ImageStillMapped(module) ||
        std::memcmp(reinterpret_cast<const void*>(base + profile->verifyRva), profile->verifyBytes.data(), profile->verifyBytes.size()) != 0) {
        Log("FORCE-SSE JSON aborted: image/signature changed before commit file=%ls target=%ls\r\n", profile->fileName.c_str(), displayName); return false;
    }
    bool anyReplacement = false;
    bool allExpected = true;
    for (const auto& patch : profile->patches) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(base + patch.rva);
        const bool expected = std::memcmp(bytes, patch.expected.data(), patch.expected.size()) == 0;
        const bool replacement = std::memcmp(bytes, patch.replacement.data(), patch.replacement.size()) == 0;
        if (!expected && !replacement) {
            Log("FORCE-SSE JSON aborted: patch bytes changed before commit file=%ls rva=0x%X\r\n", profile->fileName.c_str(), patch.rva);
            return false;
        }
        anyReplacement = anyReplacement || replacement;
        allExpected = allExpected && expected;
    }
    if (!allExpected) {
        if (anyReplacement)
            Log("FORCE-SSE JSON aborted: mixed original/replacement patch state file=%ls target=%ls\r\n", profile->fileName.c_str(), displayName);
        return false;
    }

    size_t writablePages = 0;
    for (; writablePages < pageCount; ++writablePages) {
        if (!SetMemoryProtection(reinterpret_cast<void*>(pages[writablePages].address), pageSize,
            PAGE_EXECUTE_READWRITE, &pages[writablePages].oldProtection)) {
            const DWORD error = GetLastError();
            const uintptr_t failedPage = pages[writablePages].address;
            while (writablePages > 0) {
                --writablePages;
                DWORD ignored{};
                SetMemoryProtection(reinterpret_cast<void*>(pages[writablePages].address), pageSize,
                    pages[writablePages].oldProtection, &ignored);
            }
            Log("FORCE-SSE JSON VirtualProtect failed error=%lu file=%ls page=%p\r\n",
                static_cast<unsigned long>(error), profile->fileName.c_str(), reinterpret_cast<void*>(failedPage));
            return false;
        }
    }

    for (const auto& patch : profile->patches) {
        std::memcpy(reinterpret_cast<void*>(base + patch.rva), patch.replacement.data(), patch.replacement.size());
        FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(base + patch.rva), patch.replacement.size());
    }

    bool protectionRestoreOk = true;
    for (size_t i = 0; i < pageCount; ++i) {
        DWORD ignored{};
        if (!SetMemoryProtection(reinterpret_cast<void*>(pages[i].address), pageSize, pages[i].oldProtection, &ignored))
            protectionRestoreOk = false;
    }
    if (!protectionRestoreOk)
        Log("FORCE-SSE JSON warning: one or more page protections could not be restored file=%ls\r\n", profile->fileName.c_str());
    Log("FORCE-SSE JSON applied file=%ls profile=%s target=%ls patches=%zu pages=%zu\r\n",
        profile->fileName.c_str(), profile->profileName.empty() ? "(unnamed)" : profile->profileName.c_str(),
        displayName, profile->patches.size(), pageCount);
    return true;
}

static bool ApplyMainExecutableSseProfile(HMODULE executable) noexcept {
    if (!executable || !HasMainExecutableSseProfile()) return false;
    wchar_t path[MAX_PATH]{};
    if (!GetModuleFileNameW(executable, path, MAX_PATH)) {
        Log("FORCE-SSE EXE profile: cannot resolve main executable path\r\n");
        return false;
    }
    const wchar_t* baseName = wcsrchr(path, L'\\');
    baseName = baseName ? baseName + 1 : path;
    return ApplyJsonForceSseProfile(executable, baseName, true);
}

static std::string BytesToHex(const uint8_t* bytes, size_t length) {
    char buffer[4]{};
    std::string out;
    for (size_t i = 0; i < length; ++i) {
        sprintf_s(buffer, "%02X", bytes[i]);
        if (!out.empty()) out.push_back(' ');
        out += buffer;
    }
    return out;
}

static bool BuildSseProfileFileName(const wchar_t* moduleName, std::wstring& fileName) noexcept {
    if (!moduleName || !*moduleName) return false;
    try {
        fileName = moduleName;
        if (fileName.size() < 5 || _wcsicmp(fileName.c_str() + fileName.size() - 4, L".dll") != 0)
            return false;
        fileName.resize(fileName.size() - 4);
        fileName += L".json";
        return IsSafeLeafName(fileName.c_str(), fileName.size(), true);
    }
    catch (...) { fileName.clear(); return false; }
}

static bool ValidateBuiltinSseProfileImage(HMODULE module, const IMAGE_NT_HEADERS64* nt,
    const ForceSseProfile& profile, const char*& reason) noexcept {
    if (!module || !nt || !ImageStillMapped(module)) { reason = "module is not mapped"; return false; }
    const uintptr_t base = reinterpret_cast<uintptr_t>(module);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
        nt->OptionalHeader.SizeOfImage != profile.imageSize ||
        nt->FileHeader.TimeDateStamp != profile.timeDateStamp ||
        nt->OptionalHeader.CheckSum != profile.checksum) {
        reason = "PE machine/image-size/timestamp/checksum mismatch"; return false;
    }
    if (!profile.verifyLength || profile.verifyLength > sizeof(profile.verifyBytes) ||
        profile.verifyRva > profile.imageSize || profile.verifyLength > profile.imageSize - profile.verifyRva ||
        !IsReadableImageRange(base + profile.verifyRva, profile.verifyLength) ||
        std::memcmp(reinterpret_cast<const void*>(base + profile.verifyRva), profile.verifyBytes, profile.verifyLength) != 0) {
        reason = "module verification signature mismatch"; return false;
    }
    if (!profile.patches || !profile.patchCount || profile.patchCount > 16) {
        reason = "profile patch table is empty or too large"; return false;
    }
    uint32_t minRva = UINT32_MAX, maxRva = 0;
    for (size_t i = 0; i < profile.patchCount; ++i) {
        const ForceSsePatch& patch = profile.patches[i];
        if (!patch.length || patch.length > sizeof(patch.expected) || patch.rva > profile.imageSize ||
            patch.length > profile.imageSize - patch.rva || !IsReadableImageRange(base + patch.rva, patch.length)) {
            reason = "patch range is invalid"; return false;
        }
        const uint8_t* current = reinterpret_cast<const uint8_t*>(base + patch.rva);
        const bool expectedMatch = std::memcmp(current, patch.expected, patch.length) == 0;
        const bool replacementMatch = std::memcmp(current, patch.replacement, patch.length) == 0;
        if (!expectedMatch && !replacementMatch) {
            reason = "patch original bytes do not match"; return false;
        }
        minRva = (std::min)(minRva, patch.rva);
        maxRva = (std::max)(maxRva, patch.rva + patch.length);
        for (size_t j = 0; j < i; ++j) {
            const ForceSsePatch& prior = profile.patches[j];
            if (patch.rva < prior.rva + prior.length && prior.rva < patch.rva + patch.length) {
                reason = "patch ranges overlap"; return false;
            }
        }
    }
    const SYSTEM_INFO systemInfo = [] { SYSTEM_INFO info{}; GetSystemInfo(&info); return info; }();
    const uintptr_t pageMask = static_cast<uintptr_t>(systemInfo.dwPageSize ? systemInfo.dwPageSize : 4096u) - 1u;
    if (maxRva <= minRva || maxRva - minRva > 0x10000u ||
        ((base + minRva) & ~pageMask) != ((base + maxRva - 1u) & ~pageMask)) {
        reason = "patches do not fit inside one page"; return false;
    }
    reason = nullptr;
    return true;
}

static bool WriteVerifiedJsonProfile(const std::wstring& outputPath, const wchar_t* moduleName,
    const ForceSseProfile& profile) noexcept {
    try {
        char moduleUtf8[MAX_PATH * 4]{};
        if (WideCharToMultiByte(CP_UTF8, 0, moduleName, -1, moduleUtf8,
            static_cast<int>(sizeof(moduleUtf8)), nullptr, nullptr) <= 0) return false;
        char buffer[1024]{};
        std::string json;
        json += "{\r\n  \"format\": \"RuntimeCompatJIT.SSEProfile\",\r\n  \"version\": 1,\r\n";
        sprintf_s(buffer, "  \"profile_name\": \"%s\",\r\n", profile.profileName ? profile.profileName : "Verified SSE profile");
        json += buffer;
        sprintf_s(buffer, "  \"module\": \"%s\",\r\n  \"architecture\": \"x64\",\r\n  \"status\": \"verified\",\r\n", moduleUtf8);
        json += buffer;
        sprintf_s(buffer, "  \"machine\": \"0x%04X\",\r\n  \"image_size\": \"0x%X\",\r\n  \"timestamp\": \"0x%08X\",\r\n  \"checksum\": \"0x%08X\",\r\n  \"verify_rva\": \"0x%X\",\r\n",
            IMAGE_FILE_MACHINE_AMD64, profile.imageSize, profile.timeDateStamp, profile.checksum, profile.verifyRva);
        json += buffer;
        json += "  \"verify_bytes\": \"";
        json += BytesToHex(profile.verifyBytes, profile.verifyLength);
        json += "\",\r\n  \"patches\": [\r\n";
        for (size_t i = 0; i < profile.patchCount; ++i) {
            const auto& patch = profile.patches[i];
            sprintf_s(buffer, "    { \"rva\": \"0x%X\", \"expected\": \"%s\", \"replacement\": \"%s\" }%s\r\n",
                patch.rva, BytesToHex(patch.expected, patch.length).c_str(), BytesToHex(patch.replacement, patch.length).c_str(),
                (i + 1 == profile.patchCount) ? "" : ",");
            json += buffer;
        }
        json += "  ]\r\n}\r\n";
        return WriteWholeFile(outputPath.c_str(), json);
    }
    catch (...) { return false; }
}

struct SseBranchCandidate { uint32_t rva{}; uint32_t functionBeginRva{}; uint8_t length{}; std::string mnemonic; std::string bytes; };
struct SseFunctionSummary { uint32_t beginRva{}; uint32_t endRva{}; uint32_t vex{}; uint32_t ymm{}; uint32_t legacyXmm{}; uint32_t cpuid{}; uint32_t xgetbv{}; };
static bool HasXmmOperand(const ZydisDecodedInstruction& inst, const ZydisDecodedOperand* ops) noexcept {
    for (uint8_t i = 0; i < inst.operand_count_visible; ++i)
        if (ops[i].type == ZYDIS_OPERAND_TYPE_REGISTER && ops[i].reg.value >= ZYDIS_REGISTER_XMM0 && ops[i].reg.value <= ZYDIS_REGISTER_XMM15) return true;
    return false;
}

static bool WideToUtf8String(const wchar_t* value, std::string& out) noexcept {
    if (!value) return false;
    const int needed = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return false;
    try {
        std::vector<char> buffer(static_cast<size_t>(needed));
        if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, buffer.data(), needed, nullptr, nullptr) <= 0)
            return false;
        out.assign(buffer.data());
        return true;
    }
    catch (...) { return false; }
}

static void AppendJsonQuoted(std::string& out, const std::string& value) {
    static const char hex[] = "0123456789ABCDEF";
    out.push_back('"');
    for (unsigned char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                out += "\\u00";
                out.push_back(hex[(c >> 4) & 0xF]);
                out.push_back(hex[c & 0xF]);
            } else out.push_back(static_cast<char>(c));
            break;
        }
    }
    out.push_back('"');
}

static bool BuildSseAnalysisFileNames(const wchar_t* moduleName, std::wstring& analysisName,
    std::wstring& candidateName) noexcept {
    if (!moduleName || !*moduleName) return false;
    try {
        std::wstring baseName(moduleName);
        analysisName = baseName + L".analysis.json";
        candidateName = baseName + L".candidate.json";
        return IsSafeLeafName(analysisName.c_str(), analysisName.size(), true) &&
            IsSafeLeafName(candidateName.c_str(), candidateName.size(), true);
    }
    catch (...) { analysisName.clear(); candidateName.clear(); return false; }
}

static bool WriteSseAnalysisArtifact(const std::wstring& outputPath, const std::string& json) noexcept {
    try {
        const std::wstring tempPath = outputPath + L".tmp";
        if (!WriteWholeFile(tempPath.c_str(), json)) {
            DeleteFileW(tempPath.c_str());
            return false;
        }
        if (!MoveFileExW(tempPath.c_str(), outputPath.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            const DWORD error = GetLastError();
            DeleteFileW(tempPath.c_str());
            Log("SSE-ANALYZE artifact commit failed path=%ls error=%lu\r\n", outputPath.c_str(), static_cast<unsigned long>(error));
            return false;
        }
        return true;
    }
    catch (...) { return false; }
}

static void AppendJsonRvaArray(std::string& json, const char* name, const std::vector<uint32_t>& values,
    size_t limit = 128) {
    char buffer[32]{};
    json += "  \""; json += name; json += "\": [";
    const size_t count = (std::min)(values.size(), limit);
    for (size_t i = 0; i < count; ++i) {
        sprintf_s(buffer, "\"0x%X\"", values[i]);
        if (i) json += ", ";
        json += buffer;
    }
    json += "],\r\n";
}

static void AppendJsonFunctionCandidates(std::string& json, const std::vector<SseFunctionSummary>& functions) {
    char buffer[256]{};
    json += "  \"function_candidates\": [\r\n";
    for (size_t i = 0; i < functions.size(); ++i) {
        const auto& f = functions[i];
        const char* kind = (f.vex >= 2 && f.legacyXmm >= 4) ? "MIXED" :
            (f.vex >= 2 ? "AVX_CANDIDATE" : (f.legacyXmm >= 4 ? "SSE_CANDIDATE" : "CPU_PROBE_CANDIDATE"));
        sprintf_s(buffer,
            "    { \"kind\": \"%s\", \"begin_rva\": \"0x%X\", \"end_rva\": \"0x%X\", \"vex_count\": %u, \"ymm_count\": %u, \"legacy_xmm_count\": %u, \"cpuid_count\": %u, \"xgetbv_count\": %u }%s\r\n",
            kind, f.beginRva, f.endRva, f.vex, f.ymm, f.legacyXmm, f.cpuid, f.xgetbv,
            (i + 1 == functions.size()) ? "" : ",");
        json += buffer;
    }
    json += "  ]";
}

static bool WriteSseAnalysisArtifacts(HMODULE module, const wchar_t* baseName, bool mainExecutable, bool executableFile,
    const IMAGE_NT_HEADERS64* nt, size_t execBytes, size_t decodedCount, bool scanLimited, bool functionScanLimited,
    size_t cpuidCount, size_t xgetbvCount, size_t vexCount, size_t ymmCount, size_t legacySseCount,
    const std::vector<uint32_t>& cpuidSites, const std::vector<uint32_t>& xgetbvSites,
    const std::vector<uint32_t>& vexSites, const std::vector<uint32_t>& ymmSites,
    const std::vector<SseBranchCandidate>& nearProbeBranches,
    const std::vector<SseBranchCandidate>& vectorFunctionBranches,
    const std::vector<SseFunctionSummary>& functionCandidates) noexcept {
    if (!module || !baseName || !nt || g_sseProfileDir.empty()) return false;
    std::wstring analysisName, candidateName, analysisPath, candidatePath;
    if (!BuildSseAnalysisFileNames(baseName, analysisName, candidateName) ||
        !AppendPath(analysisPath, g_sseProfileDir, analysisName) ||
        !AppendPath(candidatePath, g_sseProfileDir, candidateName)) {
        Log("SSE-ANALYZE artifact rejected module=%ls reason=invalid artifact path\r\n", baseName);
        return false;
    }

    std::string moduleUtf8;
    if (!WideToUtf8String(baseName, moduleUtf8)) {
        Log("SSE-ANALYZE artifact rejected module=%ls reason=UTF-8 conversion failed\r\n", baseName);
        return false;
    }
    char number[256]{};
    std::string report;
    std::string candidate;
    try {
        report.reserve(32768);
        report += "{\r\n  \"format\": \"RuntimeCompatJIT.SSEAnalysis\",\r\n  \"version\": 1,\r\n  \"status\": \"candidate\",\r\n";
        report += "  \"module\": "; AppendJsonQuoted(report, moduleUtf8); report += ",\r\n";
        report += "  \"target\": \""; report += mainExecutable ? "main_executable" : (executableFile ? "executable_file" : "module"); report += "\",\r\n";
        sprintf_s(number, "  \"pe\": { \"machine\": \"0x%04X\", \"image_size\": \"0x%X\", \"timestamp\": \"0x%08X\", \"checksum\": \"0x%08X\" },\r\n",
            nt->FileHeader.Machine, nt->OptionalHeader.SizeOfImage, nt->FileHeader.TimeDateStamp, nt->OptionalHeader.CheckSum);
        report += number;
        sprintf_s(number, "  \"scan\": { \"executable_bytes\": %zu, \"decoded_instructions\": %zu, \"scan_limited\": %s, \"function_scan_limited\": %s, \"cpuid_count\": %zu, \"xgetbv_count\": %zu, \"vex_count\": %zu, \"ymm_count\": %zu, \"legacy_xmm_count\": %zu },\r\n",
            execBytes, decodedCount, scanLimited ? "true" : "false", functionScanLimited ? "true" : "false",
            cpuidCount, xgetbvCount, vexCount, ymmCount, legacySseCount);
        report += number;
        AppendJsonRvaArray(report, "cpuid_rvas", cpuidSites, 128);
        AppendJsonRvaArray(report, "xgetbv_rvas", xgetbvSites, 128);
        AppendJsonRvaArray(report, "vex_sample_rvas", vexSites, 128);
        AppendJsonRvaArray(report, "ymm_sample_rvas", ymmSites, 64);
        report += "  \"branch_candidates_near_cpu_probe\": [\r\n";
        for (size_t i = 0; i < nearProbeBranches.size() && i < 256; ++i) {
            const auto& branch = nearProbeBranches[i];
            sprintf_s(number, "    { \"rva\": \"0x%X\", \"length\": %u, \"mnemonic\": ", branch.rva, branch.length);
            report += number; AppendJsonQuoted(report, branch.mnemonic);
            report += ", \"bytes\": "; AppendJsonQuoted(report, branch.bytes);
            report += (i + 1 == nearProbeBranches.size() || i + 1 == 256) ? " }\r\n" : " },\r\n";
        }
        report += "  ],\r\n  \"conditional_branches_in_avx_functions\": [\r\n";
        for (size_t i = 0; i < vectorFunctionBranches.size() && i < 512; ++i) {
            const auto& branch = vectorFunctionBranches[i];
            sprintf_s(number, "    { \"function_begin_rva\": \"0x%X\", \"rva\": \"0x%X\", \"length\": %u, \"mnemonic\": ",
                branch.functionBeginRva, branch.rva, branch.length);
            report += number; AppendJsonQuoted(report, branch.mnemonic);
            report += ", \"bytes\": "; AppendJsonQuoted(report, branch.bytes);
            report += (i + 1 == vectorFunctionBranches.size() || i + 1 == 512) ? " }\r\n" : " },\r\n";
        }
        report += "  ],\r\n";
        AppendJsonFunctionCandidates(report, functionCandidates);
        report += ",\r\n  \"review\": { \"manual_semantic_validation_required\": true, \"auto_apply\": false, \"note\": \"Instruction counts and nearby SSE code are discovery hints only; they do not prove semantic equivalence or provide safe patch bytes.\" }\r\n}\r\n";

        candidate.reserve(4096);
        candidate += "{\r\n  \"format\": \"RuntimeCompatJIT.SSEProfileCandidate\",\r\n  \"version\": 1,\r\n  \"status\": \"candidate\",\r\n";
        candidate += "  \"profile_name\": ";
        AppendJsonQuoted(candidate, moduleUtf8 + " - unverified SSE fallback candidates");
        candidate += ",\r\n  \"module\": "; AppendJsonQuoted(candidate, moduleUtf8); candidate += ",\r\n";
        candidate += "  \"target\": \""; candidate += mainExecutable ? "main_executable" : (executableFile ? "executable_file" : "module"); candidate += "\",\r\n";
        candidate += "  \"architecture\": \"x64\",\r\n  \"auto_apply\": false,\r\n  \"review_required\": true,\r\n";
        sprintf_s(number, "  \"machine\": \"0x%04X\", \"image_size\": \"0x%X\", \"timestamp\": \"0x%08X\", \"checksum\": \"0x%08X\",\r\n",
            nt->FileHeader.Machine, nt->OptionalHeader.SizeOfImage, nt->FileHeader.TimeDateStamp, nt->OptionalHeader.CheckSum);
        candidate += number;
        candidate += "  \"analysis_report\": ";
        std::string reportNameUtf8;
        if (!WideToUtf8String(analysisName.c_str(), reportNameUtf8)) return false;
        AppendJsonQuoted(candidate, reportNameUtf8);
        candidate += ",\r\n  \"proposed_patches\": [],\r\n  \"note\": \"This file is intentionally not loadable as a Force-SSE profile. A verified profile requires reviewed patch bytes, a matching SSE implementation, and runtime validation.\"\r\n}\r\n";
    }
    catch (...) {
        Log("SSE-ANALYZE artifact serialization failed module=%ls\r\n", baseName);
        return false;
    }

    const bool reportOk = WriteSseAnalysisArtifact(analysisPath, report);
    const bool candidateOk = WriteSseAnalysisArtifact(candidatePath, candidate);
    Log("SSE-ANALYZE artifacts module=%ls report=%ls status=%s candidate=%ls status=%s target=%s\r\n",
        baseName, analysisName.c_str(), reportOk ? "written" : "failed",
        candidateName.c_str(), candidateOk ? "written" : "failed",
        mainExecutable ? "main-executable" : (executableFile ? "executable-file" : "module"));
    return reportOk && candidateOk;
}

static bool AnalyzeSseModuleAndGenerateProfile(HMODULE module, const wchar_t* baseName,
    bool mainExecutable = false, bool executableFile = false) noexcept {
    if (!module || !baseName || !ImageStillMapped(module) || g_sseProfileDir.empty()) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(module);
    if (!IsReadableImageRange(base, sizeof(IMAGE_DOS_HEADER))) return false;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || static_cast<uint32_t>(dos->e_lfanew) > 0x100000u ||
        !IsReadableImageRange(base + static_cast<uint32_t>(dos->e_lfanew), sizeof(IMAGE_NT_HEADERS64))) return false;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 || !nt->OptionalHeader.SizeOfImage ||
        nt->FileHeader.NumberOfSections == 0 || nt->FileHeader.NumberOfSections > 96 ||
        nt->FileHeader.SizeOfOptionalHeader < sizeof(IMAGE_OPTIONAL_HEADER64)) {
        Log("SSE-ANALYZE skipped module=%ls reason=not a supported x64 PE image\r\n", baseName);
        return false;
    }
    const auto* checkedSections = IMAGE_FIRST_SECTION(nt);
    if (!IsReadableImageRange(reinterpret_cast<uintptr_t>(checkedSections),
        static_cast<size_t>(nt->FileHeader.NumberOfSections) * sizeof(IMAGE_SECTION_HEADER))) {
        Log("SSE-ANALYZE skipped module=%ls reason=section table outside readable image\r\n", baseName);
        return false;
    }

    size_t decodedCount = 0, execBytes = 0, vexCount = 0, ymmCount = 0, legacySseCount = 0;
    bool scanLimited = false;
    bool functionScanLimited = false;
    size_t scanBudget = 256u * 1024u * 1024u;
    size_t functionScanBudget = 64u * 1024u * 1024u;
    std::vector<uint32_t> cpuidSites, xgetbvSites, vexSites, ymmSites;
    std::vector<SseBranchCandidate> branches;
    try {
        const auto* sections = IMAGE_FIRST_SECTION(nt);
        for (WORD si = 0; si < nt->FileHeader.NumberOfSections; ++si) {
            const auto& section = sections[si];
            if (!(section.Characteristics & IMAGE_SCN_MEM_EXECUTE)) continue;
            size_t sectionSize = section.Misc.VirtualSize ? section.Misc.VirtualSize : section.SizeOfRawData;
            if (!sectionSize || section.VirtualAddress >= nt->OptionalHeader.SizeOfImage) continue;
            sectionSize = (std::min<size_t>)(sectionSize, nt->OptionalHeader.SizeOfImage - section.VirtualAddress);
            sectionSize = (std::min<size_t>)(sectionSize, 64u * 1024u * 1024u);
            if (!scanBudget) { scanLimited = true; break; }
            if (sectionSize > scanBudget) { sectionSize = scanBudget; scanLimited = true; }
            const uint8_t* code = reinterpret_cast<const uint8_t*>(base + section.VirtualAddress);
            execBytes += sectionSize;
            scanBudget -= sectionSize;
            for (size_t off = 0; off < sectionSize;) {
                const uint8_t* current = code + off;
                const size_t available = ReadableSpan(current, (std::min<size_t>)(kMaxInstruction, sectionSize - off));
                if (!available) { off = ((off / 0x1000u) + 1u) * 0x1000u; continue; }
                ZydisDecodedInstruction inst{};
                ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
                if (!DecodeAt(current, available, inst, ops)) { ++off; continue; }
                ++decodedCount;
                const uint32_t rva = section.VirtualAddress + static_cast<uint32_t>(off);
                if (inst.mnemonic == ZYDIS_MNEMONIC_CPUID && cpuidSites.size() < 128) cpuidSites.push_back(rva);
                if (inst.mnemonic == ZYDIS_MNEMONIC_XGETBV && xgetbvSites.size() < 128) xgetbvSites.push_back(rva);
                if (inst.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX) {
                    ++vexCount;
                    if (vexSites.size() < 128) vexSites.push_back(rva);
                    if (HasYmmOperand(inst, ops)) { ++ymmCount; if (ymmSites.size() < 64) ymmSites.push_back(rva); }
                }
                else if (HasXmmOperand(inst, ops)) ++legacySseCount;
                if (inst.meta.category == ZYDIS_CATEGORY_COND_BR && branches.size() < 8192) {
                    const char* name = ZydisMnemonicGetString(inst.mnemonic);
                    SseBranchCandidate candidate{};
                    candidate.rva = rva; candidate.length = inst.length;
                    candidate.mnemonic = name ? name : "jcc";
                    candidate.bytes = BytesToHex(code + off, inst.length);
                    branches.emplace_back(std::move(candidate));
                }
                off += inst.length;
            }
        }
    }
    catch (...) { Log("SSE-ANALYZE failed: allocation error module=%ls\r\n", baseName); return false; }

    std::vector<SseBranchCandidate> nearProbeBranches;
    try {
        for (const auto& branch : branches) {
            bool isNearProbe = false;
            for (uint32_t rva : cpuidSites) if (branch.rva >= (rva > 0x80 ? rva - 0x80 : 0) && branch.rva <= rva + 0x100) { isNearProbe = true; break; }
            if (!isNearProbe) for (uint32_t rva : xgetbvSites) if (branch.rva >= (rva > 0x80 ? rva - 0x80 : 0) && branch.rva <= rva + 0x100) { isNearProbe = true; break; }
            if (isNearProbe && nearProbeBranches.size() < 256) nearProbeBranches.push_back(branch);
        }
    }
    catch (...) {}

    std::vector<SseFunctionSummary> functionCandidates;
    std::vector<SseBranchCandidate> vectorFunctionBranches;
    const auto& exceptionDirectory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (exceptionDirectory.VirtualAddress && exceptionDirectory.Size &&
        exceptionDirectory.VirtualAddress < nt->OptionalHeader.SizeOfImage &&
        exceptionDirectory.Size <= nt->OptionalHeader.SizeOfImage - exceptionDirectory.VirtualAddress &&
        IsReadableImageRange(base + exceptionDirectory.VirtualAddress, exceptionDirectory.Size)) {
        const auto* runtimeFunctions = reinterpret_cast<const RUNTIME_FUNCTION*>(base + exceptionDirectory.VirtualAddress);
        const size_t availableFunctionCount = exceptionDirectory.Size / sizeof(RUNTIME_FUNCTION);
        const size_t functionCount = (std::min<size_t>)(availableFunctionCount, 50000u);
        functionScanLimited = availableFunctionCount > functionCount;
        std::vector<SseBranchCandidate> functionBranches;
        try {
            for (size_t fi = 0; fi < functionCount && functionCandidates.size() < 256; ++fi) {
                const uint32_t begin = runtimeFunctions[fi].BeginAddress;
                const uint32_t end = runtimeFunctions[fi].EndAddress;
                if (begin >= end || end > nt->OptionalHeader.SizeOfImage || end - begin > 0x20000u ||
                    !IsReadableImageRange(base + begin, end - begin)) continue;
                const size_t functionBytes = static_cast<size_t>(end - begin);
                if (functionBytes > functionScanBudget) { functionScanLimited = true; break; }
                functionScanBudget -= functionBytes;
                SseFunctionSummary summary{};
                summary.beginRva = begin; summary.endRva = end;
                functionBranches.clear();
                size_t off = begin;
                while (off < end) {
                    ZydisDecodedInstruction inst{};
                    ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
                    const uint8_t* current = reinterpret_cast<const uint8_t*>(base + off);
                    const size_t available = ReadableSpan(current, (std::min<size_t>)(kMaxInstruction, end - off));
                    if (!available || !DecodeAt(current, available, inst, ops)) { ++off; continue; }
                    if (inst.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX) {
                        ++summary.vex;
                        if (HasYmmOperand(inst, ops)) ++summary.ymm;
                    }
                    else if (HasXmmOperand(inst, ops)) ++summary.legacyXmm;
                    if (inst.meta.category == ZYDIS_CATEGORY_COND_BR && functionBranches.size() < 64) {
                        const char* branchName = ZydisMnemonicGetString(inst.mnemonic);
                        SseBranchCandidate branch{};
                        branch.rva = static_cast<uint32_t>(off);
                        branch.functionBeginRva = begin;
                        branch.length = inst.length;
                        branch.mnemonic = branchName ? branchName : "jcc";
                        branch.bytes = BytesToHex(current, inst.length);
                        functionBranches.emplace_back(std::move(branch));
                    }
                    if (inst.mnemonic == ZYDIS_MNEMONIC_CPUID) ++summary.cpuid;
                    if (inst.mnemonic == ZYDIS_MNEMONIC_XGETBV) ++summary.xgetbv;
                    off += inst.length;
                }
                if (summary.vex >= 2) {
                    for (auto& branch : functionBranches) {
                        if (vectorFunctionBranches.size() >= 512) break;
                        vectorFunctionBranches.emplace_back(std::move(branch));
                    }
                }
                if (summary.vex >= 2 || summary.legacyXmm >= 4 || summary.cpuid || summary.xgetbv)
                    functionCandidates.emplace_back(summary);
            }
        }
        catch (...) { functionCandidates.clear(); }
    }

    Log("SSE-ANALYZE scan complete module=%ls executableBytes=%zu decoded=%zu scanLimited=%u functionScanLimited=%u cpuid=%zu xgetbv=%zu VEX=%zu YMM=%zu legacyXMM=%zu branchCandidates=%zu avxFunctionBranches=%zu functionCandidates=%zu\r\n",
        baseName, execBytes, decodedCount, scanLimited ? 1u : 0u, functionScanLimited ? 1u : 0u,
        cpuidSites.size(), xgetbvSites.size(), vexCount, ymmCount, legacySseCount,
        nearProbeBranches.size(), vectorFunctionBranches.size(), functionCandidates.size());

    for (size_t i = 0; i < nearProbeBranches.size() && i < 128; ++i) {
        const auto& branch = nearProbeBranches[i];
        Log("SSE-ANALYZE branch-candidate module=%ls rva=0x%X mnemonic=%s bytes=%s\r\n",
            baseName, branch.rva, branch.mnemonic.c_str(), branch.bytes.c_str());
    }
    for (size_t i = 0; i < functionCandidates.size() && i < 128; ++i) {
        const auto& function = functionCandidates[i];
        const char* kind = (function.vex >= 2 && function.legacyXmm >= 4) ? "MIXED" :
            (function.vex >= 2 ? "AVX_CANDIDATE" : (function.legacyXmm >= 4 ? "SSE_CANDIDATE" : "CPU_PROBE_CANDIDATE"));
        Log("SSE-ANALYZE function-candidate module=%ls kind=%s begin=0x%X end=0x%X VEX=%u YMM=%u XMM=%u CPUID=%u XGETBV=%u\r\n",
            baseName, kind, function.beginRva, function.endRva, function.vex, function.ymm,
            function.legacyXmm, function.cpuid, function.xgetbv);
    }

    const bool artifactsWritten = WriteSseAnalysisArtifacts(module, baseName, mainExecutable, executableFile, nt, execBytes, decodedCount,
        scanLimited, functionScanLimited, cpuidSites.size(), xgetbvSites.size(), vexCount, ymmCount, legacySseCount,
        cpuidSites, xgetbvSites, vexSites, ymmSites, nearProbeBranches, vectorFunctionBranches, functionCandidates);

    const ForceSseProfile* known = mainExecutable ? nullptr : FindForceSseProfile(baseName);
    if (!known) {
        Log("SSE-ANALYZE candidate module=%ls reason=no trusted SSE-equivalence rule; analysis artifacts %s, no verified profile created\r\n",
            baseName, artifactsWritten ? "saved" : "write failed");
        return true;
    }

    const char* verificationReason = nullptr;
    if (!ValidateBuiltinSseProfileImage(module, nt, *known, verificationReason)) {
        Log("SSE-ANALYZE rejected module=%ls reason=%s; no verified profile created\r\n",
            baseName, verificationReason ? verificationReason : "unknown validation failure");
        return true;
    }

    std::wstring profileFileName;
    std::wstring profilePath;
    if (!BuildSseProfileFileName(baseName, profileFileName) ||
        !AppendPath(profilePath, g_sseProfileDir, profileFileName)) {
        Log("SSE-ANALYZE rejected module=%ls reason=verified profile file name/path invalid; analysis artifacts remain available\r\n", baseName);
        return true;
    }

    if (GetFileAttributesW(profilePath.c_str()) != INVALID_FILE_ATTRIBUTES) {
        JsonForceSseProfile existing{};
        std::string existingReason;
        if (LoadJsonForceSseProfile(profileFileName, existing, existingReason) &&
            _wcsicmp(existing.moduleName.c_str(), baseName) == 0 &&
            existing.imageSize == known->imageSize && existing.timeDateStamp == known->timeDateStamp &&
            existing.checksum == known->checksum && existing.verifyRva == known->verifyRva &&
            existing.verifyBytes.size() == known->verifyLength &&
            std::memcmp(existing.verifyBytes.data(), known->verifyBytes, known->verifyLength) == 0 &&
            existing.patches.size() == known->patchCount) {
            bool patchesMatch = true;
            for (size_t i = 0; i < known->patchCount; ++i) {
                const auto& parsed = existing.patches[i];
                const auto& expected = known->patches[i];
                if (parsed.rva != expected.rva || parsed.expected.size() != expected.length ||
                    parsed.replacement.size() != expected.length ||
                    std::memcmp(parsed.expected.data(), expected.expected, expected.length) != 0 ||
                    std::memcmp(parsed.replacement.data(), expected.replacement, expected.length) != 0) {
                    patchesMatch = false;
                    break;
                }
            }
            if (patchesMatch) {
                Log("SSE-ANALYZE verified profile already exists module=%ls file=%ls; not overwritten\r\n",
                    baseName, profileFileName.c_str());
            }
            else {
                Log("SSE-ANALYZE rejected existing profile module=%ls file=%ls reason=profile patch table differs; existing file not overwritten\r\n",
                    baseName, profileFileName.c_str());
            }
        }
        else {
            Log("SSE-ANALYZE rejected existing profile module=%ls file=%ls reason=%s; existing file not overwritten\r\n",
                baseName, profileFileName.c_str(), existingReason.empty() ? "profile identity/content differs" : existingReason.c_str());
        }
        return true;
    }

    std::wstring tempFileName = profileFileName + L".tmp";
    std::wstring tempPath;
    if (!AppendPath(tempPath, g_sseProfileDir, tempFileName) ||
        !WriteVerifiedJsonProfile(tempPath, baseName, *known)) {
        if (!tempPath.empty()) DeleteFileW(tempPath.c_str());
        Log("SSE-ANALYZE failed module=%ls reason=could not serialize verified profile; analysis artifacts remain available\r\n", baseName);
        return true;
    }

    JsonForceSseProfile roundTrip{};
    std::string roundTripReason;
    const bool roundTripOk = LoadJsonForceSseProfile(tempFileName, roundTrip, roundTripReason) &&
        _wcsicmp(roundTrip.moduleName.c_str(), baseName) == 0 &&
        roundTrip.machine == IMAGE_FILE_MACHINE_AMD64 &&
        roundTrip.imageSize == known->imageSize && roundTrip.timeDateStamp == known->timeDateStamp &&
        roundTrip.checksum == known->checksum && roundTrip.verifyRva == known->verifyRva &&
        roundTrip.verifyBytes.size() == known->verifyLength &&
        std::memcmp(roundTrip.verifyBytes.data(), known->verifyBytes, known->verifyLength) == 0 &&
        roundTrip.patches.size() == known->patchCount;
    if (!roundTripOk) {
        DeleteFileW(tempPath.c_str());
        Log("SSE-ANALYZE rejected module=%ls reason=generated verified profile round-trip validation failed (%s); analysis artifacts remain available\r\n",
            baseName, roundTripReason.c_str());
        return true;
    }
    for (size_t i = 0; i < known->patchCount; ++i) {
        const auto& parsed = roundTrip.patches[i];
        const auto& expected = known->patches[i];
        if (parsed.rva != expected.rva || parsed.expected.size() != expected.length ||
            parsed.replacement.size() != expected.length ||
            std::memcmp(parsed.expected.data(), expected.expected, expected.length) != 0 ||
            std::memcmp(parsed.replacement.data(), expected.replacement, expected.length) != 0) {
            DeleteFileW(tempPath.c_str());
            Log("SSE-ANALYZE rejected module=%ls reason=generated verified profile patch validation failed index=%zu; analysis artifacts remain available\r\n",
                baseName, i);
            return true;
        }
    }
    if (!ImageStillMapped(module) ||
        !ValidateBuiltinSseProfileImage(module, nt, *known, verificationReason)) {
        DeleteFileW(tempPath.c_str());
        Log("SSE-ANALYZE rejected module=%ls reason=module changed during verified profile generation (%s); analysis artifacts remain available\r\n",
            baseName, verificationReason ? verificationReason : "unknown validation failure");
        return true;
    }
    if (!MoveFileExW(tempPath.c_str(), profilePath.c_str(), MOVEFILE_WRITE_THROUGH)) {
        const DWORD error = GetLastError();
        DeleteFileW(tempPath.c_str());
        Log("SSE-ANALYZE failed module=%ls reason=atomic verified profile commit failed error=%lu; analysis artifacts remain available\r\n",
            baseName, static_cast<unsigned long>(error));
        return true;
    }
    Log("SSE-ANALYZE accepted module=%ls profile=%ls status=verified patches=%zu\r\n",
        baseName, profileFileName.c_str(), known->patchCount);
    return true;
}

static bool AnalyzeSseModuleFile(const std::wstring& path, const std::wstring& baseName,
    bool mainExecutable, bool executableFile) noexcept {
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        Log("SSE-ANALYZE file open failed module=%ls path=%ls error=%lu\r\n",
            baseName.c_str(), path.c_str(), static_cast<unsigned long>(GetLastError()));
        return false;
    }
    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY | SEC_IMAGE_NO_EXECUTE, 0, 0, nullptr);
    if (!mapping) {
        const DWORD error = GetLastError();
        CloseHandle(file);
        Log("SSE-ANALYZE SEC_IMAGE_NO_EXECUTE mapping failed module=%ls path=%ls error=%lu\r\n",
            baseName.c_str(), path.c_str(), static_cast<unsigned long>(error));
        return false;
    }
    void* image = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (!image) {
        const DWORD error = GetLastError();
        CloseHandle(mapping);
        CloseHandle(file);
        Log("SSE-ANALYZE SEC_IMAGE_NO_EXECUTE view failed module=%ls path=%ls error=%lu\r\n",
            baseName.c_str(), path.c_str(), static_cast<unsigned long>(error));
        return false;
    }
    if (!ImageStillMapped(reinterpret_cast<HMODULE>(image))) {
        UnmapViewOfFile(image);
        CloseHandle(mapping);
        CloseHandle(file);
        Log("SSE-ANALYZE SEC_IMAGE_NO_EXECUTE rejected module=%ls reason=view is not a mapped PE image\r\n", baseName.c_str());
        return false;
    }
    Log("SSE-ANALYZE offline no-execute image mapped module=%ls target=%s path=%ls\r\n",
        baseName.c_str(), mainExecutable ? "main-executable" : (executableFile ? "executable-file" : "module"), path.c_str());
    const bool ok = AnalyzeSseModuleAndGenerateProfile(reinterpret_cast<HMODULE>(image),
        baseName.c_str(), mainExecutable, executableFile);
    UnmapViewOfFile(image);
    CloseHandle(mapping);
    CloseHandle(file);
    return ok;
}

static void QueueConfiguredSseAnalyses(HMODULE mainImage) noexcept {
    if (!mainImage || g_analyzeSseModules.empty()) return;
    wchar_t mainPath[MAX_PATH]{};
    if (!GetModuleFileNameW(mainImage, mainPath, MAX_PATH)) {
        Log("SSE-ANALYZE queue skipped: cannot resolve main EXE path\r\n");
        return;
    }
    const wchar_t* slash = wcsrchr(mainPath, L'\\');
    const size_t directoryLength = slash ? static_cast<size_t>(slash - mainPath + 1) : 0;
    std::wstring directory;
    try { directory.assign(mainPath, directoryLength); }
    catch (...) { Log("SSE-ANALYZE queue skipped: directory allocation failure\r\n"); return; }
    const wchar_t* mainName = slash ? slash + 1 : mainPath;

    for (const auto& requested : g_analyzeSseModules) {
        const size_t length = requested.size();
        const bool isExe = length >= 4 && _wcsicmp(requested.c_str() + length - 4, L".exe") == 0;
        const bool isDll = length >= 4 && _wcsicmp(requested.c_str() + length - 4, L".dll") == 0;
        if (!isExe && !isDll) {
            Log("SSE-ANALYZE request skipped module=%ls reason=only .exe and .dll names are supported\r\n", requested.c_str());
            continue;
        }
        if (isDll) {
            HMODULE loadedDll = GetModuleHandleW(requested.c_str());
            if (loadedDll && IsSystemModule(loadedDll)) {
                Log("SSE-ANALYZE request skipped module=%ls reason=Windows system DLL is excluded from module analysis\r\n", requested.c_str());
                continue;
            }
            if (loadedDll) {
                Log("SSE-ANALYZE request deferred module=%ls reason=loaded DLL will be analyzed from its live image\r\n", requested.c_str());
                continue;
            }
        }
        std::wstring fullPath;
        try { fullPath = directory + requested; }
        catch (...) { Log("SSE-ANALYZE request failed module=%ls reason=path allocation failure\r\n", requested.c_str()); continue; }
        const DWORD attributes = fullPath.size() < 32760 ? GetFileAttributesW(fullPath.c_str()) : INVALID_FILE_ATTRIBUTES;
        if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY)) {
            Log("SSE-ANALYZE request not found/not a file module=%ls path=%ls\r\n", requested.c_str(), fullPath.c_str());
            continue;
        }
        const bool executableFile = isExe;
        const bool mainExecutable = executableFile && _wcsicmp(requested.c_str(), mainName) == 0;
        if (mainExecutable) {
            Log("SSE-ANALYZE queued main EXE disk image module=%ls\r\n", requested.c_str());
        } else {
            Log("SSE-ANALYZE queued offline file module=%ls target=%s\r\n",
                requested.c_str(), executableFile ? "executable-file" : "module");
        }
        QueueSseFileAnalysis(fullPath, requested, mainExecutable, executableFile);
    }
}

static bool IsForceSseModule(const wchar_t* baseName) noexcept {
    if (!baseName || !*baseName) return false;
    if (IsJsonForceSseModule(baseName)) return true;
    for (const std::wstring& name : g_forceSseModules)
        if (_wcsicmp(baseName, name.c_str()) == 0) return true;
    return false;
}

static bool ApplyForceSseProfile(HMODULE module, const wchar_t* baseName) noexcept {
    if (IsJsonForceSseModule(baseName)) return ApplyJsonForceSseProfile(module, baseName);
    const ForceSseProfile* profile = FindForceSseProfile(baseName);
    if (!profile) {
        Log("FORCE-SSE skipped: no verified profile for module=%ls\r\n", baseName ? baseName : L"?");
        return false;
    }
    if (!module || !ImageStillMapped(module)) return false;

    const uintptr_t moduleBase = reinterpret_cast<uintptr_t>(module);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
    if (!IsReadableImageRange(moduleBase, sizeof(IMAGE_DOS_HEADER)) ||
        dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 ||
        static_cast<uint32_t>(dos->e_lfanew) > 0x100000u ||
        !IsReadableImageRange(moduleBase + static_cast<uint32_t>(dos->e_lfanew), sizeof(IMAGE_NT_HEADERS64))) {
        Log("FORCE-SSE skipped: invalid PE headers module=%ls\r\n", profile->moduleName);
        return false;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(moduleBase + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        nt->OptionalHeader.SizeOfImage != profile->imageSize ||
        nt->FileHeader.TimeDateStamp != profile->timeDateStamp ||
        nt->OptionalHeader.CheckSum != profile->checksum) {
        Log("FORCE-SSE skipped: identity mismatch profile=%s size=%X timestamp=%08X checksum=%08X\r\n",
            profile->profileName, nt->OptionalHeader.SizeOfImage, nt->FileHeader.TimeDateStamp,
            nt->OptionalHeader.CheckSum);
        return false;
    }
    if (profile->verifyLength == 0 || profile->verifyLength > sizeof(profile->verifyBytes) ||
        profile->verifyRva > profile->imageSize || profile->verifyLength > profile->imageSize - profile->verifyRva ||
        !IsReadableImageRange(moduleBase + profile->verifyRva, profile->verifyLength) ||
        std::memcmp(reinterpret_cast<const void*>(moduleBase + profile->verifyRva),
            profile->verifyBytes, profile->verifyLength) != 0) {
        Log("FORCE-SSE skipped: profile signature mismatch profile=%s verifyRVA=0x%X\r\n",
            profile->profileName, profile->verifyRva);
        return false;
    }
    if (!profile->patches || profile->patchCount == 0 || profile->patchCount > 16) return false;

    uint32_t minRva = UINT32_MAX;
    uint32_t maxRva = 0;
    bool allAlreadyApplied = true;
    for (size_t i = 0; i < profile->patchCount; ++i) {
        const ForceSsePatch& patch = profile->patches[i];
        if (patch.length == 0 || patch.length > sizeof(patch.expected) ||
            patch.rva > profile->imageSize || patch.length > profile->imageSize - patch.rva ||
            !IsReadableImageRange(moduleBase + patch.rva, patch.length)) {
            Log("FORCE-SSE skipped: invalid patch range profile=%s index=%zu rva=0x%X\r\n",
                profile->profileName, i, patch.rva);
            return false;
        }
        const uint8_t* current = reinterpret_cast<const uint8_t*>(moduleBase + patch.rva);
        const bool expectedMatch = std::memcmp(current, patch.expected, patch.length) == 0;
        const bool replacementMatch = std::memcmp(current, patch.replacement, patch.length) == 0;
        if (!expectedMatch && !replacementMatch) {
            Log("FORCE-SSE skipped: patch signature mismatch profile=%s index=%zu rva=0x%X\r\n",
                profile->profileName, i, patch.rva);
            return false;
        }
        allAlreadyApplied = allAlreadyApplied && replacementMatch;
        minRva = (std::min)(minRva, patch.rva);
        maxRva = (std::max)(maxRva, patch.rva + patch.length);
    }
    if (allAlreadyApplied) {
        Log("FORCE-SSE already applied profile=%s module=%p\r\n", profile->profileName, module);
        return true;
    }
    if (maxRva <= minRva || maxRva - minRva > 0x10000u || !ImageStillMapped(module)) return false;

    ScopedSrwExclusive patchGuard(g_codePatchLock);
    if (!ImageStillMapped(module) ||
        std::memcmp(reinterpret_cast<const void*>(moduleBase + profile->verifyRva),
            profile->verifyBytes, profile->verifyLength) != 0) {
        Log("FORCE-SSE aborted: module/signature changed before patch profile=%s\r\n", profile->profileName);
        return false;
    }
    for (size_t i = 0; i < profile->patchCount; ++i) {
        const ForceSsePatch& patch = profile->patches[i];
        const uint8_t* current = reinterpret_cast<const uint8_t*>(moduleBase + patch.rva);
        if (std::memcmp(current, patch.expected, patch.length) != 0) {
            Log("FORCE-SSE aborted: patch bytes changed before commit profile=%s index=%zu\r\n",
                profile->profileName, i);
            return false;
        }
    }

    uint8_t* patchStart = reinterpret_cast<uint8_t*>(moduleBase + minRva);
    const SIZE_T patchSize = static_cast<SIZE_T>(maxRva - minRva);
    DWORD oldProtection{};
    if (!SetMemoryProtection(patchStart, patchSize, PAGE_EXECUTE_READWRITE, &oldProtection)) {
        Log("FORCE-SSE failed: VirtualProtect error=%lu profile=%s\r\n",
            static_cast<unsigned long>(GetLastError()), profile->profileName);
        return false;
    }
    for (size_t i = 0; i < profile->patchCount; ++i) {
        const ForceSsePatch& patch = profile->patches[i];
        std::memcpy(reinterpret_cast<void*>(moduleBase + patch.rva), patch.replacement, patch.length);
    }
    FlushInstructionCache(GetCurrentProcess(), patchStart, patchSize);
    DWORD ignored{};
    if (!SetMemoryProtection(patchStart, patchSize, oldProtection, &ignored)) {
        Log("FORCE-SSE warning: could not restore code protection error=%lu profile=%s\r\n",
            static_cast<unsigned long>(GetLastError()), profile->profileName);
    }
    Log("FORCE-SSE applied profile=%s module=%p patches=%zu\r\n", profile->profileName, module, profile->patchCount);
    for (size_t i = 0; i < profile->patchCount; ++i) {
        const ForceSsePatch& patch = profile->patches[i];
        Log("FORCE-SSE patch rva=0x%X bytes=%02X->%02X length=%u\r\n",
            patch.rva, patch.expected[0], patch.replacement[0], patch.length);
    }
    return true;
}

static int FindAkTargetIndex(uintptr_t target, uintptr_t moduleBase) noexcept {
    if (!target || !moduleBase) return -1;
    for (int i = 0; i < 7; ++i) {
        if (target == moduleBase + kAkTargetRvas[i]) return i;
    }
    return -1;
}

static bool AkWritableRange(uintptr_t address, size_t length) noexcept {
    if (!address || !length || address > UINTPTR_MAX - (length - 1)) return false;
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(reinterpret_cast<const void*>(address), &mbi, sizeof(mbi)) ||
        mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
        return false;
    const DWORD protection = mbi.Protect & 0xFFu;
    if (protection != PAGE_READWRITE && protection != PAGE_WRITECOPY &&
        protection != PAGE_EXECUTE_READWRITE && protection != PAGE_EXECUTE_WRITECOPY)
        return false;
    const uintptr_t regionBase = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
    if (address < regionBase) return false;
    const uintptr_t offset = address - regionBase;
    return offset <= mbi.RegionSize && length <= mbi.RegionSize - offset;
}

static bool BuildAkDispatchThunks(uintptr_t moduleBase) noexcept {
    if (!moduleBase) return false;

    auto* allocation = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!allocation) return false;

    uint8_t* codePage = allocation;
    uint8_t* counterPage = allocation + 0x1000;
    std::memset(counterPage, 0, 0x1000);

    for (int i = 0; i < 7; ++i) {
        uint8_t code[32]{};
        size_t at = 0;

        code[at++] = 0x9C;                         // pushfq
        code[at++] = 0xF0; code[at++] = 0xFF; code[at++] = 0x05; // lock inc dword ptr [rip+disp32]
        const uintptr_t nextInstruction = reinterpret_cast<uintptr_t>(codePage + i * 0x40 + 8);
        const uintptr_t counterAddress = reinterpret_cast<uintptr_t>(
            reinterpret_cast<volatile LONG*>(counterPage + i * sizeof(LONG)));
        const int64_t displacement64 = static_cast<int64_t>(counterAddress) -
            static_cast<int64_t>(nextInstruction);
        if (displacement64 < INT32_MIN || displacement64 > INT32_MAX) {
            VirtualFree(allocation, 0, MEM_RELEASE);
            std::memset(g_akDispatchThunks, 0, sizeof(g_akDispatchThunks));
            return false;
        }
        const int32_t displacement = static_cast<int32_t>(displacement64);
        std::memcpy(code + at, &displacement, sizeof(displacement));
        at += sizeof(displacement);
        code[at++] = 0x9D;                         // popfq
        code[at++] = 0x49; code[at++] = 0xBB;     // mov r11, original target
        const uint64_t targetAddress = static_cast<uint64_t>(moduleBase + kAkTargetRvas[i]);
        std::memcpy(code + at, &targetAddress, sizeof(targetAddress));
        at += sizeof(targetAddress);
        code[at++] = 0x41; code[at++] = 0xFF; code[at++] = 0xE3; // jmp r11

        if (at != 22) {
            VirtualFree(allocation, 0, MEM_RELEASE);
            std::memset(g_akDispatchThunks, 0, sizeof(g_akDispatchThunks));
            return false;
        }
        std::memcpy(codePage + i * 0x40, code, at);
        g_akDispatchThunks[i] = reinterpret_cast<uintptr_t>(codePage + i * 0x40);
    }

    DWORD oldProtection{};
    if (!SetMemoryProtection(codePage, 0x1000, PAGE_EXECUTE_READ, &oldProtection)) {
        VirtualFree(allocation, 0, MEM_RELEASE);
        std::memset(g_akDispatchThunks, 0, sizeof(g_akDispatchThunks));
        return false;
    }
    FlushInstructionCache(GetCurrentProcess(), codePage, 0x1000);

    g_akDispatchCounterPage = counterPage;
    g_akDispatchThunkPage = codePage;
    g_akDispatchCounters.store(reinterpret_cast<volatile LONG*>(counterPage), std::memory_order_release);
    return true;
}

static bool InstallAkDispatchProbe(HMODULE module) noexcept {
    if (!g_akDispatchProbe || !module) return false;
    ScopedSrwExclusive akProbeGuard(g_akProbeLock);

    const uintptr_t moduleBase = reinterpret_cast<uintptr_t>(module);
    const uintptr_t existingSite = static_cast<uintptr_t>(
        InterlockedCompareExchange64(&g_akSelectorProbeSite, 0, 0));
    if (existingSite) return existingSite == moduleBase + kAkSelectorRva;

    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 ||
        static_cast<uint32_t>(dos->e_lfanew) > 0x100000u) {
        Log("AK-DISPATCH-PROBE skipped: invalid DOS header module=%p\r\n", module);
        return false;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
        reinterpret_cast<const uint8_t*>(module) + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        nt->OptionalHeader.SizeOfImage != 0x3B000u ||
        nt->FileHeader.TimeDateStamp != 0x6A4BC924u ||
        nt->OptionalHeader.CheckSum != 0x0003A891u) {
        Log("AK-DISPATCH-PROBE skipped: DLL build identity mismatch module=%p size=%X timestamp=%08X checksum=%08X\r\n",
            module, nt->OptionalHeader.SizeOfImage, nt->FileHeader.TimeDateStamp,
            nt->OptionalHeader.CheckSum);
        return false;
    }

    const uintptr_t siteAddress = moduleBase + kAkSelectorRva;
    const uint8_t expected[7] = { 0xB8, 0x01, 0x00, 0x00, 0x00, 0xEB, 0x1F };
    if (std::memcmp(reinterpret_cast<const void*>(siteAddress), expected, sizeof(expected)) != 0) {
        Log("AK-DISPATCH-PROBE skipped: selector signature mismatch module=%p site=%p\r\n",
            module, reinterpret_cast<void*>(siteAddress));
        return false;
    }

    if (g_akDispatchProbe && !BuildAkDispatchThunks(moduleBase)) {
        Log("AK-DISPATCH-PROBE failed: could not allocate wrapper/counter pages\r\n");
        return false;
    }

    ScopedSrwExclusive patchGuard(g_codePatchLock);
    if (g_akDispatchProbe &&
        std::memcmp(reinterpret_cast<const void*>(siteAddress), expected, sizeof(expected)) != 0) {
        Log("AK-DISPATCH-PROBE aborted: selector bytes changed before installation\r\n");
        return false;
    }
    uint8_t* patchStart = reinterpret_cast<uint8_t*>(siteAddress);
    const SIZE_T patchSize = 1u;
    DWORD oldProtection{};
    if (!SetMemoryProtection(patchStart, patchSize, PAGE_EXECUTE_READWRITE, &oldProtection)) {
        Log("AK-DISPATCH-PROBE failed: VirtualProtect error=%lu\r\n",
            static_cast<unsigned long>(GetLastError()));
        return false;
    }

    if (g_akDispatchProbe) {
        InterlockedExchange64(&g_akModuleBase, static_cast<LONG64>(moduleBase));
        g_akSelectorOriginalByte = expected[0];
        InterlockedExchange64(&g_akSelectorProbeSite, static_cast<LONG64>(siteAddress));
        *reinterpret_cast<volatile uint8_t*>(siteAddress) = 0xCC;
    }
    FlushInstructionCache(GetCurrentProcess(), patchStart, patchSize);
    DWORD ignored{};
    if (!SetMemoryProtection(patchStart, patchSize, oldProtection, &ignored)) {
        Log("AK-DISPATCH-PROBE warning: could not restore code protection error=%lu\r\n",
            static_cast<unsigned long>(GetLastError()));
    }

    if (g_akDispatchProbe) {
        Log("AK-DISPATCH-PROBE installed module=%p base=%p selectorRVA=0x%X resumeRVA=0x%X slots=0x98,0xA0,0xA8 wrappers=7\r\n",
            module, reinterpret_cast<void*>(moduleBase), kAkSelectorRva, kAkSelectorResumeRva);
    }
    return true;
}

static void ProcessModule(HMODULE module) noexcept {
    if (!module || module == g_self || module == GetModuleHandleW(nullptr) || IsSystemModule(module))
        return;

    wchar_t path[MAX_PATH]{};
    if (!GetModuleFileNameW(module, path, MAX_PATH)) return;

    const wchar_t* baseName = wcsrchr(path, L'\\');
    baseName = baseName ? baseName + 1 : path;
    if (IsExcludedModule(baseName)) return;

    const bool targetModule = IsTargetModule(baseName);
    const bool analyzeSseModule = IsAnalyzeSseModule(baseName);
    const bool autoTranslateSseModule = g_autoTranslateSseModules && analyzeSseModule;
    const bool forceSseModule = IsForceSseModule(baseName);
    // Explicitly analyzed modules must still receive the legacy CPU-instruction trap scan.
    // ScanModules=0 disables broad module enumeration, but it must not disable required
    // TZCNT/LZCNT interception inside a module explicitly named by AnalyzeSseModules.
    const bool explicitCpuTrapScan = analyzeSseModule && (g_forceSse2Baseline || !g_hostBmi1 || !g_hostLzcnt);
    if (explicitCpuTrapScan && g_scanModules == 0) {
        Log("targeted CPU trap scan enabled for AnalyzeSseModules module=%ls (ScanModules=0)\r\n",
            baseName);
    }
    const bool runtimeScanRequired =
        ((g_scanModules != 0) && (g_prescan || targetModule ||
            (g_spoofMode == 1 && g_spoofDlls != 0) || g_forceSse2Baseline || !g_hostBmi1 || !g_hostLzcnt)) ||
        explicitCpuTrapScan;
    if (!runtimeScanRequired && !forceSseModule && !analyzeSseModule) return;

    if (!ImageStillMapped(module)) return;
    if (analyzeSseModule)
        AnalyzeSseModuleAndGenerateProfile(module, baseName);
    if (forceSseModule)
        ApplyForceSseProfile(module, baseName);
    if (targetModule && _wcsicmp(baseName, L"AkConvolutionReverb.dll") == 0)
        InstallAkDispatchProbe(module);
    if (runtimeScanRequired && !ScanModuleGuarded(module)) return;

    if ((g_prescan || targetModule || autoTranslateSseModule) && ImageStillMapped(module)) {
        const size_t batchLimit = ((targetModule || autoTranslateSseModule) && !g_prescan) ? 8u : 32u;
        if (autoTranslateSseModule)
            Log("AUTO-SSE selected DLL module=%ls batch=%zu\r\n", baseName, batchLimit);
        else if (targetModule)
            Log("targeted module pre-scan: module=%ls batch=%zu\r\n", baseName, batchLimit);
        PrescanModule(module, batchLimit);
    }
}

static void DrainModuleQueue() noexcept {
    std::vector<HMODULE> mods;
    std::vector<PurgeReq> gone;
    std::vector<PendingSseFileAnalysis> fileAnalyses;
    AcquireSRWLockExclusive(&g_modLock);
    mods.swap(g_pendingMods); gone.swap(g_unloadedMods); fileAnalyses.swap(g_pendingSseFileAnalyses);
    ReleaseSRWLockExclusive(&g_modLock);
    for (const auto& request : fileAnalyses) {
        if (InterlockedCompareExchange(&g_stopWorker, 0, 0)) break;
        AnalyzeSseModuleFile(request.path, request.baseName, request.mainExecutable, request.executableFile);
    }
    if (!gone.empty()) {                                // unloaded code: forget its sites/traps/hooks, then caches
        for (const PurgeReq& r : gone) {
            PurgeRange(r.lo, r.size);
            g_doneMods.erase(reinterpret_cast<HMODULE>(r.lo));
        }
        { ScopedSrwExclusive cacheGuard(g_funcCacheLock); g_funcCache.clear(); }
    }
    for (HMODULE m : mods) {
        if (InterlockedCompareExchange(&g_stopWorker, 0, 0)) break;
        if (g_doneMods.insert(m).second) ProcessModule(m);
    }
}

// kernelbase!IsProcessorFeaturePresent is also reached through GetProcAddress and from DLLs, which the IAT hook misses.
// The replacement does what the original does (reads KUSER_SHARED_DATA) and reports AVX/AVX2 as present.
static BOOL WINAPI Hook_IpfpInline(DWORD feature) {
    if (g_spoofMode != 0 && feature == 39) return TRUE;
    if (g_spoofMode != 0 && feature == 40) return g_spoofAvx2 ? TRUE : FALSE;
    if (feature < 64)
        return *reinterpret_cast<volatile const BOOLEAN*>(0x7FFE0274ull + feature) ? TRUE : FALSE;
    return FALSE;
}

static void InlineHookIpfp() noexcept {
    ScopedSrwExclusive codePatchGuard(g_codePatchLock);
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    auto* p = kb ? reinterpret_cast<uint8_t*>(GetProcAddress(kb, "IsProcessorFeaturePresent")) : nullptr;
    if (!p) return;
    DWORD old{};
    if (g_ipfpAddr) return;                                  // already hooked
    if (!SetMemoryProtection(p, 16, PAGE_EXECUTE_READWRITE, &old)) return;
    std::memcpy(g_ipfpOrig, p, sizeof(g_ipfpOrig)); g_ipfpAddr = p;
    uint8_t code[12] = { 0x48, 0xB8, 0,0,0,0,0,0,0,0, 0xFF, 0xE0 };       // mov rax, imm64 ; jmp rax
    void* fn = reinterpret_cast<void*>(&Hook_IpfpInline);
    std::memcpy(code + 2, &fn, 8);
    std::memcpy(p, code, sizeof(code));
    FlushInstructionCache(GetCurrentProcess(), p, sizeof(code));
    DWORD ig{}; SetMemoryProtection(p, 16, old, &ig);
    Log("inline hook: kernelbase!IsProcessorFeaturePresent\r\n");
}

// Undo every hook that points into this DLL (IAT entries, the kernelbase inline hook, the unhandled-exception filter):
// after FreeLibrary they would call into unmapped memory.
static LONG WINAPI CrashFilter(EXCEPTION_POINTERS* ep);
static void UnhookAll() noexcept {
    AcquireSRWLockExclusive(&g_iatLock);
    for (auto& h : g_iatHooks) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(h.thunk, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT) continue;
        if (*h.thunk != h.repl) continue;                      // somebody else re-hooked it: leave it alone
        DWORD old{};
        if (SetMemoryProtection(h.thunk, sizeof(ULONGLONG), PAGE_READWRITE, &old)) {
            *h.thunk = h.orig;
            DWORD ig{}; SetMemoryProtection(h.thunk, sizeof(ULONGLONG), old, &ig);
        }
    }
    g_iatHooks.clear();
    ReleaseSRWLockExclusive(&g_iatLock);
    if (g_ipfpAddr) {
        DWORD old{};
        if (SetMemoryProtection(g_ipfpAddr, 16, PAGE_EXECUTE_READWRITE, &old)) {
            std::memcpy(g_ipfpAddr, g_ipfpOrig, sizeof(g_ipfpOrig));
            FlushInstructionCache(GetCurrentProcess(), g_ipfpAddr, sizeof(g_ipfpOrig));
            DWORD ig{}; SetMemoryProtection(g_ipfpAddr, 16, old, &ig);
        }
        g_ipfpAddr = nullptr;
    }
    LPTOP_LEVEL_EXCEPTION_FILTER cur = SetUnhandledExceptionFilter(g_prevUef);
    if (cur && cur != CrashFilter) SetUnhandledExceptionFilter(cur);   // the game installed its own: keep it
}

// Sites that cannot be turned into a JMP cost thousands of cycles per execution. List the worst offenders.
static void DumpSlowSites() noexcept {
    struct E { uintptr_t addr; LONG hits; };
    std::vector<E> v;
    try {
        AcquireSRWLockShared(&g_lock);
        for (auto& kv : g_sites) {
            const SiteInfo& s = kv.second;
            const LONG h = s.hits;
            if (!s.patched && (s.length == 0 || s.tries == 255) && h > 1000) v.push_back(E{ kv.first, h });
        }
        ReleaseSRWLockShared(&g_lock);
        std::sort(v.begin(), v.end(), [](const E& a, const E& b) { return a.hits > b.hits; });
    } catch (...) { ReleaseSRWLockShared(&g_lock); return; }
    for (size_t i = 0; i < v.size() && i < 10; ++i) {
        ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
        const char* nm = "?";
        if (DecodeAt(reinterpret_cast<const uint8_t*>(v[i].addr), kMaxInstruction, in, ops)) {
            const char* s = ZydisMnemonicGetString(in.mnemonic);
            if (s) nm = s;
        }
        HMODULE owner = nullptr;
        const BOOL foundModule = GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(v[i].addr), &owner);
        uintptr_t moduleBase = foundModule ? reinterpret_cast<uintptr_t>(owner) : g_exeBase;
        wchar_t modulePath[MAX_PATH]{};
        char moduleName[MAX_PATH] = "?";
        if (foundModule && GetModuleFileNameW(owner, modulePath, MAX_PATH)) {
            const wchar_t* leaf = wcsrchr(modulePath, L'\\');
            leaf = leaf ? leaf + 1 : modulePath;
            WideCharToMultiByte(CP_UTF8, 0, leaf, -1, moduleName, MAX_PATH, nullptr, nullptr);
        }
        Log("SLOW site (no JMP): module=%s rva=0x%llX addr=%p %s hits=%ld\r\n",
            moduleName,
            static_cast<unsigned long long>(v[i].addr - moduleBase),
            reinterpret_cast<void*>(v[i].addr), nm, static_cast<long>(v[i].hits));
    }
}


static void DumpDiagnosticEmulationStats() noexcept;

static bool WaitForRuntimeResume() noexcept {
    if (g_resumeEvent) {
        const DWORD wait = WaitForSingleObject(g_resumeEvent, g_resumeFallbackMs);
        if (wait == WAIT_OBJECT_0)
            Log("startup gate: injector notified that primary thread was resumed\r\n");
        else if (wait == WAIT_TIMEOUT)
            Log("startup gate: resume notification absent; fallback delay %lu ms elapsed\r\n",
                static_cast<unsigned long>(g_resumeFallbackMs));
        else
            Log("startup gate: wait failed error=%lu\r\n", static_cast<unsigned long>(GetLastError()));
    } else {
        Sleep(g_resumeFallbackMs);
        Log("startup gate: resume event unavailable; fallback delay %lu ms elapsed\r\n",
            static_cast<unsigned long>(g_resumeFallbackMs));
    }
    return InterlockedCompareExchange(&g_stopWorker, 0, 0) == 0;
}

static DWORD WINAPI PromotionMain(LPVOID) {
    if (!WaitForRuntimeResume()) return 0;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    while (!InterlockedCompareExchange(&g_stopWorker, 0, 0)) {
        const DWORD wait = g_hotEvent ? WaitForSingleObject(g_hotEvent, 100) : WAIT_TIMEOUT;
        if (wait == WAIT_OBJECT_0 || wait == WAIT_TIMEOUT) {
            for (;;) {
                PromoteHotSites();
                AcquireSRWLockShared(&g_hotLock);
                const bool empty = g_hot.empty();
                ReleaseSRWLockShared(&g_hotLock);
                if (empty || InterlockedCompareExchange(&g_stopWorker, 0, 0)) break;
            }
        }
    }
    return 0;
}

static DWORD WINAPI StartupMain(LPVOID) {
    if (!WaitForRuntimeResume()) return 0;
    const bool backgroundMode = SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) != FALSE;
    if (!backgroundMode)
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);

    if (g_mainCpuScan) {
        Log("main CPU scan scheduler: background=%u batchPages=%lu window=%lu ms\r\n",
            backgroundMode ? 1u : 0u,
            static_cast<unsigned long>(g_mainCpuScanBatchPages),
            static_cast<unsigned long>(g_mainCpuScanWindowMs));
        if (g_mainCpuScanDelayMs) Sleep(g_mainCpuScanDelayMs);
        const DWORD started = GetTickCount();
        size_t totalPages = 0;
        unsigned passes = 0;
        while (!InterlockedCompareExchange(&g_stopWorker, 0, 0) &&
               static_cast<DWORD>(GetTickCount() - started) < g_mainCpuScanWindowMs) {
            totalPages += ScanMainModuleCpuTraps(g_mainCpuScanBatchPages);
            ++passes;
            Sleep(1500);
        }
        Log("main CPU deferred scan window finished: passes=%u pages=%zu window=%lu ms\r\n",
            passes, totalPages, static_cast<unsigned long>(GetTickCount() - started));
    }

    if (backgroundMode)
        SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
    if (g_inlineHook) InlineHookIpfp();
    return 0;
}

static DWORD WINAPI WorkerMain(LPVOID) {
    if (!WaitForRuntimeResume()) return 0;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    PrescanConfiguredMainExecutable();
    if (ModuleQueueEnabled()) QueueLoadedModules();

    DWORD lastSlowDump = 0;
    DWORD lastBoost = 0;
    DWORD lastStats = 0;

    while (!InterlockedCompareExchange(&g_stopWorker, 0, 0)) {
        if (g_moduleEvent) WaitForSingleObject(g_moduleEvent, 50);
        else Sleep(50);

        if (ModuleQueueEnabled()) DrainModuleQueue();
        if (!g_promotionWorker) PromoteHotSites();

        const DWORD elapsed = GetTickCount();
        if (elapsed - lastSlowDump >= 10000) {
            lastSlowDump = elapsed;
            DumpSlowSites();
        }
        if (g_boostPriority && elapsed - lastBoost >= 1000) {
            lastBoost = elapsed;
            BoostAudioThreads();
        }
        if (elapsed - lastStats >= 5000) {
            lastStats = elapsed;
            DumpDiagnosticEmulationStats();
        }
    }
    return 0;
}


static void DumpDiagnosticThreadNames() noexcept {

    typedef HRESULT (WINAPI* GetThreadDescription_t)(HANDLE, PWSTR*);
    static GetThreadDescription_t getThreadDescription = reinterpret_cast<GetThreadDescription_t>(
        GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "GetThreadDescription"));
    if (!getThreadDescription) return;

    static std::unordered_set<DWORD> seen;
    const DWORD processId = GetCurrentProcessId();
    const DWORD selfId = GetCurrentThreadId();
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return;

    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    if (Thread32First(snapshot, &entry)) {
        do {
            if (entry.th32OwnerProcessID != processId || entry.th32ThreadID == selfId)
                continue;

            HANDLE thread = OpenThread(THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
            if (!thread) continue;

            PWSTR name = nullptr;
            if (SUCCEEDED(getThreadDescription(thread, &name)) && name && name[0]) {
                bool firstSeen = false;
                try {
                    firstSeen = seen.insert(entry.th32ThreadID).second;
                } catch (...) {
                }
                if (firstSeen) {
                    Log("thread %lu '%ls'\r\n",
                        static_cast<unsigned long>(entry.th32ThreadID), name);
                }
            }

            if (name) LocalFree(name);
            CloseHandle(thread);
        } while (Thread32Next(snapshot, &entry));
    }

    CloseHandle(snapshot);
}


static void DumpAudioProfileStats() noexcept {
    if (!g_audioProfile) return;

    struct ThreadPrevious { ULONGLONG creation{}; ULONGLONG cpu{}; };
    struct ThreadRow {
        DWORD tid{};
        double cpuPct{};
        std::wstring name;
        std::wstring startModule;
        uintptr_t startAddress{};
        uintptr_t startRva{};
        int priority{ THREAD_PRIORITY_ERROR_RETURN };
        bool hasName{};
    };
    static std::unordered_map<DWORD, ThreadPrevious> previous;
    static ULONGLONG previousTick = 0;

    try {
        const ULONGLONG now = GetTickCount64();
        const ULONGLONG elapsed = previousTick ? (now - previousTick) : 0;
        previousTick = now;

        typedef HRESULT (WINAPI* GetThreadDescription_t)(HANDLE, PWSTR*);
        static GetThreadDescription_t getThreadDescription = reinterpret_cast<GetThreadDescription_t>(
            GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "GetThreadDescription"));
        typedef LONG (NTAPI* NtQueryInformationThread_t)(HANDLE, ULONG, PVOID, ULONG, PULONG);
        static NtQueryInformationThread_t ntQueryInformationThread = reinterpret_cast<NtQueryInformationThread_t>(
            GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationThread"));

        std::unordered_map<DWORD, ThreadPrevious> current;
        std::vector<ThreadRow> rows;
        current.reserve(128);
        rows.reserve(128);

        const DWORD processId = GetCurrentProcessId();
        const DWORD selfId = GetCurrentThreadId();
        HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snapshot != INVALID_HANDLE_VALUE) {
            THREADENTRY32 entry{};
            entry.dwSize = sizeof(entry);
            if (Thread32First(snapshot, &entry)) {
                do {
                    if (entry.th32OwnerProcessID != processId || entry.th32ThreadID == selfId)
                        continue;
                    HANDLE thread = OpenThread(THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
                    if (!thread) continue;

                    FILETIME creation{}, exit{}, kernel{}, user{};
                    if (GetThreadTimes(thread, &creation, &exit, &kernel, &user)) {
                        ULARGE_INTEGER created{}, k{}, u{};
                        created.LowPart = creation.dwLowDateTime;
                        created.HighPart = creation.dwHighDateTime;
                        k.LowPart = kernel.dwLowDateTime;
                        k.HighPart = kernel.dwHighDateTime;
                        u.LowPart = user.dwLowDateTime;
                        u.HighPart = user.dwHighDateTime;
                        const ULONGLONG cpu = k.QuadPart + u.QuadPart;
                        current[entry.th32ThreadID] = ThreadPrevious{ created.QuadPart, cpu };

                        auto old = previous.find(entry.th32ThreadID);
                        if (elapsed && old != previous.end() && old->second.creation == created.QuadPart &&
                            cpu >= old->second.cpu) {
                            const ULONGLONG delta = cpu - old->second.cpu;
                            const double pct = 100.0 * static_cast<double>(delta) /
                                (static_cast<double>(elapsed) * 10000.0);
                            if (pct >= 0.1) {
                                ThreadRow row{};
                                row.tid = entry.th32ThreadID;
                                row.cpuPct = pct;
                                row.priority = GetThreadPriority(thread);
                                PWSTR name = nullptr;
                                if (getThreadDescription && SUCCEEDED(getThreadDescription(thread, &name)) && name) {
                                    row.name.assign(name);
                                    row.hasName = name[0] != 0;
                                    LocalFree(name);
                                } else {
                                    row.name = L"(unnamed)";
                                    row.hasName = false;
                                }

                                if (ntQueryInformationThread) {
                                    uintptr_t startAddress = 0;
                                    ULONG returned = 0;
                                    const LONG status = ntQueryInformationThread(
                                        thread, 9u, &startAddress,
                                        static_cast<ULONG>(sizeof(startAddress)), &returned);
                                    if (status >= 0 && startAddress) {
                                        row.startAddress = startAddress;
                                        HMODULE startModule = nullptr;
                                        if (GetModuleHandleExW(
                                            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                            reinterpret_cast<LPCWSTR>(startAddress), &startModule) && startModule) {
                                            row.startRva = startAddress - reinterpret_cast<uintptr_t>(startModule);
                                            wchar_t modulePath[MAX_PATH]{};
                                            if (GetModuleFileNameW(startModule, modulePath, MAX_PATH)) {
                                                const wchar_t* slash = wcsrchr(modulePath, L'\\');
                                                row.startModule = slash ? slash + 1 : modulePath;
                                            }
                                        }
                                    }
                                }
                                rows.push_back(std::move(row));
                            }
                        }
                    }
                    CloseHandle(thread);
                } while (Thread32Next(snapshot, &entry));
            }
            CloseHandle(snapshot);
        }
        previous.swap(current);

        if (elapsed) {
            std::sort(rows.begin(), rows.end(), [](const ThreadRow& a, const ThreadRow& b) {
                return a.cpuPct > b.cpuPct;
            });
            Log("THREAD-CPU interval=%llu ms (percent of one logical CPU)\r\n",
                static_cast<unsigned long long>(elapsed));
            for (size_t i = 0; i < rows.size() && i < 12; ++i) {
                Log("THREAD-CPU tid=%lu cpu=%.1f%% name='%ls' start=%p module=%ls+0x%llX priority=%d\r\n",
                    static_cast<unsigned long>(rows[i].tid), rows[i].cpuPct, rows[i].name.c_str(),
                    reinterpret_cast<void*>(rows[i].startAddress),
                    rows[i].startModule.empty() ? L"?" : rows[i].startModule.c_str(),
                    static_cast<unsigned long long>(rows[i].startRva), rows[i].priority);
            }
            if (g_boostUnnamedHotThread && g_boostPriority > 0 &&
                GetModuleHandleW(L"AkConvolutionReverb.dll")) {
                static std::unordered_map<DWORD, unsigned> hotUnnamedSamples;
                static std::unordered_set<DWORD> boostedUnnamed;
                std::unordered_set<DWORD> observed;
                observed.reserve(rows.size());
                for (const ThreadRow& row : rows) {
                    observed.insert(row.tid);
                    if (row.hasName || row.cpuPct < 80.0) {
                        hotUnnamedSamples[row.tid] = 0;
                        continue;
                    }
                    unsigned& streak = hotUnnamedSamples[row.tid];
                    if (streak < 1000) ++streak;
                    if (streak < 2 || boostedUnnamed.count(row.tid)) continue;
                    HANDLE hotThread = OpenThread(THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_INFORMATION,
                        FALSE, row.tid);
                    if (!hotThread) continue;
                    const int currentPriority = GetThreadPriority(hotThread);
                    if (currentPriority != THREAD_PRIORITY_ERROR_RETURN &&
                        currentPriority < THREAD_PRIORITY_ABOVE_NORMAL &&
                        SetThreadPriority(hotThread, THREAD_PRIORITY_ABOVE_NORMAL)) {
                        boostedUnnamed.insert(row.tid);
                        Log("THREAD-CPU AUTO-BOOST tid=%lu cpu=%.1f%% unnamed priority=%d->%d reason=hot-unnamed-thread\r\n",
                            static_cast<unsigned long>(row.tid), row.cpuPct, currentPriority,
                            THREAD_PRIORITY_ABOVE_NORMAL);
                    } else if (currentPriority >= THREAD_PRIORITY_ABOVE_NORMAL &&
                        currentPriority != THREAD_PRIORITY_ERROR_RETURN) {
                        boostedUnnamed.insert(row.tid);
                    }
                    CloseHandle(hotThread);
                }
                for (auto& entry : hotUnnamedSamples) {
                    if (!observed.count(entry.first)) entry.second = 0;
                }
            }
        }
    } catch (...) {
        Log("THREAD-CPU profile unavailable (allocation or snapshot failure)\r\n");
    }

    struct LazyRow { uintptr_t address{}; LONG hits{}; bool patched{}; };
    bool lazyLockHeld = false;
    try {
        std::vector<LazyRow> lazy;
        AcquireSRWLockShared(&g_lock);
        lazyLockHeld = true;
        for (auto& entry : g_sites) {
            SiteInfo& site = entry.second;
            if (!site.int3Eligible) continue;
            const LONG hits = InterlockedCompareExchange(&site.hits, 0, 0);
            if (hits > 0) lazy.push_back(LazyRow{ entry.first, hits, site.patched != 0 });
        }
        ReleaseSRWLockShared(&g_lock);
        lazyLockHeld = false;

        std::sort(lazy.begin(), lazy.end(), [](const LazyRow& a, const LazyRow& b) {
            return a.hits > b.hits;
        });
        if (!lazy.empty()) {
            for (size_t i = 0; i < lazy.size() && i < 16; ++i) {
                HMODULE module = nullptr;
                wchar_t modulePath[MAX_PATH]{};
                wchar_t moduleName[MAX_PATH] = L"?";
                if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    reinterpret_cast<LPCWSTR>(lazy[i].address), &module) && module) {
                    GetModuleFileNameW(module, modulePath, MAX_PATH);
                    const wchar_t* base = wcsrchr(modulePath, L'\\');
                    lstrcpynW(moduleName, base ? base + 1 : modulePath, MAX_PATH);
                }
                const uintptr_t baseAddress = reinterpret_cast<uintptr_t>(module);
                Log("LAZY-UD-SITE module=%ls addr=%p rva=0x%llX hits=%ld patched=%u\r\n",
                    moduleName, reinterpret_cast<void*>(lazy[i].address),
                    static_cast<unsigned long long>(baseAddress ? lazy[i].address - baseAddress : 0),
                    static_cast<long>(lazy[i].hits), lazy[i].patched ? 1u : 0u);
            }
        } else {
            Log("LAZY-UD-SITE none hit yet\r\n");
        }
    } catch (...) {
        if (lazyLockHeld) ReleaseSRWLockShared(&g_lock);
        Log("LAZY-UD-SITE profile unavailable (allocation failure)\r\n");
    }
}

static void DumpAkDispatchStats() noexcept {
    volatile LONG* dispatchCounters = g_akDispatchCounters.load(std::memory_order_acquire);
    if (!g_akDispatchProbe || !dispatchCounters) return;

    static LONG previousSelectors = 0;
    static LONG previousCalls[7]{};
    const uintptr_t moduleBase = static_cast<uintptr_t>(
        InterlockedCompareExchange64(&g_akModuleBase, 0, 0));

    const LONG selectors = InterlockedCompareExchange(&g_akSelectorHits, 0, 0);
    const LONG selectorDelta = selectors - previousSelectors;
    previousSelectors = selectors;

    if (selectorDelta > 0) {
        const LONG branchMask = InterlockedCompareExchange(&g_akSelectorBranchMask, 0, 0);
        const LONG rawMask = InterlockedCompareExchange(&g_akSelectorRawMask, 0, 0);
        Log("AK-DISPATCH-SELECT total=%ld delta=%ld rawMask=0x%08lX finalMask=0x%08lX\r\n",
            static_cast<long>(selectors), static_cast<long>(selectorDelta),
            static_cast<unsigned long>(rawMask), static_cast<unsigned long>(branchMask));

        for (int slot = 0; slot < 3; ++slot) {
            const uintptr_t target = static_cast<uintptr_t>(
                InterlockedCompareExchange64(&g_akSelectedTargets[slot], 0, 0));
            const int index = FindAkTargetIndex(target, moduleBase);
            const unsigned long long rva =
                target >= moduleBase && moduleBase
                ? static_cast<unsigned long long>(target - moduleBase) : 0ull;
            Log("AK-DISPATCH-SELECT slot=+0x%llX target=%p rva=0x%llX wrapped=%u class=%s\r\n",
                static_cast<unsigned long long>(kAkFunctionSlots[slot]),
                reinterpret_cast<void*>(target), rva, index >= 0 ? 1u : 0u,
                index >= 3 ? "AVX-path" : (index >= 0 ? "SSE-path" : "unrecognized"));
        }
    }

    for (int i = 0; i < 7; ++i) {
        const LONG total = InterlockedCompareExchange(&dispatchCounters[i], 0, 0);
        const LONG delta = total - previousCalls[i];
        previousCalls[i] = total;
        if (delta > 0) {
            Log("AK-DISPATCH-CALL targetRVA=0x%X class=%s total=%ld delta=%ld\r\n",
                kAkTargetRvas[i], i >= 3 ? "AVX-path" : "SSE-path",
                static_cast<long>(total), static_cast<long>(delta));
        }
    }

    const LONG failures = InterlockedCompareExchange(&g_akSelectorFailures, 0, 0);
    static LONG previousFailures = 0;
    if (failures != previousFailures) {
        Log("AK-DISPATCH-PROBE failures=%ld delta=%ld (object pointer block not writable/readable)\r\n",
            static_cast<long>(failures), static_cast<long>(failures - previousFailures));
        previousFailures = failures;
    }
}

static void DumpDiagnosticEmulationStats() noexcept {
    const LONG total = InterlockedCompareExchange(&g_emuCount, 0, 0);
    const LONG session = InterlockedCompareExchange(&g_emuSessCount, 0, 0);
    Log("CPU trap dispatch: CPUID=%ld XGETBV=%ld BMI-VEH=%ld INT3-JIT~=%ld VZEROUPPER-fast~=%ld UD-JIT~=%ld UD-fallback=%ld\r\n",
        static_cast<long>(InterlockedCompareExchange(&g_cpuidTrapHits, 0, 0)),
        static_cast<long>(InterlockedCompareExchange(&g_xgetbvTrapHits, 0, 0)),
        static_cast<long>(InterlockedCompareExchange(&g_bmiTrapFallbackHits, 0, 0)),
        static_cast<long>(InterlockedCompareExchange(&g_int3JitDispatchHits, 0, 0)),
        static_cast<long>(InterlockedCompareExchange(&g_zeroUpperFastHits, 0, 0)),
        static_cast<long>(InterlockedCompareExchange(&g_udJitDispatchHits, 0, 0)),
        static_cast<long>(InterlockedCompareExchange(&g_fallbackHits, 0, 0)));
    DumpAudioProfileStats();
    DumpAkDispatchStats();
    if (total <= 0) return;

    Log("emu: total=%ld sess=%ld (%.1f%%)\r\n",
        total, session, 100.0 * static_cast<double>(session) / static_cast<double>(total));

    struct Item { ZydisMnemonic mnemonic{}; LONG delta{}; };
    Item top[20]{};
    static LONG previous[ZYDIS_MNEMONIC_MAX_VALUE + 1]{};
    for (int mnemonic = 0; mnemonic <= ZYDIS_MNEMONIC_MAX_VALUE; ++mnemonic) {
        const LONG current = InterlockedCompareExchange(&g_mnemStats[mnemonic].count, 0, 0);
        const LONG delta = current - previous[mnemonic];
        previous[mnemonic] = current;
        if (delta <= 0) continue;
        for (int k = 0; k < 20; ++k) {
            if (delta > top[k].delta) {
                for (int j = 19; j > k; --j) top[j] = top[j - 1];
                top[k].mnemonic = static_cast<ZydisMnemonic>(mnemonic);
                top[k].delta = delta;
                break;
            }
        }
    }

    for (int k = 0; k < 20 && top[k].delta > 0; ++k) {
        const char* name = ZydisMnemonicGetString(top[k].mnemonic);
        Log("  %s: %ld\r\n", name ? name : "?", top[k].delta);
    }
}

static DWORD WINAPI DiagnosticsMain(LPVOID) {
    if (!WaitForRuntimeResume()) return 0;
    const bool backgroundMode = SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) != FALSE;
    if (!backgroundMode)
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    PrescanConfiguredMainExecutable();
    if (ModuleQueueEnabled()) QueueLoadedModules();

    DWORD lastThreads = GetTickCount();
    DWORD lastStats = lastThreads;

    while (!InterlockedCompareExchange(&g_stopWorker, 0, 0)) {
        if (ModuleQueueEnabled()) DrainModuleQueue();
        if (!g_promotionWorker) PromoteHotSites();

        const DWORD now = GetTickCount();
        if (g_diagnosticsEnabled && now - lastThreads >= 5000) {
            lastThreads = now;
            DumpDiagnosticThreadNames();
        }
        if (g_diagnosticsEnabled && now - lastStats >= 5000) {
            lastStats = now;
            DumpDiagnosticEmulationStats();
        }

        Sleep(100);
    }

    if (backgroundMode)
        SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
    return 0;
}



// ---------------------------------------------------------------------------------------------
// Second line of defence: if the JIT cannot translate a site, emulate the instruction directly on the
// CONTEXT (movbe, vcvt[t]sd2si/ss2si). Optional last resort: UdSkip=1 skips unknown VEX instructions.
// ---------------------------------------------------------------------------------------------


static bool SafeCopy(void* dst, const void* src, size_t n) noexcept {
    __try { std::memcpy(dst, src, n); return true; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}
static bool EffAddr(const CONTEXT* c, const ZydisDecodedInstruction& in,
                    const ZydisDecodedOperand& op, uint64_t& ea) noexcept {
    if (op.type != ZYDIS_OPERAND_TYPE_MEMORY || op.mem.type != ZYDIS_MEMOP_TYPE_MEM) return false;
    const auto& m = op.mem;
    uint64_t a = 0;
    if (m.base == ZYDIS_REGISTER_RIP) {
        a = c->Rip + in.length + static_cast<uint64_t>(m.disp.value);
    } else {
        if (m.base != ZYDIS_REGISTER_NONE) a += (&c->Rax)[ZydisRegisterGetId(m.base)];
        if (m.index != ZYDIS_REGISTER_NONE) a += (&c->Rax)[ZydisRegisterGetId(m.index)] * (m.scale ? m.scale : 1);
        a += static_cast<uint64_t>(m.disp.value);
    }
    if (m.segment == ZYDIS_REGISTER_GS) a += reinterpret_cast<uint64_t>(NtCurrentTeb());
    if (in.address_width == 32) a = static_cast<uint32_t>(a);
    ea = a;
    return true;
}
// ---- software vector fallbacks for CPUs that have SSE4.2 but lack AES-NI/PCLMUL ----
static uint8_t* GetCurrentYmmBlock(bool create) noexcept {
    const DWORD tid = GetCurrentThreadId();
    const DWORD ownerTag = (tid >> 2) & (kYmmThreadSlots - 1u);
    uint8_t* block = nullptr;

    if (g_tlsIdx < 64) {
        void* cached = TlsGetValue(g_tlsIdx);
        if (cached && g_ymmShadowAllocation) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(g_ymmShadowAllocation);
            const uintptr_t ptr = reinterpret_cast<uintptr_t>(cached);
            const uintptr_t span = static_cast<uintptr_t>(kYmmBlockBytes) * (kYmmThreadSlots + 4u);
            if (ptr >= base && ptr - base < span && ((ptr - base) % kYmmBlockBytes) == 0 &&
                *reinterpret_cast<volatile DWORD*>(cached) == ownerTag)
                block = static_cast<uint8_t*>(cached);
        }
    }

    if (!block && g_ymmShadowAllocation) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(g_ymmShadowAllocation);
        uintptr_t index = ownerTag & (kYmmThreadSlots - 1u);
        for (DWORD probe = 0; probe < 4; ++probe, ++index) {
            auto* candidate = reinterpret_cast<uint8_t*>(base + index * kYmmBlockBytes);
            LONG current = InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(candidate), 0, 0);
            if (static_cast<DWORD>(current) == ownerTag) {
                block = candidate;
                break;
            }
            if (current == 0 && create) {
                const LONG prior = InterlockedCompareExchange(
                    reinterpret_cast<volatile LONG*>(candidate), static_cast<LONG>(ownerTag), 0);
                if (prior == 0) {
                    InterlockedExchange(reinterpret_cast<volatile LONG*>(candidate + 4), 0);
                    std::memset(candidate + kYmmThreadHeaderBytes, 0, 256);
                    block = candidate;
                    break;
                }
                if (static_cast<DWORD>(prior) == ownerTag) {
                    block = candidate;
                    break;
                }
            }
        }
    }

    if (block && g_tlsIdx < 64)
        TlsSetValue(g_tlsIdx, block);
    return block;
}

static bool GetVectorRegisterInfo(ZydisRegister reg, int& id, bool& wide) noexcept {
    const ZydisRegisterClass cls = ZydisRegisterGetClass(reg);
    if (cls != ZYDIS_REGCLASS_XMM && cls != ZYDIS_REGCLASS_YMM)
        return false;
    id = ZydisRegisterGetId(reg);
    wide = (cls == ZYDIS_REGCLASS_YMM);
    return id >= 0 && id < 16;
}

static bool ReadVectorRegisterValue(CONTEXT* c, ZydisRegister reg, size_t width, uint8_t out[32]) noexcept {
    std::memset(out, 0, 32);
    int id = -1;
    bool wide = false;
    if (!GetVectorRegisterInfo(reg, id, wide) || (width == 32 && !wide))
        return false;
    std::memcpy(out, &c->FltSave.XmmRegisters[id], 16);
    if (width == 32) {
        uint8_t* block = GetCurrentYmmBlock(false);
        if (block) {
            const LONG valid = InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(block + 4), 0, 0);
            if (valid & (1u << id))
                std::memcpy(out + 16, block + kYmmThreadHeaderBytes + 16u * static_cast<unsigned>(id), 16);
        }
    }
    return true;
}

static bool ReadVectorOperand(EXCEPTION_POINTERS* ep, CONTEXT* c,
    const ZydisDecodedInstruction& in, const ZydisDecodedOperand& op,
    size_t width, uint8_t out[32]) noexcept {
    std::memset(out, 0, 32);
    if (op.type == ZYDIS_OPERAND_TYPE_MEMORY) {
        uint64_t ea = 0;
        if (!EffAddr(c, in, op, ea))
            return false;
        if (!SafeCopy(out, reinterpret_cast<const void*>(ea), width)) {
            if (ep && ep->ExceptionRecord) {
                ep->ExceptionRecord->ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
                ep->ExceptionRecord->ExceptionFlags = 0;
                ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(c->Rip);
                ep->ExceptionRecord->NumberParameters = 2;
                ep->ExceptionRecord->ExceptionInformation[0] = 0;
                ep->ExceptionRecord->ExceptionInformation[1] = static_cast<ULONG_PTR>(ea);
            }
            return false;
        }
        return true;
    }
    if (op.type != ZYDIS_OPERAND_TYPE_REGISTER)
        return false;

    return ReadVectorRegisterValue(c, op.reg.value, width, out);
}

static bool WriteVectorResult(CONTEXT* c, const ZydisDecodedOperand& dst,
    const uint8_t value[32], size_t width, bool vexZeroUpper, uint8_t* knownBlock = nullptr) noexcept {
    if (dst.type != ZYDIS_OPERAND_TYPE_REGISTER)
        return false;
    int id = -1;
    bool wide = false;
    if (!GetVectorRegisterInfo(dst.reg.value, id, wide) || (width == 32 && !wide))
        return false;

    uint8_t* block = knownBlock;
    if ((width == 32 || vexZeroUpper) && !block)
        block = GetCurrentYmmBlock(true);
    if ((width == 32 || vexZeroUpper) && !block)
        return false;

    std::memcpy(&c->FltSave.XmmRegisters[id], value, 16);
    if (width == 32) {
        std::memcpy(block + kYmmThreadHeaderBytes + 16u * static_cast<unsigned>(id), value + 16, 16);
        InterlockedOr(reinterpret_cast<volatile LONG*>(block + 4), 1u << id);
    } else if (vexZeroUpper) {
        std::memset(block + kYmmThreadHeaderBytes + 16u * static_cast<unsigned>(id), 0, 16);
        InterlockedAnd(reinterpret_cast<volatile LONG*>(block + 4), ~(1u << id));
    }
    return true;
}

static uint8_t AesGfMul(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0;
    for (unsigned i = 0; i < 8; ++i) {
        if (b & 1u) r ^= a;
        const bool hi = (a & 0x80u) != 0;
        a = static_cast<uint8_t>(a << 1);
        if (hi) a ^= 0x1Bu;
        b = static_cast<uint8_t>(b >> 1);
    }
    return r;
}

static constexpr uint8_t kAesSbox[256] = {
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16
};

static constexpr uint8_t kAesInvSbox[256] = {
    0x52, 0x09, 0x6A, 0xD5, 0x30, 0x36, 0xA5, 0x38, 0xBF, 0x40, 0xA3, 0x9E, 0x81, 0xF3, 0xD7, 0xFB,
    0x7C, 0xE3, 0x39, 0x82, 0x9B, 0x2F, 0xFF, 0x87, 0x34, 0x8E, 0x43, 0x44, 0xC4, 0xDE, 0xE9, 0xCB,
    0x54, 0x7B, 0x94, 0x32, 0xA6, 0xC2, 0x23, 0x3D, 0xEE, 0x4C, 0x95, 0x0B, 0x42, 0xFA, 0xC3, 0x4E,
    0x08, 0x2E, 0xA1, 0x66, 0x28, 0xD9, 0x24, 0xB2, 0x76, 0x5B, 0xA2, 0x49, 0x6D, 0x8B, 0xD1, 0x25,
    0x72, 0xF8, 0xF6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xD4, 0xA4, 0x5C, 0xCC, 0x5D, 0x65, 0xB6, 0x92,
    0x6C, 0x70, 0x48, 0x50, 0xFD, 0xED, 0xB9, 0xDA, 0x5E, 0x15, 0x46, 0x57, 0xA7, 0x8D, 0x9D, 0x84,
    0x90, 0xD8, 0xAB, 0x00, 0x8C, 0xBC, 0xD3, 0x0A, 0xF7, 0xE4, 0x58, 0x05, 0xB8, 0xB3, 0x45, 0x06,
    0xD0, 0x2C, 0x1E, 0x8F, 0xCA, 0x3F, 0x0F, 0x02, 0xC1, 0xAF, 0xBD, 0x03, 0x01, 0x13, 0x8A, 0x6B,
    0x3A, 0x91, 0x11, 0x41, 0x4F, 0x67, 0xDC, 0xEA, 0x97, 0xF2, 0xCF, 0xCE, 0xF0, 0xB4, 0xE6, 0x73,
    0x96, 0xAC, 0x74, 0x22, 0xE7, 0xAD, 0x35, 0x85, 0xE2, 0xF9, 0x37, 0xE8, 0x1C, 0x75, 0xDF, 0x6E,
    0x47, 0xF1, 0x1A, 0x71, 0x1D, 0x29, 0xC5, 0x89, 0x6F, 0xB7, 0x62, 0x0E, 0xAA, 0x18, 0xBE, 0x1B,
    0xFC, 0x56, 0x3E, 0x4B, 0xC6, 0xD2, 0x79, 0x20, 0x9A, 0xDB, 0xC0, 0xFE, 0x78, 0xCD, 0x5A, 0xF4,
    0x1F, 0xDD, 0xA8, 0x33, 0x88, 0x07, 0xC7, 0x31, 0xB1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xEC, 0x5F,
    0x60, 0x51, 0x7F, 0xA9, 0x19, 0xB5, 0x4A, 0x0D, 0x2D, 0xE5, 0x7A, 0x9F, 0x93, 0xC9, 0x9C, 0xEF,
    0xA0, 0xE0, 0x3B, 0x4D, 0xAE, 0x2A, 0xF5, 0xB0, 0xC8, 0xEB, 0xBB, 0x3C, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2B, 0x04, 0x7E, 0xBA, 0x77, 0xD6, 0x26, 0xE1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0C, 0x7D
};

static uint8_t AesSubByte(uint8_t x) noexcept {
    return kAesSbox[x];
}

static uint8_t AesInvSubByte(uint8_t x) noexcept {
    return kAesInvSbox[x];
}

static void AesShiftRows(uint8_t state[16], bool inverse) noexcept {
    uint8_t tmp[16];
    for (unsigned row = 0; row < 4; ++row) {
        for (unsigned col = 0; col < 4; ++col) {
            const unsigned sourceCol = inverse ? ((col + 4u - row) & 3u) : ((col + row) & 3u);
            tmp[4u * col + row] = state[4u * sourceCol + row];
        }
    }
    std::memcpy(state, tmp, 16);
}

static void AesMixColumns(uint8_t state[16], bool inverse) noexcept {
    for (unsigned col = 0; col < 4; ++col) {
        uint8_t* p = state + col * 4u;
        const uint8_t a = p[0], b = p[1], c = p[2], d = p[3];
        if (!inverse) {
            p[0] = static_cast<uint8_t>(AesGfMul(a, 2) ^ AesGfMul(b, 3) ^ c ^ d);
            p[1] = static_cast<uint8_t>(a ^ AesGfMul(b, 2) ^ AesGfMul(c, 3) ^ d);
            p[2] = static_cast<uint8_t>(a ^ b ^ AesGfMul(c, 2) ^ AesGfMul(d, 3));
            p[3] = static_cast<uint8_t>(AesGfMul(a, 3) ^ b ^ c ^ AesGfMul(d, 2));
        } else {
            p[0] = static_cast<uint8_t>(AesGfMul(a, 14) ^ AesGfMul(b, 11) ^ AesGfMul(c, 13) ^ AesGfMul(d, 9));
            p[1] = static_cast<uint8_t>(AesGfMul(a, 9) ^ AesGfMul(b, 14) ^ AesGfMul(c, 11) ^ AesGfMul(d, 13));
            p[2] = static_cast<uint8_t>(AesGfMul(a, 13) ^ AesGfMul(b, 9) ^ AesGfMul(c, 14) ^ AesGfMul(d, 11));
            p[3] = static_cast<uint8_t>(AesGfMul(a, 11) ^ AesGfMul(b, 13) ^ AesGfMul(c, 9) ^ AesGfMul(d, 14));
        }
    }
}

static void AesRound(uint8_t state[16], const uint8_t roundKey[16], bool decrypt, bool last) noexcept {
    AesShiftRows(state, decrypt);
    for (unsigned i = 0; i < 16; ++i)
        state[i] = decrypt ? AesInvSubByte(state[i]) : AesSubByte(state[i]);
    if (!last)
        AesMixColumns(state, decrypt);
    for (unsigned i = 0; i < 16; ++i)
        state[i] ^= roundKey[i];
}

static void AesKeygenAssist(uint8_t dst[16], const uint8_t src[16], uint8_t rcon) noexcept {
    for (unsigned group = 0; group < 2; ++group) {
        const unsigned in = group ? 12u : 4u;
        const unsigned out = group * 8u;
        const uint8_t w0 = AesSubByte(src[in + 0]);
        const uint8_t w1 = AesSubByte(src[in + 1]);
        const uint8_t w2 = AesSubByte(src[in + 2]);
        const uint8_t w3 = AesSubByte(src[in + 3]);
        dst[out + 0] = w0;
        dst[out + 1] = w1;
        dst[out + 2] = w2;
        dst[out + 3] = w3;
        dst[out + 4] = static_cast<uint8_t>(w1 ^ rcon);
        dst[out + 5] = w2;
        dst[out + 6] = w3;
        dst[out + 7] = w0;
    }
}

static void CarrylessMul64(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) noexcept {
    lo = 0;
    hi = 0;
    for (unsigned bit = 0; bit < 64; ++bit) {
        if ((b >> bit) & 1ull) {
            if (bit == 0) lo ^= a;
            else {
                lo ^= a << bit;
                hi ^= a >> (64u - bit);
            }
        }
    }
}

static bool IsGatherMnemonic(ZydisMnemonic m, int& elementBytes, int& indexBytes) noexcept {
    switch (m) {
    case ZYDIS_MNEMONIC_VGATHERDPS: case ZYDIS_MNEMONIC_VPGATHERDD:
        elementBytes = 4; indexBytes = 4; return true;
    case ZYDIS_MNEMONIC_VGATHERQPS: case ZYDIS_MNEMONIC_VPGATHERQD:
        elementBytes = 4; indexBytes = 8; return true;
    case ZYDIS_MNEMONIC_VGATHERDPD: case ZYDIS_MNEMONIC_VPGATHERDQ:
        elementBytes = 8; indexBytes = 4; return true;
    case ZYDIS_MNEMONIC_VGATHERQPD: case ZYDIS_MNEMONIC_VPGATHERQQ:
        elementBytes = 8; indexBytes = 8; return true;
    default:
        return false;
    }
}

static bool ComputeGatherAddress(CONTEXT* c, const ZydisDecodedInstruction& in,
    const ZydisDecodedOperand& memOp, int64_t vectorIndex, uint64_t& address) noexcept {
    if (memOp.type != ZYDIS_OPERAND_TYPE_MEMORY || memOp.mem.type != ZYDIS_MEMOP_TYPE_MEM)
        return false;
    const auto& m = memOp.mem;
    uint64_t base = 0;
    if (m.base == ZYDIS_REGISTER_RIP) {
        base = c->Rip + in.length;
    } else if (m.base != ZYDIS_REGISTER_NONE) {
        const int id = ZydisRegisterGetId(m.base);
        if (id < 0 || id > 15) return false;
        base = (&c->Rax)[id];
    }
    uint64_t offset = base + static_cast<uint64_t>(m.disp.value) +
        static_cast<uint64_t>(vectorIndex) * static_cast<uint64_t>(m.scale ? m.scale : 1);
    if (in.address_width == 32)
        offset = static_cast<uint32_t>(offset);
    uint64_t result = offset;
    if (m.segment == ZYDIS_REGISTER_GS)
        result += reinterpret_cast<uint64_t>(NtCurrentTeb());
    address = result;
    return true;
}

static bool FallbackEmulateGather(EXCEPTION_POINTERS* ep, const ZydisDecodedInstruction& in,
    const ZydisDecodedOperand* ops) noexcept {
    int elementBytes = 0, indexBytes = 0;
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX ||
        !IsGatherMnemonic(in.mnemonic, elementBytes, indexBytes) ||
        in.operand_count_visible < 3 || ops[1].type != ZYDIS_OPERAND_TYPE_MEMORY)
        return false;

    int dstId = -1, maskId = -1, indexId = -1;
    bool dstWide = false, maskWide = false, indexWide = false;
    if (ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        ops[2].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        !GetVectorRegisterInfo(ops[0].reg.value, dstId, dstWide) ||
        !GetVectorRegisterInfo(ops[2].reg.value, maskId, maskWide) ||
        !GetVectorRegisterInfo(ops[1].mem.index, indexId, indexWide))
        return false;
    const size_t dstWidth = dstWide ? 32u : 16u;
    const size_t maskWidth = maskWide ? 32u : 16u;
    const size_t indexWidth = indexWide ? 32u : 16u;
    if (dstWidth != maskWidth || dstId == maskId || dstId == indexId || maskId == indexId)
        return false;

    uint8_t* block = GetCurrentYmmBlock(dstWide || maskWide);
    if ((dstWide || maskWide) && !block)
        return false;

    uint8_t dst[32]{}, mask[32]{}, indices[32]{};
    if (!ReadVectorOperand(ep, ep->ContextRecord, in, ops[0], dstWidth, dst) ||
        !ReadVectorOperand(ep, ep->ContextRecord, in, ops[2], maskWidth, mask) ||
        !ReadVectorRegisterValue(ep->ContextRecord, ops[1].mem.index, indexWidth, indices))
        return false;
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION)
        return false;

    const unsigned dstCount = static_cast<unsigned>(dstWidth / static_cast<size_t>(elementBytes));
    const unsigned indexCount = static_cast<unsigned>(indexWidth / static_cast<size_t>(indexBytes));
    const unsigned count = dstCount < indexCount ? dstCount : indexCount;
    const unsigned scale = ops[1].mem.scale ? ops[1].mem.scale : 1u;
    if (scale != 1 && scale != 2 && scale != 4 && scale != 8)
        return false;

    // For Q-index/D-result forms the unused high destination/mask lanes are
    // architecturally zero, including when a later active lane faults.
    for (unsigned lane = count; lane < dstCount; ++lane) {
        std::memset(dst + lane * static_cast<unsigned>(elementBytes), 0, static_cast<size_t>(elementBytes));
        std::memset(mask + lane * static_cast<unsigned>(elementBytes), 0, static_cast<size_t>(elementBytes));
    }

    // Hardware first normalizes every mask lane from its sign bit: all-ones
    // means active, all-zero means inactive. This must happen before any load
    // so a fault leaves the same completion mask shape as a real gather.
    for (unsigned lane = 0; lane < count; ++lane) {
        const unsigned maskSignByte = lane * static_cast<unsigned>(elementBytes) + static_cast<unsigned>(elementBytes - 1);
        const bool active = (mask[maskSignByte] & 0x80u) != 0;
        std::memset(mask + lane * static_cast<unsigned>(elementBytes), active ? 0xFF : 0,
            static_cast<size_t>(elementBytes));
    }

    for (unsigned lane = 0; lane < count; ++lane) {
        const unsigned maskSignByte = lane * static_cast<unsigned>(elementBytes) + static_cast<unsigned>(elementBytes - 1);
        if ((mask[maskSignByte] & 0x80u) == 0)
            continue;
        int64_t vectorIndex = 0;
        if (indexBytes == 4) {
            int32_t x = 0;
            std::memcpy(&x, indices + lane * 4u, sizeof(x));
            vectorIndex = x;
        } else {
            std::memcpy(&vectorIndex, indices + lane * 8u, sizeof(vectorIndex));
        }
        uint64_t ea = 0;
        if (!ComputeGatherAddress(ep->ContextRecord, in, ops[1], vectorIndex, ea))
            return false;
        uint8_t element[8]{};
        if (!SafeCopy(element, reinterpret_cast<const void*>(ea), static_cast<size_t>(elementBytes))) {
            if (!WriteVectorResult(ep->ContextRecord, ops[0], dst, dstWidth, true, block) ||
                !WriteVectorResult(ep->ContextRecord, ops[2], mask, maskWidth, true, block))
                return false;
            ep->ExceptionRecord->ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            ep->ExceptionRecord->ExceptionFlags = 0;
            ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(ep->ContextRecord->Rip);
            ep->ExceptionRecord->NumberParameters = 2;
            ep->ExceptionRecord->ExceptionInformation[0] = 0;
            ep->ExceptionRecord->ExceptionInformation[1] = static_cast<ULONG_PTR>(ea);
            return false;
        }
        std::memcpy(dst + lane * static_cast<unsigned>(elementBytes), element, static_cast<size_t>(elementBytes));
        std::memset(mask + lane * static_cast<unsigned>(elementBytes), 0, static_cast<size_t>(elementBytes));
    }

    return WriteVectorResult(ep->ContextRecord, ops[0], dst, dstWidth, true, block) &&
        WriteVectorResult(ep->ContextRecord, ops[2], mask, maskWidth, true, block);
}

static bool FallbackEmulateCrypto(EXCEPTION_POINTERS* ep, const ZydisDecodedInstruction& in,
    const ZydisDecodedOperand* ops) noexcept {
    const bool vex = in.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX;
    const bool aesRound =
        in.mnemonic == ZYDIS_MNEMONIC_AESENC || in.mnemonic == ZYDIS_MNEMONIC_AESENCLAST ||
        in.mnemonic == ZYDIS_MNEMONIC_AESDEC || in.mnemonic == ZYDIS_MNEMONIC_AESDECLAST ||
        in.mnemonic == ZYDIS_MNEMONIC_VAESENC || in.mnemonic == ZYDIS_MNEMONIC_VAESENCLAST ||
        in.mnemonic == ZYDIS_MNEMONIC_VAESDEC || in.mnemonic == ZYDIS_MNEMONIC_VAESDECLAST;
    const bool aesImc = in.mnemonic == ZYDIS_MNEMONIC_AESIMC || in.mnemonic == ZYDIS_MNEMONIC_VAESIMC;
    const bool aesKeygen = in.mnemonic == ZYDIS_MNEMONIC_AESKEYGENASSIST ||
        in.mnemonic == ZYDIS_MNEMONIC_VAESKEYGENASSIST;
    const bool pclmul = in.mnemonic == ZYDIS_MNEMONIC_PCLMULQDQ ||
        in.mnemonic == ZYDIS_MNEMONIC_VPCLMULQDQ;
    if (!aesRound && !aesImc && !aesKeygen && !pclmul)
        return false;
    if (in.operand_count_visible < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER)
        return false;

    int dstId = -1;
    bool dstWide = false;
    if (!GetVectorRegisterInfo(ops[0].reg.value, dstId, dstWide))
        return false;
    const size_t width = (aesRound || pclmul) && dstWide ? 32u : 16u;
    uint8_t dst[32]{}, src1[32]{}, src2[32]{};
    uint8_t* block = GetCurrentYmmBlock(width == 32);
    if (width == 32 && !block)
        return false;

    if (aesRound || pclmul) {
        const unsigned src1Index = vex ? 1u : 0u;
        const unsigned src2Index = vex ? 2u : 1u;
        if (in.operand_count_visible <= src2Index ||
            (pclmul && (in.operand_count_visible <= src2Index + 1u ||
                ops[src2Index + 1u].type != ZYDIS_OPERAND_TYPE_IMMEDIATE)))
            return false;
        if (!ReadVectorOperand(ep, ep->ContextRecord, in, ops[src1Index], width, src1) ||
            !ReadVectorOperand(ep, ep->ContextRecord, in, ops[src2Index], width, src2))
            return false;
        if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION)
            return false;

        if (aesRound) {
            const bool decrypt = in.mnemonic == ZYDIS_MNEMONIC_AESDEC ||
                in.mnemonic == ZYDIS_MNEMONIC_AESDECLAST ||
                in.mnemonic == ZYDIS_MNEMONIC_VAESDEC ||
                in.mnemonic == ZYDIS_MNEMONIC_VAESDECLAST;
            const bool last = in.mnemonic == ZYDIS_MNEMONIC_AESENCLAST ||
                in.mnemonic == ZYDIS_MNEMONIC_AESDECLAST ||
                in.mnemonic == ZYDIS_MNEMONIC_VAESENCLAST ||
                in.mnemonic == ZYDIS_MNEMONIC_VAESDECLAST;
            for (size_t lane = 0; lane < width; lane += 16) {
                std::memcpy(dst + lane, src1 + lane, 16);
                AesRound(dst + lane, src2 + lane, decrypt, last);
            }
        } else {
            const uint8_t immediate = static_cast<uint8_t>(ops[src2Index + 1].imm.value.u & 0xFFu);
            for (size_t lane = 0; lane < width; lane += 16) {
                const uint64_t a = 0;
                (void)a;
                const unsigned selectA = (immediate & 1u) ? 8u : 0u;
                const unsigned selectB = (immediate & 0x10u) ? 8u : 0u;
                uint64_t lo = 0, hi = 0;
                uint64_t x = 0, y = 0;
                std::memcpy(&x, src1 + lane + selectA, 8);
                std::memcpy(&y, src2 + lane + selectB, 8);
                CarrylessMul64(x, y, lo, hi);
                std::memcpy(dst + lane, &lo, 8);
                std::memcpy(dst + lane + 8, &hi, 8);
            }
        }
        return WriteVectorResult(ep->ContextRecord, ops[0], dst, width, vex, block);
    }

    if (aesImc || aesKeygen) {
        if (ops[1].type != ZYDIS_OPERAND_TYPE_REGISTER && ops[1].type != ZYDIS_OPERAND_TYPE_MEMORY)
            return false;
        if (!ReadVectorOperand(ep, ep->ContextRecord, in, ops[1], 16, src1))
            return false;
        if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION)
            return false;
        if (aesKeygen) {
            if (in.operand_count_visible < 3 || ops[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE)
                return false;
            AesKeygenAssist(dst, src1, static_cast<uint8_t>(ops[2].imm.value.u & 0xFFu));
        } else {
            std::memcpy(dst, src1, 16);
            AesMixColumns(dst, true);
        }
        return WriteVectorResult(ep->ContextRecord, ops[0], dst, 16, vex, block);
    }
    return false;
}

// Software fallback for selected VEX vector operations whose native lowering is
// unavailable on older CPUs such as AMD Phenom II. This path is deliberately
// scalar and correctness-first; it avoids executing unsupported host instructions
// and reports guest memory faults as access violations.
static bool FallbackEmulatePcmpStr(EXCEPTION_POINTERS* ep,
    const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops) noexcept {
    if (!ep || !ep->ContextRecord || !ep->ExceptionRecord || !ops ||
        in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || in.operand_count_visible < 3)
        return false;

    const bool implicit = in.mnemonic == ZYDIS_MNEMONIC_VPCMPISTRI ||
        in.mnemonic == ZYDIS_MNEMONIC_VPCMPISTRM;
    const bool maskResult = in.mnemonic == ZYDIS_MNEMONIC_VPCMPISTRM ||
        in.mnemonic == ZYDIS_MNEMONIC_VPCMPESTRM;
    const bool validMnemonic = implicit || in.mnemonic == ZYDIS_MNEMONIC_VPCMPESTRI ||
        in.mnemonic == ZYDIS_MNEMONIC_VPCMPESTRM;
    int sourceRegisterId = -1;
    bool sourceRegisterWide = false;
    if (!validMnemonic || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        !GetVectorRegisterInfo(ops[0].reg.value, sourceRegisterId, sourceRegisterWide) ||
        sourceRegisterWide || sourceRegisterId < 0 || sourceRegisterId >= 16 ||
        ops[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE)
        return false;

    CONTEXT* c = ep->ContextRecord;
    uint8_t a[32]{}, b[32]{};
    if (!ReadVectorOperand(ep, c, in, ops[0], 16, a) ||
        ep->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION ||
        !ReadVectorOperand(ep, c, in, ops[1], 16, b) ||
        ep->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION)
        return false;

    const uint8_t control = static_cast<uint8_t>(ops[2].imm.value.u);
    const unsigned elementBytes = (control & 1u) ? 2u : 1u;
    const unsigned n = 16u / elementBytes;
    const bool signedCompare = (control & 2u) != 0;
    const unsigned aggregation = (control >> 2u) & 3u;
    const unsigned polarity = (control >> 4u) & 3u;

    auto element = [&](const uint8_t* data, unsigned index) noexcept -> uint32_t {
        uint32_t value = 0;
        std::memcpy(&value, data + index * elementBytes, elementBytes);
        return value;
    };
    auto compareValue = [&](uint32_t value) noexcept -> int32_t {
        if (elementBytes == 1u)
            return signedCompare ? static_cast<int8_t>(value) : static_cast<int32_t>(value & 0xFFu);
        return signedCompare ? static_cast<int16_t>(value) : static_cast<int32_t>(value & 0xFFFFu);
    };
    auto implicitLength = [&](const uint8_t* data) noexcept -> unsigned {
        for (unsigned i = 0; i < n; ++i)
            if (element(data, i) == 0)
                return i;
        return n;
    };
    auto explicitLength = [&](uint64_t raw) noexcept -> unsigned {
        const uint32_t low = static_cast<uint32_t>(raw);
        const int32_t signedLength = static_cast<int32_t>(low);
        const uint32_t magnitude = signedLength < 0 ? (0u - low) : low;
        return magnitude > n ? n : static_cast<unsigned>(magnitude);
    };

    unsigned lengthA = n;
    unsigned lengthB = n;
    if (implicit) {
        lengthA = implicitLength(a);
        lengthB = implicitLength(b);
    } else {
        lengthA = explicitLength(c->Rax);
        lengthB = explicitLength(c->Rdx);
    }

    uint32_t result = 0;
    for (unsigned j = 0; j < n; ++j) {
        const int32_t y = compareValue(element(b, j));
        bool bit = false;
        switch (aggregation) {
        case 0: // Equal any.
            if (j < lengthB) {
                for (unsigned i = 0; i < lengthA; ++i) {
                    if (compareValue(element(a, i)) == y) {
                        bit = true;
                        break;
                    }
                }
            }
            break;
        case 1: // Ranges: complete [low, high] pairs from operand A.
            if (j < lengthB) {
                for (unsigned i = 0; i + 1u < lengthA; i += 2u) {
                    const int32_t low = compareValue(element(a, i));
                    const int32_t high = compareValue(element(a, i + 1u));
                    if (low <= y && y <= high) {
                        bit = true;
                        break;
                    }
                }
            }
            break;
        case 2: // Equal each, with invalid/invalid positions comparing equal.
            if (j < lengthA && j < lengthB)
                bit = compareValue(element(a, j)) == y;
            else
                bit = j >= lengthA && j >= lengthB;
            break;
        default: { // Equal ordered: operand A is searched within operand B.
            bit = true;
            const unsigned limit = (lengthA < (n - j)) ? lengthA : (n - j);
            for (unsigned i = 0; i < limit; ++i) {
                const unsigned u = j + i;
                if (u >= lengthB || compareValue(element(a, i)) != compareValue(element(b, u))) {
                    bit = false;
                    break;
                }
            }
            break;
        }
        }
        if (bit)
            result |= (1u << j);
    }

    const uint32_t validMask = (1u << n) - 1u;
    if (polarity == 1u)
        result ^= validMask;
    else if (polarity == 3u)
        result ^= (1u << lengthB) - 1u;
    result &= validMask;

    if (maskResult) {
        uint8_t mask[32]{};
        if (control & 0x40u) {
            for (unsigned i = 0; i < n; ++i) {
                if (result & (1u << i))
                    std::memset(mask + i * elementBytes, 0xFF, elementBytes);
            }
        } else {
            std::memcpy(mask, &result, 2u);
        }
        ZydisDecodedOperand dst = ops[0];
        dst.reg.value = ZYDIS_REGISTER_XMM0;
        if (!WriteVectorResult(c, dst, mask, 16u, true))
            return false;
    } else {
        unsigned index = n;
        if (control & 0x40u) {
            for (unsigned i = n; i-- > 0;) {
                if (result & (1u << i)) {
                    index = i;
                    break;
                }
            }
        } else {
            for (unsigned i = 0; i < n; ++i) {
                if (result & (1u << i)) {
                    index = i;
                    break;
                }
            }
        }
        c->Rcx = index; // ECX is written; the upper 32 bits are cleared in 64-bit mode.
    }

    constexpr DWORD arithmeticStatusMask = 0x000008D5u; // CF, PF, AF, ZF, SF, OF
    DWORD newFlags = 0;
    if (result != 0) newFlags |= 0x00000001u;       // CF
    if (lengthB < n) newFlags |= 0x00000040u;       // ZF: operand B is short
    if (lengthA < n) newFlags |= 0x00000080u;       // SF: operand A is short
    if (result & 1u) newFlags |= 0x00000800u;       // OF: IntRes2[0]
    c->EFlags = (c->EFlags & ~arithmeticStatusMask) | newFlags;
    return true;
}

static bool FallbackEmulateVectorOps(EXCEPTION_POINTERS* ep,
    const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops) noexcept {
    if (!ep || !ep->ContextRecord || !ep->ExceptionRecord ||
        in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || in.operand_count_visible < 2)
        return false;

    CONTEXT* c = ep->ContextRecord;
    if (in.mnemonic == ZYDIS_MNEMONIC_VPCMPISTRI ||
        in.mnemonic == ZYDIS_MNEMONIC_VPCMPISTRM ||
        in.mnemonic == ZYDIS_MNEMONIC_VPCMPESTRI ||
        in.mnemonic == ZYDIS_MNEMONIC_VPCMPESTRM)
        return FallbackEmulatePcmpStr(ep, in, ops);

    int dstId = -1;
    bool dstWide = false;
    const bool vectorDestination = ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
        GetVectorRegisterInfo(ops[0].reg.value, dstId, dstWide);
    const size_t dstWidth = vectorDestination ? (dstWide ? 32u : 16u) : 0u;
    uint8_t src1[32]{}, src2[32]{}, dst[32]{};

    auto readVector = [&](unsigned index, size_t width, uint8_t out[32]) noexcept -> bool {
        if (index >= in.operand_count_visible) return false;
        const bool ok = ReadVectorOperand(ep, c, in, ops[index], width, out);
        return ok && ep->ExceptionRecord->ExceptionCode == EXCEPTION_ILLEGAL_INSTRUCTION;
    };
    auto writeResult = [&]() noexcept -> bool {
        return vectorDestination && WriteVectorResult(c, ops[0], dst, dstWidth, true);
    };
    auto setMemoryFault = [&](bool write, uint64_t address) noexcept {
        ep->ExceptionRecord->ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        ep->ExceptionRecord->ExceptionFlags = 0;
        ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(c->Rip);
        ep->ExceptionRecord->NumberParameters = 2;
        ep->ExceptionRecord->ExceptionInformation[0] = write ? 1u : 0u;
        ep->ExceptionRecord->ExceptionInformation[1] = static_cast<ULONG_PTR>(address);
    };
    auto readScalar = [&](unsigned index, size_t bytes, uint64_t& value) noexcept -> bool {
        if (index >= in.operand_count_visible) return false;
        value = 0;
        if (ops[index].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            const int gi = ZydisToAsmJitMapper::gpArchIndex(ops[index].reg.value);
            if (gi < 0 || gi >= 16) return false;
            value = (&c->Rax)[gi];
            return true;
        }
        if (ops[index].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            uint64_t address = 0;
            if (!EffAddr(c, in, ops[index], address)) return false;
            if (SafeCopy(&value, reinterpret_cast<const void*>(address), bytes)) return true;
            setMemoryFault(false, address);
        }
        return false;
    };
    auto writeScalar = [&](unsigned index, size_t bytes, uint64_t value) noexcept -> bool {
        if (index >= in.operand_count_visible) return false;
        if (ops[index].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            const int gi = ZydisToAsmJitMapper::gpArchIndex(ops[index].reg.value);
            if (gi < 0 || gi >= 16) return false;
            if (ops[index].size == 64) (&c->Rax)[gi] = value;
            else (&c->Rax)[gi] = static_cast<uint32_t>(value);
            return true;
        }
        if (ops[index].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            uint64_t address = 0;
            if (!EffAddr(c, in, ops[index], address)) return false;
            if (SafeCopy(reinterpret_cast<void*>(address), &value, bytes)) return true;
            setMemoryFault(true, address);
        }
        return false;
    };
    auto roundIeeeToIntegral = [](uint64_t bits, bool isDouble, unsigned mode,
        bool& inexact) noexcept -> uint64_t {
        const unsigned fractionBits = isDouble ? 52u : 23u;
        const unsigned exponentBits = isDouble ? 11u : 8u;
        const int bias = isDouble ? 1023 : 127;
        const uint64_t signMask = uint64_t(1) << (fractionBits + exponentBits);
        const uint64_t fractionMask = (uint64_t(1) << fractionBits) - 1u;
        const uint64_t exponentMask = ((uint64_t(1) << exponentBits) - 1u) << fractionBits;
        const uint64_t sign = bits & signMask;
        const uint64_t magnitude = bits & ~signMask;
        const uint64_t exponent = (magnitude & exponentMask) >> fractionBits;
        const uint64_t maxExponent = (uint64_t(1) << exponentBits) - 1u;
        if (exponent == maxExponent || magnitude == 0) return bits;
        const int unbiased = exponent ? static_cast<int>(exponent) - bias : 1 - bias;
        if (unbiased >= static_cast<int>(fractionBits)) return bits;
        if (unbiased < 0) {
            inexact = true;
            bool roundAway = false;
            switch (mode & 3u) {
            case 0: roundAway = unbiased == -1 && (magnitude & fractionMask) != 0; break;
            case 1: roundAway = sign != 0; break;
            case 2: roundAway = sign == 0; break;
            default: break;
            }
            return sign | (roundAway ? (uint64_t(bias) << fractionBits) : 0u);
        }
        const unsigned shift = fractionBits - static_cast<unsigned>(unbiased);
        const uint64_t discardedMask = (uint64_t(1) << shift) - 1u;
        const uint64_t discarded = magnitude & discardedMask;
        if (!discarded) return bits;
        inexact = true;
        bool increment = false;
        switch (mode & 3u) {
        case 0: {
            const uint64_t halfway = uint64_t(1) << (shift - 1u);
            increment = discarded > halfway ||
                (discarded == halfway && ((magnitude >> shift) & 1u) != 0);
            break;
        }
        case 1: increment = sign != 0; break;
        case 2: increment = sign == 0; break;
        default: break;
        }
        uint64_t rounded = magnitude & ~discardedMask;
        if (increment) rounded += uint64_t(1) << shift;
        return sign | rounded;
    };
    auto commitPrecisionFlag = [&](bool inexact, bool suppress) noexcept -> bool {
        if (!inexact || suppress) return true;
        constexpr DWORD precisionFlag = 1u << 5;
        constexpr DWORD precisionMask = 1u << 12;
        if ((c->MxCsr & precisionMask) == 0) {
            ep->ExceptionRecord->ExceptionCode = EXCEPTION_FLT_INEXACT_RESULT;
            ep->ExceptionRecord->ExceptionFlags = 0;
            ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(c->Rip);
            ep->ExceptionRecord->NumberParameters = 0;
            return false;
        }
        c->MxCsr |= precisionFlag;
        c->FltSave.MxCsr = c->MxCsr;
        return true;
    };
    auto binary32 = [](const uint8_t* lhs, const uint8_t* rhs,
        uint8_t* result, bool subtract) noexcept {
        float a = 0.0f, b = 0.0f;
        std::memcpy(&a, lhs, sizeof(a));
        std::memcpy(&b, rhs, sizeof(b));
        volatile float va = a;
        volatile float vb = b;
        volatile float vr = subtract ? (va - vb) : (va + vb);
        const float value = vr;
        std::memcpy(result, &value, sizeof(value));
    };
    auto binary64 = [](const uint8_t* lhs, const uint8_t* rhs,
        uint8_t* result, bool subtract) noexcept {
        double a = 0.0, b = 0.0;
        std::memcpy(&a, lhs, sizeof(a));
        std::memcpy(&b, rhs, sizeof(b));
        volatile double va = a;
        volatile double vb = b;
        volatile double vr = subtract ? (va - vb) : (va + vb);
        const double value = vr;
        std::memcpy(result, &value, sizeof(value));
    };
    auto beginGuestFp = [&]() noexcept -> uint32_t {
        const uint32_t hostCsr = _mm_getcsr();
        const uint32_t guestCsr = c->MxCsr;
        // Clear only the six sticky status flags and mask exceptions while the
        // SSE2 scalar operations execute. Keep guest RC, DAZ and FTZ controls.
        _mm_setcsr((guestCsr | 0x1F80u) & ~0x3Fu);
        return hostCsr;
    };
    auto finishGuestFp = [&](uint32_t hostCsr) noexcept -> bool {
        const uint32_t operationFlags = _mm_getcsr() & 0x3Fu;
        _mm_setcsr(hostCsr);
        c->MxCsr |= operationFlags;
        c->FltSave.MxCsr = c->MxCsr;
        const uint32_t guestMasks = (c->MxCsr >> 7) & 0x3Fu;
        const uint32_t unmasked = operationFlags & ~guestMasks;
        if (!unmasked) return true;
        DWORD exceptionCode = EXCEPTION_FLT_INEXACT_RESULT;
        if (unmasked & 0x01u) exceptionCode = EXCEPTION_FLT_INVALID_OPERATION;
        else if (unmasked & 0x02u) exceptionCode = EXCEPTION_FLT_DENORMAL_OPERAND;
        else if (unmasked & 0x04u) exceptionCode = EXCEPTION_FLT_DIVIDE_BY_ZERO;
        else if (unmasked & 0x08u) exceptionCode = EXCEPTION_FLT_OVERFLOW;
        else if (unmasked & 0x10u) exceptionCode = EXCEPTION_FLT_UNDERFLOW;
        ep->ExceptionRecord->ExceptionCode = exceptionCode;
        ep->ExceptionRecord->ExceptionFlags = 0;
        ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(c->Rip);
        ep->ExceptionRecord->NumberParameters = 0;
        return false;
    };

    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_VPMINSD:
    case ZYDIS_MNEMONIC_VPMAXSD: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 3 || !readVector(1, dstWidth, src1) ||
            !readVector(2, dstWidth, src2))
            return false;
        const bool isMin = in.mnemonic == ZYDIS_MNEMONIC_VPMINSD;
        for (size_t offset = 0; offset < dstWidth; offset += sizeof(int32_t)) {
            int32_t lhs = 0, rhs = 0;
            std::memcpy(&lhs, src1 + offset, sizeof(lhs));
            std::memcpy(&rhs, src2 + offset, sizeof(rhs));
            const int32_t value = isMin ? ((lhs < rhs) ? lhs : rhs) :
                ((lhs > rhs) ? lhs : rhs);
            std::memcpy(dst + offset, &value, sizeof(value));
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPABSB:
    case ZYDIS_MNEMONIC_VPABSW:
    case ZYDIS_MNEMONIC_VPABSD: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 2 || !readVector(1, dstWidth, src1))
            return false;
        const size_t elementBytes = in.mnemonic == ZYDIS_MNEMONIC_VPABSB ? 1u :
            (in.mnemonic == ZYDIS_MNEMONIC_VPABSW ? 2u : 4u);
        const unsigned bits = static_cast<unsigned>(elementBytes * 8u);
        const uint64_t mask = (uint64_t(1) << bits) - 1u;
        const uint64_t signBit = uint64_t(1) << (bits - 1u);
        for (size_t offset = 0; offset < dstWidth; offset += elementBytes) {
            uint64_t value = 0;
            std::memcpy(&value, src1 + offset, elementBytes);
            value &= mask;
            if (value & signBit) value = (uint64_t(0) - value) & mask;
            std::memcpy(dst + offset, &value, elementBytes);
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPSIGNB:
    case ZYDIS_MNEMONIC_VPSIGNW:
    case ZYDIS_MNEMONIC_VPSIGND: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 3 || !readVector(1, dstWidth, src1) ||
            !readVector(2, dstWidth, src2))
            return false;
        const size_t elementBytes = in.mnemonic == ZYDIS_MNEMONIC_VPSIGNB ? 1u :
            (in.mnemonic == ZYDIS_MNEMONIC_VPSIGNW ? 2u : 4u);
        const unsigned bits = static_cast<unsigned>(elementBytes * 8u);
        const uint64_t mask = (uint64_t(1) << bits) - 1u;
        const uint64_t signBit = uint64_t(1) << (bits - 1u);
        for (size_t offset = 0; offset < dstWidth; offset += elementBytes) {
            uint64_t value = 0, control = 0;
            std::memcpy(&value, src1 + offset, elementBytes);
            std::memcpy(&control, src2 + offset, elementBytes);
            value &= mask;
            control &= mask;
            if (control == 0) value = 0;
            else if (control & signBit) value = (uint64_t(0) - value) & mask;
            std::memcpy(dst + offset, &value, elementBytes);
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPSHUFB: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 3 || !readVector(1, dstWidth, src1) ||
            !readVector(2, dstWidth, src2))
            return false;
        for (size_t lane = 0; lane < dstWidth; lane += 16u) {
            for (size_t i = 0; i < 16u; ++i) {
                const uint8_t control = src2[lane + i];
                dst[lane + i] = (control & 0x80u) ? 0u : src1[lane + (control & 0x0Fu)];
            }
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPALIGNR: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 4 || ops[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2))
            return false;
        const size_t shift = static_cast<size_t>(ops[3].imm.value.u & 0xFFu);
        for (size_t lane = 0; lane < dstWidth; lane += 16u) {
            for (size_t i = 0; i < 16u; ++i) {
                const size_t sourceOffset = shift + i;
                uint8_t value = 0;
                if (sourceOffset < 16u) value = src2[lane + sourceOffset];
                else if (sourceOffset < 32u) value = src1[lane + sourceOffset - 16u];
                dst[lane + i] = value;
            }
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPHADDW:
    case ZYDIS_MNEMONIC_VPHADDD:
    case ZYDIS_MNEMONIC_VPHADDSW:
    case ZYDIS_MNEMONIC_VPHSUBW:
    case ZYDIS_MNEMONIC_VPHSUBD:
    case ZYDIS_MNEMONIC_VPHSUBSW: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 3 || !readVector(1, dstWidth, src1) ||
            !readVector(2, dstWidth, src2))
            return false;
        const bool isDword = in.mnemonic == ZYDIS_MNEMONIC_VPHADDD ||
            in.mnemonic == ZYDIS_MNEMONIC_VPHSUBD;
        const bool subtract = in.mnemonic == ZYDIS_MNEMONIC_VPHSUBW ||
            in.mnemonic == ZYDIS_MNEMONIC_VPHSUBD ||
            in.mnemonic == ZYDIS_MNEMONIC_VPHSUBSW;
        const bool saturate = in.mnemonic == ZYDIS_MNEMONIC_VPHADDSW ||
            in.mnemonic == ZYDIS_MNEMONIC_VPHSUBSW;
        const size_t elementBytes = isDword ? 4u : 2u;
        const size_t elementsPerLane = 16u / elementBytes;
        const size_t pairsPerSource = elementsPerLane / 2u;
        for (size_t lane = 0; lane < dstWidth; lane += 16u) {
            for (size_t source = 0; source < 2u; ++source) {
                const uint8_t* input = source ? src2 : src1;
                for (size_t pair = 0; pair < pairsPerSource; ++pair) {
                    const size_t inputOffset = lane + pair * 2u * elementBytes;
                    const size_t outputOffset = lane +
                        (source * pairsPerSource + pair) * elementBytes;
                    if (saturate) {
                        int16_t a = 0, b = 0;
                        std::memcpy(&a, input + inputOffset, 2);
                        std::memcpy(&b, input + inputOffset + 2u, 2);
                        int32_t result = subtract ? static_cast<int32_t>(a) - b :
                            static_cast<int32_t>(a) + b;
                        result = (std::max)(-32768, (std::min)(32767, result));
                        const int16_t packed = static_cast<int16_t>(result);
                        std::memcpy(dst + outputOffset, &packed, 2);
                    } else {
                        uint64_t a = 0, b = 0;
                        std::memcpy(&a, input + inputOffset, elementBytes);
                        std::memcpy(&b, input + inputOffset + elementBytes, elementBytes);
                        const unsigned bits = static_cast<unsigned>(elementBytes * 8u);
                        const uint64_t mask = (uint64_t(1) << bits) - 1u;
                        const uint64_t result = subtract ? (a - b) & mask : (a + b) & mask;
                        std::memcpy(dst + outputOffset, &result, elementBytes);
                    }
                }
            }
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPMADDUBSW: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 3 || !readVector(1, dstWidth, src1) ||
            !readVector(2, dstWidth, src2))
            return false;
        for (size_t lane = 0; lane < dstWidth; lane += 16u) {
            for (size_t pair = 0; pair < 8u; ++pair) {
                const size_t offset = lane + pair * 2u;
                const int32_t a0 = src1[offset];
                const int32_t a1 = src1[offset + 1u];
                const int32_t b0 = static_cast<int8_t>(src2[offset]);
                const int32_t b1 = static_cast<int8_t>(src2[offset + 1u]);
                int32_t result = a0 * b0 + a1 * b1;
                result = (std::max)(-32768, (std::min)(32767, result));
                const int16_t packed = static_cast<int16_t>(result);
                std::memcpy(dst + offset, &packed, 2);
            }
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPMULHRSW: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 3 || !readVector(1, dstWidth, src1) ||
            !readVector(2, dstWidth, src2))
            return false;
        for (size_t offset = 0; offset < dstWidth; offset += 2u) {
            int16_t a = 0, b = 0;
            std::memcpy(&a, src1 + offset, 2);
            std::memcpy(&b, src2 + offset, 2);
            const int32_t product = static_cast<int32_t>(a) * static_cast<int32_t>(b);
            const int32_t rounded = (product + 0x4000) >> 15;
            const int16_t result = static_cast<int16_t>(rounded);
            std::memcpy(dst + offset, &result, 2);
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VADDSUBPS:
    case ZYDIS_MNEMONIC_VADDSUBPD:
    case ZYDIS_MNEMONIC_VHADDPS:
    case ZYDIS_MNEMONIC_VHADDPD:
    case ZYDIS_MNEMONIC_VHSUBPS:
    case ZYDIS_MNEMONIC_VHSUBPD: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 3 ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2))
            return false;

        const bool isDouble = in.mnemonic == ZYDIS_MNEMONIC_VADDSUBPD ||
            in.mnemonic == ZYDIS_MNEMONIC_VHADDPD ||
            in.mnemonic == ZYDIS_MNEMONIC_VHSUBPD;
        const size_t elementBytes = isDouble ? 8u : 4u;
        const size_t elementsPer128 = 16u / elementBytes;
        const size_t lanes128 = dstWidth / 16u;
        const uint32_t hostCsr = beginGuestFp();

        if (in.mnemonic == ZYDIS_MNEMONIC_VADDSUBPS ||
            in.mnemonic == ZYDIS_MNEMONIC_VADDSUBPD) {
            for (size_t lane = 0; lane < lanes128; ++lane) {
                const size_t laneBase = lane * 16u;
                for (size_t element = 0; element < elementsPer128; ++element) {
                    const size_t offset = laneBase + element * elementBytes;
                    const bool subtract = (element & 1u) == 0;
                    if (isDouble)
                        binary64(src1 + offset, src2 + offset, dst + offset, subtract);
                    else
                        binary32(src1 + offset, src2 + offset, dst + offset, subtract);
                }
            }
        } else if (in.mnemonic == ZYDIS_MNEMONIC_VHADDPS ||
                   in.mnemonic == ZYDIS_MNEMONIC_VHSUBPS) {
            const bool subtract = in.mnemonic == ZYDIS_MNEMONIC_VHSUBPS;
            for (size_t lane = 0; lane < lanes128; ++lane) {
                const size_t base = lane * 16u;
                binary32(src1 + base + 0u, src1 + base + 4u, dst + base + 0u, subtract);
                binary32(src1 + base + 8u, src1 + base + 12u, dst + base + 4u, subtract);
                binary32(src2 + base + 0u, src2 + base + 4u, dst + base + 8u, subtract);
                binary32(src2 + base + 8u, src2 + base + 12u, dst + base + 12u, subtract);
            }
        } else {
            const bool subtract = in.mnemonic == ZYDIS_MNEMONIC_VHSUBPD;
            for (size_t lane = 0; lane < lanes128; ++lane) {
                const size_t base = lane * 16u;
                binary64(src1 + base + 0u, src1 + base + 8u, dst + base + 0u, subtract);
                binary64(src2 + base + 0u, src2 + base + 8u, dst + base + 8u, subtract);
            }
        }

        if (!finishGuestFp(hostCsr)) return false;
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VMOVDDUP:
    case ZYDIS_MNEMONIC_VMOVSHDUP:
    case ZYDIS_MNEMONIC_VMOVSLDUP: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 2) return false;
        size_t sourceWidth = dstWidth;
        if (ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            const size_t operandWidth = static_cast<size_t>(ops[1].size / 8u);
            if (operandWidth == 4u || operandWidth == 8u ||
                operandWidth == 16u || operandWidth == 32u)
                sourceWidth = std::min(dstWidth, operandWidth);
        }
        if (!readVector(1, sourceWidth, src1)) return false;
        const size_t lanes128 = dstWidth / 16u;
        for (size_t lane = 0; lane < lanes128; ++lane) {
            const size_t base = lane * 16u;
            if (in.mnemonic == ZYDIS_MNEMONIC_VMOVDDUP) {
                uint64_t value = 0;
                std::memcpy(&value, src1 + base, sizeof(value));
                std::memcpy(dst + base + 0u, &value, sizeof(value));
                std::memcpy(dst + base + 8u, &value, sizeof(value));
            } else {
                for (size_t pair = 0; pair < 2; ++pair) {
                    const size_t sourceOffset = base + (pair * 2u +
                        (in.mnemonic == ZYDIS_MNEMONIC_VMOVSHDUP ? 1u : 0u)) * 4u;
                    uint32_t value = 0;
                    std::memcpy(&value, src1 + sourceOffset, sizeof(value));
                    std::memcpy(dst + base + pair * 8u + 0u, &value, sizeof(value));
                    std::memcpy(dst + base + pair * 8u + 4u, &value, sizeof(value));
                }
            }
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VROUNDPS:
    case ZYDIS_MNEMONIC_VROUNDPD: {
        if (!vectorDestination || in.operand_count_visible < 3 ||
            ops[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            !readVector(1, dstWidth, src1)) return false;
        const bool isDouble = in.mnemonic == ZYDIS_MNEMONIC_VROUNDPD;
        const size_t elementBytes = isDouble ? 8u : 4u;
        const size_t lanes = dstWidth / elementBytes;
        const uint8_t immediate = static_cast<uint8_t>(ops[2].imm.value.u & 0xFFu);
        const unsigned mode = (immediate & 4u) ? ((c->MxCsr >> 13) & 3u) : (immediate & 3u);
        bool inexact = false;
        for (size_t i = 0; i < lanes; ++i) {
            uint64_t raw = 0;
            std::memcpy(&raw, src1 + i * elementBytes, elementBytes);
            const uint64_t rounded = roundIeeeToIntegral(raw, isDouble, mode, inexact);
            std::memcpy(dst + i * elementBytes, &rounded, elementBytes);
        }
        if (!commitPrecisionFlag(inexact, (immediate & 8u) != 0)) return false;
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VROUNDSS:
    case ZYDIS_MNEMONIC_VROUNDSD: {
        if (!vectorDestination || dstWidth != 16 || in.operand_count_visible < 4 ||
            ops[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            !readVector(1, 16, src1)) return false;
        const bool isDouble = in.mnemonic == ZYDIS_MNEMONIC_VROUNDSD;
        const size_t elementBytes = isDouble ? 8u : 4u;
        if (!readVector(2, elementBytes, src2)) return false;
        std::memcpy(dst, src1, 16);
        uint64_t raw = 0;
        std::memcpy(&raw, src2, elementBytes);
        const uint8_t immediate = static_cast<uint8_t>(ops[3].imm.value.u & 0xFFu);
        const unsigned mode = (immediate & 4u) ? ((c->MxCsr >> 13) & 3u) : (immediate & 3u);
        bool inexact = false;
        const uint64_t rounded = roundIeeeToIntegral(raw, isDouble, mode, inexact);
        std::memcpy(dst, &rounded, elementBytes);
        if (!commitPrecisionFlag(inexact, (immediate & 8u) != 0)) return false;
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPTEST:
    case ZYDIS_MNEMONIC_VTESTPS:
    case ZYDIS_MNEMONIC_VTESTPD: {
        if (!vectorDestination || !readVector(0, dstWidth, src1) ||
            !readVector(1, dstWidth, src2)) return false;
        bool carryZero = true;
        bool andZero = true;
        if (in.mnemonic == ZYDIS_MNEMONIC_VPTEST) {
            for (size_t i = 0; i < dstWidth; ++i) {
                carryZero = carryZero && ((static_cast<uint8_t>(~src1[i]) & src2[i]) == 0);
                andZero = andZero && ((src1[i] & src2[i]) == 0);
            }
        } else {
            const size_t elementBytes = in.mnemonic == ZYDIS_MNEMONIC_VTESTPS ? 4u : 8u;
            const size_t lanes = dstWidth / elementBytes;
            for (size_t i = 0; i < lanes; ++i) {
                const size_t signByte = i * elementBytes + elementBytes - 1;
                const uint8_t aSign = src1[signByte] & 0x80u;
                const uint8_t bSign = src2[signByte] & 0x80u;
                carryZero = carryZero && ((static_cast<uint8_t>(~aSign) & bSign) == 0);
                andZero = andZero && ((aSign & bSign) == 0);
            }
        }
        constexpr DWORD arithmeticStatusMask = 0x000008D5u;
        c->EFlags &= ~arithmeticStatusMask;
        if (carryZero) c->EFlags |= 0x00000001u;
        if (andZero) c->EFlags |= 0x00000040u;
        return true;
    }
    case ZYDIS_MNEMONIC_VPMULLD: {
        if (!vectorDestination || !in.operand_count_visible || in.operand_count_visible < 3 ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2)) return false;
        const size_t lanes = dstWidth / sizeof(uint32_t);
        for (size_t i = 0; i < lanes; ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, src1 + i * 4, 4);
            std::memcpy(&b, src2 + i * 4, 4);
            const uint32_t value = static_cast<uint32_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
            std::memcpy(dst + i * 4, &value, 4);
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VMPSADBW: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 4 || ops[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2)) return false;
        const uint8_t immediate = static_cast<uint8_t>(ops[3].imm.value.u & 0xFFu);
        const size_t lanes128 = dstWidth / 16u;
        for (size_t lane = 0; lane < lanes128; ++lane) {
            const size_t base = lane * 16u;
            const size_t offsetA = lane == 0
                ? static_cast<size_t>((immediate >> 2) & 1u) * 4u
                : static_cast<size_t>((immediate >> 5) & 1u) * 4u;
            const size_t offsetB = lane == 0
                ? static_cast<size_t>(immediate & 3u) * 4u
                : static_cast<size_t>((immediate >> 3) & 3u) * 4u;
            for (size_t result = 0; result < 8; ++result) {
                unsigned sum = 0;
                for (size_t j = 0; j < 4; ++j) {
                    const int a = src1[base + offsetA + result + j];
                    const int b = src2[base + offsetB + j];
                    sum += static_cast<unsigned>(a > b ? a - b : b - a);
                }
                const uint16_t value = static_cast<uint16_t>(sum);
                std::memcpy(dst + base + result * 2u, &value, sizeof(value));
            }
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VDPPS:
    case ZYDIS_MNEMONIC_VDPPD: {
        if (!vectorDestination || (dstWidth != 16 && dstWidth != 32) ||
            in.operand_count_visible < 4 || ops[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2)) return false;

        // Run with all host FP exceptions masked, collect the guest status flags,
        // then synthesize an unmasked guest exception from the saved MXCSR.
        const uint32_t guestCsr = c->MxCsr;
        const uint32_t savedHostCsr = _mm_getcsr();
        _mm_setcsr(guestCsr | 0x1F80u);
        const uint8_t immediate = static_cast<uint8_t>(ops[3].imm.value.u & 0xFFu);
        const bool isDouble = in.mnemonic == ZYDIS_MNEMONIC_VDPPD;
        const size_t elementBytes = isDouble ? 8u : 4u;
        const size_t elementsPer128 = 16u / elementBytes;
        const size_t lanes128 = dstWidth / 16u;
        for (size_t lane = 0; lane < lanes128; ++lane) {
            const size_t base = lane * 16u;
            if (isDouble) {
                volatile double p0 = 0.0, p1 = 0.0;
                if (immediate & 0x10u) {
                    double a = 0.0, b = 0.0;
                    std::memcpy(&a, src1 + base, 8); std::memcpy(&b, src2 + base, 8);
                    p0 = a * b;
                }
                if (immediate & 0x20u) {
                    double a = 0.0, b = 0.0;
                    std::memcpy(&a, src1 + base + 8u, 8); std::memcpy(&b, src2 + base + 8u, 8);
                    p1 = a * b;
                }
                volatile double sum = p0 + p1;
                const double result = sum;
                for (size_t i = 0; i < elementsPer128; ++i) {
                    const double outValue = (immediate & (1u << i)) ? result : 0.0;
                    std::memcpy(dst + base + i * 8u, &outValue, 8);
                }
            } else {
                volatile float products[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (size_t i = 0; i < 4; ++i) {
                    if (immediate & (1u << (i + 4u))) {
                        float a = 0.0f, b = 0.0f;
                        std::memcpy(&a, src1 + base + i * 4u, 4);
                        std::memcpy(&b, src2 + base + i * 4u, 4);
                        products[i] = a * b;
                    }
                }
                volatile float sum = products[0] + products[1];
                sum = sum + products[2];
                sum = sum + products[3];
                const float result = sum;
                for (size_t i = 0; i < 4; ++i) {
                    const float outValue = (immediate & (1u << i)) ? result : 0.0f;
                    std::memcpy(dst + base + i * 4u, &outValue, 4);
                }
            }
        }
        const uint32_t fpFlags = _mm_getcsr() & 0x3Fu;
        _mm_setcsr(savedHostCsr);
        const uint32_t finalCsr = guestCsr | fpFlags;
        const uint32_t guestMasks = (guestCsr >> 7) & 0x3Fu;
        const uint32_t newlyRaisedFlags = fpFlags & ~(guestCsr & 0x3Fu);
        const uint32_t unmaskedFlags = newlyRaisedFlags & ~guestMasks;
        if (unmaskedFlags) {
            c->MxCsr = finalCsr;
            c->FltSave.MxCsr = finalCsr;
            DWORD exceptionCode = EXCEPTION_FLT_INEXACT_RESULT;
            if (unmaskedFlags & 0x01u) exceptionCode = EXCEPTION_FLT_INVALID_OPERATION;
            else if (unmaskedFlags & 0x02u) exceptionCode = EXCEPTION_FLT_DENORMAL_OPERAND;
            else if (unmaskedFlags & 0x04u) exceptionCode = EXCEPTION_FLT_DIVIDE_BY_ZERO;
            else if (unmaskedFlags & 0x08u) exceptionCode = EXCEPTION_FLT_OVERFLOW;
            else if (unmaskedFlags & 0x10u) exceptionCode = EXCEPTION_FLT_UNDERFLOW;
            ep->ExceptionRecord->ExceptionCode = exceptionCode;
            ep->ExceptionRecord->ExceptionFlags = 0;
            ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(c->Rip);
            ep->ExceptionRecord->NumberParameters = 0;
            return false;
        }
        if (!writeResult()) return false;
        c->MxCsr = finalCsr;
        c->FltSave.MxCsr = finalCsr;
        return true;
    }
    case ZYDIS_MNEMONIC_VPBLENDD:
    case ZYDIS_MNEMONIC_VPBLENDW:
    case ZYDIS_MNEMONIC_VBLENDPS:
    case ZYDIS_MNEMONIC_VBLENDPD: {
        if (!vectorDestination || in.operand_count_visible < 4 ||
            ops[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2)) return false;
        const uint8_t mask = static_cast<uint8_t>(ops[3].imm.value.u & 0xFFu);
        size_t elementBytes = 4;
        if (in.mnemonic == ZYDIS_MNEMONIC_VPBLENDW) elementBytes = 2;
        else if (in.mnemonic == ZYDIS_MNEMONIC_VBLENDPD) elementBytes = 8;
        const size_t lanes = dstWidth / elementBytes;
        for (size_t i = 0; i < lanes; ++i) {
            // VPBLENDW repeats its imm8 selection mask in each 128-bit lane.
            const unsigned maskBit = in.mnemonic == ZYDIS_MNEMONIC_VPBLENDW
                ? static_cast<unsigned>(i & 7u) : static_cast<unsigned>(i);
            const uint8_t* source = (mask & (1u << maskBit)) ? src2 : src1;
            std::memcpy(dst + i * elementBytes, source + i * elementBytes, elementBytes);
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VBLENDVPS:
    case ZYDIS_MNEMONIC_VBLENDVPD:
    case ZYDIS_MNEMONIC_VPBLENDVB: {
        if (!vectorDestination || in.operand_count_visible < 4 ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2) ||
            !readVector(3, dstWidth, dst)) return false;
        uint8_t maskBytes[32]{};
        std::memcpy(maskBytes, dst, dstWidth);
        const size_t elementBytes = in.mnemonic == ZYDIS_MNEMONIC_VBLENDVPS ? 4u :
            (in.mnemonic == ZYDIS_MNEMONIC_VBLENDVPD ? 8u : 1u);
        const size_t lanes = dstWidth / elementBytes;
        for (size_t i = 0; i < lanes; ++i) {
            const bool selectSrc2 = (maskBytes[i * elementBytes + elementBytes - 1] & 0x80u) != 0;
            const uint8_t* source = selectSrc2 ? src2 : src1;
            std::memcpy(dst + i * elementBytes, source + i * elementBytes, elementBytes);
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPBROADCASTB:
    case ZYDIS_MNEMONIC_VPBROADCASTW:
    case ZYDIS_MNEMONIC_VPBROADCASTD:
    case ZYDIS_MNEMONIC_VPBROADCASTQ:
    case ZYDIS_MNEMONIC_VBROADCASTSS:
    case ZYDIS_MNEMONIC_VBROADCASTSD:
    case ZYDIS_MNEMONIC_VBROADCASTF128:
    case ZYDIS_MNEMONIC_VBROADCASTI128: {
        if (!vectorDestination || in.operand_count_visible < 2) return false;
        size_t elementBytes = 0;
        switch (in.mnemonic) {
        case ZYDIS_MNEMONIC_VPBROADCASTB: elementBytes = 1; break;
        case ZYDIS_MNEMONIC_VPBROADCASTW: elementBytes = 2; break;
        case ZYDIS_MNEMONIC_VPBROADCASTD: case ZYDIS_MNEMONIC_VBROADCASTSS: elementBytes = 4; break;
        case ZYDIS_MNEMONIC_VPBROADCASTQ: case ZYDIS_MNEMONIC_VBROADCASTSD: elementBytes = 8; break;
        default: elementBytes = 16; break;
        }
        if (elementBytes == 16 && dstWidth != 32) return false;
        if (!readVector(1, elementBytes, src1)) return false;
        for (size_t offset = 0; offset < dstWidth; offset += elementBytes)
            std::memcpy(dst + offset, src1, elementBytes);
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPMOVZXBW: case ZYDIS_MNEMONIC_VPMOVSXBW:
    case ZYDIS_MNEMONIC_VPMOVZXBD: case ZYDIS_MNEMONIC_VPMOVSXBD:
    case ZYDIS_MNEMONIC_VPMOVZXBQ: case ZYDIS_MNEMONIC_VPMOVSXBQ:
    case ZYDIS_MNEMONIC_VPMOVZXWD: case ZYDIS_MNEMONIC_VPMOVSXWD:
    case ZYDIS_MNEMONIC_VPMOVZXWQ: case ZYDIS_MNEMONIC_VPMOVSXWQ:
    case ZYDIS_MNEMONIC_VPMOVZXDQ: case ZYDIS_MNEMONIC_VPMOVSXDQ: {
        if (!vectorDestination) return false;
        size_t srcElementBytes = 0, dstElementBytes = 0;
        switch (in.mnemonic) {
        case ZYDIS_MNEMONIC_VPMOVZXBW: case ZYDIS_MNEMONIC_VPMOVSXBW:
            srcElementBytes = 1; dstElementBytes = 2; break;
        case ZYDIS_MNEMONIC_VPMOVZXBD: case ZYDIS_MNEMONIC_VPMOVSXBD:
            srcElementBytes = 1; dstElementBytes = 4; break;
        case ZYDIS_MNEMONIC_VPMOVZXBQ: case ZYDIS_MNEMONIC_VPMOVSXBQ:
            srcElementBytes = 1; dstElementBytes = 8; break;
        case ZYDIS_MNEMONIC_VPMOVZXWD: case ZYDIS_MNEMONIC_VPMOVSXWD:
            srcElementBytes = 2; dstElementBytes = 4; break;
        case ZYDIS_MNEMONIC_VPMOVZXWQ: case ZYDIS_MNEMONIC_VPMOVSXWQ:
            srcElementBytes = 2; dstElementBytes = 8; break;
        case ZYDIS_MNEMONIC_VPMOVZXDQ: case ZYDIS_MNEMONIC_VPMOVSXDQ:
            srcElementBytes = 4; dstElementBytes = 8; break;
        default: return false;
        }
        const bool signExtend = in.mnemonic == ZYDIS_MNEMONIC_VPMOVSXBW ||
            in.mnemonic == ZYDIS_MNEMONIC_VPMOVSXBD ||
            in.mnemonic == ZYDIS_MNEMONIC_VPMOVSXBQ ||
            in.mnemonic == ZYDIS_MNEMONIC_VPMOVSXWD ||
            in.mnemonic == ZYDIS_MNEMONIC_VPMOVSXWQ ||
            in.mnemonic == ZYDIS_MNEMONIC_VPMOVSXDQ;
        const size_t lanes = dstWidth / dstElementBytes;
        const size_t srcWidth = lanes * srcElementBytes;
        if (srcWidth > sizeof(src1) || !readVector(1, srcWidth, src1)) return false;
        for (size_t i = 0; i < lanes; ++i) {
            uint64_t raw = 0, value = 0;
            std::memcpy(&raw, src1 + i * srcElementBytes, srcElementBytes);
            value = raw;
            if (signExtend) {
                if (srcElementBytes == 1) { int8_t v = 0; std::memcpy(&v, &raw, 1); value = static_cast<uint64_t>(static_cast<int64_t>(v)); }
                else if (srcElementBytes == 2) { int16_t v = 0; std::memcpy(&v, &raw, 2); value = static_cast<uint64_t>(static_cast<int64_t>(v)); }
                else { int32_t v = 0; std::memcpy(&v, &raw, 4); value = static_cast<uint64_t>(static_cast<int64_t>(v)); }
            }
            std::memcpy(dst + i * dstElementBytes, &value, dstElementBytes);
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPACKUSDW: {
        if (!vectorDestination || in.operand_count_visible < 3 ||
            !readVector(1, dstWidth, src1) || !readVector(2, dstWidth, src2)) return false;
        const size_t lanes128 = dstWidth / 16u;
        for (size_t lane = 0; lane < lanes128; ++lane) {
            for (size_t i = 0; i < 4; ++i) {
                int32_t a = 0, b = 0;
                uint16_t packedA = 0, packedB = 0;
                const size_t inputOffset = lane * 16u + i * 4u;
                const size_t outputOffset = lane * 16u + i * 2u;
                std::memcpy(&a, src1 + inputOffset, 4);
                std::memcpy(&b, src2 + inputOffset, 4);
                packedA = static_cast<uint16_t>(a < 0 ? 0 : (a > 65535 ? 65535 : a));
                packedB = static_cast<uint16_t>(b < 0 ? 0 : (b > 65535 ? 65535 : b));
                std::memcpy(dst + outputOffset, &packedA, 2);
                std::memcpy(dst + outputOffset + 8u, &packedB, 2);
            }
        }
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPHMINPOSUW: {
        if (!vectorDestination || dstWidth != 16 || !readVector(1, 16, src1)) return false;
        uint16_t minimum = 0xFFFFu;
        uint16_t minimumIndex = 0;
        for (uint16_t i = 0; i < 8; ++i) {
            uint16_t value = 0;
            std::memcpy(&value, src1 + i * 2u, 2);
            if (value < minimum) { minimum = value; minimumIndex = i; }
        }
        std::memset(dst, 0, 16);
        const uint32_t result = static_cast<uint32_t>(minimum) |
            (static_cast<uint32_t>(minimumIndex) << 16);
        std::memcpy(dst, &result, sizeof(result));
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VPEXTRB:
    case ZYDIS_MNEMONIC_VPEXTRD:
    case ZYDIS_MNEMONIC_VPEXTRQ:
    case ZYDIS_MNEMONIC_VEXTRACTPS: {
        if (in.operand_count_visible < 3 || ops[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            ops[1].type != ZYDIS_OPERAND_TYPE_REGISTER ||
            !readVector(1, 16, src1)) return false;
        const size_t elementBytes = in.mnemonic == ZYDIS_MNEMONIC_VPEXTRB ? 1u :
            (in.mnemonic == ZYDIS_MNEMONIC_VPEXTRQ ? 8u : 4u);
        const size_t lane = static_cast<size_t>(ops[2].imm.value.u & 0xFFu) & (16u / elementBytes - 1u);
        uint64_t value = 0;
        std::memcpy(&value, src1 + lane * elementBytes, elementBytes);
        return writeScalar(0, elementBytes, value);
    }
    case ZYDIS_MNEMONIC_VPINSRB:
    case ZYDIS_MNEMONIC_VPINSRD:
    case ZYDIS_MNEMONIC_VPINSRQ: {
        if (!vectorDestination || dstWidth != 16 || in.operand_count_visible < 4 ||
            ops[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE || !readVector(1, 16, src1)) return false;
        const size_t elementBytes = in.mnemonic == ZYDIS_MNEMONIC_VPINSRB ? 1u :
            (in.mnemonic == ZYDIS_MNEMONIC_VPINSRQ ? 8u : 4u);
        uint64_t value = 0;
        if (!readScalar(2, elementBytes, value)) return false;
        std::memcpy(dst, src1, 16);
        const size_t lane = static_cast<size_t>(ops[3].imm.value.u & 0xFFu) & (16u / elementBytes - 1u);
        std::memcpy(dst + lane * elementBytes, &value, elementBytes);
        return writeResult();
    }
    case ZYDIS_MNEMONIC_VINSERTPS: {
        if (!vectorDestination || dstWidth != 16 || in.operand_count_visible < 4 ||
            ops[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE || !readVector(1, 16, src1)) return false;
        uint32_t sourceLane = 0;
        if (ops[2].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            if (!readVector(2, 16, src2)) return false;
            const unsigned index = static_cast<unsigned>((ops[3].imm.value.u >> 6) & 3u);
            std::memcpy(&sourceLane, src2 + index * 4u, 4);
        } else {
            uint64_t value = 0;
            if (!readScalar(2, 4, value)) return false;
            sourceLane = static_cast<uint32_t>(value);
        }
        std::memcpy(dst, src1, 16);
        const unsigned destinationLane = static_cast<unsigned>((ops[3].imm.value.u >> 4) & 3u);
        std::memcpy(dst + destinationLane * 4u, &sourceLane, 4);
        const uint8_t zeroMask = static_cast<uint8_t>(ops[3].imm.value.u & 0x0Fu);
        for (unsigned lane = 0; lane < 4; ++lane)
            if (zeroMask & (1u << lane)) std::memset(dst + lane * 4u, 0, 4);
        return writeResult();
    }
    default:
        return false;
    }
}

static bool FallbackEmulate(CONTEXT* c, const ZydisDecodedInstruction& in,
                            const ZydisDecodedOperand* ops) noexcept {
    if (in.operand_count_visible < 2) return false;
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_MOVBE: {
        const bool load = ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER && ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY;
        const bool store = ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER;
        if (!load && !store) return false;
        const ZydisDecodedOperand& zr = load ? ops[0] : ops[1];
        const int bytes = zr.size / 8;
        if (bytes != 2 && bytes != 4 && bytes != 8) return false;
        uint64_t ea = 0;
        if (!EffAddr(c, in, load ? ops[1] : ops[0], ea)) return false;
        DWORD64& r = (&c->Rax)[ZydisRegisterGetId(zr.reg.value)];
        uint64_t v = 0;
        if (load) {
            if (!SafeCopy(&v, reinterpret_cast<const void*>(ea), bytes)) return false;
            if (bytes == 8) r = _byteswap_uint64(v);
            else if (bytes == 4) r = _byteswap_ulong(static_cast<uint32_t>(v));        // zero-extends
            else r = (r & ~0xFFFFull) | _byteswap_ushort(static_cast<uint16_t>(v));
        } else {
            v = r;
            if (bytes == 8) v = _byteswap_uint64(v);
            else if (bytes == 4) v = _byteswap_ulong(static_cast<uint32_t>(v));
            else v = _byteswap_ushort(static_cast<uint16_t>(v));
            if (!SafeCopy(reinterpret_cast<void*>(ea), &v, bytes)) return false;
        }
        return true;                                                                 // flags untouched
    }
    case ZYDIS_MNEMONIC_VCVTTSD2SI: case ZYDIS_MNEMONIC_VCVTSD2SI:
    case ZYDIS_MNEMONIC_VCVTTSS2SI: case ZYDIS_MNEMONIC_VCVTSS2SI: {
        if (ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        const bool dbl = in.mnemonic == ZYDIS_MNEMONIC_VCVTTSD2SI || in.mnemonic == ZYDIS_MNEMONIC_VCVTSD2SI;
        const bool trunc = in.mnemonic == ZYDIS_MNEMONIC_VCVTTSD2SI || in.mnemonic == ZYDIS_MNEMONIC_VCVTTSS2SI;
        const bool is64 = ops[0].size == 64;
        uint64_t bits = 0;
        if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            const int id = ZydisRegisterGetId(ops[1].reg.value);
            if (id < 0 || id > 15) return false;
            std::memcpy(&bits, &c->FltSave.XmmRegisters[id], dbl ? 8 : 4);
        } else {
            uint64_t ea = 0;
            if (!EffAddr(c, in, ops[1], ea)) return false;
            if (!SafeCopy(&bits, reinterpret_cast<const void*>(ea), dbl ? 8 : 4)) return false;
        }
        const unsigned oldCsr = _mm_getcsr();
        _mm_setcsr(c->MxCsr);                                   // honour the thread's rounding mode
        uint64_t res;
        if (dbl) {
            double d; std::memcpy(&d, &bits, 8);
            const __m128d v = _mm_set_sd(d);
            if (is64) res = static_cast<uint64_t>(trunc ? _mm_cvttsd_si64(v) : _mm_cvtsd_si64(v));
            else      res = static_cast<uint32_t>(trunc ? _mm_cvttsd_si32(v) : _mm_cvtsd_si32(v));
        } else {
            const uint32_t b32 = static_cast<uint32_t>(bits); float f; std::memcpy(&f, &b32, 4);
            const __m128 v = _mm_set_ss(f);
            if (is64) res = static_cast<uint64_t>(trunc ? _mm_cvttss_si64(v) : _mm_cvtss_si64(v));
            else      res = static_cast<uint32_t>(trunc ? _mm_cvttss_si32(v) : _mm_cvtss_si32(v));
        }
        c->MxCsr |= (_mm_getcsr() & 0x3Fu);                     // propagate exception flags
        _mm_setcsr(oldCsr);
        (&c->Rax)[ZydisRegisterGetId(ops[0].reg.value)] = res;  // 32-bit result is zero-extended
        return true;
    }
    default: return false;
    }
}
// Last resort (UdSkip=1): pretend an unknown VEX instruction produced zero. Can corrupt results but
// keeps the process alive; every use is logged so the missing mnemonic can be implemented properly.
static bool FallbackSkip(CONTEXT* c, const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops) noexcept {
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || in.operand_count_visible == 0 ||
        ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
    const int id = ZydisRegisterGetId(ops[0].reg.value);
    if (id < 0 || id > 15) return false;
    switch (ZydisRegisterGetClass(ops[0].reg.value)) {
    case ZYDIS_REGCLASS_XMM: case ZYDIS_REGCLASS_YMM:
        std::memset(&c->FltSave.XmmRegisters[id], 0, 16); return true;
    case ZYDIS_REGCLASS_GPR32: case ZYDIS_REGCLASS_GPR64:
        (&c->Rax)[id] = 0; return true;
    default: return false;
    }
}


// ---- where did a crash happen? ----
static bool InSlabInfo(uintptr_t ip, uintptr_t& siteOut) noexcept {
    siteOut = 0;
    if (!TryAcquireSRWLockShared(&g_lock)) return false;    // we may already hold g_lock on this thread
    bool in = false;
    for (auto& s : g_slabs) if (ip - reinterpret_cast<uintptr_t>(s.base) < s.size) { in = true; break; }
    if (in) {
        uintptr_t best = 0;
        for (auto& kv : g_sites) {
            const uintptr_t t = reinterpret_cast<uintptr_t>(kv.second.trampoline);
            if (t && t <= ip && ip - t < kCodePageSize && t > best) { best = t; siteOut = kv.first; }
        }
    }
    ReleaseSRWLockShared(&g_lock);
    return in;
}

static bool RestoreContextGpr(CONTEXT* context, uint8_t id, uint64_t value) noexcept {
    if (!context) return false;
    switch (id) {
    case 0: context->Rax = value; return true;
    case 1: context->Rcx = value; return true;
    case 2: context->Rdx = value; return true;
    case 3: context->Rbx = value; return true;
    case 5: context->Rbp = value; return true;
    case 6: context->Rsi = value; return true;
    case 7: context->Rdi = value; return true;
    case 8: context->R8 = value; return true;
    case 9: context->R9 = value; return true;
    case 10: context->R10 = value; return true;
    case 11: context->R11 = value; return true;
    case 12: context->R12 = value; return true;
    case 13: context->R13 = value; return true;
    case 14: context->R14 = value; return true;
    case 15: context->R15 = value; return true;
    default: return false;
    }
}

struct BmiUnwindDiagnostic {
    DWORD64 controlPc = 0;
    DWORD64 imageBase = 0;
    DWORD64 preRsp = 0;
    DWORD64 postRip = 0;
    DWORD64 postRsp = 0;
    DWORD64 establisherFrame = 0;
    uintptr_t functionEntry = 0;
    DWORD beginAddress = 0;
    DWORD endAddress = 0;
    DWORD unwindData = 0;
    DWORD prologSize = 0;
    DWORD controlOffset = 0;
    DWORD64 unwindControlPc = 0;
    uintptr_t returnSlot = 0;
    uint64_t stackReturnAddress = 0;
    bool functionEntryFound = false;
    bool returnRead = false;
    bool returnMatches = false;
    bool manualUnwind = false;
    const char* failure = "not-started";
};

static bool IsExecutableBmiReturnAddress(uint64_t address) noexcept {
    if (address < 0x10000ull) return false;
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(address)),
        &mbi, sizeof(mbi)) != sizeof(mbi)) return false;
    if (mbi.State != MEM_COMMIT || (mbi.Protect & PAGE_GUARD) != 0) return false;
    const DWORD protect = mbi.Protect & 0xFFu;
    return protect == PAGE_EXECUTE || protect == PAGE_EXECUTE_READ ||
        protect == PAGE_EXECUTE_READWRITE || protect == PAGE_EXECUTE_WRITECOPY;
}

static bool TryManualBmiUnwind(CONTEXT& context, DWORD64 imageBase,
    const RUNTIME_FUNCTION* functionEntry, DWORD controlOffset,
    uintptr_t& callerReturnSlot, BmiUnwindDiagnostic& diagnostic) noexcept {
    if (!functionEntry || functionEntry->UnwindData == 0) return false;

    uint8_t header[4]{};
    const uintptr_t unwindInfo = static_cast<uintptr_t>(imageBase + functionEntry->UnwindData);
    if (!SafeCopy(header, reinterpret_cast<const void*>(unwindInfo), sizeof(header))) return false;

    const uint8_t version = header[0] & 0x07u;
    const uint8_t flags = header[0] >> 3;
    const uint8_t prologSize = header[1];
    const uint8_t codeCount = header[2];
    const uint8_t frameRegister = header[3] & 0x0Fu;
    if (version != 1 || flags != 0 || frameRegister != 0 || codeCount == 0 || codeCount > 32)
        return false;

    uint8_t codes[64]{};
    if (!SafeCopy(codes, reinterpret_cast<const void*>(unwindInfo + sizeof(header)),
        static_cast<size_t>(codeCount) * 2u)) return false;

    const DWORD64 functionBegin = imageBase + functionEntry->BeginAddress;
    const DWORD64 functionEnd = imageBase + functionEntry->EndAddress;
    if (context.Rip < functionBegin || context.Rip >= functionEnd) return false;
    if (controlOffset > functionEntry->EndAddress - functionEntry->BeginAddress) return false;

    for (uint8_t i = 0; i < codeCount;) {
        const uint8_t codeOffset = codes[static_cast<size_t>(i) * 2u];
        const uint8_t opInfoByte = codes[static_cast<size_t>(i) * 2u + 1u];
        const uint8_t unwindOp = opInfoByte & 0x0Fu;
        const uint8_t opInfo = opInfoByte >> 4;
        ++i;

        if (codeOffset > controlOffset) continue;

        if (unwindOp == 0u) {
            uint64_t savedValue = 0;
            if (!SafeCopy(&savedValue, reinterpret_cast<const void*>(static_cast<uintptr_t>(context.Rsp)),
                sizeof(savedValue))) return false;
            if (!RestoreContextGpr(&context, opInfo, savedValue)) return false;
            if (context.Rsp > UINT64_MAX - sizeof(uint64_t)) return false;
            context.Rsp += sizeof(uint64_t);
        }
        else if (unwindOp == 2u) {
            const uint64_t allocation = static_cast<uint64_t>(opInfo) * 8ull + 8ull;
            if (context.Rsp > UINT64_MAX - allocation) return false;
            context.Rsp += allocation;
        }
        else {
            return false;
        }
    }

    uint64_t returnAddress = 0;
    if (!SafeCopy(&returnAddress,
        reinterpret_cast<const void*>(static_cast<uintptr_t>(context.Rsp)),
        sizeof(returnAddress))) return false;
    if (!IsExecutableBmiReturnAddress(returnAddress)) return false;
    if (context.Rsp > UINT64_MAX - sizeof(uint64_t)) return false;

    context.Rip = returnAddress;
    context.Rsp += sizeof(uint64_t);
    callerReturnSlot = static_cast<uintptr_t>(context.Rsp - sizeof(uint64_t));
    diagnostic.manualUnwind = true;
    diagnostic.postRip = context.Rip;
    diagnostic.postRsp = context.Rsp;
    diagnostic.returnSlot = callerReturnSlot;
    diagnostic.stackReturnAddress = returnAddress;
    diagnostic.returnRead = true;
    diagnostic.returnMatches = true;
    diagnostic.failure = "ok-manual";
    (void)prologSize;
    return true;
}

static bool UnwindBmiWrapperToCaller(CONTEXT& wrapperContext,
    uintptr_t& callerReturnSlot, BmiUnwindDiagnostic& diagnostic) noexcept {
    diagnostic = {};
    callerReturnSlot = 0;
    const DWORD64 controlPc = wrapperContext.Rip;
    diagnostic.controlPc = controlPc;
    diagnostic.preRsp = wrapperContext.Rsp;
    DWORD64 imageBase = 0;
    PRUNTIME_FUNCTION functionEntry = RtlLookupFunctionEntry(controlPc, &imageBase, nullptr);
    diagnostic.imageBase = imageBase;
    diagnostic.functionEntryFound = functionEntry != nullptr;
    diagnostic.functionEntry = reinterpret_cast<uintptr_t>(functionEntry);

    if (functionEntry) {
        diagnostic.beginAddress = functionEntry->BeginAddress;
        diagnostic.endAddress = functionEntry->EndAddress;
        diagnostic.unwindData = functionEntry->UnwindData;
        diagnostic.unwindControlPc = controlPc;

        // A faulting BMI memory instruction has not changed RSP or stack state.
        // If its address is exactly the end of the wrapper prologue, advance the
        // unwind ControlPc by one byte so the completed final prologue operation
        // is included. Do not step beyond this function's runtime-function range.
        const DWORD64 functionBegin = imageBase + functionEntry->BeginAddress;
        const DWORD64 functionEnd = imageBase + functionEntry->EndAddress;
        if (controlPc >= functionBegin && controlPc < functionEnd) {
            diagnostic.controlOffset = static_cast<DWORD>(controlPc - functionBegin);
            uint8_t unwindHeader[4]{};
            const uintptr_t unwindInfoAddress = static_cast<uintptr_t>(imageBase + functionEntry->UnwindData);
            if (SafeCopy(unwindHeader, reinterpret_cast<const void*>(unwindInfoAddress), sizeof(unwindHeader))) {
                diagnostic.prologSize = unwindHeader[1];
                if (diagnostic.controlOffset == diagnostic.prologSize &&
                    controlPc + 1 < functionEnd) {
                    diagnostic.unwindControlPc = controlPc + 1;
                }
            }
        }

        const CONTEXT preApiUnwindContext = wrapperContext;
        const DWORD controlOffset = diagnostic.controlOffset;
        if (TryManualBmiUnwind(wrapperContext, imageBase, functionEntry, controlOffset,
            callerReturnSlot, diagnostic)) {
            diagnostic.failure = "ok-manual";
            return true;
        }

        wrapperContext = preApiUnwindContext;
        PVOID handlerData = nullptr;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, diagnostic.unwindControlPc, functionEntry,
            &wrapperContext, &handlerData, &diagnostic.establisherFrame, nullptr);
    } else {
        // A function with no runtime-function entry is a leaf under the x64 ABI.
        // Simulate its single RET so the relay can fault with the caller return
        // address at [RSP]. Non-leaf MASM/C++ wrappers must have .pdata entries.
        uint64_t returnAddress = 0;
        if (!SafeCopy(&returnAddress,
            reinterpret_cast<const void*>(static_cast<uintptr_t>(wrapperContext.Rsp)),
            sizeof(returnAddress))) {
            diagnostic.failure = "leaf-return-read";
            return false;
        }
        if (wrapperContext.Rsp > UINT64_MAX - sizeof(uint64_t)) {
            diagnostic.failure = "leaf-rsp-overflow";
            return false;
        }
        wrapperContext.Rip = returnAddress;
        wrapperContext.Rsp += sizeof(uint64_t);
    }

    diagnostic.postRip = wrapperContext.Rip;
    diagnostic.postRsp = wrapperContext.Rsp;
    if (!wrapperContext.Rip || wrapperContext.Rsp < sizeof(uint64_t)) {
        diagnostic.failure = "empty-caller-context";
        return false;
    }
    if (!IsExecutableBmiReturnAddress(wrapperContext.Rip)) {
        diagnostic.failure = "caller-rip-not-executable";
        return false;
    }

    callerReturnSlot = static_cast<uintptr_t>(wrapperContext.Rsp - sizeof(uint64_t));
    diagnostic.returnSlot = callerReturnSlot;
    if (!SafeCopy(&diagnostic.stackReturnAddress,
        reinterpret_cast<const void*>(callerReturnSlot), sizeof(diagnostic.stackReturnAddress))) {
        diagnostic.failure = "caller-return-read";
        return false;
    }
    diagnostic.returnRead = true;
    diagnostic.returnMatches = diagnostic.stackReturnAddress == wrapperContext.Rip;
    if (!diagnostic.returnMatches) {
        diagnostic.failure = "caller-return-mismatch";
        return false;
    }
    if (!IsExecutableBmiReturnAddress(diagnostic.stackReturnAddress)) {
        diagnostic.failure = "stack-return-not-executable";
        return false;
    }
    diagnostic.failure = "ok-api";
    return true;
}

static void CopyUnwoundNonvolatileGprs(CONTEXT& destination,
    const CONTEXT& source) noexcept {
    destination.Rbx = source.Rbx;
    destination.Rbp = source.Rbp;
    destination.Rsi = source.Rsi;
    destination.Rdi = source.Rdi;
    destination.R12 = source.R12;
    destination.R13 = source.R13;
    destination.R14 = source.R14;
    destination.R15 = source.R15;
}

static bool BridgeBmiMemoryAccessViolation(EXCEPTION_POINTERS* ep) noexcept {
    if (!ep || !ep->ExceptionRecord || !ep->ContextRecord ||
        ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        ep->ExceptionRecord->NumberParameters < 2 ||
        ep->ExceptionRecord->ExceptionInformation[0] != 0)
        return false;

    uintptr_t originalSite = 0;
    if (!InSlabInfo(static_cast<uintptr_t>(ep->ContextRecord->Rip), originalSite) || !originalSite)
        return false;

    uint8_t stackBytes = 0;
    uint8_t savedGprs[3] = { 0xFF, 0xFF, 0xFF };
    uint8_t originalBytes[kMaxInstruction]{};
    uint8_t originalLength = 0;
    if (!TryAcquireSRWLockShared(&g_lock)) return false;
    const auto it = g_sites.find(originalSite);
    if (it != g_sites.end()) {
        stackBytes = it->second.bmiFaultStackBytes;
        savedGprs[0] = it->second.bmiFaultSavedGpr[0];
        savedGprs[1] = it->second.bmiFaultSavedGpr[1];
        savedGprs[2] = it->second.bmiFaultSavedGpr[2];
        originalLength = it->second.instructionLength;
        if (originalLength > 0 && originalLength <= kMaxInstruction)
            std::memcpy(originalBytes, it->second.orig, originalLength);
    }
    ReleaseSRWLockShared(&g_lock);

    static volatile LONG bridgeRejectLogs = 0;
    auto reject = [&](const char* reason, uintptr_t operandAddress = 0, size_t operandBytes = 0) noexcept {
        if (InterlockedIncrement(&bridgeRejectLogs) <= 32) {
            Log("BMI-AV bridge reject: site=%p reason=%s fault=%p operand=%p bytes=%zu stack=%u saved=%u,%u,%u\r\n",
                reinterpret_cast<void*>(originalSite), reason,
                reinterpret_cast<void*>(ep->ExceptionRecord->ExceptionInformation[1]),
                reinterpret_cast<void*>(operandAddress), operandBytes,
                static_cast<unsigned>(stackBytes),
                static_cast<unsigned>(savedGprs[0]), static_cast<unsigned>(savedGprs[1]),
                static_cast<unsigned>(savedGprs[2]));
        }
        return false;
    };

    if (originalLength == 0 || originalLength > kMaxInstruction)
        return reject("metadata");

    ZydisDecodedInstruction originalInstruction{};
    ZydisDecodedOperand originalOperands[ZYDIS_MAX_OPERAND_COUNT]{};
    if (!DecodeAt(originalBytes, originalLength, originalInstruction, originalOperands))
        return reject("decode-original");

    const bool savedRegistersValid =
        savedGprs[0] < 16 && savedGprs[1] < 16 && savedGprs[2] < 16 &&
        savedGprs[0] != 4 && savedGprs[1] != 4 && savedGprs[2] != 4 &&
        savedGprs[0] != savedGprs[1] && savedGprs[0] != savedGprs[2] &&
        savedGprs[1] != savedGprs[2];
    const bool sessionMetadataValid = (stackBytes == 32) && savedRegistersValid;
    const bool directBitCountMemory =
        stackBytes == 0 &&
        savedGprs[0] == 0xFF && savedGprs[1] == 0xFF && savedGprs[2] == 0xFF &&
        (originalInstruction.mnemonic == ZYDIS_MNEMONIC_TZCNT ||
         originalInstruction.mnemonic == ZYDIS_MNEMONIC_LZCNT) &&
        originalInstruction.operand_count_visible >= 2 &&
        originalOperands[1].type == ZYDIS_OPERAND_TYPE_MEMORY;
    if (!sessionMetadataValid && !directBitCountMemory)
        return reject("metadata");

    const uintptr_t jitIp = static_cast<uintptr_t>(ep->ContextRecord->Rip);
    const uintptr_t oldRsp = static_cast<uintptr_t>(ep->ContextRecord->Rsp);
    CONTEXT restored = *ep->ContextRecord;
    if (sessionMetadataValid) {
        if (oldRsp > UINTPTR_MAX - stackBytes) return reject("rsp-overflow");
        uint64_t pushed[4]{};
        if (!SafeCopy(pushed, reinterpret_cast<const void*>(oldRsp), sizeof(pushed)))
            return reject("saved-stack-unreadable");

        // Session prologue order: pushfq; push(blk); push(tmp); push(tmp2).
        // At the fault, RSP therefore addresses tmp2, tmp, blk, then the saved RFLAGS.
        if (!RestoreContextGpr(&restored, savedGprs[0], pushed[2]) ||
            !RestoreContextGpr(&restored, savedGprs[1], pushed[1]) ||
            !RestoreContextGpr(&restored, savedGprs[2], pushed[0]))
            return reject("register-restore");
        restored.EFlags = static_cast<DWORD>(pushed[3]);
        restored.Rsp = static_cast<DWORD64>(oldRsp + stackBytes);
    }
    else {
        // TZCNT/LZCNT memory forms are emitted directly as BSF/BSR [mem].
        // They do not open the 32-byte JIT register-save session, and no GPR or
        // flags have been changed at the faulting memory read. Keep the original
        // wrapper RSP/context; the shared relay later unwinds its actual .pdata frame.
        restored.Rsp = static_cast<DWORD64>(oldRsp);
    }
    restored.Rip = static_cast<DWORD64>(originalSite);
    const uint64_t faultAddressValue = ep->ExceptionRecord->ExceptionInformation[1];
    bool matchesOriginalMemoryOperand = false;
    uint64_t matchedOperandAddress = 0;
    size_t matchedOperandBytes = 0;
    for (uint8_t i = 0; i < originalInstruction.operand_count_visible; ++i) {
        if (originalOperands[i].type != ZYDIS_OPERAND_TYPE_MEMORY) continue;
        uint64_t expectedAddress = 0;
        if (!EffAddr(&restored, originalInstruction, originalOperands[i], expectedAddress)) continue;
        const size_t operandBytes = (static_cast<size_t>(originalOperands[i].size) + 7u) / 8u;
        if (operandBytes == 0 || expectedAddress > UINT64_MAX - operandBytes) continue;
        const uint64_t operandEnd = expectedAddress + operandBytes;

        // For a cross-page access Windows reports the first inaccessible byte
        // (e.g. the next page base), not necessarily the operand's starting EA.
        if (faultAddressValue >= expectedAddress && faultAddressValue < operandEnd) {
            matchesOriginalMemoryOperand = true;
            matchedOperandAddress = expectedAddress;
            matchedOperandBytes = operandBytes;
            break;
        }
    }
    if (!matchesOriginalMemoryOperand)
        return reject("fault-outside-memory-operand");

    if (!g_bmiAvRelayReadStub)
        return reject("relay-unavailable", matchedOperandAddress, matchedOperandBytes);

    // Unwind the original MASM/C++ wrapper using its actual x64 .pdata record.
    // Stage 8 wrappers intentionally push nonvolatile base/index registers in
    // addition to SUB RSP,40; a fixed +40 relay adjustment leaves RSP pointing
    // at a saved register instead of the caller return address.
    CONTEXT callerContext = restored;
    uintptr_t callerReturnSlot = 0;
    BmiUnwindDiagnostic unwindDiagnostic{};
    if (!UnwindBmiWrapperToCaller(callerContext, callerReturnSlot, unwindDiagnostic)) {
        Log("BMI-AV unwind diagnostic: failure=%s pc=%p base=%p entry=%p range=%08X-%08X unwind=%08X prolog=%u offset=%u unwindPc=%p preRsp=%p postRip=%p postRsp=%p establisher=%p retSlot=%p stackRet=%p read=%u match=%u\r\n",
            unwindDiagnostic.failure,
            reinterpret_cast<void*>(unwindDiagnostic.controlPc),
            reinterpret_cast<void*>(unwindDiagnostic.imageBase),
            reinterpret_cast<void*>(unwindDiagnostic.functionEntry),
            static_cast<unsigned>(unwindDiagnostic.beginAddress),
            static_cast<unsigned>(unwindDiagnostic.endAddress),
            static_cast<unsigned>(unwindDiagnostic.unwindData),
            static_cast<unsigned>(unwindDiagnostic.prologSize),
            static_cast<unsigned>(unwindDiagnostic.controlOffset),
            reinterpret_cast<void*>(unwindDiagnostic.unwindControlPc),
            reinterpret_cast<void*>(unwindDiagnostic.preRsp),
            reinterpret_cast<void*>(unwindDiagnostic.postRip),
            reinterpret_cast<void*>(unwindDiagnostic.postRsp),
            reinterpret_cast<void*>(unwindDiagnostic.establisherFrame),
            reinterpret_cast<void*>(unwindDiagnostic.returnSlot),
            reinterpret_cast<void*>(unwindDiagnostic.stackReturnAddress),
            unwindDiagnostic.returnRead ? 1u : 0u,
            unwindDiagnostic.returnMatches ? 1u : 0u);
        return reject("wrapper-unwind", matchedOperandAddress, matchedOperandBytes);
    }

    // The relay is a leaf with no stack adjustment. Restore callee-saved GPRs
    // that the wrapper's unwind record popped, then fault on the inaccessible
    // byte so normal Windows SEH can continue in the original caller.
    CopyUnwoundNonvolatileGprs(restored, callerContext);
    restored.Rsp = static_cast<DWORD64>(callerReturnSlot);
    restored.Rax = static_cast<DWORD64>(faultAddressValue);
    restored.Rip = reinterpret_cast<DWORD64>(g_bmiAvRelayReadStub);
    *ep->ContextRecord = restored;

    Log("BMI-AV unwind relay: mode=%s unwind=%s site=%p jit=%p relay=%p fault=%p operand=%p bytes=%zu stack=%u callerRsp=%p callerRip=%p saved=%u,%u,%u\r\n",
        sessionMetadataValid ? "session" : "direct-bitcount",
        unwindDiagnostic.manualUnwind ? "manual-pdata" : "rtl-virtual-unwind",
        reinterpret_cast<void*>(originalSite), reinterpret_cast<void*>(jitIp),
        g_bmiAvRelayReadStub, reinterpret_cast<void*>(faultAddressValue),
        reinterpret_cast<void*>(matchedOperandAddress), matchedOperandBytes,
        static_cast<unsigned>(stackBytes), reinterpret_cast<void*>(callerReturnSlot),
        reinterpret_cast<void*>(callerContext.Rip),
        static_cast<unsigned>(savedGprs[0]), static_cast<unsigned>(savedGprs[1]),
        static_cast<unsigned>(savedGprs[2]));
    return true;
}

static bool IsSyntheticXgetbvGp(uintptr_t ip, uintptr_t& originalSite) noexcept {
    uint8_t bytes[6]{};
    uint32_t marker = 0;
    originalSite = 0;
    if (!SafeCopy(bytes, reinterpret_cast<const void*>(ip), sizeof(bytes))) return false;
    if (bytes[0] != 0x0F || bytes[1] != 0x0B) return false; // UD2
    std::memcpy(&marker, bytes + 2, sizeof(marker));
    if (marker != kSyntheticXgetbvGpMarker) return false;
    return InSlabInfo(ip, originalSite) && originalSite != 0;
}
static LONG WINAPI CrashFilter(EXCEPTION_POINTERS* ep) {
    if (!ep || !ep->ExceptionRecord || !ep->ContextRecord) return EXCEPTION_CONTINUE_SEARCH;
    const DWORD code = ep->ExceptionRecord->ExceptionCode;
    const uintptr_t rip = static_cast<uintptr_t>(ep->ContextRecord->Rip);
    HMODULE mod = nullptr; wchar_t name[MAX_PATH] = L"?";
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(rip), &mod) && mod) GetModuleFileNameW(mod, name, MAX_PATH);
    const wchar_t* bn = wcsrchr(name, L'\\'); bn = bn ? bn + 1 : name;
    uint8_t bytes[16]{}; const bool rd = SafeCopy(bytes, reinterpret_cast<const void*>(rip), 16);
    char hex[64]{};
    if (rd) for (int i = 0; i < 16; ++i) sprintf_s(hex + i * 3, 4, "%02X ", bytes[i]);
    Log("CRASH code=0x%08lX rip=%p %ls+0x%llX bytes: %s\r\n", static_cast<unsigned long>(code), reinterpret_cast<void*>(rip), bn,
        static_cast<unsigned long long>(rip - reinterpret_cast<uintptr_t>(mod)), rd ? hex : "<unreadable>");
    const CONTEXT& c = *ep->ContextRecord;
    const DWORD crashTid = GetCurrentThreadId();
    const LONG initTid = InterlockedCompareExchange(&g_initThreadId, 0, 0);
    Log("  CRASH-CONTEXT tid=%lu initTid=%ld sameThread=%d exceptionAddress=%p rsp=%p rax=%016llX rcx=%016llX rdx=%016llX rbx=%016llX rbp=%016llX rsi=%016llX rdi=%016llX\r\n",
        static_cast<unsigned long>(crashTid), static_cast<long>(initTid),
        initTid != 0 && static_cast<LONG>(crashTid) == initTid ? 1 : 0,
        ep->ExceptionRecord->ExceptionAddress, reinterpret_cast<void*>(c.Rsp),
        static_cast<unsigned long long>(c.Rax), static_cast<unsigned long long>(c.Rcx),
        static_cast<unsigned long long>(c.Rdx), static_cast<unsigned long long>(c.Rbx),
        static_cast<unsigned long long>(c.Rbp), static_cast<unsigned long long>(c.Rsi),
        static_cast<unsigned long long>(c.Rdi));
    Log("  EXCEPTION-PARAMS count=%lu info0=%016llX info1=%016llX info2=%016llX\r\n",
        static_cast<unsigned long>(ep->ExceptionRecord->NumberParameters),
        static_cast<unsigned long long>(ep->ExceptionRecord->NumberParameters > 0 ? ep->ExceptionRecord->ExceptionInformation[0] : 0),
        static_cast<unsigned long long>(ep->ExceptionRecord->NumberParameters > 1 ? ep->ExceptionRecord->ExceptionInformation[1] : 0),
        static_cast<unsigned long long>(ep->ExceptionRecord->NumberParameters > 2 ? ep->ExceptionRecord->ExceptionInformation[2] : 0));
    Log("  CRASH-CONTEXT r8=%016llX r9=%016llX r10=%016llX r11=%016llX r12=%016llX r13=%016llX r14=%016llX r15=%016llX eflags=%08lX\r\n",
        static_cast<unsigned long long>(c.R8), static_cast<unsigned long long>(c.R9),
        static_cast<unsigned long long>(c.R10), static_cast<unsigned long long>(c.R11),
        static_cast<unsigned long long>(c.R12), static_cast<unsigned long long>(c.R13),
        static_cast<unsigned long long>(c.R14), static_cast<unsigned long long>(c.R15),
        static_cast<unsigned long>(c.EFlags));
    if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
        Log("  AV %s at %p\r\n", ep->ExceptionRecord->ExceptionInformation[0] ? "write" : "read",
            reinterpret_cast<void*>(ep->ExceptionRecord->ExceptionInformation[1]));
    uintptr_t site = 0;
    if (InSlabInfo(rip, site)) Log("  inside TRANSLATED code, original site RVA 0x%llX\r\n", static_cast<unsigned long long>(site - g_exeBase));
    for (unsigned i = 0; i < 24; ++i) {
        uintptr_t q = 0;
        const uintptr_t slot = static_cast<uintptr_t>(c.Rsp) + static_cast<uintptr_t>(i) * sizeof(uintptr_t);
        if (!SafeCopy(&q, reinterpret_cast<const void*>(slot), sizeof(q))) break;
        Log("  STACK[%02u] %p -> %p\r\n", i, reinterpret_cast<void*>(slot), reinterpret_cast<void*>(q));
    }
    if (rd) {
        ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
        if (DecodeAt(bytes, 16, in, ops)) { const char* n = ZydisMnemonicGetString(in.mnemonic); Log("  instruction: %s\r\n", n ? n : "?"); }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

// ---- legacy instructions missing on old CPUs, emulated directly on the CONTEXT ----
static bool FallbackEmulateLegacy(EXCEPTION_POINTERS* ep, const ZydisDecodedInstruction& in,
    const ZydisDecodedOperand* ops) noexcept {
    if (!ep || !ep->ContextRecord || !ep->ExceptionRecord)
        return false;
    CONTEXT* c = ep->ContextRecord;
    auto raiseMemoryFault = [&](ULONG_PTR access, uint64_t address) noexcept {
        ep->ExceptionRecord->ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        ep->ExceptionRecord->ExceptionFlags = 0;
        ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(c->Rip);
        ep->ExceptionRecord->NumberParameters = 2;
        ep->ExceptionRecord->ExceptionInformation[0] = access;
        ep->ExceptionRecord->ExceptionInformation[1] = static_cast<ULONG_PTR>(address);
    };
    auto copyFromGuest = [&](void* destination, uint64_t source, size_t bytes) noexcept {
        if (SafeCopy(destination, reinterpret_cast<const void*>(source), bytes)) return true;
        raiseMemoryFault(0, source);
        return false;
    };
    auto copyToGuest = [&](uint64_t destination, const void* source, size_t bytes) noexcept {
        if (SafeCopy(reinterpret_cast<void*>(destination), source, bytes)) return true;
        raiseMemoryFault(1, destination);
        return false;
    };
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_ADCX: case ZYDIS_MNEMONIC_ADOX: {
        if (in.operand_count_visible < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        const bool is64 = ops[0].size == 64;
        const DWORD flag = (in.mnemonic == ZYDIS_MNEMONIC_ADCX) ? 0x0001u : 0x0800u;   // CF or OF
        uint64_t b = 0;
        if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) b = (&c->Rax)[ZydisRegisterGetId(ops[1].reg.value)];
        else { uint64_t ea = 0; if (!EffAddr(c, in, ops[1], ea) || !copyFromGuest(&b, ea, is64 ? 8 : 4)) return false; }
        DWORD64& d = (&c->Rax)[ZydisRegisterGetId(ops[0].reg.value)];
        const uint64_t carry = (c->EFlags & flag) ? 1 : 0;
        bool cout;
        if (is64) { const uint64_t s = d + b; const uint64_t s2 = s + carry; cout = (s < d) || (s2 < s); d = s2; }
        else { const uint64_t s = static_cast<uint64_t>(static_cast<uint32_t>(d)) + static_cast<uint32_t>(b) + carry; d = static_cast<uint32_t>(s); cout = (s >> 32) != 0; }
        c->EFlags = (c->EFlags & ~flag) | (cout ? flag : 0);       // only CF (adcx) / OF (adox) change
        return true;
    }
    case ZYDIS_MNEMONIC_RDRAND: case ZYDIS_MNEMONIC_RDSEED: {
        if (in.operand_count_visible < 1 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER || !g_rtlGenRandom) return false;
        const int bytes = ops[0].size / 8;
        uint64_t v = 0;
        if ((bytes != 2 && bytes != 4 && bytes != 8) || !g_rtlGenRandom(&v, bytes)) return false;
        DWORD64& d = (&c->Rax)[ZydisRegisterGetId(ops[0].reg.value)];
        if (bytes == 8) d = v; else if (bytes == 4) d = static_cast<uint32_t>(v); else d = (d & ~0xFFFFull) | (v & 0xFFFF);
        c->EFlags = (c->EFlags & ~0x8D5u) | 1u;                    // CF=1 (valid), the other arithmetic flags cleared
        return true;
    }
    case ZYDIS_MNEMONIC_RDTSCP: {
        const unsigned long long t = __rdtsc();
        c->Rax = static_cast<uint32_t>(t); c->Rdx = static_cast<uint32_t>(t >> 32);
        c->Rcx = GetCurrentProcessorNumber();
        return true;
    }
    case ZYDIS_MNEMONIC_PREFETCHW: case ZYDIS_MNEMONIC_CLFLUSHOPT: case ZYDIS_MNEMONIC_CLWB:
        return true;                                               // hints / coherent caches: a no-op is architecturally safe
    case ZYDIS_MNEMONIC_XSAVE: case ZYDIS_MNEMONIC_XSAVE64:
    case ZYDIS_MNEMONIC_XSAVEOPT: case ZYDIS_MNEMONIC_XSAVEOPT64: {
        // Standard-format XSAVE area: legacy region [0..511], header [512..575],
        // YMM_Hi128 component [576..831]. XCR0 is virtualized as 0b111.
        uint64_t ea = 0;
        if (in.operand_count_visible < 1 || !EffAddr(c, in, ops[0], ea) || (ea & 63)) return false;
        const uint64_t requested = (((static_cast<uint64_t>(static_cast<uint32_t>(c->Rdx)) << 32) |
            static_cast<uint32_t>(c->Rax)) & 7ull);
        c->FltSave.MxCsr = c->MxCsr;
        const uint8_t* fpState = reinterpret_cast<const uint8_t*>(&c->FltSave);

        // XSAVE legacy components are split inside the 512-byte FXSAVE area:
        // x87 = [0..23] + [32..159], SSE = [24..31] + [160..415].
        if (requested & 1ull) {
            if (!copyToGuest(ea, fpState, 24) ||
                !copyToGuest(ea + 32, fpState + 32, 128)) return false;
        }
        if (requested & 2ull) {
            if (!copyToGuest(ea + 24, fpState + 24, 8) ||
                !copyToGuest(ea + 160, fpState + 160, 256)) return false;
        }

        uint64_t xstateBv = requested & 3ull;
        if (requested & 4ull) {
            uint8_t ymmState[256]{};
            uint8_t* block = GetCurrentYmmBlock(false);
            LONG validMask = 0;
            if (block)
                validMask = InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(block + 4), 0, 0);
            if (validMask) {
                for (unsigned reg = 0; reg < 16; ++reg) {
                    if (validMask & (1u << reg))
                        std::memcpy(ymmState + reg * 16u,
                            block + kYmmThreadHeaderBytes + reg * 16u, 16);
                }
                if (!copyToGuest(ea + 576, ymmState, sizeof(ymmState))) return false;
                xstateBv |= 4ull;
            }
        }

        uint8_t header[64]{};
        std::memcpy(header, &xstateBv, sizeof(xstateBv));
        // XCOMP_BV and reserved header bytes remain zero (standard, non-compacted format).
        return copyToGuest(ea + 512, header, sizeof(header));
    }
    case ZYDIS_MNEMONIC_XRSTOR: case ZYDIS_MNEMONIC_XRSTOR64: {
        uint64_t ea = 0;
        if (in.operand_count_visible < 1 || !EffAddr(c, in, ops[0], ea) || (ea & 63)) return false;
        uint64_t xstateBv = 0;
        if (!copyFromGuest(&xstateBv, ea + 512, sizeof(xstateBv))) return false;
        const uint64_t requested = (((static_cast<uint64_t>(static_cast<uint32_t>(c->Rdx)) << 32) |
            static_cast<uint32_t>(c->Rax)) & 7ull);

        uint8_t* fpState = reinterpret_cast<uint8_t*>(&c->FltSave);
        if (requested & 1ull) {
            if (xstateBv & 1ull) {
                if (!copyFromGuest(fpState, ea, 24) ||
                    !copyFromGuest(fpState + 32, ea + 32, 128)) return false;
            } else {
                std::memset(fpState, 0, 24);
                const uint16_t defaultControlWord = 0x037Fu;
                std::memcpy(fpState, &defaultControlWord, sizeof(defaultControlWord));
                std::memset(fpState + 32, 0, 128);
            }
        }
        if (requested & 2ull) {
            if (xstateBv & 2ull) {
                if (!copyFromGuest(fpState + 24, ea + 24, 8) ||
                    !copyFromGuest(fpState + 160, ea + 160, 256)) return false;
                c->MxCsr = c->FltSave.MxCsr;
            } else {
                const uint32_t defaultMxCsr = 0x1F80u;
                std::memcpy(fpState + 24, &defaultMxCsr, sizeof(defaultMxCsr));
                std::memset(fpState + 160, 0, 256);
                c->MxCsr = defaultMxCsr;
            }
        }

        if (requested & 4ull) {
            uint8_t* block = GetCurrentYmmBlock(true);
            if (!block) return false;
            if (xstateBv & 4ull) {
                uint8_t ymmState[256]{};
                if (!copyFromGuest(ymmState, ea + 576, sizeof(ymmState))) return false;
                std::memcpy(block + kYmmThreadHeaderBytes, ymmState, sizeof(ymmState));
                InterlockedExchange(reinterpret_cast<volatile LONG*>(block + 4), 0xFFFF);
            } else {
                std::memset(block + kYmmThreadHeaderBytes, 0, 256);
                InterlockedExchange(reinterpret_cast<volatile LONG*>(block + 4), 0);
            }
        }
        return true;
    }
    default: return false;
    }
}

static LONG VehFallback(EXCEPTION_POINTERS* ep) noexcept {
    CONTEXT* c = ep->ContextRecord;
    const uint8_t* ip = reinterpret_cast<const uint8_t*>(c->Rip);
    const size_t avail = ReadableSpan(ip, kMaxInstruction);
    ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
    if (avail == 0 || !DecodeAt(ip, avail, in, ops)) return EXCEPTION_CONTINUE_SEARCH;
    const LONG seen = InterlockedIncrement(&g_mnemStats[in.mnemonic].fail);
    bool ok = FallbackEmulateGather(ep, in, ops) ||
        FallbackEmulateCrypto(ep, in, ops) ||
        FallbackEmulateVectorOps(ep, in, ops) ||
        FallbackEmulateLegacy(ep, in, ops) || FallbackEmulate(c, in, ops);
    if (!ok && ep->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION)
        return EXCEPTION_CONTINUE_SEARCH;
    bool skipped = false;
    if (!ok && g_udSkip) ok = skipped = FallbackSkip(c, in, ops);
    const char* name = ZydisMnemonicGetString(in.mnemonic);

    // Successful fallback is the hot path. Resolve module names and format bytes
    // only for the first coverage record or an actual failure, not on every #UD.
    if (!ok) {
        HMODULE faultModule = nullptr;
        uintptr_t moduleBase = g_exeBase;
        wchar_t modulePath[MAX_PATH]{};
        const wchar_t* moduleName = L"unknown";
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(c->Rip), &faultModule)) {
            moduleBase = reinterpret_cast<uintptr_t>(faultModule);
            if (GetModuleFileNameW(faultModule, modulePath, MAX_PATH)) {
                const wchar_t* slash = wcsrchr(modulePath, L'\\');
                moduleName = slash ? slash + 1 : modulePath;
            }
        }
        const unsigned long long rva = static_cast<unsigned long long>(c->Rip - moduleBase);
        char instructionBytes[64]{};
        size_t byteCount = 0;
        for (size_t i = 0; i < in.length && i < 15; ++i)
            byteCount += static_cast<size_t>(sprintf_s(instructionBytes + byteCount,
                sizeof(instructionBytes) - byteCount, "%02X%s", ip[i], (i + 1 < in.length) ? " " : ""));
        Log("UNHANDLED #UD: %s module=%ls base=%p rva=0x%llX ip=%p bytes=%s\r\n",
            name ? name : "?", moduleName, reinterpret_cast<void*>(moduleBase), rva,
            reinterpret_cast<void*>(c->Rip), instructionBytes);
        return EXCEPTION_CONTINUE_SEARCH;
    }

    InterlockedIncrement(&g_fallbackHits);
    if (seen == 1 || (skipped && seen <= 50)) {
        HMODULE faultModule = nullptr;
        uintptr_t moduleBase = g_exeBase;
        wchar_t modulePath[MAX_PATH]{};
        const wchar_t* moduleName = L"unknown";
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(c->Rip), &faultModule)) {
            moduleBase = reinterpret_cast<uintptr_t>(faultModule);
            if (GetModuleFileNameW(faultModule, modulePath, MAX_PATH)) {
                const wchar_t* slash = wcsrchr(modulePath, L'\\');
                moduleName = slash ? slash + 1 : modulePath;
            }
        }
        const unsigned long long rva = static_cast<unsigned long long>(c->Rip - moduleBase);
        Log("COVERAGE %s: %s module=%ls rva=0x%llX\r\n",
            skipped ? "SKIPPED (results are wrong)" : "emulated by fallback (slow)",
            name ? name : "?", moduleName, rva);
    }
    c->Rip += in.length;
    return EXCEPTION_CONTINUE_EXECUTION;
}

static void LogVectorUdOwner(uintptr_t instructionAddress) noexcept {
    if (!g_audioProfile) return;

    const auto* code = reinterpret_cast<const uint8_t*>(instructionAddress);
    const size_t available = ReadableSpan(code, kMaxInstruction);
    if (!available) return;

    ZydisDecodedInstruction instruction{};
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
    if (!DecodeAt(code, available, instruction, operands)) return;
    if (instruction.encoding == ZYDIS_INSTRUCTION_ENCODING_LEGACY) return;

    const LONG sequence = InterlockedIncrement(&g_vectorUdOwnerTraceCount);
    if (sequence > 1024) return;

    HMODULE owner = nullptr;
    uintptr_t moduleBase = g_exeBase;
    wchar_t modulePath[MAX_PATH]{};
    wchar_t moduleName[MAX_PATH] = L"unknown";
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(instructionAddress), &owner) && owner) {
        moduleBase = reinterpret_cast<uintptr_t>(owner);
        if (GetModuleFileNameW(owner, modulePath, MAX_PATH)) {
            const wchar_t* slash = wcsrchr(modulePath, L'\\');
            lstrcpynW(moduleName, slash ? slash + 1 : modulePath, MAX_PATH);
        }
    }

    char instructionBytes[64]{};
    size_t byteCount = 0;
    for (size_t i = 0; i < instruction.length && i < kMaxInstruction; ++i) {
        const int written = sprintf_s(instructionBytes + byteCount,
            sizeof(instructionBytes) - byteCount, "%02X%s", code[i],
            (i + 1 < instruction.length) ? " " : "");
        if (written <= 0) break;
        byteCount += static_cast<size_t>(written);
    }

    const char* mnemonic = ZydisMnemonicGetString(instruction.mnemonic);
    Log("VECTOR-UD-OWNER seq=%ld module=%ls base=%p rva=0x%llX ip=%p encoding=%u mnemonic=%s len=%u tid=%lu bytes=%s\r\n",
        static_cast<long>(sequence), moduleName, reinterpret_cast<void*>(moduleBase),
        static_cast<unsigned long long>(instructionAddress - moduleBase),
        reinterpret_cast<void*>(instructionAddress), static_cast<unsigned>(instruction.encoding),
        mnemonic ? mnemonic : "?", static_cast<unsigned>(instruction.length),
        static_cast<unsigned long>(GetCurrentThreadId()), instructionBytes);
}

static LONG CALLBACK VehHandler(EXCEPTION_POINTERS* ep) {
    if (!ep || !ep->ExceptionRecord || !ep->ContextRecord)
        return EXCEPTION_CONTINUE_SEARCH;

    const DWORD code = ep->ExceptionRecord->ExceptionCode;

    if (code == EXCEPTION_BREAKPOINT) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress);
        const uintptr_t akProbeSite = static_cast<uintptr_t>(
            InterlockedCompareExchange64(&g_akSelectorProbeSite, 0, 0));
        if (akProbeSite && address == akProbeSite) {
            CONTEXT* context = ep->ContextRecord;
            const uintptr_t akModuleBase = static_cast<uintptr_t>(
                InterlockedCompareExchange64(&g_akModuleBase, 0, 0));
            const uintptr_t object = static_cast<uintptr_t>(context->Rbx);
            if (akModuleBase && AkWritableRange(object, 0xB0)) {
                for (int slot = 0; slot < 3; ++slot) {
                    const uintptr_t field = object + kAkFunctionSlots[slot];
                    auto* targetField = reinterpret_cast<volatile uintptr_t*>(field);
                    const uintptr_t target = *targetField;
                    InterlockedExchange64(&g_akSelectedTargets[slot], static_cast<LONG64>(target));
                    const int targetIndex = FindAkTargetIndex(target, akModuleBase);
                    if (targetIndex >= 0 && g_akDispatchThunks[targetIndex])
                        *targetField = g_akDispatchThunks[targetIndex];
                }
                InterlockedExchange(&g_akSelectorBranchMask,
                    static_cast<LONG>(context->Rbp & 0xFFFFFFFFu));
                const uintptr_t rawMaskAddress = static_cast<uintptr_t>(context->Rsp) + 0x50u;
                const uint32_t rawMask = *reinterpret_cast<const volatile uint32_t*>(rawMaskAddress);
                InterlockedExchange(&g_akSelectorRawMask, static_cast<LONG>(rawMask));
                InterlockedIncrement(&g_akSelectorHits);
            } else {
                InterlockedIncrement(&g_akSelectorFailures);
            }

            // The trapped bytes are "mov eax,1; jmp selector_epilogue".
            // Reproduce that result and resume at the exact epilogue; flags are unchanged.
            context->Rax = 1;
            context->Rip = static_cast<DWORD64>(
                akProbeSite + (kAkSelectorResumeRva - kAkSelectorRva));
            return EXCEPTION_CONTINUE_EXECUTION;
        }

        FastInt3Hit fastHit{};
        if (FindFastInt3Site(address, fastHit)) {
            if ((fastHit.flags & kFastInt3ZeroUpper) != 0) {
                ClearCurrentThreadYmmValidMaskFast();
                ep->ContextRecord->Rip = static_cast<DWORD64>(address + fastHit.instructionLength);
                CountFastInt3Dispatch(true);
            } else if (fastHit.trampoline) {
                CountFastInt3Dispatch(false);
                ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(fastHit.trampoline);
            } else {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }

        void* directTrampoline = nullptr;
        uint8_t directInstructionLength = 0;
        bool directZeroUpper = false;
        AcquireSRWLockShared(&g_lock);
        auto direct = g_sites.find(address);
        if (direct != g_sites.end() && direct->second.patched &&
            direct->second.int3Only && direct->second.int3Eligible) {
            directTrampoline = direct->second.trampoline;
            directInstructionLength = direct->second.instructionLength;
            directZeroUpper = direct->second.zeroUpperFast != 0;
        }
        ReleaseSRWLockShared(&g_lock);

        if (directTrampoline) {
            InterlockedIncrement(&g_int3JitDispatchHits);
            if (directZeroUpper) {
                ClearCurrentThreadYmmValidMask();
                ep->ContextRecord->Rip = static_cast<DWORD64>(address + directInstructionLength);
            } else {
                ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(directTrampoline);
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }

        const LONG result = HandleTrapBreakpoint(ep);
        if (result != EXCEPTION_CONTINUE_SEARCH) return result;
        if (ep->ExceptionRecord->ExceptionCode != code) return EXCEPTION_CONTINUE_SEARCH;

        const uintptr_t trapAddress = reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress);
        AcquireSRWLockShared(&g_lock);
        auto it = g_sites.find(trapAddress);
        void* trampoline = (it != g_sites.end()) ? it->second.trampoline : nullptr;
        const bool int3Dispatch = (it != g_sites.end()) &&
            (it->second.guardedInt3 != 0 || it->second.int3Only != 0);
        ReleaseSRWLockShared(&g_lock);

        if (!trampoline) return EXCEPTION_CONTINUE_SEARCH;
        if (int3Dispatch) InterlockedIncrement(&g_int3JitDispatchHits);
        ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(trampoline);
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    if (code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR) {
        if (code == EXCEPTION_ACCESS_VIOLATION && BridgeBmiMemoryAccessViolation(ep))
            return EXCEPTION_CONTINUE_EXECUTION;

        uintptr_t site = 0;
        if (InSlabInfo(static_cast<uintptr_t>(ep->ContextRecord->Rip), site)) {
            static volatile LONG count = 0;
            if (InterlockedIncrement(&count) <= 50) {
                const void* faultAddress =
                    ep->ExceptionRecord->NumberParameters >= 2
                    ? reinterpret_cast<void*>(ep->ExceptionRecord->ExceptionInformation[1])
                    : nullptr;
                Log("AV inside translated code: rip=%p addr=%p original site RVA 0x%llX\r\n",
                    reinterpret_cast<void*>(ep->ContextRecord->Rip),
                    faultAddress,
                    static_cast<unsigned long long>(site - g_exeBase));
            }
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }

    if (code != EXCEPTION_ILLEGAL_INSTRUCTION) return EXCEPTION_CONTINUE_SEARCH;

    uintptr_t originalXgetbvSite = 0;
    if (IsSyntheticXgetbvGp(static_cast<uintptr_t>(ep->ContextRecord->Rip), originalXgetbvSite)) {
        ep->ExceptionRecord->ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        ep->ExceptionRecord->ExceptionFlags = 0;
        ep->ExceptionRecord->NumberParameters = 2;
        ep->ExceptionRecord->ExceptionInformation[0] = 0;
        ep->ExceptionRecord->ExceptionInformation[1] = ~static_cast<ULONG_PTR>(0);
        ep->ExceptionRecord->ExceptionAddress = reinterpret_cast<void*>(originalXgetbvSite);
        ep->ContextRecord->Rip = originalXgetbvSite;
        if (InterlockedIncrement(&g_xgetbvGpLogged) <= 32)
            Log("XGETBV #GP -> STATUS_ACCESS_VIOLATION: translated invalid XCR index at %p (params=0,%p)\r\n",
                reinterpret_cast<void*>(originalXgetbvSite), reinterpret_cast<void*>(~static_cast<ULONG_PTR>(0)));
        return EXCEPTION_CONTINUE_SEARCH;
    }

    auto* site = reinterpret_cast<uint8_t*>(ep->ContextRecord->Rip);
    // Fast path: known site. Shared lock only, so threads never serialize on each other here.
    AcquireSRWLockShared(&g_lock);
    if (!g_initialized || !g_emitter) { ReleaseSRWLockShared(&g_lock); return EXCEPTION_CONTINUE_SEARCH; }
    auto it = g_sites.find(reinterpret_cast<uintptr_t>(site));
    if (it != g_sites.end()) {
        void* knownTrampoline = nullptr;
        LONG knownHits = 0;
        if (!*reinterpret_cast<volatile uint8_t*>(&it->second.patched)) {
            knownTrampoline = it->second.trampoline;
            knownHits = InterlockedIncrement(&it->second.hits);
        }
        ReleaseSRWLockShared(&g_lock);
        if (knownTrampoline) {
            CountSuccessfulUdJitDispatch();
            ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(knownTrampoline);
            if (knownHits == static_cast<LONG>(g_promoteHits)) QueueHot(reinterpret_cast<uintptr_t>(site));
        }
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    const bool knownBad = g_failedSites.count(reinterpret_cast<uintptr_t>(site)) != 0;
    ReleaseSRWLockShared(&g_lock);
    if (knownBad) return VehFallback(ep);       // do not retry (and re-log) a translation that already failed

    // Slow path: a new site must be translated (exclusive).
    AcquireSRWLockExclusive(&g_lock);
    if (!g_initialized || !g_emitter) { ReleaseSRWLockExclusive(&g_lock); return EXCEPTION_CONTINUE_SEARCH; }
    auto it2 = g_sites.find(reinterpret_cast<uintptr_t>(site));        // another thread may have just done it
    if (it2 != g_sites.end()) {
        void* tr = it2->second.trampoline;
        ReleaseSRWLockExclusive(&g_lock);
        CountSuccessfulUdJitDispatch();
        ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(tr);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    LogVectorUdOwner(reinterpret_cast<uintptr_t>(site));
    size_t patchLen{};
    void* tramp{};
    size_t trampAlloc{};
    bool ok = false;
    bool queueRetBoundaryElide = false;
    try {
        ok = PatchOne(site, patchLen, tramp, trampAlloc);
    }
    catch (...) {
        SetStatus(ERROR_NOT_ENOUGH_MEMORY, "C++ allocation/translation exception escaped the runtime patch path");
        ok = false;
    }
    if (ok) {
        ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(tramp);
        const auto created = g_sites.find(reinterpret_cast<uintptr_t>(site));
        queueRetBoundaryElide = created != g_sites.end() &&
            created->second.vzeroRetBoundaryElide != 0;
    }
    else {
        try { g_failedSites.insert(reinterpret_cast<uintptr_t>(site)); } catch (...) {}
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (ok && queueRetBoundaryElide) {
        Log("QUEUE VZEROUPPER RET-BOUNDARY: site=%p immediate promotion requested\r\n", site);
        QueueHot(reinterpret_cast<uintptr_t>(site));
    }
    if (ok) {
        CountSuccessfulUdJitDispatch();
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return VehFallback(ep);          // было: return ok ? ... : EXCEPTION_CONTINUE_SEARCH; EXCEPTION_CONTINUE_SEARCH;
}


static bool RestoreAll() noexcept {
    ScopedSrwExclusive codePatchGuard(g_codePatchLock);
    ThreadSet ts;
    if (!SuspendAll(ts)) return false;
    bool all = true;
    for (auto& kv : g_sites) {
        SiteInfo& si = kv.second;
        if (!si.patched && !si.guardedInt3) continue;
        const size_t restoreLength = (si.patched && si.length) ? si.length : 1;
        if (IpInside(ts, kv.first, restoreLength)) { all = false; continue; }
        auto* site = reinterpret_cast<uint8_t*>(kv.first);
        DWORD oldProt{};
        if (!SetMemoryProtection(site, restoreLength, PAGE_EXECUTE_READWRITE, &oldProt)) { all = false; continue; }
        if (si.patched && si.length)
            std::memcpy(site, si.orig, si.length);
        else
            *site = si.orig[0];
        FlushInstructionCache(GetCurrentProcess(), site, restoreLength);
        DWORD ig{}; SetMemoryProtection(site, restoreLength, oldProt, &ig);
        si.patched = 0;
        si.guardedInt3 = 0;
    }
    const uintptr_t akProbe = static_cast<uintptr_t>(
        InterlockedCompareExchange64(&g_akSelectorProbeSite, 0, 0));
    if (akProbe) {
        if (IpInside(ts, akProbe, 1)) {
            all = false;
        } else {
            DWORD oldProtection{};
            auto* probeByte = reinterpret_cast<uint8_t*>(akProbe);
            if (SetMemoryProtection(probeByte, 1, PAGE_EXECUTE_READWRITE, &oldProtection)) {
                *probeByte = g_akSelectorOriginalByte;
                FlushInstructionCache(GetCurrentProcess(), probeByte, 1);
                DWORD ignored{};
                SetMemoryProtection(probeByte, 1, oldProtection, &ignored);
                InterlockedExchange64(&g_akSelectorProbeSite, 0);
            } else {
                all = false;
            }
        }
    }
    return all;     // trampolines stay mapped (slabs are never freed): a thread may still be inside one
}

static void LoadConfig() noexcept {
    wchar_t path[MAX_PATH]{};
    DWORD length = GetModuleFileNameW(g_self, path, MAX_PATH);
    if (!length || length >= MAX_PATH - 12) return;

    while (length && path[length - 1] != L'\\') --length;
    if (length < MAX_PATH) path[length] = L'\0';

    wchar_t ini[MAX_PATH]{};
    wchar_t logPath[MAX_PATH]{};
    lstrcpynW(ini, path, MAX_PATH);
    lstrcpynW(ini + length, L"rcjit.ini", MAX_PATH - length);
    lstrcpynW(logPath, path, MAX_PATH);
    lstrcpynW(logPath + length, L"rcjit.log", MAX_PATH - length);

    g_promoteHits = static_cast<uint32_t>(GetPrivateProfileIntW(L"rcjit", L"PromoteHits", 2, ini));
    g_spoofMode = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"SpoofCpuid", 1, ini));
    g_boostPriority = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"BoostPriority", 0, ini));
    g_udSkip = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"UdSkip", 0, ini));
    g_fmaMode = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"FmaMode", 1, ini));
    g_fastFmaDouble = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"FastFmaDouble", 0, ini));
    g_forceSse2Baseline = GetPrivateProfileIntW(L"rcjit", L"ForceSse2Baseline", 0, ini) != 0;
    g_forceSse3Fallback = GetPrivateProfileIntW(L"rcjit", L"ForceSse3Fallback", 0, ini) != 0;
    g_forceSsse3Fallback = GetPrivateProfileIntW(L"rcjit", L"ForceSsse3Fallback", 0, ini) != 0;
    g_forceSse42Fallback = GetPrivateProfileIntW(L"rcjit", L"ForceSse42Fallback", 0, ini) != 0;
    g_tlsFast = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"TlsFast", 1, ini));
    g_ymmRuntimeTrace = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"YmmRuntimeTrace", 0, ini));
    g_prescan = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"Prescan", 0, ini));
    g_prescanAudioPlugins = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"PrescanAudioPlugins", 1, ini));
    g_elideVZeroUpperAtRet = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"ElideVZeroUpperAtRet", 1, ini)) != 0;
    g_scanModules = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"ScanModules", 1, ini));
    LoadTargetModules(ini);

    {
        wchar_t defaults[512]{};
        lstrcpynW(defaults, g_scanExclude, 512);
        GetPrivateProfileStringW(L"rcjit", L"ScanExclude", defaults, g_scanExclude, 512, ini);
        CharLowerBuffW(g_scanExclude, static_cast<DWORD>(lstrlenW(g_scanExclude)));
    }

    g_inlineHook = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"InlineHookIpfp", 0, ini));
    g_workerEnabled = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"WorkerEnabled", 0, ini));
    g_diagnosticsEnabled = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"Diagnostics", 1, ini));
    g_audioProfile = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"AudioProfile", 1, ini));
    g_akDispatchProbe = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"AkDispatchProbe", 0, ini));
    g_akForceSse = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"AkForceSse", 0, ini));
    LoadForceSseModules(ini);
    g_earlyInstallEnabled = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"EarlyInstall", 0, ini));
    g_mainCpuScan = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"MainCpuScan", 0, ini));
    if (g_forceSse2Baseline) g_mainCpuScan = 1;
    const DWORD mainScanDelay = static_cast<DWORD>(GetPrivateProfileIntW(L"rcjit", L"MainCpuScanDelayMs", 2500, ini));
    g_mainCpuScanDelayMs = std::min<DWORD>(mainScanDelay, 30000u);
    const DWORD mainScanWindow = static_cast<DWORD>(GetPrivateProfileIntW(L"rcjit", L"MainCpuScanWindowMs", 120000, ini));
    g_mainCpuScanWindowMs = std::min<DWORD>(std::max<DWORD>(mainScanWindow, 1000u), 120000u);
    const DWORD mainScanBatch = static_cast<DWORD>(GetPrivateProfileIntW(L"rcjit", L"MainCpuScanBatchPages", 8, ini));
    g_mainCpuScanBatchPages = std::min<DWORD>(std::max<DWORD>(mainScanBatch, 1u), 8u);
    const DWORD fallbackMs = static_cast<DWORD>(GetPrivateProfileIntW(L"rcjit", L"ResumeFallbackMs", 3000, ini));
    g_resumeFallbackMs = (fallbackMs < 250u) ? 250u : ((fallbackMs > 15000u) ? 15000u : fallbackMs);
    g_spoofDlls = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"SpoofDlls", 0, ini));
    g_spoofAvx2 = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"SpoofAvx2", 1, ini));

    {
        wchar_t defaults[256]{};
        lstrcpynW(defaults, g_boostNames, 256);
        GetPrivateProfileStringW(L"rcjit", L"BoostThreads", defaults, g_boostNames, 256, ini);
        CharLowerBuffW(g_boostNames, static_cast<DWORD>(lstrlenW(g_boostNames)));
    }

    {
        wchar_t list[1024]{};
        GetPrivateProfileStringW(L"rcjit", L"SpoofSites", L"", list, 1024, ini);
        g_spoofRvaCount = 0;
        for (wchar_t* current = list; *current && g_spoofRvaCount < 64;) {
            while (*current == L',' || *current == L';' || *current == L' ')
                ++current;
            if (!*current) break;

            wchar_t* end = nullptr;
            const unsigned long value = wcstoul(current, &end, 16);
            if (end == current) break;

            g_spoofRvas[g_spoofRvaCount++] = static_cast<uint32_t>(value);
            current = end;
        }
    }

    if (GetPrivateProfileIntW(L"rcjit", L"Log", 1, ini) != 0 &&
        g_logFile == INVALID_HANDLE_VALUE) {
        g_logFile = CreateFileW(logPath, FILE_APPEND_DATA,
            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL, nullptr);
    }

    LoadSseProfileConfig(ini, path);

    if (g_targetModulesTruncated) {
        Log("target modules: TargetModules value exceeds %zu characters; targeted module list rejected\r\n",
            8191u);
    }
    else if (!g_targetModulesExplicit) {
        Log("target modules: TargetModules not set; legacy PrescanAudioPlugins=%d fallback, count=%zu\r\n",
            g_prescanAudioPlugins, g_targetModules.size());
    }
    else {
        Log("target modules: TargetModules configured, count=%zu\r\n", g_targetModules.size());
    }
    for (const std::wstring& name : g_targetModules)
        Log("target modules:   %ls\r\n", name.c_str());
    Log("VZEROUPPER RET-boundary elision: %d (Win64 ABI optimization)\r\n", g_elideVZeroUpperAtRet);
    Log("Audio profiling: %d (UD-JIT counts, lazy-site hits, per-thread CPU time)\r\n", g_audioProfile);
    Log("Vector #UD owner trace: %d (first non-legacy vector instruction on first real #UD, max=1024)\r\n", g_audioProfile ? 1 : 0);
    Log("AkConvolutionReverb dispatch probe: %d (opt-in; function-pointer wrappers, selector signature-checked)\r\n", g_akDispatchProbe);
    Log("Force-SSE module profiles: count=%zu legacy AkForceSse=%d truncated=%d\r\n",
        g_forceSseModules.size(), g_akForceSse, g_forceSseModulesTruncated ? 1 : 0);
    for (const std::wstring& name : g_forceSseModules)
        Log("Force-SSE module: %ls\r\n", name.c_str());
    if (g_forceSseModulesTruncated)
        Log("Force-SSE warning: ForceSseModules setting exceeded 4095 characters; list rejected\r\n");
    Log("SSE analyzer modules: count=%zu truncated=%d\r\n", g_analyzeSseModules.size(), g_analyzeSseModulesTruncated ? 1 : 0);
    Log("AUTO-SSE translation for AnalyzeSseModules: %d (0 disables background pretranslation; runtime lazy JIT remains active)\r\n",
        g_autoTranslateSseModules ? 1 : 0);
    for (const auto& name : g_analyzeSseModules) Log("SSE analyzer module: %ls\r\n", name.c_str());
    if (g_analyzeSseModulesTruncated) Log("SSE-ANALYZE warning: AnalyzeSseModules exceeds 8191 characters; list rejected\r\n");
    Log("SSE profile directory: %ls\r\n", g_sseProfileDir.c_str());
    Log("Force-SSE JSON profiles: requested=%zu loaded=%zu truncated=%d\r\n",
        g_forceSseProfileFiles.size(), g_jsonForceSseProfiles.size(), g_forceSseProfilesTruncated ? 1 : 0);
    for (const auto& file : g_forceSseProfileFiles) Log("Force-SSE JSON requested: %ls\r\n", file.c_str());
    for (const auto& profile : g_jsonForceSseProfiles)
        Log("Force-SSE JSON loaded: file=%ls target=%ls module=%ls patches=%zu\r\n",
            profile.fileName.c_str(), profile.mainExecutable ? L"main-executable" : L"module",
            profile.moduleName.c_str(), profile.patches.size());
    if (g_forceSseProfilesTruncated) Log("FORCE-SSE warning: ForceSseProfiles exceeds 8191 characters; list rejected\r\n");
    g_boostUnnamedHotThread = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"BoostUnnamedHotThread", 0, ini));
    Log("Unnamed hot-thread boost: %d (opt-in, Wwise module required, >=80%% CPU for 2 samples, ABOVE_NORMAL cap)\r\n",
        g_boostUnnamedHotThread);
    Log("Promotion settings: PromoteHits=%u BoostPriority=%d BoostThreads=%ls\r\n",
        static_cast<unsigned>(g_promoteHits), g_boostPriority, g_boostNames);
}


} // namespace rcjit

BOOL WINAPI RuntimeCompatJIT_Initialize(void) {
    AcquireSRWLockExclusive(&rcjit::g_lock);
    if (rcjit::g_initialized) {
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return TRUE;
    }

    rcjit::LoadConfig();

    HMODULE mainImage = GetModuleHandleW(nullptr);
    rcjit::g_exeBase = reinterpret_cast<uintptr_t>(mainImage);
    rcjit::Log("main EXE base=%p\r\n", mainImage);
    if (mainImage && !rcjit::g_analyzeSseModules.empty())
        rcjit::QueueConfiguredSseAnalyses(mainImage);
    if (rcjit::HasMainExecutableSseProfile()) {
        if (!rcjit::ApplyMainExecutableSseProfile(mainImage))
            rcjit::Log("FORCE-SSE EXE profile: configured profile was not applied; inspect preceding validation messages\r\n");
    }
    rcjit::Log("FMA config: FmaMode=%d FastFmaDouble=%d (FastFmaDouble=1 uses non-fused packed-double arithmetic)\r\n",
        rcjit::g_fmaMode, rcjit::g_fastFmaDouble);
    if (rcjit::g_forceSse3Fallback)
        rcjit::Log("ForceSse3Fallback=1: SSE3 VEX instructions must use the VEH software fallback; this is a test-only override\r\n");
    if (rcjit::g_forceSse42Fallback)
        rcjit::Log("ForceSse42Fallback=1: SSE4.2 VEX string-compare instructions must use the VEH software fallback; this is a test-only override\r\n");
    if (!rcjit::g_spoofDlls)
        rcjit::Log("DLL CPUID/XGETBV spoof traps disabled: SpoofDlls=0; unsupported BMI sites are pretranslated\r\n");

    const DWORD initTid = GetCurrentThreadId();
    InterlockedExchange(&rcjit::g_initThreadId, static_cast<LONG>(initTid));
    InterlockedExchange(&rcjit::g_ymmTraceRemaining,
        rcjit::g_ymmRuntimeTrace ? rcjit::kYmmRuntimeTraceLimit : 0);
    InterlockedExchange(&rcjit::g_ymmTraceSequence, 0);

    rcjit::g_hostAvx = false;
    rcjit::g_hostAvx2 = false;
    rcjit::g_hostFma = false;
    rcjit::g_hostF16c = false;
    rcjit::g_hostBmi1 = false;
    rcjit::g_hostBmi2 = false;
    rcjit::g_hostMovbe = false;

    {
        int registers[4]{};
        __cpuid(registers, 1);
        const uint32_t leaf1Ecx = static_cast<uint32_t>(registers[2]);
        const bool cpuidAvx = (leaf1Ecx & (1u << 28)) != 0;
        const bool osxsave = (leaf1Ecx & (1u << 27)) != 0;
        rcjit::g_hostSse3 = (leaf1Ecx & (1u << 0)) != 0;
        rcjit::g_hostSsse3 = (leaf1Ecx & (1u << 9)) != 0;
        rcjit::g_hostSse41 = (leaf1Ecx & (1u << 19)) != 0;
        rcjit::g_hostSse42 = (leaf1Ecx & (1u << 20)) != 0;
        rcjit::g_hostClmul = (leaf1Ecx & (1u << 1)) != 0;
        rcjit::g_hostMovbe = (leaf1Ecx & (1u << 22)) != 0;
        rcjit::g_hostAes = (leaf1Ecx & (1u << 25)) != 0;
        const bool osAvxEnabled = IsProcessorFeaturePresent(PF_AVX_INSTRUCTIONS_AVAILABLE) != FALSE;
        rcjit::g_hostAvx = cpuidAvx && osxsave && osAvxEnabled;
        rcjit::g_hostFma = rcjit::g_hostAvx && (leaf1Ecx & (1u << 12)) != 0;
        rcjit::g_hostF16c = rcjit::g_hostAvx && (leaf1Ecx & (1u << 29)) != 0;

        __cpuid(registers, 0);
        const uint32_t maxBasicLeaf = static_cast<uint32_t>(registers[0]);
        if (maxBasicLeaf >= 7) {
            __cpuidex(registers, 7, 0);
            const uint32_t leaf7Ebx = static_cast<uint32_t>(registers[1]);
            rcjit::g_hostBmi1 = (leaf7Ebx & (1u << 3)) != 0;
            rcjit::g_hostAvx2 = rcjit::g_hostAvx && (leaf7Ebx & (1u << 5)) != 0;
            rcjit::g_hostBmi2 = (leaf7Ebx & (1u << 8)) != 0;
        }

        __cpuid(registers, static_cast<int>(0x80000000u));
        const uint32_t maxExtendedLeaf = static_cast<uint32_t>(registers[0]);
        if (maxExtendedLeaf >= 0x80000001u) {
            __cpuid(registers, static_cast<int>(0x80000001u));
            rcjit::g_hostLzcnt = (static_cast<uint32_t>(registers[2]) & (1u << 5)) != 0;
        }
    }

    rcjit::Log("RuntimeCompatJIT host features: SSE3=%d SSSE3=%d SSE4.1=%d SSE4.2=%d AVX=%d AVX2=%d FMA=%d F16C=%d BMI1=%d BMI2=%d MOVBE=%d LZCNT=%d AES=%d PCLMUL=%d\r\n",
        rcjit::g_hostSse3 ? 1 : 0, rcjit::g_hostSsse3 ? 1 : 0,
        rcjit::g_hostSse41 ? 1 : 0, rcjit::g_hostSse42 ? 1 : 0,
        rcjit::g_hostAvx ? 1 : 0, rcjit::g_hostAvx2 ? 1 : 0,
        rcjit::g_hostFma ? 1 : 0, rcjit::g_hostF16c ? 1 : 0,
        rcjit::g_hostBmi1 ? 1 : 0, rcjit::g_hostBmi2 ? 1 : 0,
        rcjit::g_hostMovbe ? 1 : 0, rcjit::g_hostLzcnt ? 1 : 0,
        rcjit::g_hostAes ? 1 : 0, rcjit::g_hostClmul ? 1 : 0);
    const char* hostVectorTier = rcjit::g_hostAvx2 ? "AVX2" :
        (rcjit::g_hostAvx ? "AVX1" :
        (rcjit::g_hostSse42 ? "SSE4.2" :
        (rcjit::g_hostSse41 ? "SSE4.1" :
        (rcjit::g_hostSsse3 ? "SSSE3" :
        (rcjit::g_hostSse3 ? "SSE3" : "SSE2")))));
    rcjit::Log("RuntimeCompatJIT host vector tier: %s\r\n", hostVectorTier);
    rcjit::Log("ForceSse2Baseline=%d (test-only: block non-SSE2 host lowerings; raw CPUID/Windows feature reporting is unchanged)\r\n",
        rcjit::g_forceSse2Baseline ? 1 : 0);
    rcjit::Log("RuntimeCompatJIT effective lowering tier: %s\r\n",
        rcjit::g_forceSse2Baseline ? "SSE2 (forced test profile)" : "physical host feature gates");
    if (rcjit::g_forceSse2Baseline)
        rcjit::Log("ForceSse2Baseline: main executable TZCNT/LZCNT trap scan forced on (MainCpuScan=1)\r\n");
    rcjit::Log("SSE3 fallback test override: %d (1=do not emit SSE3 lowerings; VEX sites must reach VEH fallback)\r\n",
        rcjit::g_forceSse3Fallback ? 1 : 0);
    rcjit::Log("SSSE3 fallback test override: %d (1=do not emit SSSE3 lowerings; VEX sites must reach VEH fallback)\r\n",
        rcjit::g_forceSsse3Fallback ? 1 : 0);
    rcjit::Log("SSE4.2 string-compare fallback test override: %d (1=do not emit PCMP string lowerings; VEX sites must reach VEH fallback)\r\n",
        rcjit::g_forceSse42Fallback ? 1 : 0);
    rcjit::Log("RuntimeCompatJIT dispatch: native instructions are left untouched; unsupported AVX-family instructions use the existing emitter/fallback path\r\n");

    if (rcjit::g_tlsFast) {
        const DWORD index = TlsAlloc();
        if (index < 64)
            rcjit::g_tlsIdx = index;
        else if (index != TLS_OUT_OF_INDEXES)
            TlsFree(index);
    }

    if (HMODULE advapi = LoadLibraryW(L"advapi32.dll")) {
        rcjit::g_rtlGenRandom =
            reinterpret_cast<rcjit::RtlGenRandom_t>(GetProcAddress(advapi, "SystemFunction036"));
    }

    rcjit::g_ymmShadowAllocation = VirtualAlloc(nullptr,
        rcjit::kRuntimeAllocationBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!rcjit::g_ymmShadowAllocation) {
        rcjit::SetStatus(GetLastError(), "could not allocate per-thread YMM-high shadow memory");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }

    rcjit::g_emitter = new (std::nothrow) rcjit::RuntimeEmitter(
        reinterpret_cast<uint64_t>(rcjit::g_ymmShadowAllocation));
    if (!rcjit::g_emitter) {
        VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
        rcjit::g_ymmShadowAllocation = nullptr;
        rcjit::SetStatus(ERROR_NOT_ENOUGH_MEMORY, "could not allocate runtime instruction emitter");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }

    if (!rcjit::g_emitter->InstallFmaHelper()) {
        delete rcjit::g_emitter;
        rcjit::g_emitter = nullptr;
        VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
        rcjit::g_ymmShadowAllocation = nullptr;
        rcjit::SetStatus(GetLastError(), "could not install software FMA helper in runtime memory");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }

    for (auto& slab : rcjit::g_slabs)
        rcjit::RegisterSlabUnwind(&slab);

    if (rcjit::InitializeBmiAvRelayReadStub()) {
        rcjit::Log("BMI-AV stack-adjusting leaf relay ready: allocation=%p entry=%p\r\n",
            rcjit::g_bmiAvRelayAllocation, rcjit::g_bmiAvRelayReadStub);
    } else {
        rcjit::Log("warning: BMI-AV leaf relay allocation failed; BMI memory AV relay unavailable\r\n");
    }

    rcjit::g_veh = AddVectoredExceptionHandler(1, rcjit::VehHandler);
    if (!rcjit::g_veh) {
        delete rcjit::g_emitter;
        rcjit::g_emitter = nullptr;
        VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
        rcjit::g_ymmShadowAllocation = nullptr;
        rcjit::SetStatus(GetLastError(), "AddVectoredExceptionHandler failed");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }

    rcjit::g_prevUef = SetUnhandledExceptionFilter(rcjit::CrashFilter);
    rcjit::g_initialized = true;
    rcjit::SetStatus(ERROR_SUCCESS,
        "RuntimeCompatJIT initialized; lazy AVX/AVX2/FMA/F16C/BMI translation enabled");
    ReleaseSRWLockExclusive(&rcjit::g_lock);

    InterlockedExchange(&rcjit::g_stopWorker, 0);
    if (!rcjit::g_hotEvent)
        rcjit::g_hotEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!rcjit::g_moduleEvent)
        rcjit::g_moduleEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!rcjit::g_resumeEvent)
        rcjit::g_resumeEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);

    if (rcjit::g_earlyInstallEnabled)
        rcjit::EarlyInstall();

    if (rcjit::ModuleQueueEnabled())
        rcjit::RegisterModuleNotifications();

    rcjit::g_promotionWorker = CreateThread(nullptr, 0, rcjit::PromotionMain, nullptr, 0, nullptr);
    if (!rcjit::g_promotionWorker)
        rcjit::Log("warning: PromotionMain thread creation failed error=%lu\r\n", static_cast<unsigned long>(GetLastError()));

    if (rcjit::g_workerEnabled) {
        rcjit::g_worker = CreateThread(nullptr, 0, rcjit::WorkerMain, nullptr, 0, nullptr);
        if (!rcjit::g_worker)
            rcjit::Log("warning: WorkerMain thread creation failed error=%lu\r\n", static_cast<unsigned long>(GetLastError()));
    } else {
        rcjit::g_worker = nullptr;
    }

    if (!rcjit::g_workerEnabled && (rcjit::g_diagnosticsEnabled || rcjit::ModuleQueueEnabled())) {
        rcjit::g_diagnosticsThread =
            CreateThread(nullptr, 0, rcjit::DiagnosticsMain, nullptr, 0, nullptr);
        if (!rcjit::g_diagnosticsThread)
            rcjit::Log("warning: module/diagnostics worker creation failed error=%lu\r\n", static_cast<unsigned long>(GetLastError()));
    }

    if (rcjit::g_mainCpuScan || rcjit::g_inlineHook) {
        rcjit::g_startupThread = CreateThread(nullptr, 0, rcjit::StartupMain, nullptr, 0, nullptr);
        if (!rcjit::g_startupThread)
            rcjit::Log("warning: StartupMain thread creation failed error=%lu\r\n", static_cast<unsigned long>(GetLastError()));
    }

    return TRUE;
}


extern "C" __declspec(dllexport) BOOL WINAPI RuntimeCompatJIT_PrepareResume(void) {
    if (!rcjit::g_initialized) return FALSE;
    rcjit::Log("pre-resume preparation complete; main EXE CPU scan deferred until after resume\r\n");
    return TRUE;
}


extern "C" __declspec(dllexport) BOOL WINAPI RuntimeCompatJIT_NotifyResumed(void) {
    if (!rcjit::g_initialized || !rcjit::g_resumeEvent) return FALSE;
    SetEvent(rcjit::g_resumeEvent);
    rcjit::Log("resume notification received from injector\r\n");
    return TRUE;
}


BOOL WINAPI RuntimeCompatJIT_Shutdown(void) {
    rcjit::UnregisterModuleNotifications();
    InterlockedExchange(&rcjit::g_stopWorker, 1);
    if (rcjit::g_resumeEvent) SetEvent(rcjit::g_resumeEvent);
    if (rcjit::g_hotEvent) SetEvent(rcjit::g_hotEvent);
    if (rcjit::g_moduleEvent) SetEvent(rcjit::g_moduleEvent);
    if (rcjit::g_worker) { WaitForSingleObject(rcjit::g_worker, INFINITE); CloseHandle(rcjit::g_worker); rcjit::g_worker = nullptr; }
    if (rcjit::g_promotionWorker) { WaitForSingleObject(rcjit::g_promotionWorker, INFINITE); CloseHandle(rcjit::g_promotionWorker); rcjit::g_promotionWorker = nullptr; }
    if (rcjit::g_startupThread) { WaitForSingleObject(rcjit::g_startupThread, INFINITE); CloseHandle(rcjit::g_startupThread); rcjit::g_startupThread = nullptr; }
    if (rcjit::g_diagnosticsThread) {
        WaitForSingleObject(rcjit::g_diagnosticsThread, INFINITE);
        CloseHandle(rcjit::g_diagnosticsThread);
        rcjit::g_diagnosticsThread = nullptr;
    }
    AcquireSRWLockExclusive(&rcjit::g_lock);
    if (!rcjit::g_initialized) {
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return TRUE;
    }
    if (!rcjit::RestoreAll()) {
        rcjit::SetStatus(ERROR_BUSY, "shutdown aborted: one or more runtime patches could not be safely restored");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }
    rcjit::RestoreTraps();
    rcjit::g_failedSites.clear();
    rcjit::g_doneMods.clear(); { rcjit::ScopedSrwExclusive cacheGuard(rcjit::g_funcCacheLock); rcjit::g_funcCache.clear(); }
    AcquireSRWLockExclusive(&rcjit::g_trapLock); rcjit::g_scannedPages.clear(); ReleaseSRWLockExclusive(&rcjit::g_trapLock);
    AcquireSRWLockExclusive(&rcjit::g_modLock);
    rcjit::g_pendingMods.clear(); rcjit::g_unloadedMods.clear();
    ReleaseSRWLockExclusive(&rcjit::g_modLock);
    if (rcjit::g_tlsIdx != TLS_OUT_OF_INDEXES) { TlsFree(rcjit::g_tlsIdx); rcjit::g_tlsIdx = TLS_OUT_OF_INDEXES; }
    if (rcjit::g_hotEvent) { CloseHandle(rcjit::g_hotEvent); rcjit::g_hotEvent = nullptr; }
    if (rcjit::g_moduleEvent) { CloseHandle(rcjit::g_moduleEvent); rcjit::g_moduleEvent = nullptr; }
    if (rcjit::g_resumeEvent) { CloseHandle(rcjit::g_resumeEvent); rcjit::g_resumeEvent = nullptr; }
    rcjit::g_sites.clear();
    rcjit::ClearFastInt3Sites();
    AcquireSRWLockExclusive(&rcjit::g_hotLock); rcjit::g_hot.clear(); ReleaseSRWLockExclusive(&rcjit::g_hotLock);
    if (rcjit::g_veh) RemoveVectoredExceptionHandler(rcjit::g_veh);
    rcjit::g_veh = nullptr;
    rcjit::UnhookAll();

    // Снятие таблиц SEH-раскрутки для всех выделенных слэбов
    for (auto& sl : rcjit::g_slabs) {
        if (sl.base) {
            auto* hdr = reinterpret_cast<rcjit::SlabUnwindHeader*>(sl.base);
            RtlDeleteFunctionTable(&hdr->rf);
        }
    }

    delete rcjit::g_emitter; rcjit::g_emitter = nullptr;
    if (rcjit::g_ymmShadowAllocation) VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
    rcjit::g_ymmShadowAllocation = nullptr;
    rcjit::g_initialized = false;
    rcjit::SetStatus(ERROR_SUCCESS, "RuntimeCompatJIT shut down; original code restored");
    ReleaseSRWLockExclusive(&rcjit::g_lock);
    return TRUE;
}


BOOL WINAPI RuntimeCompatJIT_GetStatus(RCJIT_STATUS* s) {
    if (!s || s->size < sizeof(RCJIT_STATUS)) return FALSE;
    AcquireSRWLockShared(&rcjit::g_lock);
    s->initialized = rcjit::g_initialized ? TRUE : FALSE;
    s->patched_sites = static_cast<DWORD>(rcjit::g_sites.size());
    s->unsupported_sites = static_cast<DWORD>(InterlockedCompareExchange(&rcjit::g_unsupported, 0, 0));
    s->last_error = static_cast<DWORD>(InterlockedCompareExchange(&rcjit::g_lastError, 0, 0));
    strncpy_s(s->last_message, rcjit::g_lastMessage, _TRUNCATE);
    ReleaseSRWLockShared(&rcjit::g_lock);
    return TRUE;
}

extern "C" __declspec(dllexport) BOOL WINAPI RuntimeCompatJIT_ForceTranslateF16C(void* instructionAddress) {
    if (!instructionAddress) return FALSE;

    const uintptr_t target = reinterpret_cast<uintptr_t>(instructionAddress);
    size_t patchLength = 0;
    void* trampoline = nullptr;
    size_t trampolineBytes = 0;
    bool queued = false;

    AcquireSRWLockExclusive(&rcjit::g_lock);
    if (!rcjit::g_initialized || !rcjit::g_emitter) {
        rcjit::SetStatus(ERROR_INVALID_STATE, "forced F16C translation requested before RuntimeCompatJIT initialization");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }

    const size_t readable = rcjit::ReadableSpan(reinterpret_cast<const uint8_t*>(target), rcjit::kMaxInstruction);
    ZydisDecodedInstruction decoded{};
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
    if (!readable || !rcjit::DecodeAt(reinterpret_cast<const uint8_t*>(target), readable, decoded, operands)) {
        rcjit::SetStatus(ERROR_BAD_FORMAT, "forced F16C target could not be decoded");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }
    if (decoded.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX ||
        (decoded.mnemonic != ZYDIS_MNEMONIC_VCVTPS2PH && decoded.mnemonic != ZYDIS_MNEMONIC_VCVTPH2PS)) {
        rcjit::SetStatus(ERROR_NOT_SUPPORTED, "forced target is not a VEX F16C conversion instruction");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }

    auto existing = rcjit::g_sites.find(target);
    if (existing != rcjit::g_sites.end()) {
        if (existing->second.length < rcjit::kPatchMin) {
            rcjit::SetStatus(ERROR_NOT_SUPPORTED, "existing F16C translation is lazy-only and cannot be force-patched safely");
            ReleaseSRWLockExclusive(&rcjit::g_lock);
            return FALSE;
        }
        if (!existing->second.patched) {
            rcjit::QueueHot(target);
            queued = true;
        }
    } else {
        bool ok = false;
        try {
            ok = rcjit::PatchOne(reinterpret_cast<uint8_t*>(target), patchLength, trampoline, trampolineBytes);
        } catch (...) {
            rcjit::SetStatus(ERROR_NOT_ENOUGH_MEMORY, "exception while building forced F16C translation");
            ok = false;
        }
        if (!ok) {
            rcjit::Log("FORCE F16C FAILED: site=%p mnemonic=%s error=%ld message=%s\r\n",
                instructionAddress, ZydisMnemonicGetString(decoded.mnemonic),
                static_cast<long>(InterlockedCompareExchange(&rcjit::g_lastError, 0, 0)), rcjit::g_lastMessage);
            ReleaseSRWLockExclusive(&rcjit::g_lock);
            return FALSE;
        }
        auto created = rcjit::g_sites.find(target);
        if (created == rcjit::g_sites.end() || created->second.length < rcjit::kPatchMin) {
            rcjit::SetStatus(ERROR_NOT_SUPPORTED, "F16C instruction translated but a permanent single-site JMP patch was not safe");
            ReleaseSRWLockExclusive(&rcjit::g_lock);
            return FALSE;
        }
        rcjit::QueueHot(target);
        queued = true;
    }

    const uintptr_t exeBase = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    const uintptr_t rva = target >= exeBase ? target - exeBase : target;
    rcjit::Log("FORCE F16C REQUEST: site=%p rva=0x%llX mnemonic=%s len=%u queued=%u\r\n",
        instructionAddress, static_cast<unsigned long long>(rva), ZydisMnemonicGetString(decoded.mnemonic),
        static_cast<unsigned>(decoded.length), queued ? 1u : 0u);
    ReleaseSRWLockExclusive(&rcjit::g_lock);

    bool patched = false;
bool int3Only = false;

const ULONGLONG waitStart = GetTickCount64();
const ULONGLONG waitDeadline = waitStart + 15000ULL;

for (;;) {
    if (!rcjit::g_promotionWorker)
        rcjit::PromoteHotSites();

    AcquireSRWLockShared(&rcjit::g_lock);

    auto installed = rcjit::g_sites.find(target);

    patched = installed != rcjit::g_sites.end() &&
              installed->second.patched != 0;

    int3Only = installed != rcjit::g_sites.end() &&
               installed->second.int3Only != 0;

    ReleaseSRWLockShared(&rcjit::g_lock);

    if (patched || !queued)
        break;

    if (GetTickCount64() >= waitDeadline)
        break;

    Sleep(2);
}

if (!patched) {
    rcjit::Log("FORCE F16C WAIT TIMEOUT: site=%p waited=%llu ms\r\n",
        instructionAddress,
        static_cast<unsigned long long>(GetTickCount64() - waitStart));
}

    if (!patched || int3Only) {
        rcjit::SetStatus(ERROR_WRITE_FAULT, "forced F16C translation was built but a permanent JMP was not installed");
        rcjit::Log("FORCE F16C NOT INSTALLED: site=%p patched=%u int3Only=%u\r\n",
            instructionAddress, patched ? 1u : 0u, int3Only ? 1u : 0u);
        return FALSE;
    }

    rcjit::Log("FORCE F16C INSTALLED: site=%p rva=0x%llX mnemonic=%s\r\n",
        instructionAddress, static_cast<unsigned long long>(rva), ZydisMnemonicGetString(decoded.mnemonic));
    rcjit::SetStatus(ERROR_SUCCESS, "one F16C conversion instruction was force-translated through the SSE2 emitter");
    return TRUE;
}


BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        rcjit::g_self = instance;
        DisableThreadLibraryCalls(instance); //Только для инжектора exe
        // ВАЖНО: НЕ вызываем RuntimeCompatJIT_Initialize() здесь.
        //
        // DllMain выполняется под loader lock. RuntimeCompatJIT_Initialize делает
        // вещи, которые под этой блокировкой делать нельзя:
        //   - CreateThread (worker + пометка потока);
        //   - AddVectoredExceptionHandler;
        //   - VirtualProtect + запись в IAT процесса;
        //   - VirtualProtect + запись 0xCC в код (.text);
        //   - VirtualAlloc + memcpy в 37 МБ региона.
        // Это даёт дедлоки, а при FreeLibrary — падение worker-потока
        // (его код уже выгружен), что и убивает процесс-инжектор.
        //
        // RuntimeCompatJIT_Initialize вызывается ЯВНО инжектором через
        // CreateRemoteThread после LoadLibrary (см. RemoteCallInitialize),
        // когда loader lock уже отпущен. При статическом импорте DLL нужно
        // так же вызвать RuntimeCompatJIT_Initialize() вручную.
    }
    return TRUE;
}











//Так была раньше 
//BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
//if (reason == DLL_PROCESS_ATTACH) { rcjit::g_self = instance; DisableThreadLibraryCalls(instance); }
//return TRUE;
//}


