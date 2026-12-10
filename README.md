# RuntimeCompatJIT

**RuntimeCompatJIT** — экспериментальный runtime-слой совместимости для Windows x64. Проект анализирует выбранные PE-модули, находит поддерживаемые инструкции VEX/AVX-family и может заранее передавать их существующему JIT-транслятору для выполнения на хосте, где соответствующая нативная возможность недоступна.

Основная цель проекта — исследовать и расширять запуск программ, использующих AVX/AVX2 и отдельные расширения x86, на системах с более низким доступным уровнем SIMD. Это не универсальный эмулятор x86 и не гарантия запуска любой игры или приложения: трансляция разрешается только для инструкций, которые распознаются текущим decoder/support gate и имеют реализованный путь в runtime.

> **Статус:** контрольный набор RuntimeCompatJIT Stage 10A–10E прошёл на тестовой Windows x64-системе. Подробные результаты и ограничения приведены ниже. Успешный тестовый набор не означает полной совместимости со всеми AVX-инструкциями, всеми приложениями или всеми CPU.

---

## Содержание

- [Возможности](#возможности)
- [Как это работает](#как-это-работает)
- [Поддерживаемые уровни и ограничения](#поддерживаемые-уровни-и-ограничения)
- [Проверенная тестовая конфигурация](#проверенная-тестовая-конфигурация)
- [Требования](#требования)
- [Зависимости](#зависимости)
- [Сборка RuntimeCompatJIT](#сборка-runtimecompatjit)
- [Установка и запуск](#установка-и-запуск)
- [Настройка rcjitini](#настройка-rcjitini)
- [Настройка RCJITInject](#настройка-rcjitinject)
- [Проверка Stage 10A–10E](#проверка-stage-10a10e)
- [Анализ rcjitlog](#анализ-rcjitlog)
- [Диагностика проблем](#диагностика-проблем)
- [Ограничения и безопасность](#ограничения-и-безопасность)
- [Результаты регрессионного прогона](#результаты-регрессионного-прогона)
- [Структура репозитория](#структура-репозитория)
- [Лицензия](#лицензия)

---

## Возможности

Текущая кодовая база содержит следующие компоненты и механизмы:

- Декодирование x86-64 инструкций с помощью **Zydis**.
- Генерация машинного кода и trampoline-последовательностей с помощью **AsmJit**.
- Проверка инструкций через runtime support gate до установки патча.
- Предварительное сканирование указанных EXE/DLL-модулей через `AnalyzeSseModules`.
- Автоматическая предварительная трансляция разрешённых участков при `AutoTranslateSseModules=1`.
- Установка runtime detour/JMP и переход к сгенерированному trampoline.
- Отдельная обработка некоторых инструкций, которые нельзя маршрутизировать как обычные AVX-инструкции, включая BMI1/BMI2, TZCNT/LZCNT и MOVBE.
- Диагностический журнал `rcjit.log`, инвентаризация кандидатов и отчёты анализатора.
- Два варианта интеграции: явная инжекция через `RCJITInject` и локальный `version.dll` proxy для соответствующего сценария запуска.

### Что не следует считать возможностью проекта

RuntimeCompatJIT не обещает:

- автоматическую трансляцию каждой инструкции AVX/AVX2;
- поддержку AVX-512/EVEX или XOP;
- корректную работу с любым бинарным файлом без предварительной проверки;
- автоматическое создание доказанно эквивалентного SSE-алгоритма для произвольного машинного кода;
- полноценную эмуляцию всех функций CPU, ОС или всех XState API.

Если инструкция не проходит support gate или у транслятора нет соответствующей реализации, она не должна вслепую патчиться как поддерживаемая.

---

## Как это работает

Упрощённая последовательность для автоматической трансляции:

1. Пользователь перечисляет целевые модули в `AnalyzeSseModules`.
2. Анализатор отображает PE-образ и сканирует исполняемые секции без выполнения содержимого файла. Диагностические отчёты могут сохраняться как `*.analysis.json` и `*.candidate.json`.
3. После загрузки целевого DLL или обработки основного EXE runtime получает его образ в памяти и выполняет targeted pre-scan.
4. Decoder и `IsSupportedRuntimeTarget` определяют, какие инструкции разрешено передавать в текущий emitter.
5. Для поддерживаемых участков готовятся trampoline и записи отложенной установки патчей.
6. `PromoteHotSites` выполняет продвижение подготовленных участков и устанавливает detour/JMP.
7. Строка `AUTO-SSE prescan complete` обозначает завершение предварительной обработки модуля; тестовые harness-программы ждут этого состояния до запуска машинных инструкций.

### Синхронизация Prescan/Promote

В текущем проверенном исходнике сохранено исправление `PRESCAN_RACEFIX`:

- `PrescanModule` удерживает общий `g_promoteLock` во время сканирования и подготовки trampoline;
- `PromoteHotSites` и связанные операции используют ту же синхронизацию;
- после подготовки сайтов lock освобождается, затем синхронно вызывается `PromoteHotSites()`;
- `AUTO-SSE prescan complete` записывается только после завершения этой операции.

Это устраняет гонку, при которой параллельный promotion мог изменить байты модуля, пока prescan ещё обрабатывал соседний адрес. Перекрывающиеся участки отбрасываются штатным механизмом `coveredUntil`. Поэтому отдельные сообщения `PROMOTE SKIP OVERLAP` сами по себе не являются ошибкой.

### Offline-анализ и runtime-трансляция — разные вещи

`*.analysis.json` и `*.candidate.json` — диагностические артефакты анализатора. Сам по себе candidate-файл не является готовым профилем и автоматически не превращается в проверенную замену алгоритма. Механизм `ForceSseProfiles` остаётся отдельной возможностью для вручную проверенных профилей.

---

## Поддерживаемые уровни и ограничения

### AVX / AVX2

RuntimeCompatJIT содержит emitter-пути для ряда VEX-инструкций. Реально поддерживаемый набор зависит от текущей реализации, host SSE baseline и проверки каждого конкретного opcode/формы операндов.

Stage 10A–10C проверяют арифметические, логические, shuffle/permute, convert, broadcast, move и memory-операции AVX1/AVX2, а также некоторые состояния регистров и MXCSR.

### FMA3

Для FMA3 реализован отдельный программный путь. Для bit-exact тестирования fused-результата используется `FmaMode=0`. Режим `FmaMode=1` в текущей конфигурации является быстрым путём для некоторых операций и не гарантирует fused-результат, идентичный `std::fma`.

### F16C

Проверяются преобразования half-float/float, register и memory формы, XMM/YMM формы, фиксированные режимы округления и использование текущего MXCSR.

### BMI1 / BMI2 / TZCNT / LZCNT

BMI1/BMI2 кодируются через VEX, но сами по себе не требуют включённого AVX OS-state. Поэтому их нельзя автоматически классифицировать как обычные AVX-инструкции только по VEX-префиксу: для них применяется отдельная маршрутизация по CPUID BMI1/BMI2.

TZCNT/LZCNT обрабатываются отдельным trap-путём. Для 16-битных форм важна корректная обработка префиксов, в том числе `66 F3 REX.X`. BMI relay учитывает unwind-информацию Windows x64 через `RtlLookupFunctionEntry` / `RtlVirtualUnwind`, а не полагается на фиксированное смещение стека.

### MOVBE

MOVBE использует legacy encoding и отдельную проверку CPUID.1:ECX[22]. Stage 10E проверяет 16-, 32- и 64-битные загрузки/сохранения, в том числе невыровненные адреса.

### Что пока вне подтверждённого охвата

- EVEX / AVX-512 не входят в проверенный путь Stage 10A–10E; EVEX намеренно не допускается обычным runtime support gate.
- XOP не рекламируется как поддерживаемая возможность.
- Gather использует специализированный путь и не должен автоматически рассматриваться как обычная scalar-VEX трансляция.
- AES и PCLMUL в текущем источнике маршрутизируются по реальным host feature bits, поскольку соответствующие операции не переводятся тем же программным путём.
- Полная согласованность всех Windows XState API, `XGETBV`, CPUID и thread-enabled XState требует отдельной проверки. Stage 10A–10E не следует трактовать как полную сертификацию XState/AVX-512 контракта.

---

## Проверенная тестовая конфигурация

Регрессионные прогоны Stage 10A–10E выполнялись на Windows x64 через `RCJITInject` с профилем, соответствующим следующей конфигурации:

| Параметр | Значение |
|---|---:|
| CPUID XSAVE | 1 |
| CPUID OSXSAVE | 0 |
| CPUID AVX | 1 |
| CPUID AVX2 | 0 |
| CPUID SSE4.2 | 1 |
| `IsProcessorFeaturePresent(PF_AVX=39)` | 0 |
| `IsProcessorFeaturePresent(PF_AVX2=40)` | 0 |
| Runtime native AVX / AVX2 | 0 / 0 |
| Runtime native FMA / F16C | 0 / 0 |
| Runtime native BMI1 / BMI2 | 0 / 0 |
| Runtime native MOVBE / LZCNT | 0 / 0 |

Профиль тестировался на Intel Xeon E5-2650 v2. Это reference-профиль проекта, а не утверждение, что результаты автоматически переносятся на любую другую модель CPU, Windows build или SSE baseline.

Важно различать физический CPUID и доступное ОС состояние: CPU может сообщать `AVX=1`, но при `OSXSAVE=0` и `PF_AVX=0` Windows не разрешает обычное AVX-выполнение в тестируемом процессе. Именно такой профиль нужен для проверки маршрутизации через RuntimeCompatJIT.

---

## Требования

### Для сборки runtime DLL

- Windows x64.
- Visual Studio 2026 / MSVC x64 toolchain (именно эта версия использовалась для текущей серии тестов).
- CMake **3.20 или новее**.
- Git for Windows — если зависимости загружаются через CMake FetchContent.
- C++17 toolchain.
- Windows SDK, поставляемый с Visual Studio.

### Для сборки тестовых пакетов Stage 10

Нужны утилиты из **x64 Native Tools Command Prompt for VS 2026**:

- `cl.exe`;
- `link.exe`;
- `ml64.exe`;
- `dumpbin.exe`.

Тестовые MASM-stub DLL и harness-программы собираются отдельными `BUILD_STAGE10*.bat`. Harness компилируется с SSE2-профилем, а AVX/BMI/MOVBE машинный код находится в отдельной тестовой DLL.

---

## Зависимости

Текущий CMake-проект рассчитан на следующие версии:

| Зависимость | Версия |
|---|---|
| AsmJit | commit `1da9e4d` |
| Zydis | `v4.1.1` |
| Zycore | `v1.5.0` |

Не подменяйте эти версии произвольными `master`/latest без отдельной проверки API и повторной сборки тестов.

CMakeLists поддерживает два варианта:

1. **Онлайн:** CMake FetchContent загружает зависимости из Git.
2. **Офлайн:** исходники зависимостей заранее размещены локально и передаются через `RCJIT_DEPS_DIR`.

Ожидаемая структура офлайн-зависимостей:

```text
deps/
├── asmjit/
│   └── src/asmjit/asmjit.h
├── zydis/
│   └── include/Zydis/Zydis.h
└── zycore/
    └── include/Zycore/Defines.h
```

Папка `zycore` должна содержать полный исходный проект Zycore, включая `CMakeLists.txt`.

---

## Сборка RuntimeCompatJIT

### 1. Получить исходники

Клонируйте репозиторий и перейдите в каталог, где расположен `CMakeLists.txt`:

```powershell
git clone <URL-ВАШЕГО-РЕПОЗИТОРИЯ>
cd RuntimeCompatJIT
```

### 2. Открыть x64 Developer Environment

Запустите **x64 Native Tools Command Prompt for VS 2026** или терминал, где доступны MSVC x64, CMake и Windows SDK.

### 3. Сконфигурировать Release x64

```bat
cmake -S . -B build -A x64 -DCMAKE_BUILD_TYPE=Release
```

CMake загрузит закреплённые версии AsmJit и Zydis/Zycore. Если зависимости уже находятся локально:

```bat
cmake -S . -B build -A x64 -DCMAKE_BUILD_TYPE=Release -DRCJIT_DEPS_DIR=E:/deps
```

Путь `E:/deps` должен содержать подпапки `asmjit`, `zydis` и `zycore` указанной выше структуры.

### 4. Собрать DLL

```bat
cmake --build build --config Release --target RuntimeCompatJIT version
```

Ожидаемые артефакты:

```text
build/bin/RuntimeCompatJIT.dll
build/bin/version.dll
```

`RuntimeCompatJIT.dll` — основная runtime-библиотека. `version.dll` — отдельный proxy-компонент для сценария локального proxy-запуска.

### 5. Важные параметры компиляции

Текущий CMake-проект:

- использует C++17;
- собирает MSVC runtime статически (`/MT` для Release);
- отключает IPO/LTCG;
- не задаёт `/arch:AVX`, `/arch:AVX2` или `/arch:AVX512`;
- использует `/fp:precise`;
- использует `/GL-`.

Не включайте AVX/AVX2/FMA/BMI генерацию кода для самой `RuntimeCompatJIT.dll`: compatibility runtime должен запускаться и на CPU, где эти расширения недоступны. На x64 MSVC базовая генерация использует SSE2; не добавляйте неподдерживаемые параметры `/arch` без отдельной проверки.

### 6. Сохранить артефакты сборки

Перед заменой runtime DLL в тестовой или игровой папке сохраните предыдущую версию:

```powershell
Copy-Item .\RuntimeCompatJIT.dll .\RuntimeCompatJIT.dll.backup
```

Фиксируйте вместе с DLL:

- точный исходный commit;
- CMake cache/configuration;
- версии зависимостей;
- конфигурацию Release/Debug;
- SHA-256 собранной DLL.

Пример получения SHA-256:

```powershell
Get-FileHash .\RuntimeCompatJIT.dll -Algorithm SHA256
```

---

## Установка и запуск

Есть два разных сценария запуска.

### Сценарий A — явная инжекция через RCJITInject

Этот путь используется тестовыми harness Stage 10.

1. Положите `RuntimeCompatJIT.dll` рядом с `RCJITInject.exe` либо укажите соответствующий путь в конфигурации injector.
2. Положите `rcjit.ini` в рабочую папку injector/процесса согласно используемой конфигурации.
3. Укажите целевой EXE и рабочую директорию в `rcjit_inject.ini`.
4. Запускайте **только `RCJITInject.exe`**, а не тестовый EXE напрямую.

Injector запускает target suspended, внедряет runtime DLL, вызывает экспортированные функции инициализации и только после подготовки возобновляет главный поток. Для Stage 10 используются `Initialize`, `PrepareResume` и `NotifyResumed`.

### Сценарий B — локальный version.dll proxy

Если приложение загружает системную `version.dll` по обычному Windows DLL search order, локальный proxy может использоваться в каталоге приложения. В этом сценарии `version.dll` и `RuntimeCompatJIT.dll` должны соответствовать одной сборке и лежать в ожидаемом месте.

Proxy-вариант и явная инжекция — не одно и то же. Для Stage 10 используйте `RCJITInject` в режиме `JIT_INJECT`, чтобы harness гарантированно дождался инжекции до первого вызова тестовой функции.

---

## Настройка rcjit.ini

Минимальная конфигурация для targeted pre-scan:

```ini
[rcjit]
SpoofCpuid=0
ScanModules=0
AnalyzeSseModules=AvxTests.dll
AutoTranslateSseModules=1
```

Для нескольких модулей используйте `;`:

```ini
[rcjit]
SpoofCpuid=0
ScanModules=0
AnalyzeSseModules=MyGame.exe;Renderer.dll;Physics.dll
AutoTranslateSseModules=1
```

### Значение параметров

| Параметр | Назначение |
|---|---|
| `SpoofCpuid=0` | Не включать CPUID spoofing в тестовой конфигурации Stage 10. |
| `ScanModules=0` | Не запускать общий scan всех модулей; targeted scan из `AnalyzeSseModules` остаётся отдельным механизмом. |
| `AnalyzeSseModules` | Список имён EXE/DLL для анализа и targeted pre-scan. |
| `AutoTranslateSseModules=1` | Передавать поддержанные найденные sites существующему runtime JIT-пути для предварительной трансляции. |
| `SseProfileDir` | Каталог диагностических/профильных данных, если он используется текущей конфигурацией. |
| `ForceSseProfiles` | Отдельный механизм вручную проверенных профилей; не путать с `candidate.json`. |
| `FmaMode` | Управляет выбором FMA-пути. Для Stage 10D требуется временное значение `0`. |
| `FastFmaDouble` | Настройка быстрого packed-double FMA-пути; для Stage 10D требуется `0`. |

**Не создавайте вторую секцию `[rcjit]`.** Добавляйте или меняйте только нужные ключи, сохраняя остальные настройки проекта.

`AutoTranslateSseModules=0` отключает фоновый pre-scan для перечисленных модулей, но не выключает весь compatibility runtime: обычные lazy JIT/exception пути остаются отдельным механизмом.

---

## Настройка RCJITInject

Пример `rcjit_inject.ini`:

```ini
[inject]
Mode=JIT_INJECT
Dll=RuntimeCompatJIT.dll
Launch=F:\Path\To\TestHarness.exe
Cwd=F:\Path\To\TestFolder
```

- `Mode=JIT_INJECT` — режим, используемый Stage 10.
- `Dll` — путь к RuntimeCompatJIT DLL; для воспроизводимости лучше использовать абсолютный путь.
- `Launch` — запускаемый EXE.
- `Cwd` — рабочая директория процесса.

Пути должны указывать на реальные файлы. Не копируйте пример буквально, если каталог у вас другой.

### Проверка успешной инжекции

В начале консоли ожидаются сообщения, похожие на:

```text
Mode: JIT_INJECT
LoadLibraryW OK
RuntimeCompatJIT_Initialize returned 1
RuntimeCompatJIT_PrepareResume returned 1
Primary game thread resumed
RuntimeCompatJIT_NotifyResumed returned 1
```

Предупреждение `SeDebugPrivilege not enabled` может появляться отдельно. В тестовых запусках оно не мешало успешной инжекции, когда `LoadLibraryW` и экспортированные вызовы завершались успешно. Если injector не может открыть/внедрить процесс или вернуть результат удалённого вызова, попробуйте запустить терминал с повышенными правами и проверьте разрешения процесса.

---

## Проверка Stage 10A–10E

Тестовые пакеты собираются отдельно от самой `RuntimeCompatJIT.dll`. Не заменяйте runtime DLL файлами тестового комплекта, если README конкретного пакета явно не требует этого. Для текущей регрессионной серии использовалась одна и та же проверенная runtime DLL, содержащая `PRESCAN_RACEFIX`, Stage 8 BMI prefix parsing и unwind fix.

Для всех Stage 10:

- используйте x64 Native Tools Command Prompt for VS 2026;
- не запускайте EXE напрямую;
- используйте `RCJITInject` с `Mode=JIT_INJECT`;
- сохраняйте отдельный `rcjit.log` для каждого этапа;
- не обходите fail-closed pre-scan gate;
- не включайте AVX/XSAVE OS state ради прохождения тестов;
- не используйте native bypass для BMI/MOVBE тестов.

### Stage 10A — базовый AVX1 / AVX2

**Сборка:**

```bat
BUILD_STAGE10_AVX_TEST.bat
```

Ожидаемые файлы:

- `AvxTests.dll`;
- `RuntimeCompatJIT_AVXTest_STAGE10.exe`.

Покрытие:

- 12 AVX1 функций;
- 6 AVX2 функций;
- 4096 векторов на функцию;
- всего 73 728 векторов.

Ожидаемые итоги:

```text
AVX1 SUMMARY: functions=12/12 failed=0
AVX2 SUMMARY: functions=6/6 failed=0
AVX STAGE10 SUMMARY: vectors=73728 failedFunctions=0
```

В `rcjit_inject.ini` параметр `Launch` должен указывать на `RuntimeCompatJIT_AVXTest_STAGE10.exe`, а в `AnalyzeSseModules` — на `AvxTests.dll`.

### Stage 10B — расширенный AVX1 / AVX2

**Сборка:**

```bat
BUILD_STAGE10B_AVX_TEST.bat
```

Покрытие:

- 44 функции: 28 AVX1 и 16 AVX2;
- выравнивание адресов 0..31;
- memory-operand и последовательные VEX-команды;
- переход VEX.128 → VEX.256;
- сохранение nonvolatile GPR/XMM регистров;
- чтение в конце доступной страницы;
- masked memory access рядом с `PAGE_NOACCESS`.

Fail-closed pre-scan gate:

- `translateSites >= 150`;
- `nativeSkipped=0`;
- `unsupportedVEX=0`;
- `unsupportedEVEX=0`;
- `failed=0`;
- `calls >= translateSites`.

Ожидаемый результат:

```text
AVX1 SUMMARY: functions=28/28 failed=0
AVX2 SUMMARY: functions=16/16 failed=0
AVX STAGE10B SUMMARY: vectors=180224 failedFunctions=0 guardedMemoryFailures=0
```

EXE: `RuntimeCompatJIT_AVXTest_STAGE10B.exe`. Анализируемая DLL: `AvxTests.dll`.

### Stage 10C — edge cases и MXCSR

**Сборка:**

```bat
BUILD_STAGE10C_AVX_TEST.bat
```

Stage 10C включает regression-набор Stage 10B, дополнительные AVX1 edge cases и проверки MXCSR:

- destination/source aliasing;
- VROUNDPS: nearest-even, down, up и truncate;
- VEX.128 write после YMM-операции и zero-upper semantics;
- длинная цепочка взаимозависимых VEX операций;
- IEEE edge cases для VMAXSS/VMINSS;
- MXCSR round-trip, rounding mode, precision flags и SAE;
- восстановление caller MXCSR.

Fail-closed pre-scan gate:

- `translateSites >= 200`;
- `nativeSkipped=0`;
- `unsupportedVEX=0`;
- `unsupportedEVEX=0`;
- `failed=0`;
- `calls >= translateSites`.

Ожидаемый результат:

```text
AVX1 SUMMARY: functions=40/40 failed=0
AVX2 SUMMARY: functions=16/16 failed=0
AVX STATE SUMMARY: probes=3/3 failed=0
AVX STAGE10C SUMMARY: vectors=237568 failedFunctions=0 guardedMemoryFailures=0 mxcsrFailures=0
```

EXE: `RuntimeCompatJIT_AVXTest_STAGE10C.exe`. Анализируемая DLL: `AvxTests.dll`.

### Stage 10D — FMA3 / F16C

**Сборка:**

```bat
BUILD_STAGE10D_FMA_F16C_TEST.bat
```

В `rcjit.ini` временно установите:

```ini
[rcjit]
FmaMode=0
FastFmaDouble=0
```

Остальные существующие ключи секции `[rcjit]` сохраните. Harness проверяет эти значения по журналу и не должен выполнять тесты при другой конфигурации.

Покрытие:

- 61 FMA3 wrapper: PS/PD, SS/SD, формы 132/213/231, ADD/SUB/NEGADD/NEGSUB и ADDSUB/SUBADD;
- один дополнительный FMA231PS memory-source wrapper входит в набор из 61;
- 10 F16C wrapper: PH2PS и PS2PH, register/memory, XMM/YMM, фиксированные режимы округления и MXCSR;
- всего 103 424 вызова.

Fail-closed pre-scan gate для `FmaF16Tests.dll`:

- `translateSites >= 250`;
- `nativeSkipped=0`;
- `unsupportedVEX=0`;
- `unsupportedEVEX=0`;
- `failed=0`;
- `calls >= translateSites`.

Ожидаемый результат:

```text
FMA3 SUMMARY: functions=61/61 failed=0
F16C SUMMARY: functions=10/10 failed=0
AVX STAGE10D SUMMARY: FMA3=PASS F16C=PASS MXCSR-flags=PASS calls=103424 flagProbes=4
STAGE10D: PASS
```

EXE: `RuntimeCompatJIT_FMA_F16C_STAGE10D.exe`. Анализируемая DLL: `FmaF16Tests.dll`.

После теста верните рабочее значение `FmaMode` (в проверенной конфигурации — `1`). `FmaMode=0` нужен для точного теста и может быть медленнее в обычной нагрузке.

### Stage 10E — BMI1 / BMI2 / TZCNT / LZCNT / MOVBE

**Сборка:**

```bat
BUILD_STAGE10E_BMI_MOVBE_TEST.bat
```

Ожидаемые файлы:

- `BmiTests_STAGE10E.dll`;
- `RuntimeCompatJIT_BMI_MOVBE_STAGE10E.exe`.

Покрытие:

- 128 BMI1/BMI2/TZCNT/LZCNT машинных форм register, memory, SIB и encoding;
- 6 MOVBE форм: 16/32/64-bit load и store;
- невыровненные memory operands `base+1`;
- randomized differential, SIB, encoding и page-boundary/access-violation проверки.

До выполнения BMI/MOVBE harness должен подтвердить:

```text
BMI1=0 BMI2=0 LZCNT=0 MOVBE=0
```

Не используйте `--allow-native`. AVX OS state может оставаться выключенным: BMI1/BMI2 dispatch проверяется независимо от AVX OSXSAVE.

Fail-closed pre-scan gate:

- `translateSites >= 110`;
- `nativeSkipped=0`;
- `unsupportedVEX=0`;
- `unsupportedEVEX=0`;
- `calls >= translateSites`;
- `failed=0`, `skipped=0`;
- не менее 12 TZCNT traps и 12 LZCNT traps;
- суммарное покрытие не менее 134.

Ожидаемые итоговые строки:

```text
MOVBE SUMMARY: functions=6/6 failed=0 vectors=24576
BMI STAGE10E SUMMARY: ... movbeFunctions=6/6 movbeFailures=0 movbeVectors=24576
STAGE10E: PASS
```

EXE: `RuntimeCompatJIT_BMI_MOVBE_STAGE10E.exe`. Анализируемая DLL: `BmiTests_STAGE10E.dll`.

---

## Анализ rcjit.log

Для каждого теста сохраняйте отдельную копию лога, например:

```text
logs/
├── rcjit_STAGE10A.log
├── rcjit_STAGE10B.log
├── rcjit_STAGE10C.log
├── rcjit_STAGE10D.log
└── rcjit_STAGE10E.log
```

Полезные записи:

| Строка | Что означает |
|---|---|
| `SSE-ANALYZE scan complete` | Завершился offline-анализ PE-модуля. |
| `AUTO-SSE inventory` | Инвентаризация найденных кандидатов для runtime-трансляции. |
| `AUTO-SSE RESULT` | Итоги обработки сайтов: calls, queued, lazy, failed, skipped. |
| `PROMOTE COMPLETE` | Завершился текущий promotion batch. |
| `AUTO-SSE prescan complete` | Модуль завершил обязательный pre-scan и установку подготовленных патчей. |
| `AUTO-SSE TRANSLATION-FAILED` | Сайт найден, но не удалось подготовить трансляцию. Требует анализа. |
| `AUTO-SSE UNSUPPORTED` | Инструкция не прошла текущий support gate. |
| `trap scan` | Статистика отдельных CPU trap-путей, включая TZCNT/LZCNT. |

Быстрый фильтр в PowerShell:

```powershell
Select-String -Path .\rcjit.log -Pattern 'AUTO-SSE inventory|AUTO-SSE RESULT|PROMOTE COMPLETE|AUTO-SSE prescan complete|TRANSLATION-FAILED|UNSUPPORTED|trap scan|ERROR|FATAL'
```

Для успешного Stage важны не только строки `PASS` в harness, но и корректный pre-scan. Harness Stage 10 использует fail-closed gate: при недопустимой инвентаризации, пропусках или ошибках инструкции не должны запускаться.

---

## Диагностика проблем

### Harness сообщает, что pre-scan не завершился

Проверьте:

- правильное имя DLL в `AnalyzeSseModules`;
- действительно ли DLL лежит в `Cwd`/каталоге запуска;
- загружает ли процесс нужную DLL;
- совпадает ли имя модуля в `AUTO-SSE selected DLL` с именем, которое ожидает harness;
- появился ли `AUTO-SSE RESULT`;
- появился ли `AUTO-SSE prescan complete`.

Не удаляйте fail-closed ожидание и не запускайте EXE напрямую.

### `failed` больше нуля

Найдите первое сообщение `AUTO-SSE TRANSLATION-FAILED` и изучите контекст до/после него. Важно получить полный `rcjit.log`, а не только последнюю строку summary. Проверьте, не смешаны ли логи от разных DLL или сборок.

### `nativeSkipped` или `unsupportedVEX` не равны нулю

Это не следует автоматически считать косметическим предупреждением. Сравните с порогом текущего Stage. Если harness требует ноль, тестовый результат не засчитывается даже при частичном наборе зелёных тестов.

### В журнале встречается `PROMOTE SKIP OVERLAP`

Это может быть штатным результатом обработки перекрывающихся patch ranges через `coveredUntil`. Оценивайте строку вместе с итогами `AUTO-SSE RESULT`, `PROMOTE COMPLETE` и `AUTO-SSE prescan complete`, а не отдельно.

### Возникает ошибка на границе `PAGE_NOACCESS`

В специальных page-fault probes ожидаемое обращение к защищённой странице может завершаться `0xC0000005`. Это считается PASS только если harness явно подтвердил ожидаемый адрес, код исключения и access type. Не трактуйте любое access violation как допустимое.

### Stage 10D не проходит сравнение FMA

Проверьте, что в `rcjit.log` есть:

```text
FMA config: FmaMode=0 FastFmaDouble=0
```

Для Stage 10D требуется exact fused path. После завершения теста восстановите обычную конфигурацию FMA.

### Stage 10E не проходит preflight

Проверьте, что harness действительно видит `BMI1=0 BMI2=0 LZCNT=0 MOVBE=0`, а тестовая DLL не была запущена нативно в обход RuntimeCompatJIT. Не используйте native bypass и не отключайте gate.

### Injector выводит `SeDebugPrivilege not enabled`

Само по себе это предупреждение не доказывает провал. Проверьте последующие строки `LoadLibraryW OK` и результаты удалённых вызовов `RuntimeCompatJIT_Initialize`, `RuntimeCompatJIT_PrepareResume` и `RuntimeCompatJIT_NotifyResumed`. При фактической ошибке инжекции запустите injector с необходимыми правами и проверьте доступ к target process.

---

## Ограничения и безопасность

RuntimeCompatJIT изменяет выполнение процесса: устанавливает перехваты, создаёт trampoline и может изменять исполняемую память целевых модулей. Ошибка в декодировании, ABI, unwind, memory access или семантике инструкции способна привести к зависанию, повреждению состояния или аварийному завершению процесса.

Рекомендации:

1. Начинайте с тестового приложения, а не с основной игровой установки.
2. Делайте резервные копии DLL, INI и оригинального каталога приложения.
3. Не добавляйте в `ForceSseProfiles` автоматически созданные `candidate.json`.
4. Не отключайте fail-closed gates для «прохождения» теста.
5. Не включайте AVX/XSAVE OS state ради Stage 10.
6. При каждом изменении runtime source повторяйте весь регрессионный набор.
7. Храните точные версии runtime DLL и test harness рядом с логами.
8. Не используйте экспериментальную DLL в критичных или production-процессах без собственной проверки.

Проект не предназначен для обхода античита, DRM, лицензирования или механизмов безопасности приложений. Используйте его только на собственных системах и с программами, запуск которых вам разрешён.

---

## Результаты регрессионного прогона

Ниже сведены результаты повторного прогона Stage 10A–10E на одной проверенной сборке RuntimeCompatJIT. Результаты получены из консольных отчётов harness и соответствующих `rcjit.log`.

| Stage | Проверки | Результат |
|---|---|---|
| 10A | AVX1 12/12, AVX2 6/6, 73 728 vectors | PASS |
| 10B | AVX1 28/28, AVX2 16/16, 180 224 vectors, guard memory | PASS |
| 10C | AVX1 40/40, AVX2 16/16, 3 state probes, 237 568 vectors, MXCSR | PASS |
| 10D | FMA3 61/61, F16C 10/10, 103 424 calls, 4 MXCSR flag probes | PASS |
| 10E | BMI fixed/memory/random/SIB/encoding, MOVBE 6/6, 24 576 MOVBE vectors | PASS |

### Подтверждённые показатели pre-scan

| Stage | Модуль | translateSites | calls | failed | skipped | Дополнительно |
|---|---|---:|---:|---:|---:|---|
| 10A | `AvxTests.dll` | 221 | 221 | 0 | 0 | `PROMOTE COMPLETE` присутствует |
| 10B | `AvxTests.dll` | 221 | 221 | 0 | 0 | 135 patch sites promoted |
| 10C | `AvxTests.dll` | 221 | 221 | 0 | 0 | 135 patch sites promoted |
| 10D | `FmaF16Tests.dll` | 331 | 331 | 0 | 0 | 262 patch sites promoted |
| 10E | `BmiTests_STAGE10E.dll` | 110 | 110 | 0 | 0 | 12 TZCNT + 12 LZCNT traps; coverage 134/134 |

В Stage 10E дополнительно подтверждены:

- `FIXED PASS=61 FAIL=0`;
- `RANDOM FUNCTIONS PASS=64 FAIL=0 VECTORS=131072`;
- `PAGE VALID PASS=64 FAIL=0` и `PAGE FAULT PASS=32 FAIL=0`;
- `SIB FUNCTIONS PASS=32 FAIL=0 VECTORS=65536`;
- `ENCODING FUNCTIONS PASS=32 FAIL=0 VECTORS=65536`;
- `MOVBE SUMMARY: functions=6/6 failed=0 vectors=24576`;
- финальная строка `STAGE10E: PASS`.

Эти результаты подтверждают конкретную протестированную версию, набор инструкций и reference host profile. Они не являются формальной сертификацией всех возможных входных данных, всех CPU или всех приложений.

---

## Структура репозитория

Рекомендуемая организация GitHub-репозитория:

```text
RuntimeCompatJIT/
├── README.md
├── LICENSE
├── CMakeLists.txt
├── RuntimeCompatJIT.cpp
├── RuntimeCompatJIT.h
├── version_proxy.cpp
├── version.def
├── version.rc
├── config/
│   ├── rcjit.example.ini
│   └── rcjit_inject.example.ini
├── tests/
│   ├── stage10a/
│   ├── stage10b/
│   ├── stage10c/
│   ├── stage10d/
│   └── stage10e/
└── logs/
    └── README.md
```

Это рекомендуемая структура для публикации, а не утверждение, что все перечисленные каталоги уже присутствуют в текущем исходном архиве. Не коммитьте `build/`, промежуточные `.obj`, `.pdb`, временные `.new`, локальные абсолютные пути, персональные конфиги и большие runtime-логи без необходимости.

Полезно добавить отдельные example INI и сохранить оригинальные Stage README/build scripts в `tests/stage10*/`. Для воспроизводимости публикуйте SHA-256 бинарных release artifacts и указывайте исходный commit, из которого они собраны.

---

## Лицензия

Перед публичной публикацией добавьте файл `LICENSE` и укажите выбранные условия использования. Лицензия не была однозначно задана в предоставленных материалах проекта; не следует автоматически объявлять код MIT/GPL/Apache без решения автора и проверки происхождения всех включённых компонентов.

---

## Вклад и отчёты об ошибках

При отправке issue приложите:

- Windows version и architecture;
- модель CPU и CPUID/XSTATE профиль;
- версию MSVC/CMake;
- commit RuntimeCompatJIT;
- SHA-256 `RuntimeCompatJIT.dll`;
- используемые `rcjit.ini` и `rcjit_inject.ini` без секретных/локальных данных;
- полный `rcjit.log`;
- полный вывод harness или injector;
- точное имя модуля и адрес/RVA проблемной инструкции, если он есть в журнале.

Для регрессий укажите последний Stage, который проходил успешно, и минимальное изменение после него. Не присылайте только финальную строку `FAIL`: для анализа важен первый сбой и контекст до него.

---

**RuntimeCompatJIT — исследовательский проект runtime binary translation.** Его надёжность определяется не количеством заявленных CPU-флагов, а точностью конкретных трансляций, безопасной установкой patch/trampoline и воспроизводимыми тестами на целевом host profile.
