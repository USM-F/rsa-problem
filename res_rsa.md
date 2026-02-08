## Modified files (tests only)

### `test/test_cli.py`
```python
"""
Test CLI interface for RSA solver.

Why these tests:
- test_help: ensures the single CLI entry point is discoverable and stable.
- test_solve_creates_run_artifacts: validates the production pipeline creates a run folder
  with the required artifacts (config/input/solution/debug log).
"""

import logging
from pathlib import Path
import unittest
import tempfile
import subprocess

logger = logging.getLogger("rsa-test")

MAIN_PATH = Path(__file__).parent.parent.joinpath("rsa.py").resolve()
CONFIG_DIR = (
    Path(__file__).parent.parent.joinpath("src", "config", "node_link").resolve()
)


class TestCLI(unittest.TestCase):
    """Test CLI interface functionality."""

    def test_help(self):
        """Help must work for the only public entry point."""
        command = ["python3", str(MAIN_PATH), "--help"]
        result = subprocess.run(
            command, capture_output=True, text=True, cwd=Path(__file__).parent
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("RSA problem solver", result.stdout)

    def test_solve_creates_run_artifacts(self):
        """Solve must create run artifacts deterministically in overwrite mode."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            data_dir = tmp_path / "data"
            req_dir = data_dir / "request_data"
            req_dir.mkdir(parents=True, exist_ok=True)

            graph_name = "g_graph.txt"
            request_name = "g_2_3.txt"

            graph_file = data_dir / graph_name
            graph_file.write_text(
                "\n".join(
                    [
                        "3 2",
                        "0 1",
                        "1 2",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            request_file = req_dir / request_name
            request_file.write_text(
                "\n".join(
                    [
                        "2 3",
                        "0 2 2",
                        "0 2 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            runs_dir = tmp_path / "runs"
            cmd = [
                "python3",
                str(MAIN_PATH),
                "--config-dir",
                str(CONFIG_DIR),
                "solve-node-link",
                "--data-dir",
                str(data_dir),
                "--graph-name",
                graph_name,
                "--request-name",
                request_name,
                "--runs-dir",
                str(runs_dir),
                "--run-mode",
                "overwrite",
                "--solver-type",
                "CP_SAT",
                "--time-limit-sec",
                "5",
                "--threads",
                "1",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            run_dir = runs_dir / "node_link"
            self.assertTrue(run_dir.exists())

            self.assertTrue((run_dir / "config.yaml").exists())
            self.assertTrue((run_dir / "debug.log").exists())
            self.assertTrue((run_dir / "solution.txt").exists())
            self.assertTrue((run_dir / request_file.name).exists())
            self.assertTrue((run_dir / graph_file.name).exists())
```

### `test/test_node_link_optimizer.py`
```python
"""
Node-link optimizer tests.

Why these tests:
- validate the core MILP model is solvable on a tiny deterministic instance;
- validate non-overlap is enforced on shared arcs (the key RSA constraint).
"""

import tempfile
import unittest
from pathlib import Path

from src.helpers.instance_io import load_instance
from src.signal_routing.node_link.optimizer import solve_node_link


class TestNodeLinkOptimizer(unittest.TestCase):
    """Test node-link model build/solve on a tiny instance."""

    def test_small_instance_non_overlap(self):
        """Two demands forced onto same path must be assigned disjoint spectrum."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            graph_file = tmp_path / "g_graph.txt"
            graph_file.write_text(
                "\n".join(
                    [
                        "3 2",
                        "0 1",
                        "1 2",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            request_file = tmp_path / "g_2_3.txt"
            request_file.write_text(
                "\n".join(
                    [
                        "2 3",
                        "0 2 2",
                        "0 2 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            instance, _ = load_instance(request_file, graph_file)

            class Cfg:
                class solver:
                    type = "CP_SAT"
                    time_limit_sec = 5.0
                    threads = 1
                    relative_gap = 0.0
                    random_seed = 0
                    enable_output = False

                class model:
                    add_degree_constraints = True
                    add_flow_conservation_constraints = True
                    add_spectrum_non_overlap_constraints = True
                    add_makespan_constraints = True
                    add_path_length_of = True
                    add_spectrum_size_of = True

            solution = solve_node_link(instance, Cfg, logger=_NullLogger())

            self.assertIn(
                solution["termination_reason"],
                ("TerminationReason.OPTIMAL", "TerminationReason.FEASIBLE"),
            )
            self.assertEqual(solution["spectrum_size"], 3)

            d0 = next(d for d in solution["demands"] if d["id"] == "d0")
            d1 = next(d for d in solution["demands"] if d["id"] == "d1")

            self.assertEqual(d0["arcs"], [(0, 1), (1, 2)])
            self.assertEqual(d1["arcs"], [(0, 1), (1, 2)])

            l0 = d0["left_slot"]
            l1 = d1["left_slot"]
            self.assertTrue(l0 + d0["width"] <= l1 or l1 + d1["width"] <= l0)


class _NullLogger:
    """Minimal logger stub for core tests."""

    def debug(self, *args, **kwargs):
        return

    def info(self, *args, **kwargs):
        return

    def warning(self, *args, **kwargs):
        return

    def error(self, *args, **kwargs):
        return
```

---

## `explainer.md`
```markdown
# Объяснение изменений (только тесты)

## 1) Исправление падающих тестов

### Причина падения `TestCLI.test_solve_creates_run_artifacts`
Фактический CLI в `rsa.py` публикует подкоманду **`solve-node-link`**, а тест вызывал **`solve`**, из‑за чего argparse завершался с кодом 2.

**Исправление:** в тесте заменена подкоманда `solve` → `solve-node-link`. Логика проекта не менялась.

**Before**
```python
"solve",
```

**After**
```python
"solve-node-link",
```

---

### Причина падения `TestNodeLinkOptimizer.test_small_instance_non_overlap`
Математическое ядро (`src/signal_routing/node_link/optimizer.py`) валидирует наличие ключа:
- `model.add_makespan_constraints`

Тестовый `Cfg.model` этот флаг не определял, поэтому `_validate_cfg` падал с `ValueError: Missing required config key`.

**Исправление:** добавлен флаг `add_makespan_constraints = True` в тестовый `Cfg.model`, чтобы конфигурация соответствовала контракту ядра. Логика модели не менялась.

**Before**
```python
class model:
    add_degree_constraints = True
    add_flow_conservation_constraints = True
    add_spectrum_non_overlap_constraints = True
    add_path_length_of = True
    add_spectrum_size_of = True
```

**After**
```python
class model:
    add_degree_constraints = True
    add_flow_conservation_constraints = True
    add_spectrum_non_overlap_constraints = True
    add_makespan_constraints = True
    add_path_length_of = True
    add_spectrum_size_of = True
```

---

## Рекомендации по тестам (что можно добавить позже)
- Отдельный smoke-test, что при `run.enable_visualization=true` действительно создаются `graph.png` и `spectrum.png`.
- Тест на контракт конфигурации: проверять, что `add_spectrum_size_of=true` запрещено без `add_makespan_constraints=true` (это уже проверяет ядро, но можно закрепить тестом).

---

## 2) Места в проекте, связанные с обратной совместимостью, фолбэками и «тихими» изменениями

Ниже перечисление наблюдаемых механизмов, которые могут менять поведение без явной ошибки (их **не нужно** исправлять в рамках этой задачи, только фиксируем как факты).

### 2.1. Обратная совместимость/обёртки
1) `src/signal_routing/node_link/data/graph.py`
- Явная «compatibility wrapper» обёртка, реэкспортирует `Arc`, `DirectedGraph`, `read_graph_txt`.

### 2.2. Фолбэки по вводу/путям
2) `src/helpers/config_loader.py::_normalize_config_name`
- «Тихо» принимает `config.yaml`/`config.yml` и приводит к имени без расширения.

3) `src/helpers/instance_io.py::infer_graph_path_from_request`
- Если `graph_path` не задан, пытается угадать путь к графу по соглашению имени файла запроса `<name>_<demands>_<slots>.txt` и ищет граф в двух местах:
  - рядом с request
  - на уровень выше
- Это полезный фолбэк, но поведение зависит от структуры каталогов.

4) `src/signal_routing/routing.py::_resolve_io_paths`
- Допускает два режима задания request:
  - `io.input_path`
  - или пара `(io.data_dir, io.request_name)`
- Аналогично для графа: `io.graph_path` или `(io.data_dir, io.graph_name)`.
- Отсутствующие ключи читаются через `_optional_str`, который возвращает `None` для пустых строк и несуществующих ключей (мягкий фолбэк).

5) `rsa.py::_resolve_request_path` и `rsa.py::_resolve_graph_path`
- Если переданы `--data-dir` и имена файлов, тест/CLI «тихо» резолвит:
  - абсолютные пути как есть
  - относительные — относительно `--data-dir`
  - для `request_name` поддерживает как `request_data/<file>`, так и просто `<file>` (автодобавление `request_data/`).

### 2.3. «Тихие» изменения интерпретации данных
6) `src/helpers/text_parsing.py::infer_index_offset`
- При неоднозначности индексации (когда все id попадают в диапазон `[1, n-1]`) выбирает **1-based** и пишет warning.
- Это «тихо» меняет семантику узлов при некоторых данных.

7) `src/helpers/graph.py::read_graph_txt`
- Входной файл трактуется как список **связей (links)**, а затем преобразуется в **двунаправленные дуги**: для каждой строки `(u, v)` добавляется `u→v` и `v→u`.
- Если кто-то ожидает строго направленный ввод, это будет «тихим» расширением графа.

### 2.4. Фолбэки в решателе/выходе
8) `src/signal_routing/node_link/optimizer.py::_build_solve_params`
- Параметры решателя применяются условно:
  - `time_limit_sec <= 0` → лимит не задаётся
  - `threads <= 0` → не задаётся (дефолт решателя)
  - `relative_gap < 0` → не задаётся
  - `random_seed < 0` → не задаётся

9) `src/signal_routing/node_link/optimizer.py::_build_solution`
- Если нет примального решения (`result.variable_values()` бросает исключение или возвращает пусто), возвращается структура решения с пустым списком demands, без падения пайплайна.

10) `src/signal_routing/node_link/optimizer.py::_order_arcs_as_path`
- Если обнаружено ветвление или цикл в выбранных дугах, функция возвращает «неупорядоченный» список дуг вместо строгого пути `s→t`.
- Это «мягкая деградация» формата решения (полезно для диагностики, но может скрывать проблемы модели/данных).

---

## 3) Описание математической модели (node-link) на русском

### 3.1. Множества и параметры
- Ориентированный граф сети: \( G=(V, A) \), где \(V\) — узлы, \(A\) — дуги (в реализации дуги строятся как двунаправленные для каждой связи).
- Набор заявок (demands): \(D\).
- Число частотных слотов: \(F\) (в коде `instance.spectrum_slots`).
- Для каждой заявки \(d \in D\):
  - источник \(s(d)\),
  - сток \(t(d)\),
  - ширина спектра \(w_d \in \mathbb{Z}_{+}\) (число слотов подряд).

### 3.2. Переменные
1) Маршрутизация (node-link):
\[
y_{d,e} \in \{0,1\}, \quad \forall d \in D,\; e \in A
\]
\(y_{d,e}=1\) если заявка \(d\) использует дугу \(e\).

2) Назначение спектра:
\[
\ell_d \in \{0,\dots,F-w_d\}, \quad \forall d \in D
\]
\(\ell_d\) — индекс левого (первого) слота для заявки \(d\).

3) Ограничение сверху на используемый спектр:
\[
c \in \{0,\dots,F\}
\]
\(c\) — «огибающая» (максимально используемый слот + 1 в терминах \(\ell_d+w_d\)).

4) Порядок на дуге для непересечения:
\[
o_{d_1,d_2,e} \in \{0,1\}, \quad \forall e\in A,\; d_1<d_2
\]
Интерпретация: \(o=1\) означает «\(d_1\) расположен ниже \(d_2\) на дуге \(e\)», то есть \(\ell_{d_1}+w_{d_1} \le \ell_{d_2}\) (когда обе заявки используют дугу).

---

### 3.3. Ограничения

#### (A) Сохранение потока (flow conservation) — опционально
Для каждого \(d \in D\) и \(v \in V\):
\[
\sum_{e\in\delta^{-}(v)} y_{d,e} - \sum_{e\in\delta^{+}(v)} y_{d,e} =
\begin{cases}
-1, & v=s(d) \\
\phantom{-}1, & v=t(d) \\
\phantom{-}0, & \text{иначе}
\end{cases}
\]
Это задаёт единичный несмещаемый поток от источника к стоку.

#### (B) Ограничения степеней для простого пути — опционально
Для каждого спроса \(d\):
- В источнике \(s=s(d)\):
\[
\sum_{e\in\delta^{-}(s)} y_{d,e}=0,\quad \sum_{e\in\delta^{+}(s)} y_{d,e}=1
\]
- В стоке \(t=t(d)\):
\[
\sum_{e\in\delta^{+}(t)} y_{d,e}=0,\quad \sum_{e\in\delta^{-}(t)} y_{d,e}=1
\]
- Для промежуточных узлов \(v\notin\{s,t\}\):
\[
\sum_{e\in\delta^{-}(v)} y_{d,e}\le 1,\quad \sum_{e\in\delta^{+}(v)} y_{d,e}\le 1
\]
Вместе с сохранением потока это резко снижает симметрию и подавляет циклы/ветвления.

#### (C) Связь «огибающей» спектра (makespan) — опционально
Для каждого \(d\in D\):
\[
\ell_d + w_d \le c
\]
Это обеспечивает корректный смысл переменной \(c\) как максимальной используемой позиции спектра.

#### (D) Непересечение спектра на общей дуге (non-overlap) — опционально
Пусть \(M = F\). Для всех дуг \(e\in A\) и пар \(d_1<d_2\):
Сначала в коде добавляются связи для уменьшения симметрии:
\[
o_{d_1,d_2,e} \le y_{d_1,e},\quad o_{d_1,d_2,e} \le y_{d_2,e}
\]
Далее используется Big-M с активацией по факту совместного использования дуги. Введём:
\[
\text{relax} = M\cdot(2-y_{d_1,e}-y_{d_2,e})
\]
Тогда:
\[
\ell_{d_1}+w_{d_1} \le \ell_{d_2} + M(1-o_{d_1,d_2,e}) + \text{relax}
\]
\[
\ell_{d_2}+w_{d_2} \le \ell_{d_1} + Mo_{d_1,d_2,e} + \text{relax}
\]
Если \(y_{d_1,e}=y_{d_2,e}=1\), то \(\text{relax}=0\) и одна из двух альтернатив (через \(o\)) вынуждает интервалы быть непересекающимися.
Если хотя бы одно из \(y\) равно 0, \(\text{relax}\) «выключает» ограничение.

---

### 3.4. Целевая функция
В проекте цель собирается из двух возможных терминов (флаги `model.add_spectrum_size_of` и `model.add_path_length_of`).

1) Минимизация использования спектра:
\[
\min c
\]

2) Вторичный термин «длина пути» (на самом деле — число использованных дуг):
\[
\min \sum_{d\in D}\sum_{e\in A} y_{d,e}
\]
Он используется для снятия симметрии и подавления циклов (как tie-breaker).

Если включены оба, применяется «лексикографически безопасная» взвешенная сумма:
\[
\min \Big( (|D|\cdot|A|+1)\cdot c + \sum_{d,e} y_{d,e} \Big)
\]
Такой вес гарантирует, что любое улучшение \(c\) на 1 важнее любых изменений \(\sum y\), так как \(\sum y \le |D|\cdot|A|\).

---

### 3.5. Что включается флагами конфигурации
- `add_flow_conservation_constraints`, `add_degree_constraints`, `add_makespan_constraints`, `add_spectrum_non_overlap_constraints` включают соответствующие группы ограничений.
- `add_spectrum_size_of` включает термин \(c\) в цель (и по контракту требует `add_makespan_constraints=true`).
- `add_path_length_of` включает \(\sum y\) в цель.
```

