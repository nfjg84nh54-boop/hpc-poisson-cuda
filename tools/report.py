#!/usr/bin/env python3
"""python3 tools/report.py previous/report_variant5_tasks_1-8.docx URL

Rebuild report.docx from the previous report and results/*.log. Optional
results/analysis.txt adds the author's discussion, one paragraph per block.
Requires python-docx, Pillow, and Arial or DejaVu Sans with Cyrillic.
"""
import argparse
import csv
import io
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

MODES = ("seq", "omp", "mpi", "hybrid", "cuda")
PHASES = ("total", "init", "coeff", "start", "stencil", "update", "direction",
          "reduce", "halo", "collective", "pack", "h2d", "d2h", "finish", "solve")


def read_logs():
    groups, checks = defaultdict(list), []
    for path in sorted(Path("results").glob("*.log")):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if not line.startswith(("RESULT ", "CHECK ")):
                continue
            fields = line.split()
            r = dict(item.split("=", 1) for item in fields[1:] if "=" in item)
            try:
                for key in ("M", "N", "ranks", "threads"):
                    r[key] = int(r[key])
                    if r[key] < 1:
                        raise ValueError(f"{key} must be positive")
                if r["mode"] not in MODES:
                    raise ValueError("unrecognized mode")
                if fields[0] == "CHECK":
                    r["max_abs"] = float(r["max_abs"])
                    if int(r["nodes"]) != (r["M"] + 1) * (r["N"] + 1):
                        raise ValueError("incomplete grid")
                    if not math.isfinite(r["max_abs"]) or r["max_abs"] < 0:
                        raise ValueError("invalid error")
                    checks.append(r)
                    continue
                for key in ("steps", "limit", "px", "py"):
                    r[key] = int(r[key])
                for key in PHASES + ("delta", "diff"):
                    r[key] = float(r[key])
                    if not math.isfinite(r[key]) or r[key] < 0:
                        raise ValueError(f"invalid {key}")
                if not r["total"] or not r["solve"] or r["steps"] <= 0:
                    raise ValueError("empty run")
                if r["limit"] and r["limit"] != r["steps"]:
                    raise ValueError("unexpected iteration count")
                if not r["limit"] and not r["diff"] < r["delta"]:
                    raise ValueError("PCG did not converge")
                if r["px"] * r["py"] != r["ranks"]:
                    raise ValueError("inconsistent process grid")
                groups[r["M"], r["N"], r["limit"], r["delta"]].append(r)
            except (KeyError, ValueError) as err:
                raise ValueError(f"{path}:{i}: {err}") from err
    return dict(sorted(groups.items())), checks


def title(doc, url):
    ps = doc.paragraphs
    ps[0].text = "Решение задачи Пуассона на CPU и GPU"
    ps[2].text = "Вариант 5  ·  OpenMP, MPI, MPI + OpenMP и MPI + CUDA"
    ps[4].text = "Декабрь 2026"
    doc.core_properties.title = ps[0].text
    doc.core_properties.author = ps[3].text.split(",")[0]
    doc.core_properties.subject = ps[2].text
    doc.core_properties.comments = ""
    doc.core_properties.created = doc.core_properties.modified = datetime.now(timezone.utc)
    if url and url != "-":
        p = ps[5].insert_paragraph_before()
        p.alignment = Align.CENTER
        p.add_run("Код и результаты  ·  ")
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
        run = p.add_run(url)
        run.font.color.rgb = RGBColor.from_string("155D82")
        run.underline = True
        link.append(run._r)
        p._p.append(link)
    footer = doc.sections[-1].footer.paragraphs[0]
    footer.alignment = Align.RIGHT
    f = footer.add_run("Вариант 5    /    ")
    f.font.size = Pt(9)
    f.font.color.rgb = RGBColor.from_string("526276")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)


def heading(doc, text):
    h = doc.add_heading(text, level=1)
    h.paragraph_format.page_break_before = True


def caption(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(11)


def table(doc, columns, widths, rows):
    t = doc.add_table(rows=0, cols=len(columns))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Cm(16.95 * width / sum(widths))
    data = [columns] + list(rows)
    for i, row in enumerate(data):
        tr = t.add_row()
        props = tr._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        if i == 0:
            props.append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(tr.cells, row)):
            bg = OxmlElement("w:shd")
            bg.set(qn("w:fill"), "24445F" if i == 0 else ("ECF2F6" if i % 2 else "FAFBFC"))
            cell._tc.get_or_add_tcPr().append(bg)
            p = cell.paragraphs[0]
            p.alignment = Align.LEFT if j == 0 else Align.RIGHT
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = i + 1 < len(data)
            run = p.add_run(str(value))
            run.font.name = "Times New Roman"
            run.font.size = Pt(9.5)
            run.bold = i == 0
            if i == 0:
                run.font.color.rgb = RGBColor(255, 255, 255)


def font(size, bold=False):
    for name in (("Arial Bold.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("Arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError("Install Arial or DejaVu Sans to render Russian text")


def number(x):
    return f"{x:.2f}" if x >= 0.01 else f"{x:.2g}"


def chart(doc, sections, labels=("Ускорение S", "Эффективность E, %"), tall=False):
    """Two independent, zero-based bar charts with one scale per column."""
    height = 60 if tall else 42
    img = Image.new("RGB", (1600, 60 + sum(len(rows) * height + 54 for _, rows in sections)), "white")
    d = ImageDraw.Draw(img)
    base, bold = font(31), font(32, True)
    dark = "#203d57"
    columns = (350, 978)
    for x, label in zip((10,) + columns, ("Режим",) + labels):
        d.text((x, 27), label, font=bold, anchor="lm", fill=dark)
    peaks = [max(row[i] for _, rows in sections for row in rows) for i in (1, 2)]
    y = 55
    for group, rows in sections:
        d.rectangle((0, y, 1599, y + 46), fill="#e9f0f5")
        d.text((10, y + 23), group, fill=dark, font=bold, anchor="lm")
        y += 52
        for label, s, e in rows:
            mid = y + height // 2
            d.text((10, mid), label, font=base, fill=dark, anchor="lm")
            for x, peak, v, color in zip(columns, peaks, (s, e), ("#28648e", "#04796c")):
                end = x + int(450 * v / peak)
                d.rectangle((x, mid - 12, x + 450, mid + 12), fill="#edf2f4")
                d.rectangle((x, mid - 12, end, mid + 12), fill=color)
                d.text((x + 607, mid), number(v), font=base, fill=dark, anchor="rm")
            y += height
        y += 2
    stream = io.BytesIO()
    img.save(stream, format="PNG")
    p = doc.add_paragraph()
    p.alignment = Align.CENTER
    p.add_run().add_picture(stream, width=Cm(16.9))


def historical(doc):
    heading(doc, "12. Ускорение и эффективность на CPU")
    doc.add_paragraph(
        "Для каждой серии S = Tпосл / T, где Tпосл соответствует исходному коду без MPI и OpenMP "
        "на той же сетке. Эффективность E = 100 S / p выражена в процентах. Для OpenMP p равно "
        "числу нитей, для MPI — числу процессов, для MPI + OpenMP — их произведению. "
        "Подпись гибридного режима показывает число процессов × число нитей на процесс.")
    by_grid = defaultdict(list)
    history = previous_runs()
    baseline = {(r["series"], r["M"], r["N"]): r["time"] for r in history if r["mode"] == "seq"}
    for r in sorted(history, key=lambda row: (row["M"], row["N"])):
        if r["mode"] == "seq":
            continue
        key = (r["series"], r["M"], r["N"])
        s = baseline[key] / r["time"]
        grid = f'{r["M"]} × {r["N"]}'
        by_grid[grid].append((label(r), s, 100 * s / resource_count(r)))
    caption(doc, "Рисунок 4. Сравнение по времени решения в разделах 7–9")
    chart(doc, list(by_grid.items()))
    doc.add_paragraph(
        "На сетке 800 × 1200 переход от 4 к 8 нитям на каждый из 4 процессов увеличил S "
        "с 16,15 до 20,00. Эффективность в пересчёте на нить упала со 101 до 62,5 %. "
        "При SMT аппаратные потоки делят ресурсы одного ядра. Небольшие превышения 100 % "
        "возможны из-за разброса времени и лучшего использования кэша. Для графика взяты минимумы из трёх "
        "запусков в приложении, включая OpenMP с одной нитью.")


def label(r):
    n, t = r["ranks"], r["threads"]
    return {"seq": "Послед.", "omp": f"OpenMP {t}", "mpi": f"MPI {n}",
            "hybrid": f"MPI+OMP {n}×{t}", "cuda": f"{n} GPU"}[r["mode"]]


def config(r):
    return MODES.index(r["mode"]), r["ranks"], r["threads"]


def resource_count(r):
    return r["ranks"] if r["mode"] == "cuda" else r["ranks"] * r["threads"]


def description(key):
    m, n, limit, delta = key
    task = f"фиксированное число шагов — {limit}" if limit else f"до сходимости при δ = {delta:g}"
    return f"{m} × {n}   ·   {task}"


def implementation(doc, checks, groups):
    heading(doc, "13. Реализация MPI + CUDA")
    doc.add_paragraph(
        "Каждому процессу MPI соответствует один GPU. Блоки сетки формируются по правилам "
        "раздела 5. Семь массивов двойной точности хранятся на GPU. Основные ядра используют по 256 нитей на блок, последняя ступень редукции — 32. "
        "Соседние нити обрабатывают соседние элементы, а шаг каждой нити равен общему числу "
        "запущенных нитей. Число блоков ограничено сверху значением 8192.")
    doc.add_paragraph(
        "Первое ядро отсекает ячейки, вычисляет Q и диагональ, записывает B сразу в r. "
        "Второе находит z, p и локальную сумму (z, r). На каждом шаге один проход даёт Ap и "
        "(Ap, p), следующий обновляет w, r, z и одновременно накапливает (z, r), (p, p). "
        "Если нужен ещё один шаг, отдельное ядро обновляет p.")
    doc.add_paragraph(
        "Группы по 32 нити суммируют значения в регистрах операциями shuffle. Промежуточные "
        "суммы записываются в глобальную память. Следующие ядра повторяют редукцию, пока "
        "не останется один результат. Между процессами суммы объединяет MPI_Allreduce. "
        "Разделяемая память, atomicAdd, cuBLAS и cuSPARSE не используются.")
    doc.add_paragraph(
        "Перед вычислением Ap ядро упаковывает грани p со смежными блоками. MPI_Sendrecv "
        "обменивается ими через закреплённые буферы CPU. Принятые данные возвращаются на GPU "
        "и распаковываются в граничный слой. Углы для пятиузлового шаблона не нужны. "
        "Вызовы cudaDeviceSynchronize отделяют вычисления от копирования и обменов.")
    doc.add_paragraph(
        "В Makefile переменная ARCH=sm_35 или ARCH=sm_60 выбирает целевую архитектуру, "
        "HOST_COMP=mpicc задаёт хост-компилятор nvcc. Для Tesla P100 используется sm_60. "
        "Для сборки под sm_35 сохранён тот же набор операций.")
    caption(doc, "Проверка по полному полю")
    if checks:
        doc.add_paragraph(
            "Последовательная программа служит эталоном. Для каждой пары файлов вычисляется "
            "максимум абсолютной разности во всех (M + 1)(N + 1) узлах, включая границу. "
            "Порог проверки равен 10⁻⁸. Порядок сложения в редукциях меняется, поэтому "
            "возможны расхождения в последних разрядах. Разбиения 1 × 2 и 2 × 1 на двух GPU "
            "проверяют обмены по обеим осям.")
        ordered = sorted(checks, key=lambda x: (x["M"], x["N"], config(x)))
        table(doc, ["Режим", "Сетка", "Узлов", "max |w − wпосл|"], [4, 3, 3, 4],
              [(label(r), f'{r["M"]} × {r["N"]}', r["nodes"], f'{r["max_abs"]:.4e}') for r in ordered])
        if any(r["max_abs"] > 1e-8 for r in checks):
            doc.add_paragraph("Порог проверки превышен хотя бы в одном опыте.")
    else:
        doc.add_paragraph("В журналах новой серии нет сравнений по всем узлам.")
    if not any(r["mode"] == "cuda" for r in checks):
        doc.add_paragraph("Проверка MPI + CUDA по полному полю пока не подтверждена.")
    memory = sorted({(m, n, r["ranks"], int(r["bytes"]), int(r["capacity"]))
                     for (m, n, limit, _), runs in groups.items() if limit
                     for r in runs if r["mode"] == "cuda" and r.get("bytes") and r.get("capacity")})
    if memory:
        caption(doc, "Память на одном GPU в опытах с фиксированным числом шагов")
        table(doc, ["Сетка", "GPU", "Выделено, ГиБ", "Всего, ГиБ", "Доля, %"], [4, 2, 4, 3, 3],
              [(f"{m} × {n}", p, f"{b/2**30:.3f}", f"{c/2**30:.3f}", f"{100*b/c:.1f}")
               for m, n, p, b, c in memory])
        doc.add_paragraph(
            "Доля памяти равна отношению объёма выделенных массивов к ёмкости устройства. "
            "При разделении той же сетки между двумя GPU на каждый приходится примерно "
            "половина исходных данных. Этот показатель не измеряет загрузку вычислительных блоков.")


def time_s(x):
    if x == 0:
        return "0"
    if x < .0001:
        return f"{x:.2e}"
    return f"{x:.{max(0, 7-len(str(int(x))))}f}"


def performance(doc, groups):
    if not groups:
        doc.add_heading("14. Сравнение CPU и GPU", level=1)
        doc.add_paragraph(
            "Новая серия замеров отсутствует. По данным предыдущих этапов нельзя установить, "
            "превосходит ли MPI + CUDA версии на CPU.")
        return
    heading(doc, "14. Сравнение CPU и GPU")
    doc.add_paragraph(
        "Замеры на IBM Polus выполнены 18–19 декабря 2026 г. Каждый запуск занимал один узел. "
        "На c4 выполнены последовательный расчёт большой сетки (LSF 1670729) и серия на "
        "одной и двух Tesla P100 (1670730). На c3 проведены контрольные и параллельные расчёты "
        "на POWER8 (1670687). Использованы GCC 4.8.5, Spectrum MPI и CUDA 10.2. "
        "В столбце «Блоки» дано разбиение процессов по осям сетки.")
    doc.add_paragraph(
        "Время T охватывает работу программы от входа в main до завершения расчёта и "
        "освобождения ресурсов, включая инициализацию и завершение MPI. Интервал t охватывает "
        "только расчёт коэффициентов и итерации. В основной серии выполнено по одному полному "
        "запуску в каждом режиме. Ускорение S = Tпосл / T и эффективность E = 100 S / p рассчитаны по T. "
        "Для сопоставления вычислительной части приведено также s = tпосл / t.")
    doc.add_paragraph(
        "База сравнения — последовательная версия исходного алгоритма без MPI и OpenMP на той "
        "же сетке с тем же правилом остановки. Для CPU делитель p определён в разделе 12. "
        "Для MPI + CUDA p равно числу GPU. Значение E больше 100 % для GPU означает, что "
        "ускорение относительно одного CPU-потока превышает число ускорителей. "
        "Это не процент занятости GPU.")
    doc.add_paragraph(
        "В задаче Пуассона нет временной переменной. На большой сетке объём работы ограничен "
        "одинаковым числом итераций метода сопряжённых градиентов. Такой опыт измеряет "
        "производительность, а достижение заданной точности проверяется отдельным расчётом "
        "до сходимости. В большом опыте для контроля копируется одно значение из центра "
        "сетки. Значения других узлов на диск не выводятся.")
    plotted = 0
    small = []
    seen_check = False
    for key, runs in sorted(groups.items(), key=lambda item: item[0][2] == 0):
        best = {}
        for r in sorted(runs, key=lambda x: x["total"]):
            best.setdefault(config(r), r)
        rows = [best[k] for k in sorted(best)]
        base = next((r for r in rows if r["mode"] == "seq"), None)
        if not key[2] and not seen_check:
            seen_check = True
            heading(doc, "14.1. Контрольные расчёты до сходимости")
            doc.add_paragraph(
                "На малых сетках в полное время входят сбор решения и запись всех узлов в файл. "
                "Поэтому отдельно показана скорость решения без вывода. При малом числе узлов "
                "выигрыш от распараллеливания могут перекрыть затраты на запуск ядер, "
                "копирование скаляров и синхронизацию процессов.")
        caption(doc, description(key))
        show, bars = [], []
        for r in rows:
            ratio = ["—"] * 3
            if base:
                speed = base["total"] / r["total"]
                eff = 100 * speed / resource_count(r)
                ratio = [number(speed), number(eff), number(base["solve"] / r["solve"])]
                bars.append((label(r), speed, eff))
            show.append([label(r), f'{r["px"]}×{r["py"]}', r["steps"], time_s(r["total"]),
                         time_s(r["solve"])] + ratio)
        table(doc, ["Режим", "Блоки", "Шаги", "T, с", "t, с", "S", "E, %", "s"],
              [3.3, 1.4, 1.4, 2.2, 2.2, 1.7, 1.8, 1.7], show)
        if not base:
            doc.add_paragraph("Сопоставимое последовательное время в журналах отсутствует.")
        elif key[2] and len(rows) > 1:
            caption(doc, f"Рисунок {5 + plotted}. Ускорение и эффективность по полному времени")
            chart(doc, [(description(key), bars)], tall=True)
            plotted += 1
            cpu = [r for r in rows if r["mode"] in ("mpi", "omp", "hybrid")]
            gpu = [r for r in rows if r["mode"] == "cuda"]
            if cpu and gpu:
                fastest = min(cpu, key=lambda x: x["total"])
                text = (f'Лучшее полное время среди параллельных версий на CPU показал режим {label(fastest)} '
                        f'({fastest["total"]:.4f} с). ')
                for r in gpu:
                    speed = fastest["total"] / r["total"]
                    text += (f'На {r["ranks"]} GPU программа работала в '
                             f'{max(speed, 1/speed):.2f} раза '
                             f'{"быстрее" if speed >= 1 else "медленнее"}. ')
                if len(gpu) == 2 and [r["ranks"] for r in gpu] == [1, 2]:
                    s2 = gpu[0]["total"] / gpu[1]["total"]
                    text += (f'При переходе с одного на два GPU ускорение составило {s2:.2f}, '
                             f'эффективность относительно одного GPU — {50*s2:.1f} %.')
                doc.add_paragraph(text)
        if not key[2]:
            errors = [r["diff"] for r in runs]
            doc.add_paragraph(
                f"Максимальная норма последней поправки по этой серии равна {max(errors):.4e}.")
            if base and len(rows) > 1:
                small.append((description(key), [
                    (label(r), base["solve"] / r["solve"],
                     100 * base["solve"] / (r["solve"] * resource_count(r)))
                    for r in rows]))
    if small:
        caption(doc, f"Рисунок {5 + plotted}. Контрольные сетки, время решения без вывода")
        chart(doc, small, ("Ускорение s", "Эффективность 100 s / p, %"))
    fixed = [r for key, runs in groups.items() if key[2] for r in runs]
    have = {(r["mode"], r["ranks"], r["threads"]) for r in fixed}
    required = [("seq", 1, 1), ("omp", 1, 20), ("mpi", 20, 1),
                ("hybrid", 20, 8), ("cuda", 1, 1), ("cuda", 2, 1)]
    missing = [label(dict(mode=m, ranks=n, threads=t)) for m, n, t in required if (m, n, t) not in have]
    if missing:
        doc.add_paragraph("В серии с фиксированным числом шагов отсутствуют результаты для "
                          + ", ".join(missing) + ".")


def details(doc, groups):
    if not groups:
        return
    heading(doc, "15. Времена этапов каждого запуска")
    doc.add_paragraph(
        "Все времена приведены в секундах. Первая таблица каждой серии содержит полное "
        "время T, инициализацию, расчёт коэффициентов, построение начальных векторов, "
        "вычисление Ap и (Ap, p), обновление w, r, z со скалярными произведениями, пересчёт p "
        "и отдельные ядра редукции. На CPU локальные суммы входят в соответствующие циклы.")
    doc.add_paragraph(
        "Вторая таблица содержит упаковку и распаковку границ, копирование CPU → GPU и "
        "GPU → CPU, обмен слоями между процессами, глобальные суммы MPI_Allreduce, завершение "
        "и время решения t. Ноль означает отсутствие соответствующей операции или отдельного "
        "интервала. Одинаковые номера в паре таблиц относятся к одному запуску.")
    doc.add_paragraph(
        "Время измерено по монотонным часам std::chrono::steady_clock. "
        "Указаны максимумы фаз по процессам. Завершение включает освобождение памяти, сбор "
        "статистики и MPI_Finalize. Полное время измерено на процессе 0. Максимумы могут "
        "приходиться на разные процессы. В D→H входит также чтение результата в фазе завершения. Сумма столбцов может отличаться от T.")
    def times(title, rows):
        caption(doc, title + "   ·   вычисления")
        table(doc, ["№  Режим", "T", "Иниц.", "Коэф.", "Старт", "Ap", "w, r, z", "p", "Ред."],
              [3.2] + [1.73] * 8, [[name] + [time_s(float(r[k])) for k in PHASES[:8]] for name, r in rows])
        caption(doc, title + "   ·   обмены и завершение")
        keys = ("pack", "h2d", "d2h", "halo", "collective", "finish", "solve")
        table(doc, ["№  Режим", "Упак.", "H→D", "D→H", "Слои", "Суммы", "Заверш.", "t"],
              [3.2] + [1.9] * 7, [[name] + [time_s(float(r[k])) for k in keys] for name, r in rows])

    for key, runs in groups.items():
        rows = [(f"{i}  {label(r)}", r) for i, r in enumerate(sorted(runs, key=config), 1)]
        for offset in range(0, len(rows), 9):
            times(description(key), rows[offset:offset+9])
    pilot = Path("results/pilot.txt")
    if pilot.exists():
        rows = []
        for line in pilot.read_text().splitlines():
            if line.startswith("RESULT "):
                r = dict(pair.split("=", 1) for pair in line.split()[1:])
                rows.append((f'{len(rows)+1}  {r["ranks"]} GPU', r))
        if rows:
            caption(doc, "Пробные расчёты до прерывания задания LSF 1670706")
            doc.add_paragraph(
                "Указаны четыре завершённых запуска в порядке выполнения. Строки 1 и 4 — "
                "сетка 80 × 80, строка 2 — 128 × 96, строка 3 — 16 384 × 16 384 (8 шагов). "
                "Эти данные в расчёт ускорений основной серии не входят.")
            times("Пробная серия", rows)


def previous_runs():
    with Path("results/previous.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for r in rows:
        for key in ("M", "N", "ranks", "threads"):
            r[key] = int(r[key])
        r["time"] = min(float(r[k]) for k in ("t1", "t2", "t3"))
    return rows


def appendix(doc):
    by_series = defaultdict(list)
    for r in previous_runs():
        by_series[r["series"]].append(r)
    heading(doc, "Приложение. Повторные замеры на CPU")
    doc.add_paragraph(
        "В таблицах приведены все три замера времени решения в секундах из предыдущих серий "
        "Polus. Номера заданий LSF — 1611872, 1632752 и 1635534. В разделах 7–9 для "
        "сравнения использован минимум каждого ряда. В этих запусках отдельные фазы "
        "не измерялись. Новая разбивка по фазам приведена в разделе 15.")
    for name, rows in by_series.items():
        caption(doc, "Серия " + name)
        table(doc, ["Режим", "Сетка", "Шаги", "Замер 1", "Замер 2", "Замер 3"],
              [3.7, 2.5, 1.4, 3.1, 3.1, 3.1],
              [[label(r), f'{r["M"]} × {r["N"]}', r["steps"], r["t1"], r["t2"], r["t3"]]
               for r in sorted(rows, key=lambda r: (r["M"], r["N"], config(r)))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_report")
    parser.add_argument("url")
    args = parser.parse_args()
    doc = Document(args.previous_report)
    groups, checks = read_logs()
    title(doc, args.url)
    historical(doc)
    implementation(doc, checks, groups)
    performance(doc, groups)
    details(doc, groups)
    analysis = Path("results/analysis.txt")
    if analysis.exists():
        heading(doc, "16. Анализ результатов" if groups else "15. Анализ результатов")
        for para in analysis.read_text(encoding="utf-8").split("\n\n"):
            if para.startswith("## "):
                caption(doc, para[3:].strip())
            elif para.strip():
                doc.add_paragraph(" ".join(para.strip().splitlines()))
    appendix(doc)
    doc.save("report.docx")


if __name__ == "__main__":
    main()
