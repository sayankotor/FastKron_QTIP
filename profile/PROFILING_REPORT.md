# Профилирование генерации квантованной Qwen3.5-27B (QTIP k4 / k2)

**Вопрос:** почему end-to-end генерация медленная, хотя кастомный matvec-кернел быстрый.

**Сравнение** (их `bench_decode_only.py`, двухдлинное вычитание wall(72)−wall(8), без профайлера):

| | decode ms/tok | prefill | GPU busy/tok | ядер/tok | GPU idle (decode) | пик |
|---|---|---|---|---|---|---|
| **bf16** | **81.8** | 0.13 с | ~42 мс | 3 431 | ~49 % | 54.7 ГБ |
| **k4** | **214** | 9.47 с | ~42 мс | 8 183 | ~80 % | 18.3 ГБ |
| **k2** | **224** | 7.31 с | ~41 мс | 8 183 | ~82 % | 12.2 ГБ |

**Короткий ответ (две независимые причины):**
1. **Prefill ≈ 9.5 с (k4) / 7.3 с (k2)** против 0.13 с у bf16 — при bs>1 не вызывается ни
   decode-кернел, ни `decompress_matmat` (для 27B-шейпов он не скомпилирован), и код падает в
   `get_hatW` — **деквантизацию ВСЕХ весов torch-ом** (GPU-bound). На коротком ответе это
   ~60 % wall.
2. **Decode медленный (214 мс против 82 у bf16), хотя GPU-работа та же (~42 мс).** Причина —
   число запусков: квант гонит **8 183 ядра/tok** против 3 431 у bf16 (деквантизация/
   Hadamard/scale = отдельные мелкие ядра) → CPU не успевает их запускать → **GPU простаивает
   ~80 %**. Сам matvec — лишь **34 %** GPU-работы шага.

Итого: кернел быстрый, но в decode тонет в launch-оверхеде, а prefill вообще его не
использует. Узкое место — не в кернеле.

Инструменты: nsys 2025.2.1 (из conda-env, не ставил). **ncu не запускался** — счётчики GPU
требуют root (`RmProfilingAdminOnly=1`), см. §5.

---

## Как мерили

**Бенчмарк генерации** — их скрипт `qwen35_27b_run1/bench_decode_only.py` (без изменений):
сначала **warmup** `generate(40)`, затем **замеряемый** `generate` на промпте
`"The history of quantization"`, bs=1, greedy. decode выделяется из prefill вычитанием
wall(72)−wall(8). Отсюда числа скорости.

**Профилировщик — nsys** (NVIDIA Nsight Systems): утилита, которая запускает процесс и пишет
на таймлайн **все** запуски CUDA-ядер и их выполнение на GPU — не одно ядро, а весь процесс
целиком (разбор внутренностей одного ядра — это другой инструмент, ncu). Цепляется **к
питон-процессу**, который мы под ним стартуем (сам `generate`), и через CUPTI перехватывает
CUDA-вызовы.
- Файл-обёртка: `profile/prof_gen_nvtx.py` (квант) и `prof_gen_nvtx_bf16.py` (bf16) — грузят
  модель, гоняют тот же `generate`, добавляют ТОЛЬКО разметку (NVTX-диапазоны `prefill`/
  `decode` + `cudaProfilerStart/Stop` вокруг замера). Код модели/кернелов не тронут.
- Команда: `nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi … -o gen_* <python обёртка>` (полные команды — ниже).
- Выход: `gen_{bf16,k4_eager,k2_eager}.nsys-rep` (+`.sqlite`), из них считались все разбивки.
- Под nsys абсолютные ms/tok завышены (~1.8×, launch-латентность); доли/структура — честные.

---

## Команды профилирования (что реально запускалось)

```bash
NSYS=/home/jovyan/.mlspace/envs/skripkin_llm_proof/nsight-compute-2025.2.1/host/target-linux-x64/nsys
PY=/home/jovyan/.mlspace/envs/qtip_clean/bin/python
R=/home/jovyan/shares/SR004.nfs2/chekalina
cd $R/FastKron_QTIP

# nsys-профиль (eager), NVTX prefill/decode + cudaProfilerApi вокруг замера:
CUDA_VISIBLE_DEVICES=0 \
  $NSYS profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-event-trace=false --force-overwrite=true \
    -o profile/gen_bf16 $PY profile/prof_gen_nvtx_bf16.py
QTIP_CUDAGRAPH=0 MLP_GRAPH=0 CUDA_VISIBLE_DEVICES=0 Q27=$R/qwen35_27b_run1/quant_k4_hf \
  $NSYS profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-event-trace=false --force-overwrite=true \
    -o profile/gen_k4_eager $PY profile/prof_gen_nvtx.py
QTIP_CUDAGRAPH=0 MLP_GRAPH=0 CUDA_VISIBLE_DEVICES=2 Q27=$R/qwen35_27b_run1/quant_k2_hf \
  $NSYS profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-event-trace=false --force-overwrite=true \
    -o profile/gen_k2_eager $PY profile/prof_gen_nvtx.py

# Экспорт .sqlite (из него считались все разбивки по таймлайну ядра):
$NSYS stats --report nvtx_sum --format csv -o x gen_k4_eager.nsys-rep   # создаёт gen_k4_eager.sqlite
# далее — запросы к CUPTI_ACTIVITY_KIND_KERNEL / NVTX_EVENTS (окно NVTX=decode) на python+sqlite3.
```

---

## 1. Что за кернелы в генерации

- Кастомный кернел: `qtip-kernels/src/inference.cu` →
  `kernel_decompress_matvec<L=16,S=9,R=K,V=1,…>`, зовётся из
  `lib/codebook/bitshift.py::BitshiftLinear.forward` (путь bs==1, строки 535–566).
- bf16-базлайн: `Qwen/Qwen3.5-27B` в HF-кэше (52 ГБ, 11 шардов), `attn=sdpa`.

### 1a. Почему bf16 сейчас 81.8 ms/tok, а в «старых логах 371»

371 ms/tok — это **не bf16**. Строка из `qwen35_27b_run1/bench_cudagraph.log` с признаками
`QL=400`, `kernel=400`, `peak=18.3GB` — это **квантованная k4, naive-число (incl prefill)** от
`bench_gen_cudagraph.py` (целый `generate`/64). Сходится с моим k4 naive 343 ms/tok.
Настоящий bf16 в тех же старых логах (`bench_bf16_graph.log`, `bench_decode_only.log`) —
**85.5 / 87.2 ms/tok**, что совпадает с моими 81.8. Итог: bf16 не менялся; 371 — перепутанная
квантовая цифра.

---

## 4. Цифры профиля

### 4b. GPU-кернелы по категориям — ВСЯ генерация (k4, 11.8 с GPU, 941 652 запуска)

| категория | время | % |
|---|---|---|
| elementwise (деквант-арифметика + act/scale) | 8.12 с | **68.7** |
| reduce(sum) (trellis-декод) | 1.44 с | 12.2 |
| **QUANT matvec (ваш кернел)** | **0.92 с** | **7.7** |
| cat | 0.70 с | 5.9 |
| GEMM/matmul (attn/lm_head) | 0.42 с | 3.5 |
| Hadamard | 0.13 с | 1.1 |

Вся генерация доминируется prefill'ом: ~90 % GPU-времени — распаковка/деквантизация весов,
ваш кернел 7.7 %. k2 — то же.

### 4c. Профиль decode

| категория | bf16 | k4 | k2 |
|---|---|---|---|
| **операция matmul** (умножение на веса: bf16 — cuBLAS GEMM, квант — ваш matvec) | **69.9 %** | **48.3 %** | 47.9 % |
| elementwise (деквант-арифм./act/scale) | 17.0 % | **39.8 %** | 40.1 % |
| reduce(sum) (trellis-декод) | 2.8 % | 2.5 % | 2.5 % |
| Hadamard | — | 4.9 % | 5.0 % |
| attention / norm | 0.8 % | 0.8 % | 0.8 % |
| cat / other | 9.4 % | 3.7 % | 3.7 % |
| **ядер на токен** | **3 431** | **8 183** | **8 183** |
| **decode wall (без проф.)** | **81.8 мс** | **214 мс** | **224 мс** |
| GPU busy/token | ~42 мс | ~42 мс | ~41 мс |
| **GPU idle** | **~49 %** | **~80 %** | **~82 %** |

**Ключ:** GPU-работа на токен у bf16 и кванта ПОЧТИ ОДИНАКОВА (~42 мс). Но:
- у bf16 70 % — большие GEMM (чтение 54 ГБ весов, memory-bound, GPU занят, 3 431 ядро/tok);
- у кванта matvec лишь 34 %, остальное — обвязка
  (elementwise 40 %+Hadamard 5 %), раздробленная на **8 183 мелких ядра/tok**. CPU не
  успевает их запускать → GPU простаивает ~80 % → decode 214 мс против 82 у bf16.

Быстрый кернел **не ускоряет decode**, потому что тонет в launch-оверхеде.

### 4c.1 Разбор elementwise в decode по подкатегориям

**Что такое обвязка.** Это поэлементные операции, которые идут **до и после** главного
умножения на веса, но сами умножением на веса не являются — пред/постобработка. У bf16 их
нет; они появляются только из-за квантования (incoherence-скейлы SU/SV, деление на scale,
касты fp32↔fp16 вокруг matvec) — это и есть «налог кванта».

**Что такое модель.** Это операции самой сети, не зависящие от квантования и присутствующие
и у bf16: RMSNorm, активации (silu), RoPE, residual-сложения, конкатенации KV-кэша, токен-
миксинг DeltaNet. В таблице ниже они одинаковы у bf16/k4/k2 — значит, к кванту отношения не
имеют. На каждую линейку:

```
x → *SU → Hadamard(x) → /scale, каст fp16 → ★decompress_matvec★ → Hadamard → *SV·scale, каст → выход
```
Всё, кроме ★, — обвязка. Разбивка elementwise-ядер в decode (мс/tok · запусков/tok):

| подкатегория | тег | bf16 | k4 | k2 |
|---|---|---|---|---|
| **mul fp32 (SU/SV/scale)** | **ОБВЯЗКА** | 1.03·373 | **6.62·1973** | 6.59·1973 |
| copy/cast (generic) | ОБВЯЗКА* | 2.32·535 | 4.05·935 | 4.07·935 |
| add (residual/accum) | модель* | 1.34·535 | 2.10·935 | 1.99·935 |
| RMSNorm (pow/mean/rsqrt) | модель | 1.59·483 | 1.51·483 | 1.39·483 |
| **cast →bf16** | **ОБВЯЗКА** | 0.36·163 | 1.23·563 | 1.21·563 |
| DeltaNet (lin-attn) | модель | 1.01·224 | 1.00·224 | 0.96·224 |
| **cast →fp16** (только квант) | **ОБВЯЗКА** | 0·0 | 0.87·400 | 0.87·400 |
| silu/act | модель | 0.65·224 | 0.62·224 | 0.55·224 |
| cat (KV/rotate_half) | модель | 0.51·100 | 0.50·100 | 0.45·100 |
| mul bf16 (RoPE/gating) | модель | 0.46·144 | 0.41·144 | 0.39·144 |
| **ИТОГО** | | **9.3·2804** | **19.0·6004** | **18.5·6004** |

- **Модельные строки у всех трёх почти равны** (RMSNorm, silu, cat, DeltaNet, RoPE —
  одинаковое число запусков) → к кванту отношения не имеют. RoPE отдельным ядром не
  выделяется — он в `mul bf16` + `cat` (rotate_half).
- **Разницу дают строки ОБВЯЗКА**, которых у bf16 почти/совсем нет: `mul fp32 (SU/SV/scale)`
  +1 600 ядер/tok, `cast→fp16` +400 (у bf16 — ноль), `cast→bf16`+generic ещё +800. Итого
  **налог кванта ≈ +9.7 мс · +3 200 запусков/tok**.
- **k2 ≈ k4**: число запусков идентично (6 004/tok) — SU/SV/scale и касты от разрядности не
  зависят; GPU-время чуть меньше (2-битный matvec легче).
- Налог в GPU-времени всего +9.7 мс, а разрыв decode-wall bf16↔k4 — 132 мс → дело в
  **числе запусков**, не в мс. Цель фьюза — вшить SU/SV/scale+касты в кернел.

### 4d. CUDA API (CPU-сторона, k4)

| вызов | % | время | число |
|---|---|---|---|
| **cudaLaunchKernel** | **98.0** | 6.97 с | **935 188** |
| cuLaunchKernel | 1.1 | 0.08 с | 6 464 |
| cudaStreamSynchronize | 0.9 | 0.06 с | 198 |
| cudaMemcpyAsync | 0.1 | 0.01 с | 441 |

→ **Все 935 188 запусков идут через `cudaLaunchKernel` = 98 % CPU-API**. Синхронизаций мало
(0.9 %) — проблема не в `.item()`/`.cpu()`, а в чистой латентности запуска почти миллиона
мелких ядер. Это и есть «почему decode медленный».

### 4e. Форма вызова кернела в decode
`kernel_decompress_matvec_16_9_{K}_1_{m}_1_{numel}` — только **matvec (N=1)**, bs=1.
`decompress_matmat` (батч-путь для prefill) в трейсе **0 раз** — для 27B-шейпов не скомпилирован.

### 4f. Деквант-арифметика/касты — где в коде
Основная масса мелких ядер (elementwise/reduce/cat) — распаковка trellis и обвязка matvec
(`lib/codebook/bitshift.py`):
- `decode_1mad/2mad/3inst` (стр. 56–82): `x & mask`, `x >> k`, `(…).sum`, `.to(float32)` —
  распаковка trellis → elementwise + reduce.
- `get_hatW` + `unpack_trellis` + `torch.cat` (стр. 461, 614–623): материализация полного
  fp16-веса + конкатенация чанков (**ядро prefill**, ~9 с).
- `forward`: `x.view(-1,n).to(torch.float32)` (521), `x.to(torch.float16).T` (563),
  `self._qtip_out.T` (566); `cache_hatW`: `.float()/scale` (480), `.T.contiguous().to(
  internal_dtype)` (492/496) — касты/транспозиции вокруг matvec.

### 4g. k4 vs k2
Узкие места идентичны: decode wall k4 214 / k2 224 мс/tok, prefill k4 9.47 / k2 7.31 с,
одинаково **8 183 ядра/tok**, доля matvec в decode почти равна (k4 34.3 % / k2 33.6 %).
Отличие — память (k4 18.3 / k2 12.2 ГБ) и чуть больший prefill у k4 (больше бит на вес →
больше работы в `get_hatW`).

---

## 5. Nsight Compute (ncu) — НЕ выполнено

`cat /proc/driver/nvidia/params → RmProfilingAdminOnly: 1`: сбор аппаратных счётчиков ncu
требует root (или `modprobe nvidia NVreg_RestrictProfilingToAdminUsers=0`). Под `jovyan` ncu
упадёт с `ERR_NVGPUCTRPERM`. Менять параметр модуля/ставить ничего не стал (ваш запрет).
**Важно:** roofline-анализ кернела низкоприоритетен — кернел это 8 % (вся ген.) / 34 %
(decode) времени, а decode упирается в запуск ядер (GPU простаивает ~80 %), не во внутренности
кернела. Нужен ncu — запустите под админом, дам команду с `--launch-skip`/`--launch-count`.

---

## 6. Узкие места и исправления (по убыванию выигрыша)

1. **Prefill деквантизует ВСЮ модель torch-ом (~9.5 с, ~60 % wall).** bs>1 не берёт ни
   batch-кернел, ни bs==1-matvec-кернел; `decompress_matmat` для 27B не скомпилирован → падает
   в `get_hatW` (bitshift.py:607–623), распаковывая trellis всех 400 линеек.
   *Фиксы:* (а) скомпилировать `decompress_matmat_16_9_K_1_m_4_n` для 27B-шейпов и включить
   батч-путь (строки 592–606); либо (б) **кэшировать `hatW` после первого prefill**
   (`cache_hatW` уже есть) — убирает повтор декода на каждый вызов; либо (в) гнать prefill
   по токенам через bs==1 matvec-кернел.

2. **Decode упирается в запуск ядер — GPU простаивает ~80 %** (42 мс GPU / 214 мс wall на
   токен; `cudaLaunchKernel` 98 %, 935 188 вызовов, **8 183 ядра/tok**). Распаковка, Hadamard
   и scale раздроблены на ~5 700 мелких elementwise-ядер/tok вокруг matvec.
   *Фикс:* **вфьюзить распаковку + Hadamard + scale + matvec в один кернел** (резко сократить
   число запусков), а в пределе — собрать весь шаг decode в один вызов. Это главный рычаг.

3. **В decode ваш matvec — лишь 34 % GPU-работы; 64 % — обвязка** (elementwise 40 %+
   Hadamard 5 %), касты fp32↔fp16 и `.T/.contiguous` вокруг matvec (bitshift.py:521,563,566;
   cache_hatW:480,492).
   *Фикс:* держать активации в fp16 на всём пути; хранить транспонированную раскладку (убрать
   `.T.contiguous()`); вфьюзить Hadamard+scale в кернел. Снижает и GPU-работу, и число запусков.

---

## Воспроизведение
```bash
NSYS=/home/jovyan/.mlspace/envs/skripkin_llm_proof/nsight-compute-2025.2.1/host/target-linux-x64/nsys
PY=/home/jovyan/.mlspace/envs/qtip_clean/bin/python
cd /home/jovyan/shares/SR004.nfs2/chekalina/FastKron_QTIP
# скорость (их bench_decode_only.py, двухдлинное вычитание):
KIND=quant Q27=.../quant_k4_hf   $PY ../qwen35_27b_run1/bench_decode_only.py
KIND=bf16  Q27=Qwen/Qwen3.5-27B  $PY ../qwen35_27b_run1/bench_decode_only.py
# nsys-профиль (k4; bf16 -> prof_gen_nvtx_bf16.py):
Q27=.../quant_k4_hf $NSYS profile --trace=cuda,nvtx,osrt \
   --capture-range=cudaProfilerApi --capture-range-end=stop \
   -o profile/gen_k4_eager $PY profile/prof_gen_nvtx.py
# разбивки — по таймлайну ядра из gen_*.sqlite (NVTX=decode-окно).
```
Профили: `profile/gen_bf16.nsys-rep`, `gen_k4_eager.nsys-rep`, `gen_k2_eager.nsys-rep`
(+ `.sqlite`). Harness: `prof_gen_nvtx.py` (квант), `prof_gen_nvtx_bf16.py` (bf16).
Логи: `profile/*.log`.
