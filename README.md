# mev-rl: RL для web-3 MEV-аукциона

Репозиторий магистерской работы (МФТИ, магистратура «Науки о данных»). Содержит **две независимые части**:

1. **Python-код** в `src/` — RL-агент (PPO), который выбирает размер взятки (bribe) в аукционе MEV-бандитов так, чтобы выигрывать торги с максимальной прибылью. Описание — ниже, начиная с раздела [«Установка»](#установка).
2. **Текст магистерской работы** в `thesis/` — исходники LaTeX (pdfLaTeX + bibtex), из которых собирается итоговый PDF. Описание структуры, зависимостей и сборки — в разделе [«Текст магистерской работы»](#текст-магистерской-работы).

Основное про код:
- Данные — Excel-отчёт `atlas_mev.xlsx`, лист `Atlas_top`.
- Два типа сред: без истории (`BribeEnv`) и с историей (`BribeBanditWithHistoryEnv`).
- Агент: PPO из `stable-baselines3`.
- Оценка: v1 (порог = `WIN_BRIBE`), v2 (порог = `WIN_BRIBE_v2`), MEVx-срез.
- CLI на `typer`, конфиг через `pydantic-settings`, логи и артефакты — в `artifacts/<run>/`.

## Текст магистерской работы

Все LaTeX-исходники текста ВКР лежат в каталоге `thesis/`. Этот каталог самодостаточен: PDF собирается из него независимо от Python-кода.

### Структура `thesis/`

```
thesis/
├── thesis.tex                # главный файл ВКР (single-file, без \input/\include)
├── thesis.bib                # библиография в формате BibTeX
├── thesis.bbl                # результат прогона bibtex (commit-ится, чтобы PDF можно было собрать без полного цикла)
├── utf8gost705u.bst          # стиль библиографии по ГОСТ 7.05 (UTF-8)
└── thesis_latex_template/    # исходный шаблон МФТИ (main.tex / main.pdf / bst) — используется как референс для оформления
```

`thesis.tex` устроен как один большой файл — отдельных `\input{}` / `\include{}` для глав нет. Графика подтягивается через `\graphicspath{{./}{../notebooks/}{../artifacts/}}`, поэтому при сборке рисунки из `notebooks/` и `artifacts/` доступны без копирования в `thesis/`.

### Зависимости

Шаблон рассчитан на **pdfLaTeX** + **bibtex** со стилем `utf8gost705u.bst`. XeLaTeX/fontspec с этим набором пакетов несовместим (`fontenc[T2A]` + `inputenc[utf8]` + `lmodern` + `babel-russian` подразумевают pdfLaTeX-стек).

Минимальный набор пакетов на Debian/Ubuntu (для других дистрибутивов поставьте аналоги из TeX Live):

```bash
sudo apt-get install \
    texlive-latex-base \
    texlive-latex-recommended \
    texlive-latex-extra \
    texlive-fonts-recommended \
    texlive-lang-cyrillic \
    texlive-bibtex-extra \
    latexmk
```

Используемые в `thesis.tex` пакеты (для справки, если придётся доставлять что-то вручную):
`geometry`, `fontenc[T2A]`, `inputenc[utf8]`, `lmodern`, `babel[russian]`, `float`, `flafter`, `wrapfig`, `hyperref[pdftex,unicode]`, `microtype`, `amsmath / amssymb / amsfonts`, `mathtext`, `graphicx`, `caption`, `subcaption`, `placeins`, `longtable`, `rotating`, `multirow`, `color / colortbl`, `booktabs`, `array`, `makecell`, `indentfirst`, `enumitem`, `appendix`, `tocloft`, `url`, `xspace`, `seqsplit`.

### Сборка PDF

```bash
cd thesis && latexmk -pdf thesis.tex
```

`latexmk` сам выполняет нужное число проходов pdfLaTeX и вызывает `bibtex` для библиографии. На выходе — `thesis/thesis.pdf`.

Очистка вспомогательных файлов (`.aux`, `.log`, `.toc`, `.out`, `.blg`, и т. д.) после успешной сборки:

```bash
cd thesis && latexmk -c
```

Полная очистка вместе с итоговым PDF и `.bbl` — `latexmk -C` (использовать осторожно: `thesis.bbl` закоммичен, потом его придётся восстановить отдельным прогоном `bibtex thesis`).

## Установка

Проект использует [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

После `uv sync` появляется консольная команда `mev-rl`.

## Файл данных

По умолчанию путь — `./atlas_mev.xlsx` (в корне репозитория). Положите файл туда или переопределите путь:

```bash
MEV_DATA_FILE_PATH=/path/to/report.xlsx uv run mev-rl run -e base_rl
```

## Структура кода

Проект использует плоский src layout — модули импортируются по их именам (`from config import ...`, `from data.loader import ...`).

```
src/
├── cli.py                   # typer CLI: команды run и list
├── config.py                # pydantic-settings: все параметры эксперимента
├── logging_setup.py         # console + file handler для run.log
├── data/
│   ├── loader.py            # чтение Excel + первичная фильтрация
│   ├── mevx.py              # разметка MEVx + построение df_mev_eval (рынок без MEVx)
│   ├── target.py            # WIN_BID_v2 (second price + delta) и фильтры профита
│   ├── routes.py            # фичи по ROUTE (bag-of-tokens + базовые статистики)
│   ├── splits.py            # train/test-split + упакованные SplitArrays
│   └── pipeline.py          # оркестратор: raw → mevx → target → features → split
├── embeddings/
│   ├── time_series.py       # canonicalize_route + лаги/rolling/EMA/diff + pad_sequences
│   ├── vae_model.py         # LSTMVariationalAutoencoder + ELBO loss
│   ├── trainer.py           # обучение VAE + извлечение mu-эмбеддингов
│   └── pipeline.py          # filtered_df → row-aligned embedding states
├── envs/
│   ├── stateless.py         # BribeEnv (однофазный бандит, без истории)
│   └── history.py           # BribeBanditWithHistoryEnv (обзор K из H тиков)
├── agents/
│   └── ppo_agent.py         # фабрика PPO из PPOSettings
├── evaluation/
│   ├── metrics.py           # EvaluationSummary + postprocess_bribe (+0.03 / cap 0.98)
│   ├── stateless_eval.py    # одноразовый прогон по test
│   ├── history_eval.py      # Monte Carlo (n прогонов с разными seed истории)
│   ├── baselines.py         # CONST / HIST_MAX / HIST_P90
│   └── plots.py             # cumulative profit plot (MEVx vs stateless vs history)
└── experiments/
    ├── base.py                                  # Experiment (ABC) + TwoPolicyExperimentTemplate (stateless + history flow)
    ├── base_rl_experiment.py                    # отправной эксперимент: stateless + history + сравнительный plot
    ├── ngram_route_rl_experiment.py             # тот же flow, но к bag-of-tokens добавлены биграммы и триграммы по ROUTE
    ├── embedding_rl_experiment.py               # тот же flow, но states = LSTM-VAE time-series embeddings
    ├── joint_autoencoder_rl_experiment.py       # две фазы history-PPO: онлайн LSTM-VAE → PPO на замороженном латенте
    ├── random_embeddings_rl_experiment.py       # контроль: случайные per-route векторы + learnable W·e в цикле из 50 итераций
    ├── random_embeddings_plots.py               # box-plot распределения метрик random_embeddings_rl vs reference embedding_rl
    └── registry.py                              # mapping "имя" → класс эксперимента
```

#### `joint_autoencoder_rl`: двухфазное обучение с онлайн-AE

Этот эксперимент проверяет гипотезу: если обучать автоэнкодер *вместе* с
RL-агентом, а потом переобучить RL-агента на полученных эмбеддингах, то
итоговые метрики на тесте вырастут.

* **Phase 1** — PPO обучается на `BribeBanditWithHistoryEnv` с теми же
  bag-of-tokens признаками, что и в `base_rl`. В фоновом режиме работает
  `OnlineAutoencoderTrainingCallback`: он копит наблюдения среды в
  кольцевом replay-буфере и после каждого PPO-rollout делает N
  mini-batch обновлений β-VAE (той же архитектуры
  `LSTMVariationalAutoencoder`, что и в `embedding_rl`). β линейно
  прогревается с 0 до `beta_max` за `beta_warmup_rollouts` роллаутов.
* **Phase 2** — с нуля обучается новый PPO на том же `history`-окружении,
  но с custom features extractor
  (`AutoencoderEncoderFeaturesExtractor`): наблюдение прогоняется через
  замороженный энкодер LSTM-VAE, а PPO работает уже над латентом
  размерности `latent_dim`.

На выходе — `metrics.json` со сводками обеих фаз и baselines, плюс
сравнительный график `fig_mevx_two_phase_comparison.{pdf,png}` (Phase 1
vs Phase 2 vs реализованный MEVx) и диагностика AE
`fig_autoencoder_training.{pdf,png}`.

Ключевые параметры (префикс `MEV_JOINT_AE_`):

| Переменная                             | Смысл                                                         | По умолчанию |
|----------------------------------------|---------------------------------------------------------------|--------------|
| `MEV_JOINT_AE_HIDDEN_DIM`               | Скрытая размерность LSTM-VAE                                  | `64`         |
| `MEV_JOINT_AE_LATENT_DIM`               | Размерность латента (вход PPO в Phase 2)                      | `16`         |
| `MEV_JOINT_AE_LEARNING_RATE`            | Adam lr для AE                                                | `1e-3`       |
| `MEV_JOINT_AE_REPLAY_BUFFER_SIZE`       | Размер кольцевого буфера наблюдений                           | `10000`      |
| `MEV_JOINT_AE_MINIBATCH_SIZE`           | Размер мини-батча AE                                          | `64`         |
| `MEV_JOINT_AE_UPDATES_PER_ROLLOUT`      | Количество AE-апдейтов после каждого PPO-rollout              | `10`         |
| `MEV_JOINT_AE_BETA_WARMUP_ROLLOUTS`     | KL-annealing: ролауты прогрева β от 0 до `beta_max`           | `50`         |
| `MEV_JOINT_AE_BETA_MAX`                 | Целевое значение β для β-VAE                                  | `1.0`        |
| `MEV_JOINT_AE_FREEZE_ENCODER_IN_PHASE_TWO` | Заморозить энкодер во 2-й фазе (если `false` — fine-tuning) | `true`       |
| `MEV_JOINT_AE_LOG_EVERY_N_ROLLOUTS`     | Частота логов прогресса AE-тренировки                         | `10`         |
| `MEV_JOINT_AE_DEVICE`                   | `cpu` / `cuda` / `auto` для AE                                | `auto`       |

#### `random_embeddings_rl`: контрольный эксперимент со случайными эмбеддингами

Проверяет гипотезу: насколько качество обученного PPO зависит от
содержимого эмбеддинга. Вместо VAE-эмбеддингов каждому уникальному
canonical ROUTE присваивается случайный вектор размерности
`latent_dim`, каждая компонента которого гарантированно ненулевая
(|x| ≥ `min_abs_component_value`, иначе resample).

На входе PPO политики стоит **learnable linear layer** `W`
(custom features extractor): для stateless — `Linear(latent_dim,
projected_dim)`, для history — та же `W` применяется к каждому из
`K` тиков истории (win_bribe остаётся как есть). Это даёт агенту
возможность выучить любую линейную комбинацию случайных координат —
если содержимое эмбеддинга важно, метрики на 50 итерациях должны
существенно расходиться с результатом `embedding_rl`.

Цикл: `num_iterations` независимых прогонов (по умолчанию 50),
каждый на укороченном числе таймстепов (`stateless_total_timesteps`
и `history_total_timesteps`, по умолчанию `1000`). Для каждой итерации
считается полный набор метрик (stateless v1/v2/mevx + history MC), в
конце — агрегированная статистика (mean/std/q25/q50/q75) и box-plot
распределений.

Ключевые параметры (префикс `MEV_RANDOM_EMB_`):

| Переменная                             | Смысл                                                           | По умолчанию |
|----------------------------------------|-----------------------------------------------------------------|--------------|
| `MEV_RANDOM_EMB_LATENT_DIM`             | Размерность случайного per-route вектора                        | `16`         |
| `MEV_RANDOM_EMB_PROJECTED_DIM`          | Размерность после learnable `W` (вход MLP политики)             | `16`         |
| `MEV_RANDOM_EMB_NUM_ITERATIONS`         | Количество итераций цикла (независимых наборов эмбеддингов)     | `50`         |
| `MEV_RANDOM_EMB_STATELESS_TOTAL_TIMESTEPS` | Timesteps stateless PPO (укороченное обучение)              | `1000`       |
| `MEV_RANDOM_EMB_HISTORY_TOTAL_TIMESTEPS` | Timesteps history PPO                                           | `1000`       |
| `MEV_RANDOM_EMB_BASE_RANDOM_SEED`       | Базовый seed; итерация `i` использует `base + i`                | `1000`       |
| `MEV_RANDOM_EMB_DISTRIBUTION`           | Распределение: `normal` или `uniform`                           | `normal`     |
| `MEV_RANDOM_EMB_MIN_ABS_COMPONENT_VALUE` | Минимальный модуль компоненты; при нарушении — resample        | `1e-3`       |
| `MEV_RANDOM_EMB_MAX_RESAMPLE_ATTEMPTS`  | Максимум попыток resample компоненты                            | `64`         |
| `MEV_RANDOM_EMB_REFERENCE_EMBEDDING_RL_RUN` | Имя run-а `embedding_rl` в `artifacts/` для overlay на plot | `None`       |

### Поток данных

`pipeline.prepare_experiment_data` последовательно вызывает:

1. `loader.load_raw_dataset` — читает Excel, фильтрует `MEV > 0`, оставляет строки хотя бы с одним `BID_x_SUCCESS`.
2. `mevx.annotate_mevx_participation` — размечает MEVx-строки, считает `win_bin`, `mevx_profit`, `mevx_bribe`.
3. `mevx.build_mevx_free_market` — строит `df_mev_eval`: рынок как если бы MEVx не было (используется для MEVx-сравнений).
4. `target.compute_second_price_target` — добавляет `WIN_BID_v2 = BID_{win+1} + delta`.
5. `target.filter_training_rows` — оставляет строки с валидным профитом и bribe.
6. `routes.build_route_features` — собирает state-вектор `[route_len, route_unique_cnt, consec_repeats, route_freq=0, cnt_<token>*]`. `routes.build_route_ngram_features` дополнительно добавляет блоки биграмм и триграмм (`cnt_n2_<a+b>*`, `cnt_n3_<a+b+c>*`) — используется в эксперименте `ngram_route_rl`.
7. `splits.split_dataset` — train/test-split (по умолчанию 50/50, без shuffle — хронологически).

Итог — `ExperimentData` с двумя `SplitArrays` (train, test), выровненными с MEVx-срезами.

### Среды

- `BribeEnv` (stateless): obs — вектор фичей маршрута, reward = `mev * (1 - bribe)` если `bribe > true_bribe`, иначе 0, минус гладкий штраф за приближение к краям `[0, 1]`.
- `BribeBanditWithHistoryEnv`: obs — `K` случайно выбранных тиков из последних `H`, упорядоченных хронологически, с фичами и `win_bribe`. Reward — тот же, опционально с edge-penalty (`edge_tau > 0`).

### Эксперименты

Каждый эксперимент в проекте обучает **обе** политики (stateless и history) на одном и том же сплите данных, считает метрики по обеим и в конце строит сравнительный график. Общий поток зашит в `Experiment.run`; подклассы отвечают только за настройку обучения и оценки.

| Тип                    | Обучает                                                                                                           | Что измеряет                                                                                                                                                 |
|------------------------|-------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `base_rl`              | `BribeEnv` и `BribeBanditWithHistoryEnv`                                                                          | v1 / v2 / MEVx-срез (stateless), Monte Carlo + базовые стратегии (history), cumulative profit plot                                                            |
| `ngram_route_rl`       | то же, что и `base_rl`, но state = bag-of-tokens (unigrams) + биграммы + триграммы по ROUTE                        | те же метрики, что и в `base_rl`; размер state-вектора растёт за счёт блоков `cnt_n2_<a+b>*` и `cnt_n3_<a+b+c>*`                                               |
| `embedding_rl`         | то же, но `states` = LSTM-VAE эмбеддинги ROUTE (а не bag-of-tokens)                                                | те же метрики, плюс `embedding_training_report` (per-epoch loss VAE), плюс `route_embeddings.npz` и `vae_model.pt`                                             |
| `joint_autoencoder_rl` | **две фазы** на `BribeBanditWithHistoryEnv`: PPO + онлайн LSTM-VAE (Phase 1), затем PPO на замороженном латенте AE (Phase 2) | MC-оценка Phase 1 + Phase 2 + baselines, `fig_mevx_two_phase_comparison.{pdf,png}`, `fig_autoencoder_training.{pdf,png}`, `joint_autoencoder.pt`, обе модели PPO |
| `random_embeddings_rl` | контроль: `BribeEnv` + `BribeBanditWithHistoryEnv` на **случайных** per-route векторах размерности `latent_dim` с learnable linear layer `W` на входе PPO. В цикле `num_iterations` (по умолчанию 50) генерируются независимые наборы эмбеддингов, обучение происходит на укороченном числе таймстепов | stateless (v1/v2/mevx) и history MC-оценка для каждой из 50 итераций, агрегированная статистика (mean/std/q25/q50/q75), box-plot распределения метрик, опциональное сравнение с reference-run `embedding_rl` |

## CLI

Две команды:

```bash
uv run mev-rl run --experiment <name> [--tag <tag>] [--artifacts-root <path>]
uv run mev-rl list
```

Флаги `run`:

| Флаг                     | Тип     | Обязательный | Описание                                                                   |
|--------------------------|---------|--------------|----------------------------------------------------------------------------|
| `--experiment` / `-e`    | string  | да           | Тип эксперимента (`base_rl`, `ngram_route_rl`, `embedding_rl`, `joint_autoencoder_rl`, `random_embeddings_rl`). |
| `--tag` / `-t`           | string  | нет          | Добавляется суффиксом к имени директории артефактов.                       |
| `--artifacts-root`       | path    | нет          | Переопределяет корень для артефактов (по умолчанию берётся из config).     |

Имя run-а: `<experiment>__<YYYYMMDD-HHMMSS>[__<tag>]`. Например: `base_rl__20260419-101530__baseline_v0`.

### Артефакты

В каждой run-директории сохраняются:

```
artifacts/<run>/
├── run.log                           # полные логи (console mirror)
├── inputs.json                       # дамп всего Settings (что именно использовалось)
├── metrics.json                      # метрики по обеим политикам + данные графика
├── stateless_model.zip               # обученный stateless PPO
├── history_model.zip                 # обученный history PPO
└── fig_mevx_comparison.{pdf,png}     # сравнительный plot (MEVx vs stateless vs history)
```

## Переопределение параметров

Все параметры — в `config.Settings` (модуль `src/config.py` — flat src layout). Переопределяются env-переменными с префиксом `MEV_` или `.env`-файлом в корне.

Примеры переменных (не полный список):

| Переменная                            | Смысл                                                | По умолчанию |
|---------------------------------------|------------------------------------------------------|--------------|
| `MEV_DATA_FILE_PATH`                   | Путь к Excel-файлу                                   | `./atlas_mev.xlsx` |
| `MEV_DATA_SHEET_NAME`                  | Лист Excel                                           | `Atlas_top`  |
| `MEV_DATA_TARGET_DELTA`                | Надбавка к second-price для `WIN_BID_v2`             | `0.01`       |
| `MEV_DATA_TEST_SIZE`                   | Размер тестовой выборки                              | `0.5`        |
| `MEV_PPO_LEARNING_RATE`                | learning rate PPO                                    | `1e-5`       |
| `MEV_PPO_DEVICE`                       | `cpu` / `cuda` / `auto`                              | `cpu`        |
| `MEV_TRAIN_STATELESS_TOTAL_TIMESTEPS`  | Таймстепы для stateless PPO                          | `200000`     |
| `MEV_TRAIN_HISTORY_TOTAL_TIMESTEPS`    | Таймстепы для history PPO                            | `500000`     |
| `MEV_HIST_HISTORY_TOTAL`               | Окно `H` для history env                             | `10`         |
| `MEV_HIST_HISTORY_MODEL`               | Сэмплируемое `K` из `H`                              | `5`          |
| `MEV_EVAL_MC_N_RUNS`                   | Число Monte-Carlo прогонов                           | `100`        |
| `MEV_EVAL_POST_SHIFT` / `POST_CAP`     | Постобработка ставки                                 | `0.03` / `0.98` |
| `MEV_EMB_LATENT_DIM`                   | Размерность латента LSTM-VAE                         | `16`          |
| `MEV_EMB_HIDDEN_DIM`                   | Скрытая размерность LSTM                             | `64`          |
| `MEV_EMB_EPOCHS`                       | Число эпох обучения LSTM-VAE                         | `130`         |
| `MEV_EMB_LEARNING_RATE`                | Learning rate Adam для VAE                           | `1e-3`        |
| `MEV_EMB_DEVICE`                       | `cpu` / `cuda` / `auto` для VAE                      | `auto`        |
| `MEV_EMB_MAX_SEQUENCE_LENGTH`          | Truncate route sequence length to last N тиков       | `200`         |
| `MEV_EMB_BETA_WARMUP_EPOCHS`           | KL-annealing: эпохи разогрева β от 0 до `beta_max`   | `30`          |
| `MEV_EMB_BETA_MAX`                     | Целевое значение β для β-VAE                         | `1.0`         |
| `MEV_EMB_TRAIN_ONLY_ROUTES`            | Учить VAE только на train-rows (без утечки)          | `true`        |
| `MEV_EMB_CONCAT_WITH_BAG_OF_TOKENS`    | State = concat(bag-of-tokens, embedding)             | `false`       |
| `MEV_DATA_TOP_TAIL_FRAC`               | Оставить только топ N% строк по MEV                  | `1.0`         |
| `MEV_ENV_MISS_PENALTY_COEFFICIENT`     | Доля отрицательного reward на промахе                | `0.0`         |
| `MEV_ENV_LEARNABLE_SHIFT`              | 2D action: PPO учит и сам shift вместо post_shift    | `false`       |
| `MEV_HIST_USE_LSTM_FEATURES_EXTRACTOR` | Custom LSTM-extractor поверх K тиков истории         | `false`       |
| `MEV_NGRAM_ROUTE_EXTRA_NGRAM_SIZES`    | Какие n-grams добавить к base-features в `ngram_route_rl` (JSON-массив) | `[2, 3]` |
| `MEV_ART_ROOT_DIR`                     | Корень артефактов                                    | `./artifacts` |

## Примеры запуска

Запуск отправного RL-эксперимента:

```bash
uv run mev-rl run --experiment base_rl
```

С пользовательским тегом и увеличенным числом таймстепов для stateless:

```bash
MEV_TRAIN_STATELESS_TOTAL_TIMESTEPS=500000 \
  uv run mev-rl run -e base_rl -t lr1e5_500k
```

С другим путём к данным:

```bash
MEV_DATA_FILE_PATH=/data/atlas_latest.xlsx \
  uv run mev-rl run -e base_rl -t quick_check
```

Переопределение каталога артефактов:

```bash
uv run mev-rl run -e base_rl --artifacts-root /tmp/mev_rl_runs
```

Список доступных экспериментов:

```bash
uv run mev-rl list
```

Через модуль (без установленной команды):

```bash
uv run python src/cli.py run -e base_rl
```

## Разработка

Форматирование и линтинг (обязательны перед коммитом):

```bash
uv run ruff check --fix && uv run ruff format
```

Добавить / удалить зависимость:

```bash
uv add <package>
uv remove <package>
```

## Добавление нового эксперимента

Каждый эксперимент обучает обе политики (stateless и history), поэтому общий поток (persist inputs → train → save models → evaluate → plot → save metrics) зашит в `Experiment.run`. Подклассу достаточно описать только то, что отличается от `base_rl`.

1. Создать файл `src/experiments/<name>_experiment.py` с классом, наследующимся от `Experiment` (см. `base_rl_experiment.py` как шаблон).
2. Реализовать методы `train(context) -> TrainedPolicies` (обучить обе политики и собрать test-env для history) и `evaluate(context, policies) -> dict`.
3. Задать `experiment_type: str` — имя будет использовано в CLI.
4. Зарегистрировать класс в `registry.EXPERIMENT_REGISTRY`.
5. После этого `uv run mev-rl list` покажет новый тип, а `uv run mev-rl run -e <name>` запустит его. Артефакты (обе модели, метрики, сравнительный plot) сохранятся автоматически.
