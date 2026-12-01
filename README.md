# MA thesis: individual prediction of repeated digital nudge effects

Научный проект (ИТМО, ИИПЭ): индивидуальное прогнозирование эффектов повторных цифровых воздействий с учетом привыкания и восстановления реакции на данных микрорандомизированных испытаний (MRT).

## Текущий этап

Этап 1: постановка задачи, обзор литературы, загрузка HeartSteps V1, валидация протокола MRT, EDA.

Основной файл: `research_habituation_mrt.ipynb`

## Данные

HeartSteps V1 лежит в `data/heartsteps_v1/`:

- `suggestions.csv`
- `users.csv`

Источник: [klasnja/HeartStepsV1](https://github.com/klasnja/HeartStepsV1)

Если файлов нет локально, скачайте репозиторий HeartSteps V1 и положите CSV в `data/heartsteps_v1/`.

## Как запустить

1. Python 3.10+ и Jupyter.
2. Установите зависимости: `pandas`, `numpy`, `matplotlib`, `scipy` (полный список появится на следующих этапах).
3. Откройте `research_habituation_mrt.ipynb` и выполните ячейки сверху вниз.

## Репозиторий

https://github.com/zverulana/MA-thesis
