# MA thesis: individual prediction of repeated digital nudge effects

Научный проект (ИТМО, ИИПЭ): индивидуальное прогнозирование эффектов повторных цифровых воздействий с учетом привыкания и восстановления реакции на данных MRT.

## Текущий этап

Этап 3: модель PDHM (латентная нагрузка $z$, индивидуальный прогноз $\tau$), динамический baseline ExpHabBaseline и первый прогон на HeartSteps (Task 1 по $Y$ + модельный $\hat\tau$).

Основной файл: `research_habituation_mrt.ipynb`.

## Содержимое

- `research_habituation_mrt.ipynb` - основной ноутбук;
- `data/heartsteps_v1/` - HeartSteps V1 ([источник](https://github.com/klasnja/HeartStepsV1));
- `data/results/habituation_mrt/` - таблицы и графики текущего этапа;

## Окружение

Работаю в Python 3.10+ / Jupyter. Стек этапа 3: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `statsmodels`; опционально `catboost` / `torch`.

## Что дальше

Этап 4: синтетический генератор MRT и проверка восстановления истинного $\tau$.
