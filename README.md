# MA thesis: individual prediction of repeated digital nudge effects

Научный проект (ИТМО, ИИПЭ): индивидуальное прогнозирование эффектов повторных цифровых воздействий с учетом привыкания и восстановления реакции на данных MRT.

## Текущий этап

Этап 2: дизайн MRT (Tasks 1-3), baselines (StaticOLS, Tree, WCLS, ARX, Seq) и сравнение на HeartSteps по прогнозу Y и WCLS ATE.

Основной файл: `research_habituation_mrt.ipynb`.

## Содержимое

- `research_habituation_mrt.ipynb` - основной ноутбук;
- `data/heartsteps_v1/` - HeartSteps V1 ([источник](https://github.com/klasnja/HeartStepsV1));
- `data/results/habituation_mrt/` - таблицы и графики текущего этапа;

## Окружение

Работаю в Python 3.10+ / Jupyter. Стек этапа 2: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `statsmodels`; опционально `catboost` / `torch`.
