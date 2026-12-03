# Индивидуальное прогнозирование эффектов повторных цифровых воздействий (ВКР / НИР, ИТМО, ИИПЭ)

Научный проект (ИТМО, ИИПЭ): индивидуальное прогнозирование эффектов повторных цифровых воздействий с учетом привыкания и восстановления реакции на данных MRT.

## Текущий этап

Этап 5A: полный цикл экспериментов (синтетика, HeartSteps, myBP), сравнение PDHM с baselines (GLM, WCLS, CatBoost, ARX, sequential), ablation, cold/warm-start, проверки на утечки; модуль `pdhm_model.py` и pytest.

Основной файл: `research_habituation_mrt.ipynb` (локальный прогон с выводами - `research_habituation_mrt_full_executed.ipynb`).

## Содержимое

- `research_habituation_mrt.ipynb` - основной ноутбук;
- `pdhm_model.py` - PDHM и вспомогательные функции;
- `scripts/` - полный пересчет и точечный rerun ячеек;
- `tests/` - audit/leakage и контроли PDHM;
- `data/heartsteps_v1/` - HeartSteps V1 ([источник](https://github.com/klasnja/HeartStepsV1));
- `data/results/habituation_mrt/` - таблицы и графики (в git не коммичу, см. `.gitignore`);

## Окружение

Работаю в Python 3.10+ / Jupyter. Стек: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `statsmodels`; опционально `catboost` / `torch`.

## Что дальше

Препринт, презентация к защите НИР, выкладка артефактов к 11.01.2027.