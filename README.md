# Индивидуальное прогнозирование эффектов повторных цифровых воздействий

НИР (3 семестр), ИТМО, ИИПЭ: Personalized Dynamic Habituation Model (PDHM) на данных микрорандомизированных испытаний.

## Состав репозитория

- `research_habituation_mrt.ipynb` - основной ноутбук с результатами экспериментов;
- `pdhm_model.py` - реализация PDHM и вспомогательные функции;
- `tests/` - автоматические проверки (pytest);
- `data/heartsteps_v1/` - HeartSteps V1 ([источник](https://github.com/klasnja/HeartStepsV1));

Метрики прогона собраны в `RESULTS` в ноутбуке. Протокол: `QUICK_RUN=True`, случайность зафиксирована `RANDOM_SEED`.
