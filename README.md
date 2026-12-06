# Что узнала видеосеть

Ruslan Papina, группа М25-555

ДЗ №2 по модулю 5. Берём готовую R3D-18 (Kinetics-400) и смотрим, что она скажет про два ролика (боулинг и стрельба из лука), если перемешать кадры или подать один и тот же кадр 16 раз. Ничего не обучаем.

Отчёт: [REPORT.md](REPORT.md)

## Что где

- `homework.py` - мои четыре функции: выбор кадров, инференс, усреднение клипов, перемешивание и заморозка
- `run.py` - готовый скрипт, не трогал
- `data/` - видео, `manifest.json` и откуда взяты ролики (`SOURCES.md`)
- `outputs/` - всё, что сохраняет `run.py` (seed 42)
- `outputs_seed7/` - то же с seed 7, без видео

## Что получилось

Вероятность правильного класса, seed 42:

| видео | original | shuffled | frozen |
|---|---:|---:|---:|
| bowling | 1.000 | 1.000 | 1.000 |
| archery | 0.768 | 0.287 | 0.530 |

Top-1 везде правильный. С seed 7 перемешанный archery превращается в abseiling.

![сравнение](outputs/comparison.png)

## Как запустить

Python 3.11, хватает CPU. В первый раз скачаются веса (~127 МБ).

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python run.py
python run.py --seed 7 --output outputs_seed7
```
